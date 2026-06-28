from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core.dataset_manager import (
    KOIN_RUPIAH_LABELS,
    image_label,
    list_classes,
    list_images,
    load_label_mapping,
)
from core.image_ops import to_gray
from core.preprocessing import minmax_normalization
from core.single_image_pipeline import segment_largest_contour

DEFAULT_ARTIFACT_DIR = Path("models") / "nominal-koin" / "latest"


@dataclass(frozen=True)
class HogFeatureConfig:
    kind: str = "hog"
    image_size: tuple[int, int] = (96, 96)
    orientations: int = 9
    pixels_per_cell: tuple[int, int] = (8, 8)
    cells_per_block: tuple[int, int] = (2, 2)


DEFAULT_HOG_CONFIG = HogFeatureConfig()


@dataclass(frozen=True)
class ClassificationMetrics:
    labels: list[str]
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: np.ndarray


@dataclass(frozen=True)
class PredictionResult:
    label: str
    label_name: str
    confidence: float
    probabilities: dict[str, float]
    feature_count: int


@dataclass(frozen=True)
class TrainingRunResult:
    artifact_dir: Path
    model_path: Path
    comparison_model_path: Path
    metadata_path: Path
    labels: list[str]
    split_counts: dict[str, int]
    primary_model_name: str
    comparison_model_name: str
    validation_metrics: dict[str, ClassificationMetrics]
    test_metrics: ClassificationMetrics
    comparison_test_metrics: ClassificationMetrics


@dataclass(frozen=True)
class _SplitData:
    paths: list[Path]
    labels: list[str]


@dataclass(frozen=True)
class NominalKoinClassifier:
    model: Any
    labels: list[str]
    label_names: dict[str, str]
    feature_config: HogFeatureConfig

    def predict(self, image: np.ndarray) -> PredictionResult:
        features = extract_hog_features(image, self.feature_config)
        predicted = str(self.model.predict([features])[0])
        probabilities = _predict_probabilities(self.model, features, self.labels)
        confidence = probabilities.get(predicted, 0.0)

        return PredictionResult(
            label=predicted,
            label_name=self.label_names.get(predicted, predicted),
            confidence=confidence,
            probabilities=probabilities,
            feature_count=int(features.size),
        )


def evaluate_predictions(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> ClassificationMetrics:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true dan y_pred harus punya panjang sama.")

    label_list = list(labels)
    label_index = {label: idx for idx, label in enumerate(label_list)}
    matrix = np.zeros((len(label_list), len(label_list)), dtype=np.int64)

    for actual, predicted in zip(y_true, y_pred, strict=True):
        if actual not in label_index or predicted not in label_index:
            continue
        matrix[label_index[actual], label_index[predicted]] += 1

    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    precision_scores: list[float] = []
    recall_scores: list[float] = []
    f1_scores: list[float] = []

    for idx in range(len(label_list)):
        tp = float(matrix[idx, idx])
        fp = float(matrix[:, idx].sum() - matrix[idx, idx])
        fn = float(matrix[idx, :].sum() - matrix[idx, idx])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

    return ClassificationMetrics(
        labels=label_list,
        accuracy=accuracy,
        precision=float(np.mean(precision_scores)) if precision_scores else 0.0,
        recall=float(np.mean(recall_scores)) if recall_scores else 0.0,
        f1_score=float(np.mean(f1_scores)) if f1_scores else 0.0,
        confusion_matrix=matrix,
    )


def extract_hog_features(
    image: np.ndarray, config: HogFeatureConfig = DEFAULT_HOG_CONFIG
) -> np.ndarray:
    segmentation = segment_largest_contour(image)
    crop = segmentation.coin_crop if segmentation.coin_crop.size else image
    gray = minmax_normalization(to_gray(crop))
    resized = cv2.resize(gray, config.image_size, interpolation=cv2.INTER_AREA)
    features = hog(
        resized,
        orientations=config.orientations,
        pixels_per_cell=config.pixels_per_cell,
        cells_per_block=config.cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return np.asarray(features, dtype=np.float32)


def train_and_evaluate_nominal_classifier(
    dataset_root: Path,
    artifact_dir: Path | None = None,
    feature_config: HogFeatureConfig = DEFAULT_HOG_CONFIG,
) -> TrainingRunResult:
    target_dir = artifact_dir or DEFAULT_ARTIFACT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    labels = list_classes(dataset_root, "train")
    if not labels:
        raise ValueError("Dataset train tidak berisi kelas Koin Rupiah.")

    label_names = load_label_mapping(dataset_root) or dict(KOIN_RUPIAH_LABELS)
    train_data = _load_split(dataset_root, "train")
    validation_data = _load_split(dataset_root, "validation")
    test_data = _load_split(dataset_root, "test")

    x_train = _features_for_paths(train_data.paths, feature_config)
    x_validation = _features_for_paths(validation_data.paths, feature_config)
    x_test = _features_for_paths(test_data.paths, feature_config)

    svm_model, svm_validation_metrics, svm_params = _select_svm_model(
        x_train, train_data.labels, x_validation, validation_data.labels, labels
    )
    knn_model, knn_validation_metrics, knn_params = _select_knn_model(
        x_train, train_data.labels, x_validation, validation_data.labels, labels
    )

    svm_test_predictions = [str(p) for p in svm_model.predict(x_test)]
    knn_test_predictions = [str(p) for p in knn_model.predict(x_test)]
    svm_test_metrics = evaluate_predictions(test_data.labels, svm_test_predictions, labels)
    knn_test_metrics = evaluate_predictions(test_data.labels, knn_test_predictions, labels)

    model_path = target_dir / "svm_rbf.joblib"
    comparison_model_path = target_dir / "knn.joblib"
    metadata_path = target_dir / "metadata.json"

    _save_model_bundle(model_path, svm_model, labels, label_names, feature_config)
    _save_model_bundle(comparison_model_path, knn_model, labels, label_names, feature_config)
    metadata = {
        "feature_extraction": asdict(feature_config),
        "training_split": "train",
        "validation_split": "validation",
        "test_split": "test",
        "labels": labels,
        "label_names": label_names,
        "split_counts": {
            "train": len(train_data.paths),
            "validation": len(validation_data.paths),
            "test": len(test_data.paths),
        },
        "models": {
            "primary": {"name": "svm_rbf", "params": svm_params},
            "comparison": {"name": "knn", "params": knn_params},
        },
        "validation_metrics": {
            "svm_rbf": _metrics_to_dict(svm_validation_metrics),
            "knn": _metrics_to_dict(knn_validation_metrics),
        },
        "test_metrics": {
            "svm_rbf": _metrics_to_dict(svm_test_metrics),
            "knn": _metrics_to_dict(knn_test_metrics),
        },
        "artifacts": {
            "primary_model": str(model_path),
            "comparison_model": str(comparison_model_path),
            "metadata": str(metadata_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return TrainingRunResult(
        artifact_dir=target_dir,
        model_path=model_path,
        comparison_model_path=comparison_model_path,
        metadata_path=metadata_path,
        labels=labels,
        split_counts=metadata["split_counts"],
        primary_model_name="svm_rbf",
        comparison_model_name="knn",
        validation_metrics={"svm_rbf": svm_validation_metrics, "knn": knn_validation_metrics},
        test_metrics=svm_test_metrics,
        comparison_test_metrics=knn_test_metrics,
    )


def load_classifier_artifacts(artifact_dir: Path | None = None) -> NominalKoinClassifier:
    model_path = (artifact_dir or DEFAULT_ARTIFACT_DIR) / "svm_rbf.joblib"
    bundle = joblib.load(model_path)
    return NominalKoinClassifier(
        model=bundle["model"],
        labels=list(bundle["labels"]),
        label_names=dict(bundle["label_names"]),
        feature_config=_feature_config_from_dict(bundle["feature_config"]),
    )


def _load_split(dataset_root: Path, split: str) -> _SplitData:
    paths = list_images(dataset_root, split)
    if not paths:
        raise ValueError(f"Split {split} tidak berisi citra Koin Rupiah.")
    return _SplitData(paths=paths, labels=[image_label(path) for path in paths])


def _features_for_paths(paths: Sequence[Path], config: HogFeatureConfig) -> np.ndarray:
    features = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Tidak bisa membaca image: {path}")
        features.append(extract_hog_features(image, config))
    return np.vstack(features)


def _select_svm_model(
    x_train: np.ndarray,
    y_train: Sequence[str],
    x_validation: np.ndarray,
    y_validation: Sequence[str],
    labels: Sequence[str],
) -> tuple[Pipeline, ClassificationMetrics, dict[str, object]]:
    candidates: list[dict[str, object]] = [
        {"C": 1.0, "gamma": "scale"},
        {"C": 10.0, "gamma": "scale"},
    ]
    best = None
    for params in candidates:
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    SVC(
                        kernel="rbf",
                        C=float(params["C"]),
                        gamma=str(params["gamma"]),
                    ),
                ),
            ]
        )
        model.fit(x_train, list(y_train))
        predictions = [str(p) for p in model.predict(x_validation)]
        metrics = evaluate_predictions(y_validation, predictions, labels)
        if best is None or _metric_rank(metrics) > _metric_rank(best[1]):
            best = (model, metrics, params)

    assert best is not None
    return best


def _select_knn_model(
    x_train: np.ndarray,
    y_train: Sequence[str],
    x_validation: np.ndarray,
    y_validation: Sequence[str],
    labels: Sequence[str],
) -> tuple[Pipeline, ClassificationMetrics, dict[str, object]]:
    max_neighbors = len(y_train)
    candidates: list[dict[str, object]] = [
        {"n_neighbors": n} for n in sorted({1, min(3, max_neighbors)})
    ]
    best = None
    for params in candidates:
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=int(params["n_neighbors"]))),
            ]
        )
        model.fit(x_train, list(y_train))
        predictions = [str(p) for p in model.predict(x_validation)]
        metrics = evaluate_predictions(y_validation, predictions, labels)
        if best is None or _metric_rank(metrics) > _metric_rank(best[1]):
            best = (model, metrics, params)

    assert best is not None
    return best


def _metric_rank(metrics: ClassificationMetrics) -> tuple[float, float]:
    return metrics.f1_score, metrics.accuracy


def _predict_probabilities(
    model: Any, features: np.ndarray, labels: Sequence[str]
) -> dict[str, float]:
    if not hasattr(model, "predict_proba"):
        if hasattr(model, "decision_function"):
            scores = np.asarray(model.decision_function([features]), dtype=np.float64).reshape(-1)
            classes = [str(label) for label in model.classes_]
            if scores.size == 1 and len(classes) == 2:
                scores = np.array([-scores[0], scores[0]], dtype=np.float64)
            scores = scores - float(scores.max())
            exp_scores = np.exp(scores)
            total = float(exp_scores.sum())
            raw = {
                label: float(score / total)
                for label, score in zip(classes, exp_scores, strict=True)
                if total
            }
            return {label: raw.get(label, 0.0) for label in labels}

        predicted = str(model.predict([features])[0])
        return {label: 1.0 if label == predicted else 0.0 for label in labels}

    probabilities = np.asarray(model.predict_proba([features])[0], dtype=np.float64)
    classes = [str(label) for label in model.classes_]
    raw = {
        label: float(probability) for label, probability in zip(classes, probabilities, strict=True)
    }
    return {label: raw.get(label, 0.0) for label in labels}


def _save_model_bundle(
    path: Path,
    model: Any,
    labels: Sequence[str],
    label_names: dict[str, str],
    feature_config: HogFeatureConfig,
) -> None:
    joblib.dump(
        {
            "model": model,
            "labels": list(labels),
            "label_names": dict(label_names),
            "feature_config": asdict(feature_config),
        },
        path,
    )


def _feature_config_from_dict(data: dict[str, Any]) -> HogFeatureConfig:
    return HogFeatureConfig(
        kind=str(data.get("kind", "hog")),
        image_size=tuple(data.get("image_size", DEFAULT_HOG_CONFIG.image_size)),
        orientations=int(data.get("orientations", DEFAULT_HOG_CONFIG.orientations)),
        pixels_per_cell=tuple(data.get("pixels_per_cell", DEFAULT_HOG_CONFIG.pixels_per_cell)),
        cells_per_block=tuple(data.get("cells_per_block", DEFAULT_HOG_CONFIG.cells_per_block)),
    )


def _metrics_to_dict(metrics: ClassificationMetrics) -> dict[str, object]:
    return {
        "labels": metrics.labels,
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1_score": metrics.f1_score,
        "confusion_matrix": metrics.confusion_matrix.tolist(),
    }
