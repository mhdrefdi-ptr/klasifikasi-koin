from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from core.dataset_manager import KOIN_RUPIAH_LABELS
from core.nominal_classifier import (
    evaluate_predictions,
    load_classifier_artifacts,
    train_and_evaluate_nominal_classifier,
)


def test_evaluate_predictions_reports_macro_metrics_and_confusion_matrix() -> None:
    metrics = evaluate_predictions(
        y_true=["100", "100", "200", "200"],
        y_pred=["100", "200", "200", "200"],
        labels=["100", "200"],
    )

    assert metrics.labels == ["100", "200"]
    assert metrics.accuracy == 0.75
    assert metrics.precision == 0.8333333333333333
    assert metrics.recall == 0.75
    assert metrics.f1_score == 0.7333333333333334
    np.testing.assert_array_equal(metrics.confusion_matrix, np.array([[1, 1], [0, 2]]))


def write_training_coin(path: Path, class_id: str, variant: int) -> None:
    idx = list(KOIN_RUPIAH_LABELS).index(class_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((96, 96, 3), 245, dtype=np.uint8)
    center = (48 + variant, 48)
    radius = 20 + (idx * 3)
    color = (70 + idx * 20, 120 + idx * 10, 190 - idx * 12)
    cv2.circle(image, center, radius, color, -1)
    cv2.circle(image, center, max(radius - 8, 8), (235, 235, 235), 2)
    cv2.putText(
        image,
        class_id,
        (center[0] - 20, center[1] + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (20, 35, 70),
        2,
    )
    assert cv2.imwrite(str(path), image)


def make_training_dataset(root: Path) -> Path:
    mapping_path = root / "data" / "cat_to_name.json"
    mapping_path.parent.mkdir(parents=True)
    mapping_path.write_text(json.dumps(KOIN_RUPIAH_LABELS), encoding="utf-8")

    for class_id in KOIN_RUPIAH_LABELS:
        for idx in range(2):
            write_training_coin(
                root / "data" / "train" / class_id / f"train_{idx}.png",
                class_id,
                idx,
            )
        write_training_coin(root / "data" / "validation" / class_id / "validation.png", class_id, 1)
        write_training_coin(root / "data" / "test" / class_id / "test.png", class_id, 2)

    return root


def test_train_evaluate_saves_hog_svm_knn_artifacts_and_reuses_them(tmp_path: Path) -> None:
    dataset_root = make_training_dataset(tmp_path / "klasifikasi-koin")

    result = train_and_evaluate_nominal_classifier(
        dataset_root=dataset_root,
        artifact_dir=tmp_path / "artifacts",
    )

    assert result.labels == list(KOIN_RUPIAH_LABELS)
    assert result.primary_model_name == "svm_rbf"
    assert result.comparison_model_name == "knn"
    assert result.split_counts == {"train": 8, "validation": 4, "test": 4}
    assert set(result.validation_metrics) == {"svm_rbf", "knn"}
    assert result.test_metrics.confusion_matrix.shape == (4, 4)
    assert result.comparison_test_metrics.confusion_matrix.shape == (4, 4)
    assert result.model_path.exists()
    assert result.comparison_model_path.exists()
    assert result.metadata_path.exists()

    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert metadata["feature_extraction"]["kind"] == "hog"
    assert metadata["training_split"] == "train"
    assert metadata["validation_split"] == "validation"
    assert metadata["test_split"] == "test"
    assert metadata["models"]["primary"]["name"] == "svm_rbf"
    assert metadata["models"]["comparison"]["name"] == "knn"

    classifier = load_classifier_artifacts(result.artifact_dir)
    image = cv2.imread(str(dataset_root / "data" / "test" / "100" / "test.png"))
    assert image is not None
    prediction = classifier.predict(image)

    assert prediction.label in result.labels
    assert prediction.label_name == KOIN_RUPIAH_LABELS[prediction.label]
    assert 0.0 <= prediction.confidence <= 1.0
    assert prediction.feature_count > 0
