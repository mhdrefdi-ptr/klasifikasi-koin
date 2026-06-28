from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from core.dataset_manager import (
    EXPECTED_SPLITS,
    KOIN_RUPIAH_LABELS,
    image_label,
    image_relative_path,
    image_split,
    list_images,
)
from core.evaluation import find_ground_truth_mask, iou_from_masks, load_mask
from core.exporter import EXPORT_ROOT, save_image, save_manual_matrix
from core.nominal_classifier import (
    ClassificationMetrics,
    evaluate_predictions,
    load_classifier_artifacts,
)
from core.single_image_pipeline import (
    FeatureMatchingResult,
    SingleImagePipelineResult,
    run_single_image_pipeline,
)


@dataclass(frozen=True)
class BatchReportResult:
    output_dir: Path
    image_records_csv: Path
    image_records_xlsx: Path
    metrics_csv: Path
    metrics_xlsx: Path
    confusion_matrix_csv: Path
    confusion_matrix_xlsx: Path
    confusion_matrix_png: Path
    record_count: int
    metrics: ClassificationMetrics


def generate_batch_report(
    dataset_root: Path,
    artifact_dir: Path | None = None,
    output_root: Path | None = None,
    split: str = "test",
    include_all: bool = False,
    run_id: str | None = None,
    mask_root: Path | None = None,
) -> BatchReportResult:
    """Export per-image rubric outputs and aggregate classifier metrics."""
    selected_splits = tuple(EXPECTED_SPLITS) if include_all else (split,)
    mode = "all" if include_all else split
    output_dir = _create_output_dir(output_root or EXPORT_ROOT, mode, run_id)
    image_artifact_dir = output_dir / "images"

    classifier = load_classifier_artifacts(artifact_dir)
    representative_paths = _representative_paths(dataset_root)
    rows: list[dict[str, Any]] = []
    y_true: list[str] = []
    y_pred: list[str] = []

    for image_path in _iter_images(dataset_root, selected_splits):
        actual_label = image_label(image_path)
        image = _read_image(image_path)
        representative, representative_path = _read_representative(
            actual_label, image_path, representative_paths
        )
        pipeline_result = run_single_image_pipeline(image, match_image=representative)
        prediction = classifier.predict(image)

        relative_stem = _image_stem(dataset_root, image_path)
        record_dir = image_artifact_dir / relative_stem
        artifacts = _write_pipeline_artifacts(record_dir, pipeline_result)
        evaluation = _evaluate_segmentation(
            image_path=image_path,
            dataset_root=dataset_root,
            mask_root=mask_root,
            predicted_mask=pipeline_result.segmentation.mask,
        )

        row: dict[str, Any] = {
            "image_path": str(image_path),
            "split": image_split(dataset_root, image_path),
            "actual_label": actual_label,
            "actual_label_name": KOIN_RUPIAH_LABELS.get(actual_label, actual_label),
            "predicted_label": prediction.label,
            "predicted_label_name": prediction.label_name,
            "confidence": prediction.confidence,
            "probabilities_json": json.dumps(prediction.probabilities, sort_keys=True),
            "correct": prediction.label == actual_label,
            "feature_count": prediction.feature_count,
            "contour_area": pipeline_result.segmentation.contour_area,
            "threshold_value": pipeline_result.segmentation.threshold_value,
            "bounding_rect": json.dumps(pipeline_result.segmentation.bounding_rect),
            "hole_count": pipeline_result.hole_count,
            "feature_detection_keypoint_count": (pipeline_result.feature_detection.keypoint_count),
            **artifacts,
            **_matching_fields(pipeline_result.feature_matching, representative_path),
            **evaluation,
        }
        rows.append(row)
        y_true.append(actual_label)
        y_pred.append(prediction.label)

    metrics = evaluate_predictions(y_true, y_pred, classifier.labels)
    image_records_csv, image_records_xlsx = _save_table(output_dir, "image_records", rows)
    metrics_csv, metrics_xlsx = _save_table(output_dir, "metrics", _metrics_rows(metrics))
    confusion_csv, confusion_xlsx, confusion_png = save_manual_matrix(
        output_dir, metrics.confusion_matrix, "confusion_matrix"
    )

    return BatchReportResult(
        output_dir=output_dir,
        image_records_csv=image_records_csv,
        image_records_xlsx=image_records_xlsx,
        metrics_csv=metrics_csv,
        metrics_xlsx=metrics_xlsx,
        confusion_matrix_csv=confusion_csv,
        confusion_matrix_xlsx=confusion_xlsx,
        confusion_matrix_png=confusion_png,
        record_count=len(rows),
        metrics=metrics,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Koin Rupiah batch report export.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=EXPORT_ROOT)
    parser.add_argument("--split", default="test")
    parser.add_argument("--all", action="store_true", dest="include_all")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--mask-root", type=Path, default=None)
    args = parser.parse_args(argv)

    result = generate_batch_report(
        dataset_root=args.dataset_root,
        artifact_dir=args.artifact_dir,
        output_root=args.output_root,
        split=args.split,
        include_all=args.include_all,
        run_id=args.run_id,
        mask_root=args.mask_root,
    )
    print(result.output_dir)
    return 0


def _create_output_dir(output_root: Path, mode: str, run_id: str | None) -> Path:
    safe_run_id = _safe_name(run_id or datetime.now().strftime("%Y%m%d_%H%M%S"))
    out_dir = output_root / f"batch_{_safe_name(mode)}_{safe_run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _iter_images(dataset_root: Path, splits: Iterable[str]) -> list[Path]:
    images: list[Path] = []
    for split in splits:
        images.extend(list_images(dataset_root, split))
    return sorted(images, key=lambda path: str(path).lower())


def _representative_paths(dataset_root: Path) -> dict[str, list[Path]]:
    paths: dict[str, list[Path]] = {}
    for label in KOIN_RUPIAH_LABELS:
        candidates = list_images(dataset_root, "train", label)
        if candidates:
            paths[label] = candidates
    return paths


def _read_representative(
    actual_label: str, image_path: Path, representative_paths: dict[str, list[Path]]
) -> tuple[np.ndarray | None, Path | None]:
    candidates = representative_paths.get(actual_label, [])
    representative_path = next((path for path in candidates if path != image_path), None)
    if representative_path is None:
        return None, None
    return _read_image(representative_path), representative_path


def _read_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Tidak bisa membaca image: {image_path}")
    return image


def _write_pipeline_artifacts(
    record_dir: Path, result: SingleImagePipelineResult
) -> dict[str, str]:
    fields: dict[str, str] = {
        "original_path": str(save_image(record_dir / "original.png", _rgb_image(result.original))),
        "segmentation_mask_path": str(
            save_image(record_dir / "segmentation_mask.png", result.segmentation.mask)
        ),
        "segmentation_crop_path": str(
            save_image(
                record_dir / "segmentation_crop.png",
                _rgb_image(result.segmentation.coin_crop),
            )
        ),
        "feature_detection_visualization_path": str(
            save_image(
                record_dir / "feature_detection.png",
                _rgb_image(result.feature_detection.visualization),
            )
        ),
    }

    for name, image in result.preprocessing.items():
        fields[f"preprocessing_{name}_path"] = str(
            save_image(record_dir / f"preprocessing_{name}.png", _rgb_image(image))
        )
    for name, image in result.filtering.items():
        fields[f"filtering_{name}_path"] = str(
            save_image(record_dir / f"filtering_{name}.png", _rgb_image(image))
        )
    for name, image in result.edges.items():
        fields[f"edge_{name}_path"] = str(save_image(record_dir / f"edge_{name}.png", image))
    for name, image in result.basic_morphology.items():
        fields[f"morphology_{name}_path"] = str(
            save_image(record_dir / f"morphology_{name}.png", image)
        )
    for name, image in result.advanced_morphology.items():
        fields[f"morphology_{name}_path"] = str(
            save_image(record_dir / f"morphology_{name}.png", image)
        )

    if result.feature_matching and result.feature_matching.visualization is not None:
        fields["feature_matching_visualization_path"] = str(
            save_image(
                record_dir / "feature_matching.png",
                _rgb_image(result.feature_matching.visualization),
            )
        )
    else:
        fields["feature_matching_visualization_path"] = ""

    return fields


def _matching_fields(
    matching: FeatureMatchingResult | None, representative_path: Path | None
) -> dict[str, Any]:
    if matching is None:
        return {
            "feature_matching_strategy": "none",
            "representative_image_path": str(representative_path or ""),
            "feature_matching_keypoints_a": 0,
            "feature_matching_keypoints_b": 0,
            "feature_matching_match_count": 0,
        }
    return {
        "feature_matching_strategy": "representative",
        "representative_image_path": str(representative_path or ""),
        "feature_matching_keypoints_a": matching.keypoints_a,
        "feature_matching_keypoints_b": matching.keypoints_b,
        "feature_matching_match_count": matching.match_count,
    }


def _evaluate_segmentation(
    image_path: Path,
    dataset_root: Path,
    mask_root: Path | None,
    predicted_mask: np.ndarray,
) -> dict[str, Any]:
    if mask_root is None:
        return {
            "mask_path": "",
            "mask_found": False,
            "intersection": None,
            "union": None,
            "iou": None,
        }

    gt_path = find_ground_truth_mask(image_path, dataset_root, mask_root)
    if gt_path is None:
        return {
            "mask_path": "",
            "mask_found": False,
            "intersection": None,
            "union": None,
            "iou": None,
        }

    gt_mask = load_mask(gt_path, target_shape=predicted_mask.shape)
    score = iou_from_masks(predicted_mask, gt_mask)
    return {"mask_path": str(gt_path), "mask_found": True, **score}


def _metrics_rows(metrics: ClassificationMetrics) -> list[dict[str, Any]]:
    return [
        {"metric": "accuracy", "value": metrics.accuracy},
        {"metric": "precision", "value": metrics.precision},
        {"metric": "recall", "value": metrics.recall},
        {"metric": "f1_score", "value": metrics.f1_score},
    ]


def _save_table(path: Path, name: str, rows: list[dict[str, Any]]) -> tuple[Path, Path]:
    path.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = path / f"{name}.csv"
    xlsx_path = path / f"{name}.xlsx"
    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False)
    return csv_path, xlsx_path


def _image_stem(dataset_root: Path, image_path: Path) -> Path:
    return image_relative_path(dataset_root, image_path).with_suffix("")


def _rgb_image(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.size == 0:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "-" for char in value)


if __name__ == "__main__":
    raise SystemExit(main())
