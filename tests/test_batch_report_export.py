from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from core.batch_report import generate_batch_report
from core.dataset_manager import KOIN_RUPIAH_LABELS
from core.nominal_classifier import train_and_evaluate_nominal_classifier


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


def test_batch_report_export_writes_test_split_artifacts(tmp_path: Path) -> None:
    dataset_root = make_training_dataset(tmp_path / "klasifikasi-koin")
    training = train_and_evaluate_nominal_classifier(
        dataset_root=dataset_root,
        artifact_dir=tmp_path / "model-artifacts",
    )

    result = generate_batch_report(
        dataset_root=dataset_root,
        artifact_dir=training.artifact_dir,
        output_root=tmp_path / "exports",
        run_id="fixture",
    )

    assert result.output_dir == tmp_path / "exports" / "batch_test_fixture"
    assert result.record_count == 4
    assert result.image_records_csv.exists()
    assert result.image_records_xlsx.exists()
    assert result.metrics_csv.exists()
    assert result.metrics_xlsx.exists()
    assert result.confusion_matrix_png.exists()

    records = pd.read_csv(result.image_records_csv)
    assert len(records) == 4
    assert set(records["split"]) == {"test"}
    assert set(records["actual_label"].astype(str)) == set(KOIN_RUPIAH_LABELS)
    assert set(records["feature_matching_strategy"]) == {"representative"}

    required_columns = {
        "original_path",
        "preprocessing_minmax_path",
        "filtering_gaussian_path",
        "edge_sobel_path",
        "segmentation_mask_path",
        "morphology_closing_path",
        "feature_detection_visualization_path",
        "feature_matching_strategy",
        "predicted_label",
        "predicted_label_name",
        "confidence",
        "correct",
        "iou",
    }
    assert required_columns.issubset(records.columns)

    sample_paths = [
        records.loc[0, "original_path"],
        records.loc[0, "segmentation_mask_path"],
        records.loc[0, "feature_detection_visualization_path"],
    ]
    for exported_path in sample_paths:
        image = cv2.imread(exported_path)
        assert image is not None

    probabilities = json.loads(records.loc[0, "probabilities_json"])
    assert set(probabilities) == set(KOIN_RUPIAH_LABELS)

    metrics = pd.read_csv(result.metrics_csv)
    assert set(metrics["metric"]) >= {"accuracy", "precision", "recall", "f1_score"}


def test_batch_report_export_can_include_all_scoped_images(tmp_path: Path) -> None:
    dataset_root = make_training_dataset(tmp_path / "klasifikasi-koin")
    training = train_and_evaluate_nominal_classifier(
        dataset_root=dataset_root,
        artifact_dir=tmp_path / "model-artifacts",
    )

    result = generate_batch_report(
        dataset_root=dataset_root,
        artifact_dir=training.artifact_dir,
        output_root=tmp_path / "exports",
        include_all=True,
        run_id="fixture",
    )

    assert result.output_dir == tmp_path / "exports" / "batch_all_fixture"
    assert result.record_count == 16

    records = pd.read_csv(result.image_records_csv)
    assert len(records) == 16
    assert set(records["split"]) == {"train", "validation", "test"}
