from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from core.camera_classifier import classify_camera_frame_from_artifacts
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


def train_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    dataset_root = make_training_dataset(tmp_path / "klasifikasi-koin")
    result = train_and_evaluate_nominal_classifier(
        dataset_root=dataset_root,
        artifact_dir=tmp_path / "artifacts",
    )
    return dataset_root, result.artifact_dir


def test_camera_frame_with_no_visible_coin_returns_not_detected(tmp_path: Path) -> None:
    _, artifact_dir = train_artifacts(tmp_path)
    frame = np.full((140, 160, 3), 245, dtype=np.uint8)

    result = classify_camera_frame_from_artifacts(frame, artifact_dir)

    assert result.state == "no_coin"
    assert result.message == "Koin tidak terdeteksi"
    assert result.prediction is None


def test_camera_frame_with_one_coin_returns_prediction_and_confidence(tmp_path: Path) -> None:
    dataset_root, artifact_dir = train_artifacts(tmp_path)
    frame = cv2.imread(str(dataset_root / "data" / "test" / "100" / "test.png"))
    assert frame is not None

    result = classify_camera_frame_from_artifacts(frame, artifact_dir)

    assert result.state == "classified"
    assert result.segmentation is not None
    assert result.prediction is not None
    assert result.prediction.label in KOIN_RUPIAH_LABELS
    assert result.prediction.label_name == KOIN_RUPIAH_LABELS[result.prediction.label]
    assert 0.0 <= result.prediction.confidence <= 1.0


def test_camera_frame_with_multiple_contours_uses_largest_and_warns(tmp_path: Path) -> None:
    _, artifact_dir = train_artifacts(tmp_path)
    frame = np.full((160, 220, 3), 245, dtype=np.uint8)
    cv2.circle(frame, (65, 80), 42, (70, 120, 190), -1)
    cv2.circle(frame, (165, 80), 22, (90, 140, 180), -1)

    result = classify_camera_frame_from_artifacts(frame, artifact_dir)

    assert result.state == "multiple_coins"
    assert result.warning is not None
    assert "satu koin" in result.warning
    assert result.segmentation is not None
    assert result.segmentation.contour_count == 2
    assert result.segmentation.bounding_rect[0] < 40
    assert result.segmentation.bounding_rect[2] > 75
    assert result.prediction is not None
    assert result.prediction.label in KOIN_RUPIAH_LABELS
