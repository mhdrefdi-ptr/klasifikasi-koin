from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.dataset_manager import (
    EXPECTED_SPLITS,
    KOIN_RUPIAH_LABELS,
    list_classes,
    list_images,
    load_label_mapping,
    prepare_local_dataset,
    summarize_nominal_counts,
    summarize_split_counts,
    validate_structure,
)


def write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    cv2.circle(image, (10, 10), 6, (120, 160, 200), -1)
    assert cv2.imwrite(str(path), image)


def make_coin_dataset(root: Path) -> Path:
    data = root / "data"
    data.mkdir(parents=True)

    for split in EXPECTED_SPLITS:
        write_image(data / split / "Rp 50" / f"{split}_ignored.png")
        for class_id in KOIN_RUPIAH_LABELS:
            write_image(data / split / f"Rp {class_id}" / f"{split}_{class_id}.png")

    write_image(data / "train" / "Rp 100" / "train_100_extra.png")
    return root


def test_dataset_api_scopes_coin_images_to_nominal_koin_rupiah(tmp_path: Path) -> None:
    dataset_root = make_coin_dataset(tmp_path / "klasifikasi-koin")

    assert list_classes(dataset_root, "train") == ["100", "200", "500", "1000"]
    assert load_label_mapping(dataset_root) == {
        "100": "Nominal Koin 100 Rupiah",
        "200": "Nominal Koin 200 Rupiah",
        "500": "Nominal Koin 500 Rupiah",
        "1000": "Nominal Koin 1000 Rupiah",
    }

    train_images = list_images(dataset_root, "train")
    assert len(train_images) == 5
    assert all("/Rp 50/" not in image.as_posix() for image in train_images)
    assert len(list_images(dataset_root, "train", "Rp 100")) == 2
    assert list_images(dataset_root, "train", "50") == []

    assert summarize_split_counts(dataset_root) == {"train": 5, "validation": 4, "test": 4}
    assert summarize_nominal_counts(dataset_root)["train"] == {
        "Nominal Koin 100 Rupiah": 2,
        "Nominal Koin 200 Rupiah": 1,
        "Nominal Koin 500 Rupiah": 1,
        "Nominal Koin 1000 Rupiah": 1,
    }

    structure = validate_structure(dataset_root)
    assert structure["valid"] is True
    assert structure["num_classes"] == 4
    assert structure["splits"]["train"]["classes"] == 4
    assert structure["splits"]["train"]["images"] == 5


def test_prepare_local_dataset_splits_unsplit_kaggle_class_folder(tmp_path: Path) -> None:
    source = tmp_path / "raw" / "Klasifikasi Koin - Dataset"
    for class_id in KOIN_RUPIAH_LABELS:
        for index in range(4):
            write_image(source / f"Rp {class_id}" / f"{class_id}_{index}.png")

    dataset_root = prepare_local_dataset(source, target_root=tmp_path / "prepared")

    assert list_classes(dataset_root, "train") == ["100", "200", "500", "1000"]
    assert summarize_split_counts(dataset_root) == {"train": 8, "validation": 4, "test": 4}
    assert validate_structure(dataset_root)["valid"] is True
    assert (dataset_root / "data" / "train" / "100").is_dir()
