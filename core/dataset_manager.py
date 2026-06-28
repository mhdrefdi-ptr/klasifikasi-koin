from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import kagglehub

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
EXPECTED_SPLITS = ("train", "validation", "test")
DEFAULT_DATASET_HANDLE = "ameeeliaas/klasifikasi-koin"
DEFAULT_DATASET_ROOT = Path("datasets") / "klasifikasi-koin"
DEFAULT_MASK_ROOT = Path("datasets") / "klasifikasi-koin-masks"
KOIN_RUPIAH_LABELS = {
    "100": "Nominal Koin 100 Rupiah",
    "200": "Nominal Koin 200 Rupiah",
    "500": "Nominal Koin 500 Rupiah",
    "1000": "Nominal Koin 1000 Rupiah",
}
KOIN_RUPIAH_CLASS_IDS = tuple(KOIN_RUPIAH_LABELS)


def is_koin_rupiah_class(class_name: str) -> bool:
    return canonical_class_id(class_name) is not None


def canonical_class_id(class_name: str) -> str | None:
    if class_name in KOIN_RUPIAH_LABELS:
        return class_name
    normalized = (
        class_name.lower()
        .replace("rupiah", " ")
        .replace("koin", " ")
        .replace("coin", " ")
        .replace("rp", " ")
    )
    digits = "".join(char for char in normalized if char.isdigit())
    if digits in KOIN_RUPIAH_LABELS:
        return digits
    return None


def _koin_class_dirs(split_dir: Path) -> list[Path]:
    dirs_by_label: dict[str, Path] = {}
    for child in split_dir.iterdir() if split_dir.exists() else []:
        if not child.is_dir():
            continue
        label = canonical_class_id(child.name)
        if label is not None:
            dirs_by_label.setdefault(label, child)
    return [dirs_by_label[label] for label in KOIN_RUPIAH_CLASS_IDS if label in dirs_by_label]


def download_dataset(handle: str = DEFAULT_DATASET_HANDLE, force_download: bool = False) -> Path:
    path = Path(kagglehub.dataset_download(handle, force_download=force_download))
    return path


def _has_expected_structure(root: Path) -> bool:
    data_dir = _data_dir(root)
    return data_dir.exists() and all((data_dir / split).exists() for split in EXPECTED_SPLITS)


def _has_unsplit_structure(root: Path) -> bool:
    data_dir = _data_dir(root)
    labels = {canonical_class_id(path.name) for path in data_dir.iterdir() if path.is_dir()}
    return set(KOIN_RUPIAH_CLASS_IDS).issubset(labels)


def find_dataset_root(download_path: Path) -> Path:
    candidates = [download_path, *(p for p in download_path.rglob("*") if p.is_dir())]
    for candidate in candidates:
        if _has_expected_structure(candidate) or _has_unsplit_structure(candidate):
            return candidate
    return download_path


def prepare_local_dataset(
    download_path: Path,
    target_root: Path = DEFAULT_DATASET_ROOT,
    refresh_existing: bool = False,
) -> Path:
    target_root.parent.mkdir(parents=True, exist_ok=True)
    if target_root.exists():
        if refresh_existing:
            shutil.rmtree(target_root)
        else:
            return target_root

    split_images = _collect_split_images(download_path)
    if not split_images:
        raise ValueError("Dataset Klasifikasi Koin Rupiah tidak berisi citra yang dikenali.")

    for split in EXPECTED_SPLITS:
        for class_id in KOIN_RUPIAH_CLASS_IDS:
            (target_root / "data" / split / class_id).mkdir(parents=True, exist_ok=True)

    for split, class_images in split_images.items():
        for class_id, paths in class_images.items():
            for source in paths:
                target = _unique_target_path(target_root / "data" / split / class_id / source.name)
                shutil.copy2(source, target)

    mapping_file = target_root / "data" / "cat_to_name.json"
    mapping_file.write_text(json.dumps(KOIN_RUPIAH_LABELS, indent=2), encoding="utf-8")
    return target_root


def get_mask_root(dataset_root: Path | None = None) -> Path:
    if dataset_root is None:
        return DEFAULT_MASK_ROOT
    return dataset_root.parent / f"{dataset_root.name}-masks"


def ensure_mask_root_structure(mask_root: Path) -> None:
    for split in EXPECTED_SPLITS:
        (mask_root / split).mkdir(parents=True, exist_ok=True)


def validate_structure(dataset_root: Path) -> dict[str, Any]:
    data_dir = _data_dir(dataset_root)
    info: dict[str, Any] = {
        "dataset_root": str(dataset_root),
        "valid": False,
        "errors": [],
        "splits": {},
        "num_classes": 0,
    }

    if not data_dir.exists():
        info["errors"].append("Folder 'data' tidak ditemukan.")
        return info

    for split in EXPECTED_SPLITS:
        split_dir = data_dir / split
        if not split_dir.exists():
            info["errors"].append(f"Folder split '{split}' tidak ditemukan.")
            continue

        class_dirs = _koin_class_dirs(split_dir)
        class_ids = {canonical_class_id(path.name) for path in class_dirs}
        missing_classes = [
            class_id for class_id in KOIN_RUPIAH_CLASS_IDS if class_id not in class_ids
        ]
        if missing_classes:
            labels = ", ".join(KOIN_RUPIAH_LABELS[class_id] for class_id in missing_classes)
            info["errors"].append(f"Kelas Koin Rupiah belum lengkap di split '{split}': {labels}.")

        image_count = 0
        for class_dir in class_dirs:
            image_count += len(
                [
                    p
                    for p in class_dir.rglob("*")
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                ]
            )

        info["splits"][split] = {
            "path": str(split_dir),
            "classes": len(class_dirs),
            "images": image_count,
            "nominal_counts": {
                KOIN_RUPIAH_LABELS[class_id]: len(list_images(dataset_root, split, class_id))
                for class_id in KOIN_RUPIAH_CLASS_IDS
            },
        }

    info["num_classes"] = max((v.get("classes", 0) for v in info["splits"].values()), default=0)
    info["valid"] = len(info["errors"]) == 0
    return info


def load_label_mapping(dataset_root: Path) -> dict[str, str]:
    return dict(KOIN_RUPIAH_LABELS)


def list_classes(dataset_root: Path, split: str) -> list[str]:
    split_dir = _data_dir(dataset_root) / split
    if not split_dir.exists():
        return []
    available = {canonical_class_id(path.name) for path in _koin_class_dirs(split_dir)}
    return [class_id for class_id in KOIN_RUPIAH_CLASS_IDS if class_id in available]


def list_images(dataset_root: Path, split: str, class_name: str | None = None) -> list[Path]:
    split_dir = _data_dir(dataset_root) / split
    if not split_dir.exists():
        return []

    targets = []
    if class_name and class_name != "ALL":
        class_id = canonical_class_id(class_name)
        if class_id is None:
            return []
        targets = [
            path
            for path in _koin_class_dirs(split_dir)
            if canonical_class_id(path.name) == class_id
        ]
    else:
        targets = _koin_class_dirs(split_dir)

    images: list[Path] = []
    for target in targets:
        images.extend(
            [p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        )

    return sorted(images, key=lambda p: str(p).lower())


def summarize_split_counts(dataset_root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in EXPECTED_SPLITS:
        counts[split] = len(list_images(dataset_root, split, class_name=None))
    return counts


def summarize_nominal_counts(dataset_root: Path) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for split in EXPECTED_SPLITS:
        counts[split] = {
            label: len(list_images(dataset_root, split, class_id))
            for class_id, label in KOIN_RUPIAH_LABELS.items()
        }
    return counts


def resolve_mask_path(image_path: Path, dataset_root: Path, mask_root: Path) -> Path:
    rel = image_relative_path(dataset_root, image_path)
    return (mask_root / rel).with_suffix(".png")


def image_label(image_path: Path) -> str:
    return canonical_class_id(image_path.parent.name) or image_path.parent.name


def image_relative_path(dataset_root: Path, image_path: Path) -> Path:
    data_dir = _data_dir(dataset_root)
    try:
        return image_path.relative_to(data_dir)
    except ValueError:
        return image_path.relative_to(dataset_root)


def image_split(dataset_root: Path, image_path: Path) -> str:
    return image_relative_path(dataset_root, image_path).parts[0]


def mask_coverage_summary(dataset_root: Path, mask_root: Path) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for split in EXPECTED_SPLITS:
        images = list_images(dataset_root, split, class_name=None)
        total = len(images)
        has_mask = 0
        for image_path in images:
            if resolve_mask_path(image_path, dataset_root, mask_root).exists():
                has_mask += 1
        summary[split] = {
            "total_images": total,
            "has_mask": has_mask,
            "missing_mask": total - has_mask,
        }
    return summary


def _data_dir(dataset_root: Path) -> Path:
    data_dir = dataset_root / "data"
    return data_dir if data_dir.exists() else dataset_root


def _collect_split_images(source_root: Path) -> dict[str, dict[str, list[Path]]]:
    data_dir = _data_dir(source_root)
    if all((data_dir / split).is_dir() for split in EXPECTED_SPLITS):
        return {split: _collect_class_images(data_dir / split) for split in EXPECTED_SPLITS}

    unsplit = _collect_class_images(data_dir)
    if not unsplit:
        return {}

    split_images: dict[str, dict[str, list[Path]]] = {
        split: {class_id: [] for class_id in KOIN_RUPIAH_CLASS_IDS} for split in EXPECTED_SPLITS
    }
    for class_id, paths in unsplit.items():
        train, validation, test = _stratified_class_paths(paths)
        split_images["train"][class_id] = train
        split_images["validation"][class_id] = validation
        split_images["test"][class_id] = test
    return split_images


def _collect_class_images(root: Path) -> dict[str, list[Path]]:
    class_images: dict[str, list[Path]] = {class_id: [] for class_id in KOIN_RUPIAH_CLASS_IDS}
    for class_dir in _koin_class_dirs(root):
        class_id = canonical_class_id(class_dir.name)
        if class_id is None:
            continue
        class_images[class_id].extend(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return {
        class_id: sorted(paths, key=lambda path: str(path).lower())
        for class_id, paths in class_images.items()
        if paths
    }


def _stratified_class_paths(paths: list[Path]) -> tuple[list[Path], list[Path], list[Path]]:
    ordered = sorted(paths, key=lambda path: str(path).lower())
    total = len(ordered)
    if total < 3:
        return ordered, [], []

    validation_count = max(1, round(total * 0.15))
    test_count = max(1, round(total * 0.15))
    train_count = max(1, total - validation_count - test_count)
    if train_count + validation_count + test_count > total:
        train_count = total - validation_count - test_count

    train_end = train_count
    validation_end = train_end + validation_count
    return ordered[:train_end], ordered[train_end:validation_end], ordered[validation_end:]


def _unique_target_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    for index in range(1, 10000):
        candidate = path.with_name(f"{stem}_{index}{suffix}")
        if not candidate.exists():
            return candidate
    raise ValueError(f"Terlalu banyak file duplikat untuk {path.name}")
