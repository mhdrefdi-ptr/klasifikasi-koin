from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


MODULES = [
    "app",
    "streamlit_app",
    "core.app_state",
    "core.camera_classifier",
    "core.convolution",
    "core.cv_techniques",
    "core.dataset_manager",
    "core.evaluation",
    "core.exporter",
    "core.image_ops",
    "core.manual_lab",
    "core.matching",
    "core.morphology",
    "core.nominal_classifier",
    "core.preprocessing",
    "core.single_image_pipeline",
    "scripts.klasifikasi_langsung_webcam",
]


DATASET_PAGE = "pages/01_Dataset_Manager.py"

WORKBENCH_PAGE_FILES = [
    "pages/02_Preprocessing.py",
    "pages/03_CV_Techniques.py",
    "pages/04_Konvolusi.py",
    "pages/05_Morfologi.py",
    "pages/06_Feature_Matching.py",
    "pages/07_Evaluation_IoU.py",
    "pages/08_Manual_Calculation_Lab.py",
    "pages/09_Export_Reporting.py",
    "pages/10_Single_Image_Rubric_Pipeline.py",
    "pages/11_Training_Evaluation.py",
    "pages/12_Klasifikasi_Langsung.py",
]


def import_page(path: Path, module_name: str) -> None:
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)


def write_fixture_image(path: Path, shift: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    cv2.circle(image, (40 + shift, 40), 22, (80, 140, 210), -1)
    assert cv2.imwrite(str(path), image)


def seed_streamlit_state(tmp_path: Path) -> None:
    dataset_root = tmp_path / "klasifikasi-koin"
    mask_root = tmp_path / "klasifikasi-koin-masks"
    image_a = dataset_root / "data" / "train" / "100" / "coin_a.png"
    image_b = dataset_root / "data" / "train" / "100" / "coin_b.png"
    mask_a = mask_root / "train" / "100" / "coin_a.png"

    write_fixture_image(image_a, 0)
    write_fixture_image(image_b, 4)
    mask_a.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((80, 80), dtype=np.uint8)
    cv2.circle(mask, (40, 40), 22, 255, -1)
    assert cv2.imwrite(str(mask_a), mask)

    images = [str(image_a), str(image_b)]
    st.session_state.dataset_root = str(dataset_root)
    st.session_state.mask_root = str(mask_root)
    st.session_state.dataset_valid = True
    st.session_state.available_images = images
    st.session_state.selected_samples = images
    st.session_state.selected_image = images[0]
    st.session_state.matching_pair = images
    st.session_state.last_export_dir = str(tmp_path / "exports")
    Path(st.session_state.last_export_dir).mkdir(parents=True, exist_ok=True)


def test_streamlit_workbench_imports(tmp_path: Path) -> None:
    for module in MODULES:
        importlib.import_module(module)

    import_page(PROJECT_ROOT / DATASET_PAGE, "smoke_dataset_page")
    seed_streamlit_state(tmp_path)

    for idx, page_file in enumerate(WORKBENCH_PAGE_FILES):
        import_page(PROJECT_ROOT / page_file, f"smoke_page_{idx}")
