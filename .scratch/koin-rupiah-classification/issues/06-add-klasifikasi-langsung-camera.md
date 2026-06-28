# Add Klasifikasi Langsung Camera

Status: done

## Parent

.scratch/koin-rupiah-classification/PRD.md

## What to build

Add Klasifikasi Langsung for Koin Tunggal using the trained Nominal Koin classifier. The Streamlit app should support browser camera input, and a secondary local webcam script should support OpenCV camera usage.

## Acceptance criteria

- [x] Streamlit camera input accepts a frame and attempts Koin Tunggal segmentation.
- [x] Frame with no visible coin returns a "Koin tidak terdeteksi" state instead of a forced prediction.
- [x] Frame with one coin returns Nominal Koin prediction and confidence.
- [x] Frame with multiple contours uses the largest contour and warns the user to use one coin.
- [x] OpenCV webcam script provides the same classification behavior for local demos.
- [x] Camera flow uses saved model artifacts instead of retraining.
- [x] Tests cover camera classifier states using static frame fixtures.

## Blocked by

- .scratch/koin-rupiah-classification/issues/04-train-evaluate-nominal-koin-classifier.md

## Comments

### 2026-06-18 - Agent

Summary: Added `core.camera_classifier` for camera-frame segmentation/classification states, Streamlit page `12_Klasifikasi_Langsung.py`, and `python -m scripts.klasifikasi_langsung_webcam` OpenCV demo. No-coin frames return `Koin tidak terdeteksi`; multi-contour frames use largest contour and warn.

Tests run: `.venv/bin/pytest -q`, `.venv/bin/mypy .`, `.venv/bin/ruff check .`, `.venv/bin/ruff format --check .`.

Files changed: `core/camera_classifier.py`, `pages/12_Klasifikasi_Langsung.py`, `scripts/__init__.py`, `scripts/klasifikasi_langsung_webcam.py`, `tests/test_camera_classifier.py`, `tests/test_smoke_imports.py`, `.scratch/koin-rupiah-classification/issues/06-add-klasifikasi-langsung-camera.md`.

Follow-up: none.
