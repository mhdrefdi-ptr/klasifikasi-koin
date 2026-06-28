# Complete Single-Image Rubric Pipeline

Status: done

## Parent

.scratch/koin-rupiah-classification/PRD.md

## What to build

Complete the per-image pipeline required by the Pra-UAS rubric for a selected Koin Rupiah image. The user should be able to view original image, preprocessing, filtering, edge detection, segmentation, morphology, feature detection, and feature matching outputs in the Streamlit app.

## Acceptance criteria

- [x] Preprocessing includes min-max normalization, contrast enhancement, and sharpening.
- [x] Filtering includes Gaussian Blur and Median Filter.
- [x] Edge detection includes Sobel and Prewitt outputs.
- [x] Segmentation separates Koin Tunggal from background using thresholding and largest contour crop.
- [x] Morfologi dasar includes dilation, erosion, opening, and closing.
- [x] Morfologi lanjutan includes filling holes, hole counting, and skeletonization.
- [x] ORB feature detection and ORB matching are demoable from the app.
- [x] Tests cover output contracts for each processing step.

## Blocked by

- .scratch/koin-rupiah-classification/issues/02-scope-dataset-to-koin-rupiah.md

## Comments

### 2026-06-18 - Agent

Summary:
- Added single-image rubric pipeline service with preprocessing, filtering, edge detection, threshold + largest-contour segmentation, morphology, ORB detection, and ORB matching outputs.
- Added Streamlit page `10_Single_Image_Rubric_Pipeline.py` to view all per-image rubric outputs in one place.
- Added contract test for every pipeline output group and updated smoke import coverage.

Tests run:
- `.venv/bin/pytest -q`
- `.venv/bin/mypy .`
- `.venv/bin/ruff check .`
- `.venv/bin/ruff format --check .`

Files changed:
- `core/single_image_pipeline.py`
- `pages/10_Single_Image_Rubric_Pipeline.py`
- `tests/test_single_image_pipeline.py`
- `tests/test_smoke_imports.py`
- `.scratch/koin-rupiah-classification/issues/03-complete-single-image-rubric-pipeline.md`

Follow-up:
- None for this issue.
