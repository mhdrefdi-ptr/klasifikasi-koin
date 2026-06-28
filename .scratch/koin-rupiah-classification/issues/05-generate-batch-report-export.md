# Generate Batch Report Export

Status: done

## Parent

.scratch/koin-rupiah-classification/PRD.md

## What to build

Add batch report export for Koin Rupiah classification. The user should run one command or app action to generate per-image rubric outputs, aggregate metrics, and confusion matrix artifacts for the test split, with optional full dataset export.

## Acceptance criteria

- [x] Batch export processes every test image by default.
- [x] Optional mode can export all 180 scoped Koin Rupiah images.
- [x] Each exported image record includes original, preprocessing, filtering, edge, segmentation, morphology, feature detection, feature matching or representative matching, classifier output, and evaluation fields.
- [x] Export includes CSV/XLSX metrics.
- [x] Export includes confusion matrix image.
- [x] Output folder naming is deterministic enough to find latest run.
- [x] Integration test verifies batch export writes expected artifacts on a small fixture dataset.

## Blocked by

- .scratch/koin-rupiah-classification/issues/03-complete-single-image-rubric-pipeline.md
- .scratch/koin-rupiah-classification/issues/04-train-evaluate-nominal-koin-classifier.md

## Comments

### 2026-06-18 - Agent

Summary: Added `core.batch_report.generate_batch_report` plus `python -m core.batch_report` command. Default exports `test`; `--all` exports train/validation/test. Outputs per-image rubric artifact paths, classifier/evaluation fields, `image_records.csv/.xlsx`, `metrics.csv/.xlsx`, and `confusion_matrix.png`.

Tests: `pytest -q` (via `.venv`), `mypy .`, `ruff check .`, `ruff format --check .`, CLI help smoke.

Files changed: `core/batch_report.py`, `tests/test_batch_report_export.py`.

Follow-up: none.
