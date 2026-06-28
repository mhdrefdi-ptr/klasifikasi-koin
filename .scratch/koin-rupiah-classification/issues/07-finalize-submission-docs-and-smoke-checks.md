# Finalize Submission Docs And Smoke Checks

Status: done

## Parent

.scratch/koin-rupiah-classification/PRD.md

## What to build

Finalize the Pra-UAS submission surface. The repo should explain setup, dataset prep, training, evaluation, batch export, Streamlit demo, and Klasifikasi Langsung, then provide smoke checks that verify the delivered app can be run for assessment.

## Acceptance criteria

- [x] README covers install, dataset setup, Streamlit run, training, batch export, and webcam run.
- [x] Docs describe Koin Rupiah scope and Nominal Koin labels.
- [x] Docs mention expected camera conditions for Koin Tunggal.
- [x] Smoke checks verify imports, model training on fixture or small subset, batch export, and camera classifier fixture flow.
- [x] All issue statuses or comments are updated with completion notes when implementation is done.
- [x] No stale references to Pra-UTS remain in user-facing app text except historical attribution where useful.

## Blocked by

- .scratch/koin-rupiah-classification/issues/01-port-pra-uts-workbench-baseline.md
- .scratch/koin-rupiah-classification/issues/02-scope-dataset-to-koin-rupiah.md
- .scratch/koin-rupiah-classification/issues/03-complete-single-image-rubric-pipeline.md
- .scratch/koin-rupiah-classification/issues/04-train-evaluate-nominal-koin-classifier.md
- .scratch/koin-rupiah-classification/issues/05-generate-batch-report-export.md
- .scratch/koin-rupiah-classification/issues/06-add-klasifikasi-langsung-camera.md

## Comments

### 2026-06-18 - Agent

Summary:
- Expanded README into final Pra-UAS runbook: setup, dataset prep, Streamlit demo, training/evaluation, batch export, Klasifikasi Langsung, webcam run, smoke checks, local paths.
- Documented Koin Rupiah scope, Nominal Koin labels, and Koin Tunggal camera conditions.
- Removed stale Pra-UTS mention from user-facing README.
- Added README regression test for submission docs and smoke-check coverage.

Tests run:
- `.venv/bin/pytest`
- `.venv/bin/mypy .`
- `.venv/bin/ruff check .`
- `.venv/bin/ruff format --check .`

Files changed:
- `README.md`
- `tests/test_submission_docs.py`
- `.scratch/koin-rupiah-classification/issues/07-finalize-submission-docs-and-smoke-checks.md`
- `.scratch/koin-rupiah-classification/PRD.md`

Follow-up:
- None.
