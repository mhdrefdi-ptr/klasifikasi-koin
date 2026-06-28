# Scope Dataset To Koin Rupiah

Status: done

## Parent

.scratch/koin-rupiah-classification/PRD.md

## What to build

Make the dataset flow focus on Koin Rupiah only. The user should be able to download or point at the coin dataset, see only the four Nominal Koin options, and verify counts for the train, validation, and test splits.

## Acceptance criteria

- [x] Dataset manager exposes only Nominal Koin 100, 200, 500, and 1000 Rupiah.
- [x] Dataset summary shows image counts per split and per Nominal Koin.
- [x] App prevents accidental use of non-Koin Rupiah classes in training, evaluation, and demos.
- [x] Label mapping uses stable human-readable Nominal Koin names.
- [x] Regression test or fixture verifies only Koin Rupiah classes are included.

## Blocked by

- .scratch/koin-rupiah-classification/issues/01-port-pra-uts-workbench-baseline.md

## Comments

### 2026-06-18 - Agent

Summary:
- Scoped dataset manager to Koin Rupiah class IDs `100`, `200`, `500`, and `1000` only.
- Added stable labels: Nominal Koin 100, 200, 500, and 1000 Rupiah.
- Added per-split and per-Nominal Koin count summary in Dataset Manager UI.
- Made image listing, mask coverage, and selected samples ignore non-Koin classes.
- Added regression fixture covering scoped classes, stable labels, split counts, and ignored non-Koin dirs.

Tests run:
- `.venv/bin/pytest -q`
- `.venv/bin/mypy .`
- `.venv/bin/ruff check .`
- `.venv/bin/ruff format --check .`

Files changed:
- `core/dataset_manager.py`
- `pages/01_Dataset_Manager.py`
- `streamlit_app.py`
- `tests/conftest.py`
- `tests/test_koin_dataset_scope.py`
- `.scratch/koin-rupiah-classification/issues/02-scope-dataset-to-koin-rupiah.md`

Follow-up:
- None for this issue.

### 2026-06-18 - Agent Revision

Summary:
- Switched final dataset from the old coin-images scope to Kaggle `ameeeliaas/klasifikasi-koin`.
- Updated stable labels to `100`, `200`, `500`, and `1000`.
- Added fallback stratified 70/15/15 split when source dataset has class folders without split folders.
