# Train Evaluate Nominal Koin Classifier

Status: done

## Parent

.scratch/koin-rupiah-classification/PRD.md

## What to build

Add end-to-end training and evaluation for Nominal Koin classification. The user should train SVM RBF with HOG features, compare KNN with the same feature extraction, save model artifacts, and view final metrics on the test split.

## Acceptance criteria

- [x] Training uses only the train split.
- [x] Validation split is available for parameter comparison.
- [x] Test split is used for final metrics only.
- [x] SVM RBF with HOG features is the primary classifier.
- [x] KNN with the same feature extraction is available as comparison.
- [x] Evaluation reports accuracy, precision, recall, F1-score, and confusion matrix.
- [x] Model artifacts and metadata are saved for reuse by batch export and Klasifikasi Langsung.
- [x] Tests cover classifier service contracts and metrics calculation on fixtures.

## Blocked by

- .scratch/koin-rupiah-classification/issues/02-scope-dataset-to-koin-rupiah.md
- .scratch/koin-rupiah-classification/issues/03-complete-single-image-rubric-pipeline.md

## Comments

### 2026-06-18 - Agent

Summary:
- Added `core.nominal_classifier` with HOG feature extraction, train-only SVM RBF tuning, KNN comparison, validation metrics, final test metrics, artifact save/load, and prediction contract.
- Added Streamlit page `11_Training_Evaluation.py` for training, validation comparison, final test metrics, confusion matrix, and artifact paths.
- Added runtime deps for scikit-learn/joblib and ignored generated `models/`.
- Added classifier fixture tests for metrics calculation, train/evaluate contract, saved artifacts, and artifact reuse.

Tests run:
- `.venv/bin/pytest -q`
- `.venv/bin/mypy .`
- `.venv/bin/ruff check .`
- `.venv/bin/ruff format --check .`

Files changed:
- `.gitignore`
- `requirements.txt`
- `core/app_state.py`
- `core/nominal_classifier.py`
- `pages/11_Training_Evaluation.py`
- `tests/test_nominal_classifier.py`
- `tests/test_smoke_imports.py`
- `.scratch/koin-rupiah-classification/issues/04-train-evaluate-nominal-koin-classifier.md`

Follow-up:
- None for this issue. Next slice can build batch report export from saved classifier artifacts.
