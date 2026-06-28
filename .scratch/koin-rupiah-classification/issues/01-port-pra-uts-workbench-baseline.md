# Port Pra-UTS Workbench Baseline

Status: done

## Parent

.scratch/koin-rupiah-classification/PRD.md

## What to build

Bring the existing Pra-UTS Streamlit workbench shape into this repo as the runnable baseline for the Pra-UAS app. The result should open as a working Streamlit app with dataset management, core image-processing pages, feature matching, evaluation/export foundation, and project docs ready for later Koin Rupiah slices.

## Acceptance criteria

- [x] Streamlit app runs from this repo without depending on the Pra-UTS repo path.
- [x] Existing workbench pages load and keep their baseline behavior.
- [x] Required dependencies are declared for local setup.
- [x] README explains basic setup and app launch.
- [x] Smoke test or equivalent command verifies the app imports without runtime import errors.

## Blocked by

None - can start immediately

## Comments

### 2026-06-18 - Agent

Summary:
- Ported Pra-UTS Streamlit baseline into this repo: `streamlit_app.py`, `app.py`, `core/`, `pages/`.
- Added README setup/run docs, runtime/dev dependency files, tool config, `.gitignore`.
- Added smoke import test with synthetic image/mask fixture for app, core, and page modules.
- Started local Streamlit server at `http://localhost:8501`.

Tests run:
- `.venv/bin/pytest -q`
- `.venv/bin/mypy .`
- `.venv/bin/ruff check .`
- `.venv/bin/ruff format --check .`

Files changed:
- `.gitignore`
- `README.md`
- `app.py`
- `streamlit_app.py`
- `core/*`
- `pages/*`
- `pyproject.toml`
- `requirements.txt`
- `requirements-dev.txt`
- `tests/test_smoke_imports.py`
- `.scratch/koin-rupiah-classification/issues/01-port-pra-uts-workbench-baseline.md`

Follow-up:
- None for this issue. Next slice can scope dataset to Koin Rupiah labels.
