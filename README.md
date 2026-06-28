# Computer Vision Pra-UAS

Aplikasi Pra-UAS untuk klasifikasi Nominal Koin dari citra Koin Rupiah. Dataset utama memakai Kaggle `ameeeliaas/klasifikasi-koin` dengan empat Nominal Koin: 100, 200, 500, dan 1000 Rupiah.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt -r requirements-dev.txt
```

## Dataset

Dataset default:

```text
datasets/klasifikasi-koin
```

Struktur yang dipakai:

```text
datasets/klasifikasi-koin/data/train/<class_id>/*.jpg
datasets/klasifikasi-koin/data/validation/<class_id>/*.jpg
datasets/klasifikasi-koin/data/test/<class_id>/*.jpg
```

Download/prepare lewat Streamlit:

```bash
streamlit run streamlit_app.py
```

Buka halaman `01 Dataset Manager`, lalu download dataset `ameeeliaas/klasifikasi-koin`. Jika dataset belum memiliki split, aplikasi membuat split stratified 70/15/15.

Scope Koin Rupiah:

- `100` - Nominal Koin 100 Rupiah
- `200` - Nominal Koin 200 Rupiah
- `500` - Nominal Koin 500 Rupiah
- `1000` - Nominal Koin 1000 Rupiah

## Streamlit Demo

```bash
streamlit run streamlit_app.py
```

Compatibility entrypoint:

```bash
streamlit run app.py
```

Alur demo:

1. `01 Dataset Manager` - validasi dataset Koin Rupiah.
2. `10 Single Image Rubric Pipeline` - cek preprocessing, filtering, edge, segmentasi, morfologi, feature detection, feature matching.
3. `11 Training & Evaluation` - train SVM RBF + HOG, bandingkan KNN, lihat accuracy/precision/recall/F1/confusion matrix.
4. `09 Export & Reporting` - jalankan batch export dari model tersimpan.
5. `12 Klasifikasi Langsung` - uji Koin Tunggal via kamera browser.

## Training & Evaluation

Lewat UI: buka `Halaman 11 - Training & Evaluation`, pilih dataset root, lalu jalankan training.

Programmatic smoke/training:

```bash
python - <<'PY'
from pathlib import Path
from core.nominal_classifier import train_and_evaluate_nominal_classifier

result = train_and_evaluate_nominal_classifier(
    dataset_root=Path("datasets/klasifikasi-koin"),
    artifact_dir=Path("models/nominal-koin/latest"),
)
print(result.artifact_dir)
print(result.test_metrics.accuracy)
PY
```

Output model default:

```text
models/nominal-koin/latest/
```

## Batch Export

Export test split:

```bash
python -m core.batch_report \
  --dataset-root datasets/klasifikasi-koin \
  --artifact-dir models/nominal-koin/latest \
  --output-root exports
```

Export semua split scoped Koin Rupiah:

```bash
python -m core.batch_report \
  --dataset-root datasets/klasifikasi-koin \
  --artifact-dir models/nominal-koin/latest \
  --output-root exports \
  --all
```

Output berisi `image_records.csv/.xlsx`, `metrics.csv/.xlsx`, `confusion_matrix.png`, dan artefak gambar per citra.

## Klasifikasi Langsung

Kondisi kamera untuk Koin Tunggal:

- background polos
- lighting cukup
- satu Koin Rupiah di tengah frame
- jarak kamera stabil
- hindari lebih dari satu koin atau bayangan kuat

Browser camera: buka `Halaman 12 - Klasifikasi Langsung`.

OpenCV webcam:

```bash
python -m scripts.klasifikasi_langsung_webcam \
  --artifact-dir models/nominal-koin/latest
```

## Smoke Checks

```bash
pytest -q tests/test_smoke_imports.py
pytest -q tests/test_nominal_classifier.py
pytest -q tests/test_batch_report_export.py
pytest -q tests/test_camera_classifier.py
```

Full verification:

```bash
pytest
mypy .
ruff check .
ruff format --check .
```

## Local Paths

```text
datasets/klasifikasi-koin
datasets/klasifikasi-koin-masks
models/nominal-koin/latest
exports/
```

`datasets/`, `models/`, `exports/`, and `.venv/` are local-only.
