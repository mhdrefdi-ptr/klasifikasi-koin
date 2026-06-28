from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_documents_submission_workflow_domain_and_smoke_checks() -> None:
    text = README.read_text(encoding="utf-8")

    required_phrases = [
        "pip install -r requirements.txt -r requirements-dev.txt",
        "datasets/klasifikasi-koin",
        "streamlit run streamlit_app.py",
        "Halaman 11 - Training & Evaluation",
        "python -m core.batch_report",
        "python -m scripts.klasifikasi_langsung_webcam",
        "Koin Rupiah",
        "Nominal Koin 100 Rupiah",
        "Nominal Koin 200 Rupiah",
        "Nominal Koin 500 Rupiah",
        "Nominal Koin 1000 Rupiah",
        "Koin Tunggal",
        "background polos",
        "lighting cukup",
        "tests/test_smoke_imports.py",
        "tests/test_nominal_classifier.py",
        "tests/test_batch_report_export.py",
        "tests/test_camera_classifier.py",
    ]

    for phrase in required_phrases:
        assert phrase in text

    assert "Pra-UTS" not in text
