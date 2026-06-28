from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from core.app_state import init_state
from core.dataset_manager import KOIN_RUPIAH_LABELS, summarize_split_counts, validate_structure
from core.nominal_classifier import (
    DEFAULT_ARTIFACT_DIR,
    ClassificationMetrics,
    TrainingRunResult,
    train_and_evaluate_nominal_classifier,
)

init_state()


def metrics_row(name: str, metrics: ClassificationMetrics) -> dict[str, float | str]:
    return {
        "Model": name,
        "Accuracy": metrics.accuracy,
        "Precision": metrics.precision,
        "Recall": metrics.recall,
        "F1-score": metrics.f1_score,
    }


def confusion_frame(metrics: ClassificationMetrics) -> pd.DataFrame:
    labels = [KOIN_RUPIAH_LABELS.get(label, label) for label in metrics.labels]
    return pd.DataFrame(metrics.confusion_matrix, index=labels, columns=labels)


def show_result(result: TrainingRunResult) -> None:
    st.subheader("Validation Metrics")
    validation_rows = [
        metrics_row("SVM RBF", result.validation_metrics["svm_rbf"]),
        metrics_row("KNN", result.validation_metrics["knn"]),
    ]
    st.dataframe(validation_rows, use_container_width=True, hide_index=True)

    st.subheader("Final Test Metrics")
    test_rows = [
        metrics_row("SVM RBF", result.test_metrics),
        metrics_row("KNN", result.comparison_test_metrics),
    ]
    st.dataframe(test_rows, use_container_width=True, hide_index=True)
    st.write("Confusion Matrix - SVM RBF")
    st.dataframe(confusion_frame(result.test_metrics), use_container_width=True)

    st.subheader("Model Artifacts")
    st.write(
        {
            "artifact_dir": str(result.artifact_dir),
            "primary_model": str(result.model_path),
            "comparison_model": str(result.comparison_model_path),
            "metadata": str(result.metadata_path),
        }
    )


st.title("Training & Evaluation")
st.caption("SVM RBF utama dan KNN pembanding memakai HOG features pada split bawaan dataset.")

if not st.session_state.dataset_root:
    st.info("Dataset belum disiapkan. Buka Dataset Manager terlebih dahulu.")
    st.stop()

dataset_root = Path(st.session_state.dataset_root)
structure = st.session_state.dataset_structure or validate_structure(dataset_root)
if not structure.get("valid", False):
    st.warning("Dataset belum valid untuk Koin Rupiah.")
    st.stop()

st.subheader("Split Dataset")
split_rows = [
    {"Split": split, "Jumlah citra": count}
    for split, count in summarize_split_counts(dataset_root).items()
]
st.dataframe(
    split_rows,
    use_container_width=True,
    hide_index=True,
)
st.write(
    {
        "training_split": "train",
        "validation_split": "validation",
        "test_split": "test",
        "primary": "SVM RBF + HOG",
        "comparison": "KNN + HOG",
    }
)

default_artifact_dir = st.session_state.last_model_artifact_dir or str(DEFAULT_ARTIFACT_DIR)
artifact_dir = Path(st.text_input("Folder artifact model", value=default_artifact_dir))

if st.button("Train & Evaluate", type="primary"):
    with st.spinner("Training SVM RBF dan KNN dengan HOG features..."):
        result = train_and_evaluate_nominal_classifier(dataset_root, artifact_dir=artifact_dir)
    st.session_state.last_model_artifact_dir = str(result.artifact_dir)
    st.session_state.last_results["nominal_classifier"] = result
    st.success("Training dan evaluasi selesai.")

result = st.session_state.last_results.get("nominal_classifier")
if isinstance(result, TrainingRunResult):
    show_result(result)
