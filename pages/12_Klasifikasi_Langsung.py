from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from core.app_state import init_state
from core.camera_classifier import classify_camera_frame_from_artifacts
from core.image_ops import bgr_to_rgb
from core.nominal_classifier import DEFAULT_ARTIFACT_DIR

init_state()


def decode_camera_frame(raw_bytes: bytes) -> np.ndarray:
    encoded = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Frame kamera tidak bisa dibaca.")
    return frame


st.title("Klasifikasi Langsung")
st.caption("Koin Tunggal dengan artifact model Nominal Koin yang sudah dilatih.")

default_artifact_dir = st.session_state.last_model_artifact_dir or str(DEFAULT_ARTIFACT_DIR)
artifact_dir = Path(st.text_input("Folder artifact model", value=default_artifact_dir))
camera_frame = st.camera_input("Ambil frame koin")

if camera_frame is None:
    st.info("Ambil frame dengan satu koin jelas di atas latar kontras.")
else:
    try:
        frame = decode_camera_frame(camera_frame.getvalue())
        result = classify_camera_frame_from_artifacts(frame, artifact_dir)
    except FileNotFoundError:
        st.error("Artifact model belum ditemukan. Jalankan Training & Evaluation terlebih dahulu.")
    except ValueError as exc:
        st.error(str(exc))
    else:
        left, right = st.columns(2)
        with left:
            st.image(bgr_to_rgb(frame), caption="Frame kamera", width="stretch")

        if result.state == "no_coin":
            st.warning(result.message)
        else:
            if result.warning:
                st.warning(result.warning)

            assert result.prediction is not None
            assert result.segmentation is not None

            st.subheader("Prediksi")
            metric_left, metric_right = st.columns(2)
            metric_left.metric("Nominal Koin", result.prediction.label_name)
            metric_right.metric("Confidence", f"{result.prediction.confidence:.1%}")

            with right:
                st.image(
                    bgr_to_rgb(result.segmentation.coin_crop),
                    caption="Crop koin",
                    width="stretch",
                )
                st.image(result.segmentation.mask, caption="Mask segmentasi", width="stretch")

            st.write(
                {
                    "label": result.prediction.label,
                    "contour_count": result.segmentation.contour_count,
                    "contour_area": result.segmentation.contour_area,
                    "bounding_rect": result.segmentation.bounding_rect,
                }
            )
