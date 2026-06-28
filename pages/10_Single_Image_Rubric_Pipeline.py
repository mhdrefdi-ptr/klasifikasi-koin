from __future__ import annotations

from pathlib import Path

import streamlit as st

from core.app_state import init_state
from core.image_ops import bgr_to_rgb, read_image, resize_max
from core.single_image_pipeline import run_single_image_pipeline

init_state()


st.title("Single-Image Rubric Pipeline")
st.caption(
    "Original, preprocessing, filtering, edge detection, segmentasi Koin Tunggal, "
    "morfologi, ORB feature detection, dan ORB matching."
)

images = st.session_state.available_images
if not images:
    st.info("Pilih dataset dan sample di Dataset Manager terlebih dahulu.")
    st.stop()

selected = st.selectbox(
    "Pilih citra",
    images,
    index=images.index(st.session_state.selected_image)
    if st.session_state.selected_image in images
    else 0,
    format_func=lambda p: Path(p).name,
)
st.session_state.selected_image = selected

match_options = [p for p in images if p != selected]
match_selected = None
if match_options:
    match_selected = st.selectbox(
        "Citra pembanding ORB",
        match_options,
        index=0,
        format_func=lambda p: Path(p).name,
    )

image = resize_max(read_image(selected), 900)
match_image = resize_max(read_image(match_selected), 900) if match_selected else None
result = run_single_image_pipeline(image, match_image=match_image)

st.subheader("Original")
st.image(bgr_to_rgb(result.original), caption=Path(selected).name)

st.subheader("Preprocessing")
p1, p2, p3 = st.columns(3)
p1.image(result.preprocessing["minmax"], caption="Min-Max Normalization", clamp=True)
p2.image(result.preprocessing["contrast"], caption="Contrast Enhancement", clamp=True)
p3.image(result.preprocessing["sharpened"], caption="Sharpening", clamp=True)

st.subheader("Filtering")
f1, f2 = st.columns(2)
f1.image(result.filtering["gaussian"], caption="Gaussian Blur", clamp=True)
f2.image(result.filtering["median"], caption="Median Filter", clamp=True)

st.subheader("Edge Detection")
e1, e2 = st.columns(2)
e1.image(result.edges["sobel"], caption="Sobel", clamp=True)
e2.image(result.edges["prewitt"], caption="Prewitt", clamp=True)

st.subheader("Segmentation")
s1, s2 = st.columns(2)
s1.image(result.segmentation.mask, caption="Threshold + Largest Contour Mask", clamp=True)
if result.segmentation.coin_crop.size:
    s2.image(bgr_to_rgb(result.segmentation.coin_crop), caption="Largest Contour Crop")
else:
    s2.warning("Koin tidak terdeteksi.")
st.write(
    {
        "threshold": result.segmentation.threshold_value,
        "bounding_rect": result.segmentation.bounding_rect,
        "contour_area": round(result.segmentation.contour_area, 2),
    }
)

st.subheader("Morfologi Dasar")
m1, m2, m3, m4 = st.columns(4)
m1.image(result.basic_morphology["dilation"], caption="Dilation", clamp=True)
m2.image(result.basic_morphology["erosion"], caption="Erosion", clamp=True)
m3.image(result.basic_morphology["opening"], caption="Opening", clamp=True)
m4.image(result.basic_morphology["closing"], caption="Closing", clamp=True)

st.subheader("Morfologi Lanjutan")
a1, a2 = st.columns(2)
a1.image(result.advanced_morphology["filled"], caption="Filling Holes", clamp=True)
a2.image(result.advanced_morphology["skeleton"], caption="Skeletonization", clamp=True)
st.write(f"Hole count: {result.hole_count}")

st.subheader("ORB Feature Detection")
st.image(
    bgr_to_rgb(result.feature_detection.visualization),
    caption=f"Keypoints: {result.feature_detection.keypoint_count}",
)
if result.feature_detection.descriptors is not None:
    st.write(f"Descriptor shape: {result.feature_detection.descriptors.shape}")

st.subheader("ORB Feature Matching")
if result.feature_matching is None:
    st.info("Pilih minimal 2 citra untuk matching.")
elif result.feature_matching.visualization is None:
    st.warning("Descriptor tidak cukup untuk matching.")
else:
    st.image(
        bgr_to_rgb(result.feature_matching.visualization),
        caption=f"Matches: {result.feature_matching.match_count}",
    )

st.session_state.last_results["single_image_pipeline"] = {
    "image_path": selected,
    "original": bgr_to_rgb(result.original),
    "preprocess_minmax": result.preprocessing["minmax"],
    "preprocess_contrast": result.preprocessing["contrast"],
    "preprocess_sharpened": result.preprocessing["sharpened"],
    "filter_gaussian": result.filtering["gaussian"],
    "filter_median": result.filtering["median"],
    "edge_sobel": result.edges["sobel"],
    "edge_prewitt": result.edges["prewitt"],
    "segmentation_mask": result.segmentation.mask,
    "segmentation_crop": bgr_to_rgb(result.segmentation.coin_crop)
    if result.segmentation.coin_crop.size
    else result.segmentation.coin_crop,
    "morph_dilation": result.basic_morphology["dilation"],
    "morph_erosion": result.basic_morphology["erosion"],
    "morph_opening": result.basic_morphology["opening"],
    "morph_closing": result.basic_morphology["closing"],
    "morph_filled": result.advanced_morphology["filled"],
    "morph_skeleton": result.advanced_morphology["skeleton"],
    "orb_keypoints": bgr_to_rgb(result.feature_detection.visualization),
    "orb_matching": bgr_to_rgb(result.feature_matching.visualization)
    if result.feature_matching is not None and result.feature_matching.visualization is not None
    else None,
}
