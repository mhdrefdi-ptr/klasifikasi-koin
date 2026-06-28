from __future__ import annotations

import cv2
import numpy as np

from core.single_image_pipeline import run_single_image_pipeline


def coin_fixture(shift: int = 0) -> np.ndarray:
    image = np.full((140, 160, 3), 245, dtype=np.uint8)
    center = (80 + shift, 70)
    cv2.circle(image, center, 42, (70, 120, 190), -1)
    cv2.circle(image, center, 24, (220, 220, 235), 3)
    cv2.line(image, (center[0] - 26, 70), (center[0] + 26, 70), (20, 40, 80), 2)
    cv2.putText(image, "500", (center[0] - 28, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 30, 70), 2)
    return image


def assert_gray_uint8(image: np.ndarray, shape: tuple[int, int]) -> None:
    assert image.shape == shape
    assert image.dtype == np.uint8


def assert_binary(image: np.ndarray, shape: tuple[int, int]) -> None:
    assert_gray_uint8(image, shape)
    assert set(np.unique(image)).issubset({0, 255})


def test_single_image_pipeline_outputs_rubric_sections() -> None:
    image = coin_fixture()
    match_image = coin_fixture(shift=3)

    result = run_single_image_pipeline(image, match_image=match_image)

    shape = image.shape[:2]
    assert result.original.shape == image.shape

    assert set(result.preprocessing) == {"minmax", "contrast", "sharpened"}
    for output in result.preprocessing.values():
        assert_gray_uint8(output, shape)

    assert set(result.filtering) == {"gaussian", "median"}
    for output in result.filtering.values():
        assert_gray_uint8(output, shape)

    assert set(result.edges) == {"sobel", "prewitt"}
    for output in result.edges.values():
        assert_gray_uint8(output, shape)

    assert_binary(result.segmentation.mask, shape)
    assert result.segmentation.coin_crop.size > 0
    assert result.segmentation.bounding_rect[2] > 50
    assert result.segmentation.bounding_rect[3] > 50

    assert set(result.basic_morphology) == {"dilation", "erosion", "opening", "closing"}
    for output in result.basic_morphology.values():
        assert_binary(output, shape)

    assert set(result.advanced_morphology) == {"filled", "skeleton"}
    for output in result.advanced_morphology.values():
        assert_binary(output, shape)
    assert result.hole_count >= 0

    assert result.feature_detection.keypoint_count > 0
    assert result.feature_detection.visualization.shape == image.shape
    assert result.feature_matching is not None
    assert result.feature_matching.match_count >= 0
    if result.feature_matching.visualization is not None:
        assert result.feature_matching.visualization.ndim == 3
