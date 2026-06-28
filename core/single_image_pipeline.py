from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize

from core.convolution import gaussian_blur, prewitt_edges, sobel_edges
from core.image_ops import binary_mask, to_gray
from core.matching import bf_match, orb_detect
from core.morphology import closing, fill_holes, opening
from core.preprocessing import contrast_enhancement, minmax_normalization, sharpening


@dataclass(frozen=True)
class SegmentationResult:
    mask: np.ndarray
    coin_crop: np.ndarray
    bounding_rect: tuple[int, int, int, int]
    contour_area: float
    threshold_value: int


@dataclass(frozen=True)
class FeatureDetectionResult:
    keypoint_count: int
    descriptors: np.ndarray | None
    visualization: np.ndarray


@dataclass(frozen=True)
class FeatureMatchingResult:
    keypoints_a: int
    keypoints_b: int
    match_count: int
    visualization: np.ndarray | None


@dataclass(frozen=True)
class SingleImagePipelineResult:
    original: np.ndarray
    preprocessing: dict[str, np.ndarray]
    filtering: dict[str, np.ndarray]
    edges: dict[str, np.ndarray]
    segmentation: SegmentationResult
    basic_morphology: dict[str, np.ndarray]
    advanced_morphology: dict[str, np.ndarray]
    hole_count: int
    feature_detection: FeatureDetectionResult
    feature_matching: FeatureMatchingResult | None


def median_filter(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    return cv2.medianBlur(to_gray(image), ksize)


def segment_largest_contour(image: np.ndarray) -> SegmentationResult:
    gray = to_gray(image)
    threshold_value, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask, contour, area = _select_coin_mask(gray, otsu)

    if contour is None:
        empty_crop = image[0:0, 0:0].copy()
        return SegmentationResult(mask, empty_crop, (0, 0, 0, 0), 0.0, int(threshold_value))

    x, y, w, h = cv2.boundingRect(contour)
    return SegmentationResult(
        mask, image[y : y + h, x : x + w].copy(), (x, y, w, h), area, int(threshold_value)
    )


def count_holes(binary_image: np.ndarray, min_area: float = 8.0) -> int:
    img = binary_mask(binary_image)
    contours, hierarchy = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    return sum(
        1
        for index, relation in enumerate(hierarchy[0])
        if relation[3] != -1 and cv2.contourArea(contours[index]) >= min_area
    )


def skeleton(binary_image: np.ndarray) -> np.ndarray:
    img = binary_mask(binary_image) > 0
    return (skeletonize(img).astype(np.uint8) * 255).astype(np.uint8)


def run_single_image_pipeline(
    image: np.ndarray, match_image: np.ndarray | None = None
) -> SingleImagePipelineResult:
    original = image.copy()
    gaussian, _ = gaussian_blur(original)
    segmentation = segment_largest_contour(original)
    mask = segmentation.mask
    kernel = np.ones((3, 3), np.uint8)

    opened, _ = opening(mask)
    closed, _ = closing(mask)
    filled = fill_holes(closed)
    keypoints, descriptors, keypoint_vis = orb_detect(original)
    matching = _feature_matching(original, match_image)

    sobel, _ = sobel_edges(original)
    prewitt, _ = prewitt_edges(original)

    return SingleImagePipelineResult(
        original=original,
        preprocessing={
            "minmax": minmax_normalization(original),
            "contrast": contrast_enhancement(original),
            "sharpened": sharpening(original),
        },
        filtering={
            "gaussian": gaussian,
            "median": median_filter(original),
        },
        edges={
            "sobel": sobel,
            "prewitt": prewitt,
        },
        segmentation=segmentation,
        basic_morphology={
            "dilation": cv2.dilate(mask, kernel, iterations=1),
            "erosion": cv2.erode(mask, kernel, iterations=1),
            "opening": opened,
            "closing": closed,
        },
        advanced_morphology={
            "filled": filled,
            "skeleton": skeleton(filled),
        },
        hole_count=count_holes(closed),
        feature_detection=FeatureDetectionResult(
            keypoint_count=len(keypoints),
            descriptors=descriptors,
            visualization=keypoint_vis,
        ),
        feature_matching=matching,
    )


def _feature_matching(
    image: np.ndarray, match_image: np.ndarray | None
) -> FeatureMatchingResult | None:
    if match_image is None:
        return None

    result = bf_match(image, match_image)
    return FeatureMatchingResult(
        keypoints_a=len(result["keypoints_a"]),
        keypoints_b=len(result["keypoints_b"]),
        match_count=len(result["matches"]),
        visualization=result["match_vis"],
    )


def _select_coin_mask(
    gray: np.ndarray, otsu_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None, float]:
    candidates = [otsu_mask, cv2.bitwise_not(otsu_mask)]
    best: tuple[float, np.ndarray, np.ndarray | None, float] | None = None

    for candidate in candidates:
        contour, area, touches_border = _largest_contour(candidate)
        if contour is None:
            continue
        score = area * (0.2 if touches_border else 1.0)
        if best is None or score > best[0]:
            clean = np.zeros_like(gray, dtype=np.uint8)
            cv2.drawContours(clean, [contour], -1, 255, thickness=cv2.FILLED)
            best = (score, clean, contour, area)

    if best is None:
        return np.zeros_like(gray, dtype=np.uint8), None, 0.0
    return best[1], best[2], best[3]


def _largest_contour(binary_image: np.ndarray) -> tuple[np.ndarray | None, float, bool]:
    contours, _ = cv2.findContours(
        binary_mask(binary_image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None, 0.0, False

    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    x, y, w, h = cv2.boundingRect(contour)
    height, width = binary_image.shape[:2]
    touches_border = x <= 0 or y <= 0 or x + w >= width or y + h >= height
    return contour, area, touches_border
