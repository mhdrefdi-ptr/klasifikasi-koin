from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from core.image_ops import binary_mask, to_gray
from core.nominal_classifier import (
    NominalKoinClassifier,
    PredictionResult,
    load_classifier_artifacts,
)

CameraState = Literal["no_coin", "classified", "multiple_coins"]


@dataclass
class CameraSegmentationResult:
    mask: np.ndarray
    coin_crop: np.ndarray
    bounding_rect: tuple[int, int, int, int]
    contour_area: float
    threshold_value: int
    contour_count: int


@dataclass
class CameraClassificationResult:
    state: CameraState
    message: str
    segmentation: CameraSegmentationResult | None
    prediction: PredictionResult | None
    warning: str | None = None


def classify_camera_frame_from_artifacts(
    frame: np.ndarray, artifact_dir: Path | None = None
) -> CameraClassificationResult:
    classifier = load_classifier_artifacts(artifact_dir)
    return classify_camera_frame(frame, classifier)


def classify_camera_frame(
    frame: np.ndarray,
    classifier: NominalKoinClassifier,
    min_contour_area_ratio: float = 0.01,
    max_contour_area_ratio: float = 0.75,
) -> CameraClassificationResult:
    segmentation = segment_camera_coin(
        frame,
        min_contour_area_ratio=min_contour_area_ratio,
        max_contour_area_ratio=max_contour_area_ratio,
    )
    if segmentation is None:
        return CameraClassificationResult(
            state="no_coin",
            message="Koin tidak terdeteksi",
            segmentation=None,
            prediction=None,
        )

    prediction = classifier.predict(segmentation.coin_crop)
    if segmentation.contour_count > 1:
        return CameraClassificationResult(
            state="multiple_coins",
            message=prediction.label_name,
            segmentation=segmentation,
            prediction=prediction,
            warning="Terdeteksi beberapa kontur. Gunakan satu koin.",
        )

    return CameraClassificationResult(
        state="classified",
        message=prediction.label_name,
        segmentation=segmentation,
        prediction=prediction,
    )


def segment_camera_coin(
    frame: np.ndarray,
    min_contour_area_ratio: float = 0.01,
    max_contour_area_ratio: float = 0.75,
) -> CameraSegmentationResult | None:
    gray = to_gray(frame)
    if gray.size == 0:
        return None

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    threshold_value, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    height, width = gray.shape[:2]
    frame_area = float(height * width)
    min_area = frame_area * min_contour_area_ratio
    max_area = frame_area * max_contour_area_ratio

    candidates = [
        _valid_contours(otsu, min_area=min_area, max_area=max_area),
        _valid_contours(cv2.bitwise_not(otsu), min_area=min_area, max_area=max_area),
    ]
    contours = max(
        candidates,
        key=lambda items: max((cv2.contourArea(contour) for contour in items), default=0.0),
    )
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    x, y, w, h = cv2.boundingRect(contour)
    mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)

    return CameraSegmentationResult(
        mask=mask,
        coin_crop=frame[y : y + h, x : x + w].copy(),
        bounding_rect=(x, y, w, h),
        contour_area=area,
        threshold_value=int(threshold_value),
        contour_count=len(contours),
    )


def _valid_contours(binary_image: np.ndarray, min_area: float, max_area: float) -> list[np.ndarray]:
    contours, _ = cv2.findContours(
        binary_mask(binary_image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    valid: list[np.ndarray] = []
    height, width = binary_image.shape[:2]
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w >= width * 0.95 and h >= height * 0.95:
            continue
        valid.append(contour)
    return valid
