from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from core.camera_classifier import CameraClassificationResult, classify_camera_frame
from core.nominal_classifier import DEFAULT_ARTIFACT_DIR, load_classifier_artifacts


def draw_result(frame: np.ndarray, result: CameraClassificationResult) -> np.ndarray:
    canvas = frame.copy()
    color = (0, 200, 0)
    text = result.message
    if result.state == "no_coin":
        color = (0, 180, 255)
    elif result.state == "multiple_coins":
        color = (0, 140, 255)
        text = f"{result.message} | gunakan satu koin"

    if result.segmentation is not None:
        x, y, w, h = result.segmentation.bounding_rect
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
    if result.prediction is not None:
        text = f"{text} ({result.prediction.confidence:.1%})"

    cv2.putText(canvas, text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return canvas


def run_webcam(camera_index: int = 0, artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> int:
    classifier = load_classifier_artifacts(artifact_dir)
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Tidak bisa membuka kamera index {camera_index}")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                continue
            result = classify_camera_frame(frame, classifier)
            try:
                cv2.imshow("Klasifikasi Langsung Koin Rupiah", draw_result(frame, result))
                key = cv2.waitKey(1) & 0xFF
            except cv2.error as exc:
                raise RuntimeError("OpenCV GUI backend tidak tersedia") from exc
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Demo webcam Klasifikasi Langsung Koin Rupiah.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    args = parser.parse_args(argv)
    return run_webcam(camera_index=args.camera_index, artifact_dir=args.artifact_dir)


if __name__ == "__main__":
    raise SystemExit(main())
