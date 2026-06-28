from __future__ import annotations

import cv2
import numpy as np
import pytest

from core.camera_classifier import CameraClassificationResult
from scripts import klasifikasi_langsung_webcam as webcam


class FakeCapture:
    def __init__(self) -> None:
        self.released = False

    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        return True, np.zeros((24, 24, 3), dtype=np.uint8)

    def release(self) -> None:
        self.released = True


def test_run_webcam_reports_missing_opencv_gui_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    capture = FakeCapture()

    monkeypatch.setattr(webcam.cv2, "VideoCapture", lambda camera_index: capture)
    monkeypatch.setattr(webcam, "load_classifier_artifacts", lambda artifact_dir: object())
    monkeypatch.setattr(
        webcam,
        "classify_camera_frame",
        lambda frame, classifier: CameraClassificationResult(
            state="no_coin",
            message="Koin tidak terdeteksi",
            segmentation=None,
            prediction=None,
        ),
    )
    monkeypatch.setattr(
        webcam.cv2,
        "imshow",
        lambda window_name, frame: (_ for _ in ()).throw(
            cv2.error("OpenCV(4.10.0) The function is not implemented in function 'cvShowImage'")
        ),
    )
    monkeypatch.setattr(
        webcam.cv2,
        "destroyAllWindows",
        lambda: (_ for _ in ()).throw(
            cv2.error(
                "OpenCV(4.10.0) The function is not implemented in function 'cvDestroyAllWindows'"
            )
        ),
    )

    with pytest.raises(RuntimeError, match="OpenCV GUI backend tidak tersedia"):
        webcam.run_webcam()

    assert capture.released
