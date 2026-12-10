"""Safe webcam acquisition and release helpers."""

from contextlib import contextmanager
from collections.abc import Iterator

import cv2


class CameraError(RuntimeError):
    """Raised when a camera cannot be opened or read."""


def open_camera(camera_index: int = 0) -> cv2.VideoCapture:
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise CameraError(
            f"Could not open webcam {camera_index}. Check that it is connected and not in use."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return camera


@contextmanager
def camera_session(camera_index: int = 0) -> Iterator[cv2.VideoCapture]:
    camera = open_camera(camera_index)
    try:
        yield camera
    finally:
        camera.release()