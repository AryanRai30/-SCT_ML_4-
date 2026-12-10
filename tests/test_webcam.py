import unittest
from unittest.mock import patch

from hand_gesture.webcam import CameraError, camera_session, open_camera


class FakeCamera:
    def __init__(self, opened: bool) -> None:
        self.opened = opened
        self.released = False
        self.settings: list[tuple[int, int]] = []

    def isOpened(self) -> bool:
        return self.opened

    def release(self) -> None:
        self.released = True

    def set(self, property_id: int, value: int) -> None:
        self.settings.append((property_id, value))


class WebcamLifecycleTests(unittest.TestCase):
    def test_open_camera_releases_device_if_initialization_fails(self) -> None:
        camera = FakeCamera(opened=False)
        with patch("hand_gesture.webcam.cv2.VideoCapture", return_value=camera):
            with self.assertRaises(CameraError):
                open_camera(4)
        self.assertTrue(camera.released)

    def test_camera_session_releases_device_after_use(self) -> None:
        camera = FakeCamera(opened=True)
        with patch("hand_gesture.webcam.cv2.VideoCapture", return_value=camera):
            with camera_session(2) as active_camera:
                self.assertIs(active_camera, camera)
                self.assertFalse(camera.released)
        self.assertTrue(camera.released)


if __name__ == "__main__":
    unittest.main()