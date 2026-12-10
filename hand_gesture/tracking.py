"""MediaPipe hand tracking and landmark rendering."""

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision


@dataclass(frozen=True)
class HandObservation:
    handedness: str
    landmarks: tuple[tuple[float, float, float], ...]
    bounding_box: tuple[int, int, int, int]


class HandTracker:
    """Track up to two hands and expose their 21 normalized landmarks."""

    def __init__(
        self,
        max_hands: int = 2,
        detection_confidence: float = 0.65,
        tracking_confidence: float = 0.55,
    ) -> None:
        model_path = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Hand Landmarker model not found at {model_path}. "
                "Download the model as described in README.md."
            )
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._tracker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def process(self, frame: cv2.typing.MatLike) -> list[HandObservation]:
        """Detect hands in a BGR frame and return normalized landmark data."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = max(time.monotonic_ns() // 1_000_000, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        results = self._tracker.detect_for_video(image, timestamp_ms)
        observations: list[HandObservation] = []

        if not results.hand_landmarks:
            return observations

        height, width = frame.shape[:2]
        for index, landmark_set in enumerate(results.hand_landmarks):
            label = "Hand"
            if index < len(results.handedness) and results.handedness[index]:
                label = results.handedness[index][0].category_name

            landmarks = tuple(
                (point.x, point.y, point.z) for point in landmark_set
            )
            x_values = [point[0] for point in landmarks]
            y_values = [point[1] for point in landmarks]
            box = (
                max(0, int(min(x_values) * width)),
                max(0, int(min(y_values) * height)),
                min(width - 1, int(max(x_values) * width)),
                min(height - 1, int(max(y_values) * height)),
            )
            observations.append(HandObservation(label, landmarks, box))

        return observations

    def draw(self, frame: cv2.typing.MatLike, observations: list[HandObservation]) -> None:
        """Draw all 21 landmarks and their connections for each detected hand."""
        for observation in observations:
            height, width = frame.shape[:2]
            pixels = [
                (int(x * width), int(y * height))
                for x, y, _ in observation.landmarks
            ]
            for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
                start = pixels[connection.start]
                end = pixels[connection.end]
                cv2.line(frame, start, end, (255, 190, 75), 2, cv2.LINE_AA)
            for point in pixels:
                cv2.circle(frame, point, 4, (80, 225, 160), -1, cv2.LINE_AA)
            x1, y1, x2, _ = observation.bounding_box
            cv2.putText(
                frame,
                observation.handedness.upper(),
                (x1, max(24, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (80, 225, 160),
                2,
                cv2.LINE_AA,
            )

    def close(self) -> None:
        self._tracker.close()