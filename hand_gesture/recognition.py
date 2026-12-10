"""Geometry-based finger and gesture recognition with temporal smoothing."""

from collections import Counter, deque
from dataclasses import dataclass
from math import acos, degrees, hypot

Landmark = tuple[float, float, float]


@dataclass(frozen=True)
class FingerState:
    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool

    @property
    def count(self) -> int:
        return sum((self.thumb, self.index, self.middle, self.ring, self.pinky))

    @property
    def extended(self) -> tuple[bool, bool, bool, bool, bool]:
        return self.thumb, self.index, self.middle, self.ring, self.pinky


@dataclass(frozen=True)
class GesturePrediction:
    label: str
    confidence: float
    fingers: FingerState
    pinch: bool


def _distance(first: Landmark, second: Landmark) -> float:
    return hypot(first[0] - second[0], first[1] - second[1])


def _angle(first: Landmark, joint: Landmark, last: Landmark) -> float:
    first_vector = (first[0] - joint[0], first[1] - joint[1])
    last_vector = (last[0] - joint[0], last[1] - joint[1])
    first_length = hypot(*first_vector)
    last_length = hypot(*last_vector)
    if first_length == 0 or last_length == 0:
        return 0.0
    cosine = sum(a * b for a, b in zip(first_vector, last_vector))
    cosine /= first_length * last_length
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def detect_fingers(landmarks: tuple[Landmark, ...] | list[Landmark]) -> FingerState:
    """Classify extended fingers using joint angles and palm-relative length."""
    if len(landmarks) != 21:
        raise ValueError(f"Expected 21 hand landmarks, received {len(landmarks)}")

    wrist = landmarks[0]
    palm_scale = max(_distance(wrist, landmarks[9]), 1e-6)
    thumb_angle = _angle(landmarks[2], landmarks[3], landmarks[4])
    thumb_extended = (
        thumb_angle >= 145
        and _distance(wrist, landmarks[4]) > _distance(wrist, landmarks[3]) * 1.08
        and _distance(landmarks[4], landmarks[5]) > 0.28 * palm_scale
    )

    finger_results = []
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        joint_angle = _angle(landmarks[mcp], landmarks[pip], landmarks[tip])
        extended = (
            joint_angle >= 150
            and _distance(wrist, landmarks[tip])
            > _distance(wrist, landmarks[pip]) * 1.08
        )
        finger_results.append(extended)

    return FingerState(thumb_extended, *finger_results)


def recognize_gesture(
    landmarks: tuple[Landmark, ...] | list[Landmark], handedness: str = "Unknown"
) -> GesturePrediction:
    """Recognize named poses from landmark geometry, independent of hand side."""
    fingers = detect_fingers(landmarks)
    wrist = landmarks[0]
    palm_scale = max(_distance(wrist, landmarks[9]), 1e-6)
    pinch_distance = _distance(landmarks[4], landmarks[8]) / palm_scale
    pinch = pinch_distance <= 0.25
    ok_sign = pinch_distance <= 0.34 and all(
        (fingers.middle, fingers.ring, fingers.pinky)
    )
    label = "Unknown"
    confidence = 0.55

    if fingers.count == 5:
        label, confidence = "Open Palm", 0.94
    elif fingers.count == 0:
        label, confidence = "Fist", 0.94
    elif ok_sign:
        label, confidence = "OK Sign", 0.88
    elif pinch:
        label, confidence = "Pinch", 0.9
    elif fingers.thumb and not any((fingers.index, fingers.middle, fingers.ring, fingers.pinky)):
        thumb_vertical = landmarks[4][1] - landmarks[3][1]
        if thumb_vertical < -0.025:
            label, confidence = "Thumbs Up", 0.88
        elif thumb_vertical > 0.025:
            label, confidence = "Thumbs Down", 0.88
        else:
            label, confidence = "Thumb", 0.72
    elif fingers.index and fingers.middle and fingers.ring and not fingers.pinky:
        label, confidence = "Three Fingers", 0.9
    elif fingers.index and fingers.middle and not fingers.ring and not fingers.pinky:
        label, confidence = "Peace Sign", 0.92
    elif fingers.index and not any((fingers.middle, fingers.ring, fingers.pinky, fingers.thumb)):
        label, confidence = "One Finger", 0.9
    elif fingers.count == 4:
        label, confidence = "Four Fingers", 0.82

    del handedness  # Finger geometry is side-independent; handedness is used for display/tracking.
    return GesturePrediction(label, confidence, fingers, pinch)


class GestureSmoother:
    """Use a short majority vote to keep frame-to-frame labels stable."""

    def __init__(self, window_size: int = 7) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        self._history: deque[GesturePrediction] = deque(maxlen=window_size)

    def update(self, prediction: GesturePrediction) -> GesturePrediction:
        self._history.append(prediction)
        labels = Counter(item.label for item in self._history)
        winner = max(labels, key=lambda label: (labels[label], self._newest_index(label)))
        matching = [item for item in self._history if item.label == winner]
        latest = matching[-1]
        average_confidence = sum(item.confidence for item in matching) / len(matching)
        return GesturePrediction(winner, average_confidence, latest.fingers, latest.pinch)

    def _newest_index(self, label: str) -> int:
        for index in range(len(self._history) - 1, -1, -1):
            if self._history[index].label == label:
                return index
        return -1