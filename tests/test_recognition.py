import unittest

from hand_gesture.recognition import GestureSmoother, detect_fingers, recognize_gesture


def make_hand(extended: set[str]) -> list[tuple[float, float, float]]:
    points = [(0.5, 0.8, 0.0) for _ in range(21)]
    points[0] = (0.5, 0.8, 0.0)
    points[1] = (0.47, 0.72, 0.0)
    points[2] = (0.43, 0.68, 0.0)
    points[3] = (0.36, 0.60, 0.0)
    points[4] = (0.29, 0.50, 0.0) if "thumb" in extended else (0.46, 0.76, 0.0)

    finger_specs = {
        "index": (5, 6, 7, 8, 0.40),
        "middle": (9, 10, 11, 12, 0.46),
        "ring": (13, 14, 15, 16, 0.53),
        "pinky": (17, 18, 19, 20, 0.60),
    }
    for name, (mcp, pip, dip, tip, x) in finger_specs.items():
        points[mcp] = (x, 0.58, 0.0)
        points[pip] = (x, 0.46, 0.0) if name in extended else (x, 0.51, 0.0)
        points[dip] = (x, 0.37, 0.0) if name in extended else (x + 0.02, 0.53, 0.0)
        points[tip] = (x, 0.28, 0.0) if name in extended else (x + 0.04, 0.56, 0.0)
    return points


class GestureRecognitionTests(unittest.TestCase):
    def test_counts_fingers_from_zero_to_five(self) -> None:
        names = ("thumb", "index", "middle", "ring", "pinky")
        for count in range(6):
            with self.subTest(count=count):
                hand = make_hand(set(names[:count]))
                self.assertEqual(detect_fingers(hand).count, count)

    def test_recognizes_core_gestures(self) -> None:
        cases = (
            (set(), "Fist"),
            ({"thumb", "index", "middle", "ring", "pinky"}, "Open Palm"),
            ({"thumb"}, "Thumbs Up"),
            ({"index"}, "One Finger"),
            ({"index", "middle"}, "Peace Sign"),
            ({"index", "middle", "ring"}, "Three Fingers"),
        )
        for fingers, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(recognize_gesture(make_hand(fingers)).label, expected)

    def test_recognizes_thumbs_down_orientation(self) -> None:
        hand = make_hand({"thumb"})
        hand[2] = (0.43, 0.64, 0.0)
        hand[3] = (0.36, 0.72, 0.0)
        hand[4] = (0.29, 0.80, 0.0)
        self.assertEqual(recognize_gesture(hand).label, "Thumbs Down")

    def test_recognizes_ok_sign_and_pinch_distance(self) -> None:
        hand = make_hand({"middle", "ring", "pinky"})
        hand[4] = (0.40, 0.43, 0.0)
        hand[8] = (0.405, 0.435, 0.0)
        prediction = recognize_gesture(hand)
        self.assertEqual(prediction.label, "OK Sign")
        self.assertTrue(prediction.pinch)

    def test_finger_count_is_independent_of_handedness(self) -> None:
        hand = make_hand({"index", "middle"})
        left = recognize_gesture(hand, "Left")
        right = recognize_gesture(hand, "Right")
        self.assertEqual(left.fingers.count, right.fingers.count)
        self.assertEqual(left.label, right.label)

    def test_smoother_prefers_majority_label(self) -> None:
        hand = make_hand({"index"})
        alternate = make_hand({"index", "middle"})
        smoother = GestureSmoother(window_size=3)
        smoother.update(recognize_gesture(hand))
        smoother.update(recognize_gesture(alternate))
        stable = smoother.update(recognize_gesture(hand))
        self.assertEqual(stable.label, "One Finger")


if __name__ == "__main__":
    unittest.main()