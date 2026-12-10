"""Run the real-time MediaPipe tracking and gesture-recognition dashboard."""

import argparse
from collections import deque
from datetime import datetime
import time

import cv2

from .interface import render_dashboard
from .recognition import GesturePrediction, GestureSmoother, recognize_gesture
from .tracking import HandTracker
from .webcam import CameraError, camera_session


def run(camera_index: int = 0) -> int:
    tracker = HandTracker(max_hands=2)
    smoothers: dict[str, GestureSmoother] = {}
    previous_labels: dict[str, str] = {}
    history: deque[str] = deque(maxlen=8)
    previous_time = time.perf_counter()
    smoothed_fps = 0.0
    window_name = "Real-Time Hand Tracking and Gesture Recognition"

    try:
        with camera_session(camera_index) as camera:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            while True:
                success, frame = camera.read()
                if not success or frame is None:
                    print("Webcam stopped returning frames. Check the camera connection.")
                    return 1

                observations = tracker.process(frame)
                predictions: dict[str, GesturePrediction] = {}
                active_hands: set[str] = set()
                for observation in observations:
                    side = observation.handedness
                    active_hands.add(side)
                    prediction = recognize_gesture(observation.landmarks, side)
                    smoother = smoothers.setdefault(side, GestureSmoother(window_size=7))
                    stable_prediction = smoother.update(prediction)
                    predictions[side] = stable_prediction
                    if stable_prediction.label != previous_labels.get(side) and stable_prediction.label != "Unknown":
                        history.appendleft(
                            f"{datetime.now():%H:%M:%S}  {side}: {stable_prediction.label}"
                        )
                    previous_labels[side] = stable_prediction.label

                for side in tuple(smoothers):
                    if side not in active_hands:
                        del smoothers[side]
                        previous_labels.pop(side, None)

                tracker.draw(frame, observations)
                now = time.perf_counter()
                instant_fps = 1.0 / max(now - previous_time, 1e-6)
                previous_time = now
                smoothed_fps = instant_fps if smoothed_fps == 0 else 0.85 * smoothed_fps + 0.15 * instant_fps
                dashboard = render_dashboard(frame, observations, predictions, smoothed_fps, history)
                cv2.imshow(window_name, dashboard)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
    except CameraError as error:
        print(f"Camera error: {error}")
        return 1
    except cv2.error as error:
        print(f"OpenCV error: {error}")
        return 1
    finally:
        tracker.close()
        cv2.destroyAllWindows()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-time two-hand gesture recognition")
    parser.add_argument("--camera", type=int, default=0, help="webcam device index (default: 0)")
    arguments = parser.parse_args()
    return run(arguments.camera)


if __name__ == "__main__":
    raise SystemExit(main())