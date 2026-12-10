"""OpenCV dashboard rendering for the live hand-tracking application."""

from collections import deque

import cv2

from .recognition import GesturePrediction
from .tracking import HandObservation

PANEL_WIDTH = 340
BACKGROUND = (25, 30, 34)
PANEL = (34, 41, 46)
MINT = (86, 220, 166)
TEXT = (235, 240, 238)
MUTED = (150, 164, 161)


def render_dashboard(
    frame: cv2.typing.MatLike,
    observations: list[HandObservation],
    predictions: dict[str, GesturePrediction],
    fps: float,
    history: deque[str],
) -> cv2.typing.MatLike:
    height, width = frame.shape[:2]
    canvas = cv2.copyMakeBorder(
        frame, 0, 0, 0, PANEL_WIDTH, cv2.BORDER_CONSTANT, value=BACKGROUND
    )
    cv2.rectangle(canvas, (width, 0), (width + PANEL_WIDTH, height), PANEL, -1)
    _text(canvas, "HAND / TRACKER", (width + 24, 36), MINT, 0.72, 2)
    _text(canvas, "REAL-TIME GESTURE LAB", (width + 24, 60), MUTED, 0.43)
    cv2.line(canvas, (width + 24, 78), (width + PANEL_WIDTH - 24, 78), (65, 77, 78), 1)

    _section(canvas, "TRACKING", width, 108)
    _text(canvas, f"STATUS   {'TRACKING' if observations else 'SEARCHING'}", (width + 24, 137), TEXT)
    _text(canvas, f"HANDS    {len(observations)} / 2", (width + 24, 164), TEXT)
    _text(canvas, f"FPS      {fps:5.1f}", (width + 24, 191), TEXT)

    _section(canvas, "RECOGNITION", width, 233)
    row_y = 264
    if observations:
        for observation in observations:
            prediction = predictions.get(observation.handedness)
            if prediction is None:
                continue
            _text(canvas, f"{observation.handedness.upper()} HAND", (width + 24, row_y), MINT, 0.48)
            row_y += 27
            _text(canvas, prediction.label, (width + 24, row_y), TEXT, 0.66, 2)
            row_y += 25
            _text(
                canvas,
                f"FINGERS  {prediction.fingers.count}/5   |   {prediction.confidence:.0%}",
                (width + 24, row_y),
                MUTED,
                0.43,
            )
            row_y += 22
            _text(canvas, f"PINCH    {'YES' if prediction.pinch else 'NO'}", (width + 24, row_y), MUTED, 0.43)
            row_y += 34
    else:
        _text(canvas, "Show one or both hands", (width + 24, row_y), MUTED, 0.47)

    history_top = max(row_y + 4, min(height - 180, 400))
    _section(canvas, "RECENT GESTURES", width, history_top)
    for index, item in enumerate(list(history)[-5:]):
        _text(canvas, item, (width + 24, history_top + 30 + index * 24), TEXT, 0.43)

    footer_y = height - 32
    cv2.line(canvas, (width + 24, footer_y - 20), (width + PANEL_WIDTH - 24, footer_y - 20), (65, 77, 78), 1)
    _text(canvas, "ESC  QUIT     Q  CLOSE", (width + 24, footer_y), MUTED, 0.4)
    return canvas


def _section(canvas: cv2.typing.MatLike, label: str, panel_x: int, y: int) -> None:
    _text(canvas, label, (panel_x + 24, y), MINT, 0.42, 1)


def _text(
    canvas: cv2.typing.MatLike,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 0.48,
    thickness: int = 1,
) -> None:
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)