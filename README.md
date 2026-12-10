# Hand Gesture Recognition and Tracking

This project contains two independent workflows:

- The existing CNN workflow collects labeled images, trains `gesture_model.h5`, and predicts its four numeric classes.
- The real-time MediaPipe application tracks up to two hands, counts extended fingers, recognizes geometric gestures, and shows a live dashboard. It does not replace or retrain the CNN.

## Python Setup

The project-local `.venv` keeps dependencies separate from global Python. MediaPipe 0.10.35 provides Windows wheels for Python 3.14 and its Tasks Hand Landmarker API, so Python 3.11 is not required for this setup. The current `.venv` uses Python 3.14; activate it in PowerShell and install the project dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The MediaPipe package supplies the OpenCV contrib build. Do not separately install `opencv-python` beside it, because both distributions provide the `cv2` module. The app uses the official Hand Landmarker bundle at `models/hand_landmarker.task`.

## Real-Time Application

```powershell
python run_hand_tracking.py
```

Select another camera device when needed:

```powershell
python run_hand_tracking.py --camera 1
```

The dashboard displays hand side, finger count, the current gesture, confidence, pinch status, hand count, FPS, and recent gesture changes. Press `Esc` or `q` to exit. If the webcam cannot be opened, the app prints a camera-specific error and releases resources. The video preview is intentionally unmirrored so MediaPipe's handedness labels remain accurate.

Recognized poses include Open Palm, Fist, Thumbs Up, Thumbs Down, Peace Sign, OK Sign, One Finger, Three Fingers, and Pinch. Recognition uses landmark geometry and a short majority-vote history to reduce flicker; confidence is a rule-based pose score, not a calibrated model probability.

## Existing CNN Workflow

The original scripts and `gesture_model.h5` remain in place:

```powershell
python collect_data.py
python train.py
python predict.py
```

`collect_data.py` currently selects its dataset class by editing the `label` value in the script. `train.py` loads class-named folders under `dataset/train/` and trains the existing four-output CNN. The MediaPipe recognizer is separate and does not change those numeric labels.

## Tests

Run the offline logic and camera-lifecycle checks with a webcam not required:

```powershell
python -m unittest discover -s tests -v
```

The tests verify finger counts, common poses, hand-side-independent geometry, smoothing, camera-open failure handling, and camera release. Webcam operation itself must be verified on the machine with the desired camera connected.