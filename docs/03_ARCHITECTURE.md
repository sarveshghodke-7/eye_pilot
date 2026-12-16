# 3. Architecture

## Recommended initial stack
- Python 3.11 in a virtual environment.
- OpenCV for camera capture and frame preparation.
- MediaPipe Face Landmarker for facial landmarks, blendshape scores, and facial transformation matrix.
- NumPy and scikit-learn for feature processing and baseline regression models.
- PySide6 for settings/calibration windows, tray icon, and overlay notifications.
- Windows UI Automation integration (evaluate `pywinauto`/UIA support) for target bounds and accessible controls.
- `pywin32` only where direct Windows APIs are required.
- Pytest for tests.
- Avoid making PyAutoGUI the core architecture; it can be used behind an execution adapter in later phases, but not in preview mode.

Check current package compatibility and licensing before pinning versions. Keep versions pinned in the project lock/requirements files after a working environment is verified.

## High-level components
```text
CameraSource
    ↓ frames
FaceTracker (MediaPipe)
    ↓ landmarks / blendshapes / head pose
FeatureExtractor
    ↓ normalized eye/head feature vector
CalibrationStore + GazeEstimator
    ↓ normalized screen coordinate + confidence
CoordinateFilter
    ↓ filtered gaze coordinate
TargetResolver (UIA → geometry → optional OCR fallback)
    ↓ candidate target + bounds + confidence
GestureRecognizer + InteractionStateMachine
    ↓ typed IntentEvent
PreviewPolicy / SafetyGate
    ↓ AlertEvent in Phase 1
OverlayNotifier + EventLogger

Later only:
SafetyGate → WindowsActionAdapter → OS interaction
```

## Module boundaries
- `camera/source.py`: capture, timestamp frames, recover from camera errors.
- `vision/face_tracker.py`: MediaPipe initialization/inference; no OS actions.
- `vision/features.py`: stable feature vector extraction.
- `gaze/calibration.py`: calibration workflow and data collection.
- `gaze/estimator.py`: model fitting/inference and confidence/quality metrics.
- `gaze/filtering.py`: smoothing, outlier rejection, face-loss behavior.
- `targets/resolver.py`: map screen point to accessible UI target and bounds.
- `gestures/blink_detector.py`: blink events, not actions.
- `gestures/recognizer.py`: combine gaze dwell and blink events into intents.
- `core/state_machine.py`: enforce modes, cooldowns, precedence, and safety rules.
- `actions/preview.py`: convert intents into alerts only.
- `actions/windows.py`: future execution adapter; disabled by default.
- `ui/overlay.py`: transparent, non-modal, non-activating overlays.
- `ui/tray.py`: pause/resume, modes, settings, exit.
- `config/settings.py`: validated configuration with safe defaults.
- `logging/event_log.py`: timestamped event records without video.
- `tests/`: pure unit tests for recognizers, state transitions, safety gate, and target confidence.

## Gaze estimation strategy
1. Start with MediaPipe eye/iris and face landmarks plus head-pose features. Verify landmark indexing against current official model documentation rather than guessing.
2. Normalize eye features relative to eye corners and face geometry to reduce sensitivity to distance.
3. Calibrate with 9 points across the active display. Capture multiple samples per point and discard low-quality frames.
4. Compare baseline models: polynomial regression and/or scikit-learn regression. Use a train/validation split by target point, not random adjacent frames.
5. Apply a low-pass or One Euro-style filter and dead zone.
6. Evaluate mean/median screen error, error by region, and target-selection success. A single webcam may not support reliable pixel-accurate gaze across all users; fall back to larger target regions and head-assisted control if needed, clearly labeled as such.

## Existing desktop target resolution
- Prefer Windows UI Automation for accessible elements and their bounding rectangles.
- Taskbar and desktop integration may be inconsistent across Windows versions, apps, display scaling, and custom shells. Build a capability probe and diagnostics.
- Use OCR or image matching only as a lower-confidence fallback, never as a silent authoritative source.
- Avoid continuously drawing highlights that steal focus or intercept clicks. Use a click-through overlay where possible.
- Do not create a separate launcher as a workaround for unsupported targets.

## Event contract
Use typed events, for example:
```python
IntentEvent(
    name="OPEN_CANDIDATE",
    confidence=0.86,
    target_id="uia:...",
    target_label="Visual Studio Code",
    timestamp=...,
    source="gaze_dwell",
)
```
An intent event describes a hypothesis. It must not execute an action. The preview policy turns it into an alert. Only a separate safety gate may pass approved events to an action adapter.

## State machine
- `STARTING`: load config/model and initialize camera.
- `CALIBRATION`: collect calibration data; no OS actions.
- `PREVIEW`: infer intents and show alerts only.
- `ENABLED`: future opt-in execution mode; disabled by default in initial releases.
- `PAUSED`: no pointer/gesture commands emitted.
- `ERROR`: camera/model failure; no commands emitted.
- Transitions to `ENABLED` must require explicit user action and a warning/confirmation.
- Any face-loss, low-confidence, calibration-invalid, or overlay failure must fail closed to preview/pause.

## Alert overlay
- Non-modal, topmost, translucent, non-focus-stealing.
- Avoid blocking target under gaze.
- Display action, target, confidence, and why the system inferred it.
- Use a short visual lifetime for informational events; keep high-risk candidate alerts visible until dismissed or timeout.
- Alerting should be rate-limited so continuous gaze doesn't spam notifications.
