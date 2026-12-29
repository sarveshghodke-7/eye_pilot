# 3. Architecture

## Technology stack (`pyproject.toml`, Python 3.10–3.12 `<3.13`)
- **Vision & inference:** `opencv-python` (`CameraSource`), `mediapipe` Tasks `FaceLandmarker` (`RunningMode.VIDEO`, 478 landmarks + blendshapes + facial transform), `onnxruntime` CPU (`mobilenetv2_gaze.onnx`).
- **Modeling & filtering:** `numpy` + `scikit-learn` (`StandardScaler` + `PolynomialFeatures` + `Ridge`), OpenCV planar homography (`cv2.findHomography`), custom One Euro + fixation lock + multi-blink freeze filter.
- **Desktop UI & Windows UIA:** `PySide6` (Qt windows, `QSystemTrayIcon`, click-through translucent overlays) and `pywinauto` UIA / `ctypes` Win32 geometry.
- **Validation & testing:** `pydantic` settings schema (`EyeControlSettings`) and `pytest<9.0.0`.

## High-level runtime pipeline
```text
CameraSource (1280x720)
    ├──> FaceTracker (MediaPipe VIDEO) ──> landmarks / blendshapes / 4x4 transform
    └──> AppearanceWorker (async QThread, 448x448 crop -> mobilenetv2_gaze.onnx EMA)
              │
              ▼
FeatureExtractor (FEATURE_SCHEMA_VERSION = 4, 12 floats + unclamped proj_gaze_y)
              │
              ▼
GazeEstimator (fixed avg_iris_poly2_ridge or CV) ──> CoordinateFilter (One Euro + fixation lock + 1.60s blink hold)
              │
              ├── [if Tile Selector 3x2 active] ──> TileSelectorController ◄── STA TargetWorker (UIA region BFS)
              │         └── 3x2 Region Lock ─► <= 6 Paged Large Tiles ─► Trial / Confirm / Cancel
              │
              └── [else] ──> STA TargetWorker (resolve_at_point + 42px UIA snap) ──> TargetDwellTracker
              │
              ▼
InteractionStateMachine (BlinkDetector [0.40-0.80s long blink / 2nd-onset double] + pause_detector [>=1.50s] + GestureRecognizer)
              │
              ▼
PreviewPolicy (central safety gate, allow_execution_phase=False -> executed=False)
              │
              ├──> AlertOverlay / TileSelectorOverlay / GazeCursorOverlay / DiagnosticsWindow
              └──> EventLogger (logs/events.jsonl) ──> ReadingSessionMonitor & GateEvaluator (core/gates.py)
```

## Implemented module map (`src/eyecontrol/`)
- `config/settings.py`: Validated Pydantic configs (`CameraConfig`, `BlinkConfig`, `GazeZoneConfig`, `CalibrationConfig`, `AppearanceGazeConfig`, `FilterConfig`, `TargetConfig`, `TileSelectorConfig`, `ReadingSessionConfig`, `GateConfig`, `ActionPolicyConfig`, `UIConfig`) + fail-closed `load_settings()`.
- `camera/source.py`: OpenCV capture, mirrored horizontal option, camera missing/stale recovery.
- `vision/face_tracker.py`: MediaPipe `FaceLandmarker` wrapper + model downloader.
- `vision/appearance_gaze.py`: Async `AppearanceGazeModel` wrapper over binned Gaze360 `mobilenetv2_gaze.onnx` with velocity-adaptive EMA.
- `vision/features.py`: `FeatureExtractor` extracting 12-float `FEATURE_SCHEMA_VERSION = 4` vectors (`left_iris_x/y`, `right_iris_x/y`, `avg_iris_x/y`, `app_gaze_yaw/pitch_rad`, `proj_gaze_x/y`, `head_yaw/pitch_rad`) plus teal iris reticle debug rendering.
- `gaze/geometry.py`: Continuous 3D gaze-ray monitor-plane projection (`clip_output=False` avoids top-row `0.0` clamping).
- `gaze/calibration.py`: 9-point calibration + 5-point unseen targets, MAD outlier filtering, `CalibrationStore`, and `CalibrationTraceStore` saving unique UTC-timestamped `v4` JSONs under `calibration/traces/`.
- `gaze/estimator.py`: Shared candidate builders (`build_ridge_candidate_specs`, `build_homography_candidate_specs`), `detect_head_target_confounding`, fixed baseline / `LeaveOneGroupOut` CV fit, 1-point `recenter_from_samples`, and pure-JSON persistence.
- `gaze/benchmark.py`: Multi-session evaluator (`evaluate_trace`, `evaluate_traces`) sharing `CalibrationConfig` (`ridge_alpha = 1.5`) and confounding filters with the live app (`scripts/evaluate_gaze.py`).
- `gaze/filtering.py`: `CoordinateFilter` combining 3-frame median, One Euro smoothing, fixation lock, single-frame spike guard, and `hold_only` blink freeze (`blink_hold_s = 1.60 s`, `post_blink_settle_frames = 2`).
- `targets/resolver.py`: Layered `TargetResolver` supporting single-point UIA, `42 px` magnetic snap, Win32 fallback, DWM-cloaked/self-PID filtering, and bounds-pruned `enum_in_region()` / `enumerate_region()`.
- `targets/dwell.py`: Sustained dwell timer with blink latch (`blink_latch_s = 1.60 s`).
- `targets/tile_selector.py`: `TileSelectorController`, lossless `build_target_pages()`, `layout_page_tiles()`, and `TileTrialManager`.
- `targets/probe.py`: Windows UIA capability probe for Foreground window, Taskbar, and Desktop.
- `gestures/blink_detector.py`: Hysteresis blink + deliberate `0.40–0.80 s` `LONG_BLINK` + `>= 1.50 s` `PAUSE_CLOSURE` + `DOUBLE_BLINK` onset-timed detector.
- `gestures/recognizer.py`: Precedence-ordered recognizer ignoring ordinary blinks when `confirm_gesture_mode == "long_blink"`.
- `core/events.py`, `core/state_machine.py`: Immutable dataclasses + dual-detector (`_blink_detector`, `_pause_detector`) state machine.
- `core/reading_session.py`: `ReadingSessionMonitor` tracking timed normal-reading trials, natural blink count, and false activations.
- `core/gates.py`, `gate_cli.py`: `evaluate_gate_log` with exact one-sided 95% Clopper-Pearson binomial lower bound (`binomial_lower_bound`), reading duration validation, and `scripts/evaluate_gates.py`.
- `actions/preview.py`: Central `PreviewPolicy` safety gate keeping `executed=False`.
- `logging/event_log.py`: Metadata-only JSONL writer (`log_alert`, `log_status`, `log_tile_trial`, `log_reading_false_activation`, `log_reading_session_summary`).
- `ui/diagnostics.py`, `ui/overlay.py`, `ui/tile_overlay.py`, `ui/calibration.py`, `ui/tray.py`: Desktop UI, overlays, calibration wizard, and tray menu.
- `app.py`, `diagnostics_cli.py`: `EyeControlAppController`, worker QThreads (`AppearanceWorker`, `VisionWorker`, `TargetWorker`), and CLI entry points.

## Event & safety contracts
- All perception, targeting, and intent outputs cross module boundaries as frozen dataclasses (`TrackingSample`, `TargetCandidate`, `IntentEvent`, `AlertEvent`, `TileTrialOutcome`, `ReadingSessionSummary`, `GateEvaluationReport`).
- Overlays apply `FramelessWindowHint | WindowStaysOnTopHint | Tool | WindowDoesNotAcceptFocus | WindowTransparentForInput` plus `WA_TranslucentBackground` and `WA_ShowWithoutActivating` so underlying applications never lose keyboard focus or mouse pass-through.
- Modes (`STARTING`, `CALIBRATION`, `PREVIEW`, `PAUSED`, `ERROR`, future `ENABLED`): while `policy.allow_execution_phase` is `False`, `InteractionStateMachine.request_mode(AppMode.ENABLED)` and `load_settings()` always fail closed back to `PREVIEW`.
