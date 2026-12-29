# 2. Requirements

## Functional requirements

### FR-01 — Camera and tracking
- Open the built-in webcam (`CameraConfig`, default `1280×720` @ `30 fps`, configurable index/resolution) with graceful stale-frame and missing-camera error reporting.
- Track facial landmarks, eye/iris landmarks, eye-blink blendshapes (`eyeBlinkLeft`, `eyeBlinkRight`), and 4×4 facial transformation matrices locally via MediaPipe `FaceLandmarker`.
- Extract anonymized `v4` gaze features (`FEATURE_NAMES`, 12 floats) including rigid eye-corner iris ratios and unclamped 3D ray-plane projections (`project_gaze_to_screen_plane(..., clip_output=False)` so top-row upward rays do not saturate at `0.0`).
- Display tracking status, confidence, and optional local-only landmark overlay in `DiagnosticsWindow`.
- Fail closed (`gaze_valid=False`, frozen actions) whenever tracking confidence drops below `min_tracking_confidence` or face detection is lost.

### FR-02 — Calibration and trustworthy evaluation
- Run 9-point calibration (`5%` margins) followed by a 5-point unseen interior test without target overlap (`CalibrationCollector`, `CalibrationWindow`).
- Support pinning a single deterministic baseline model (`CalibrationConfig.fixed_model_name`, default `"avg_iris_poly2_ridge"`) or comparing CV candidates when `None`.
- Save each calibration + unseen session to its own timestamped file under `calibration/traces/trace_<UTC>.json` (`recenter_enabled`, `recenter_offset`, zero raw images).
- Ensure offline evaluation (`gaze/benchmark.py`) shares the exact `CalibrationConfig` defaults (`ridge_alpha = 1.5`, `head_confound_corr_threshold = 0.50`) and candidate filtering rules as live calibration, aggregating `mean`, `median`, `p95`, and `worst session` across all traces.
- Support optional 1-point center re-centering (`Ctrl+Alt+C`), allow disabling it cleanly during baseline evaluations (`allow_recenter`), and log all re-center events/offsets.

### FR-03 — Cursor preview & multi-blink stabilization
- Render a click-through gaze preview marker (`GazeCursorOverlay`) in `PREVIEW` mode without moving the real OS cursor (`move_os_cursor = False`).
- Smooth coordinates via `CoordinateFilter` (sliding median + One Euro filter + fixation lock + single-frame spike guard).
- Freeze pointer coordinates across multi-blinks (`blink_hold_s = 1.60 s`) and skip `post_blink_settle_frames` (`2`) distorted half-open eyelid recovery frames before resuming live updates.
- Suppress pointer display on low confidence or prolonged face loss (`> face_loss_hold_s = 0.25 s`).

### FR-04 — Desktop target detection & two-stage 3×2 tile selector
- Layered single-point target resolution (`TargetResolver`: Windows UIA -> `42 px` magnetic UIA snap -> Win32 `WindowFromPoint` geometry -> disabled-by-default low-confidence OCR hook).
- Exclude EyeControl's own `pid`, DWM-cloaked windows, disabled controls, unlabeled controls, tiny bounds (`< 10 px`), and oversized containers (`> 55%` of screen).
- Provide a 2-step **3×2 region → large-tile selector** (`Ctrl+Alt+T`, `PREVIEW`-only):
  1. Gaze highlights one of 6 large screen regions (`0.03` boundary hysteresis + blink latch); deliberate confirmation locks that region.
  2. Enumerate actionable UIA controls intersecting that region (`WindowsUIABackend.enum_in_region` on background STA `TargetWorker`).
  3. Display up to 6 large overlay tiles (`TileSelectorOverlay`, non-focus-stealing); automatically insert `Previous Page` / `Next Page` tiles when `> 6` controls exist so **zero targets are silently dropped**.
  4. Provide easy cancel back to regions via `DOUBLE_BLINK`, `Esc`, tray/Diagnostics button, or the `Back` tile.
- Provide a prompted random-target **Tile Trial Test** (`TileTrialManager`) logging `intended_target_*`, `selected_target_*`, `correct`, `cancelled`, `elapsed_s`, `page_turns`, and `region_cancels` (`tile_trial_result` in `logs/events.jsonl`).

### FR-05 — Deliberate blink & pause-closure gesture engine
- Use hysteresis onset/offset detection (`close_threshold = 0.55`, `open_threshold = 0.38`) in `BlinkDetector` rather than frame-counting.
- In default `confirm_gesture_mode = "long_blink"`:
  - Require `0.40–0.80 s` deliberate closure (`LONG_BLINK`) to confirm hovered targets, 3×2 regions, tiles/pages, and directional navigation.
  - Ignore ordinary spontaneous blinks (`< 0.40 s`) for all confirmations.
  - Maintain a silent deadband `(0.80 s, 1.50 s)` between confirmation and pause closure.
  - Detect sustained eye closure `>= 1.50 s` (`PAUSE_CLOSURE`) to toggle `PREVIEW <-> PAUSED` without triggering a confirm event upon reopening.
- Support `DOUBLE_BLINK` (measuring 2nd blink onset against 1st blink reopen within `0.72 s`) for easy tile cancel or preview-only `CLOSE_CANDIDATE`.

### FR-06 — Timed normal-reading monitor & release gates (Phase 4)
- Provide configurable timed normal-reading sessions (`Reading 1m / 5m / 30m` via `ReadingSessionMonitor`), counting natural blinks and logging any accidental activations (`reading_false_activation`) and session summaries (`reading_session_summary`).
- Evaluate quantitative readiness strictly in `PREVIEW` mode (`evaluate_gate_log`, `scripts/evaluate_gates.py`, and Diagnostics **Check Gates**):
  - Confirmed selection accuracy `>= 99%` empirical AND `>= 99%` one-sided `95%` exact binomial lower bound (~300 error-free trials).
  - At least one completed `>= 30 min` (`1800 s`) reading session with `0` false activations.
  - Median initial-target (`page_turns == 0`) selection time `< 3.0 s`.

### FR-07 — Safety gate, logging, and Windows integration
- Central `PreviewPolicy` guarantees `executed=False` for every alert while `allow_execution_phase` is `False`; tampered config files requesting `ENABLED` or OS action flags fail closed to `PREVIEW` inside `load_settings()` and `InteractionStateMachine`.
- `logs/events.jsonl` and `calibration/traces/` must never contain raw frames or camera imagery.
- Diagnostics (`DiagnosticsWindow`), tray menu (`EyeControlTray`), and non-activating overlays run cleanly in the signed-in user session with DPI awareness and zero administrator requirements.

## Non-functional requirements
- **Strict local processing:** MediaPipe and `mobilenetv2_gaze.onnx` execute locally on CPU (`onnxruntime` / MediaPipe Tasks).
- **Truthful metrics only:** Accuracy claims and gate readiness must cite only observed calibration trace metrics or logged trial/reading counts.
- **UI responsiveness:** Heavy CV, ONNX inference (`AppearanceWorker`), and COM STA UIA tree scans (`TargetWorker`) run on dedicated `QThread` workers outside the Qt main loop.
- **Offline testability:** Gesture state machines, coordinate filtering, calibration regression, gate statistics, and non-activating overlays must pass automated headless `pytest` suites without requiring an active webcam.
