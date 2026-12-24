# EyeControl — Design Decisions (Phase 0–4)

## 1. Strict Layered Pipeline & Safety Gate
Perception (`CameraSource` -> `FaceTracker` -> `FeatureExtractor`), gesture interpretation (`BlinkDetector`, `GestureRecognizer`, `InteractionStateMachine`), and execution policy (`PreviewPolicy`) are separated into independent modules communicating via immutable dataclasses (`TrackingSample`, `IntentEvent`, `AlertEvent`).

- **Trade-off:** Extra boilerplate vs. direct callbacks from OpenCV to OS APIs.
- **Why:** Deterministic unit testing without a webcam, guaranteed zero OS side-effects in `PREVIEW`/`PAUSED`/`ERROR`, and a single auditable `PreviewPolicy` gate before any future Phase 5 execution adapter can be attached.
- **Tamper resistance:** `load_settings()` and `InteractionStateMachine` enforce that while `allow_execution_phase` is `False` (the Phase 0/1 invariant), all action flags remain `False` and requests to enter `ENABLED` fail closed to `PREVIEW`.

## 2. Python Version & Dependency Choices
- **Python 3.10–3.12 (`<3.13`):** MediaPipe (`mediapipe==1.4.0`) ships prebuilt `win_amd64` wheels for Python 3.10–3.12, not Python 3.13. On Python 3.10.0 specifically, `pytest<9.0.0` is required because `pytest 9.2` uses `dataclasses(slots=True, kw_only=True)` with `init=False` fields that hit a Python 3.10.0 stdlib bug.
- **MediaPipe Tasks `FaceLandmarker` (`RunningMode.VIDEO`):** Chosen over legacy `mp.solutions.face_mesh` because `FaceLandmarker` provides 478 landmarks (including 10 iris landmarks via `FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS` / `FACE_LANDMARKS_RIGHT_IRIS`), 52 ARKit-compatible blendshapes (`eyeBlinkLeft`, `eyeBlinkRight`), and the 4x4 facial transformation matrix in one bundled `.task` model.
- **PySide6 for UI/Tray/Overlay:** Chosen over Tkinter/PyGame for native Windows DPI scaling awareness, `QSystemTrayIcon`, and non-activating translucent window flags (`WindowTransparentForInput`, `WindowDoesNotAcceptFocus`, `WA_ShowWithoutActivating`).

## 3. Blink Disambiguation Trade-Off
To prevent a double-blink from firing `BLINK` / `OPEN_CANDIDATE` on the first closure and then `CLOSE_CANDIDATE` on the second closure:
- `BlinkDetector` uses onset/offset hysteresis (`close_threshold=0.55`, `open_threshold=0.30`, bounded duration `[0.06s, 0.65s]`) rather than counting closed frames.
- Completing a single blink buffers a pending `SINGLE_BLINK` for `double_blink_window_s` (`0.55s`). If a second complete blink occurs within that window, it resolves unambiguously to `DOUBLE_BLINK`; otherwise `SINGLE_BLINK` emits after the window expires.
- **Trade-off:** Single-blink confirmation incurs ~550 ms disambiguation latency in exchange for eliminating contradictory single+double firings.

## 4. Phase 1 Gaze Proxy vs. Calibrated Gaze (Phase 2)
- In Phase 1, `FeatureExtractor` computes a normalized **uncalibrated iris-in-eye ratio** using MediaPipe eye contour and iris landmark bounds, and suppresses gaze updates (`gaze_valid=False`) whenever `max(eyeBlinkLeft, eyeBlinkRight) >= 0.45`.
- Head pose (`yaw`, `pitch`, `roll`) is extracted separately for diagnostics and is **never** labeled or substituted as eye gaze.
- **Limitation:** Uncalibrated iris-in-eye ratios depend on camera placement, seating distance, and glasses reflections. Coarse screen zones (`top`, `bottom`, `left`, `right`) and vertical movement deltas work for Phase 1 alerting, but accurate screen coordinates require Phase 2's 9-point calibration and held-out validation.

## 5. Unsupported / Deferred Desktop Targets in Phase 0/1
Phase 1 does not implement Windows UI Automation (`pywinauto`/UIA) target resolution (planned for Phase 3). A toggle in the Diagnostics window (`Simulate hovered target`) allows testing `OPEN_CANDIDATE` alerts deterministically.

Desktop targets that are known to be inconsistent or unsupported without further Phase 3 capability probing and Phase 5 privilege design include:
- **Windows 11 Taskbar & System Tray icons:** Custom XAML/Shell surfaces where UIA bounds vary across Windows builds and multi-monitor DPI configurations.
- **Desktop shortcut icons:** Exposed through Explorer `SysListView32` / shell views with DPI-scaling quirks.
- **Elevated (Administrator / UAC) windows:** Standard user-session apps cannot inspect or control elevated windows due to Windows UIPI (User Interface Privilege Isolation).
- **Custom-rendered apps, full-screen games, and canvas-only WebViews:** May expose few or no accessible UIA bounding rectangles; later phases will expose confidence and unsupported status rather than inventing fake geometry or building a separate launcher.

## 6. Phase 2 Calibration, Held-Out Validation, and Pointer Preview
- **Feature vector (`FEATURE_SCHEMA_VERSION = 1`):** Combines normalized left/right/average iris-in-eye coordinates, eye aspect ratios, continuous head pose (`yaw`, `pitch`, `roll` in radians), and inter-ocular distance (`inter_ocular_dist`) so regression can compensate modest head shifts and distance changes while keeping head pose distinct from eye gaze.
- **Leave-one-target-out validation:** `GazeEstimator.fit_and_evaluate` compares linear Ridge vs. degree-2 polynomial Ridge pipelines using `LeaveOneGroupOut` grouped by calibration target index (never random frame splits, which leak near-duplicate adjacent frames). Calibrations exceeding `max_acceptable_mean_error_norm` are rejected with an explicit reason instead of silently saving noisy fits.
- **JSON model serialization:** Fitted `StandardScaler` + `Ridge` parameters are saved to `calibration/gaze_calibration.json` as plain JSON arrays rather than `pickle`, avoiding arbitrary-code-execution risks on load.
- **One Euro smoothing & fail-closed pointer preview:** `CoordinateFilter` combines adaptive One Euro low-pass filtering, a small dead zone (`dead_zone_norm`), single-frame spike suppression, and a short face-loss hold before clearing (`None`). `GazeCursorOverlay` renders only on the preview overlay and hides whenever confidence is low, face is lost, or mode is not `PREVIEW`; the real OS cursor remains untouched (`move_os_cursor = False`).
- **Known Phase 2 limitations:** Precision with a single 720p webcam is suited for large-target regions and zone navigation rather than dense small icons; multi-monitor calibration spans the primary screen in Phase 2 and will expand alongside Phase 3 target resolution.

- **Gaze & calibration upgrade (`FEATURE_SCHEMA_VERSION = 3`):**
  - **Pretrained ONNX appearance gaze model (`mobilenetv2_gaze.onnx`, MIT license, `onnxruntime` CPU):** Runs asynchronously in `AppearanceWorker(QThread)` on 448×448 padded face crops with velocity-adaptive EMA smoothing (`alpha = 0.25` during fixations, `0.72` on saccades) so 4° bin quantization does not inject staircase noise into the 30 fps `VisionWorker` pipeline.
  - **3D gaze-ray monitor projection (`src/eyecontrol/gaze/geometry.py`):** Projects continuous 3D head pose + Gaze360 angles from MediaPipe's metric camera frame onto the laptop monitor plane (`proj_gaze_x`, `proj_gaze_y`).
  - **Planar Binocular Homography + Anti-Confounding CV Guard (`src/eyecontrol/gaze/estimator.py`):** Alongside Ridge models (`WebGazer`-style), EyeControl evaluates planar projective homographies (`homography_avg_iris`, `homography_binocular_blend`) over rigid eye-corner iris medians—capturing webcam-to-screen trapezoidal perspective directly—and guards `LeaveOneGroupOut` CV against head-pitch confounding (`|corr(head_pitch, target_y)| >= 0.72`), preventing models that over-rely on head tilt during calibration from collapsing under minor posture shifts later.
  - **Quick 1-Point Drift Re-Centering (`Ctrl+Alt+C`, `Beam`-style) & Fixation-Lock Filter (`filtering.py`):** Adds a 5-frame rolling median + hysteresis fixation lock (locking micro-jitter during fixations while unlocking cleanly on 2-frame saccades) plus an instant 1-point Center bias offset persisted in `gaze_calibration.json`.
  - **Magnetic UIA Target Snapping (`Talon`/`OptiKey`-inspired, `src/eyecontrol/targets/resolver.py`):** When direct hit-testing lands on an empty/oversized container near a control, `TargetResolver` probes a 42 px neighborhood for the nearest actionable UIA leaf control (`uia-snap`) and surfaces a dashed snap ring on `GazeCursorOverlay` while staying strictly in `PREVIEW` mode.
  - **5-point held-out test & offline trace benchmark (`calibration.py`, `benchmark.py`, `scripts/evaluate_gaze.py`):** Collects 5 unseen interior test dots post-calibration and saves anonymized feature-only traces (`calibration/calibration_trace.json`) for quantitative comparison.
- **UI refinements:** `AlertOverlay` anchors **top-center** below the laptop camera rather than bottom-right, and `draw_debug_landmarks()` renders a soft cyan-teal iris reticle instead of bright yellow eyelid dots.

## 7. Phase 3 Desktop Target Resolution, Dwell Gating, and Highlight Overlay
- **Layered target strategy (`TargetResolver`):** Queries `WindowsUIABackend` (`pywinauto` / `IUIAutomation::ElementFromPoint`) first, falls back to `WindowGeometryBackend` (`user32.WindowFromPoint` + `GetWindowRect` at lower confidence `<= 0.54`), and keeps an optional `OCRFallbackBackend` disabled by default (`enable_ocr_fallback=False`, capped `<= 0.55`).
- **Throttled background STA worker (`TargetWorker`):** UIA COM hit-tests run in a dedicated background `QThread` (initialized with `CoInitializeEx(2)` STA) throttled to `probe_interval_ms` (`120 ms` default), preventing slow accessibility trees from stalling the 30 fps webcam pipeline or the Qt UI thread.
- **DPI coordinate conversion:** `normalized_to_physical` maps `[0, 1]` Qt screen coordinates into physical Win32 pixels via `devicePixelRatio()` for UIA lookup, and `physical_to_logical_bounds` maps returned Win32 `RECT` bounds back to Qt logical pixels for `TargetHighlightOverlay`.
- **Container & self-window filtering:** Oversized containers (`> 55%` of screen area), tiny controls (`< 10 px`), unlabeled controls, disabled controls, and EyeControl's own `pid` are marked `is_actionable=False` with explicit `unsupported_reason` so low-confidence or background surfaces never highlight or create `OPEN_CANDIDATE`.
- **Dwell + non-activating highlight (`TargetDwellTracker`, `TargetHighlightOverlay`):** Requires `0.55s` continuous hover (`grace_period_s=0.18s`) before setting `has_eligible_target=True`; resets immediately on face loss or low confidence. The highlight widget uses `WindowTransparentForInput`, `WindowDoesNotAcceptFocus`, and `WA_ShowWithoutActivating`.
- **Capability probe (`--diagnostics` / Diagnostics UI):** Explicitly reports Taskbar (`Shell_TrayWnd`), Desktop (`Progman`), Foreground Window accessibility, and UIPI/custom-surface limitations rather than inventing fake targets.

## 8. Phase 4 Gesture-to-Intent Integration & Precedence
- **Explicit precedence hierarchy:** Safety/mode gates (`PAUSED`, `ERROR`, `CALIBRATION`, face loss, low confidence) > `DOUBLE_BLINK` (`CLOSE_CANDIDATE`) > `SINGLE_BLINK` (`OPEN_CANDIDATE` on eligible/latched target > `CONFIRM_CANDIDATE` on pending directional nav > plain `BLINK`) > scroll (`zone` / `movement`) and directional navigation (`LEFT` / `RIGHT`).
- **Blink-latch for target confirmation:** Because `gaze_valid` drops while eyes close, `TargetDwellTracker` preserves an active/eligible target across `blink_active=True` for up to `blink_latch_s` (`1.35s`) when face confidence remains healthy, and `GestureRecognizer` latches the hovered target across `double_blink_window_s`. This lets single-blink `OPEN_CANDIDATE` succeed reliably without wiping out the target mid-blink, while `DOUBLE_BLINK` supersedes it cleanly with `CLOSE_CANDIDATE`.
- **Peak blink closure confidence:** `BlinkDetector` tracks `_peak_closed_score` across closed frames rather than sampling the reopen frame's low blink score, producing accurate confidence values on emitted `BlinkEvent`s.
- **Directional navigation confirmation:** Sustained left/right gaze arms `_pending_nav` (`nav_confirm_window_s = 2.50s`) and requires a neutral-zone reset before re-proposing. A subsequent single blink within the window emits `CONFIRM_CANDIDATE` for `Switch Previous` / `Switch Next`.
- **Post-blink motion suppression:** `BlinkDetector.is_motion_suppressed()` freezes vertical movement scroll, zone scroll, and directional nav while eyes are closed, during `double_blink_window_s`, and for `post_blink_suppress_s` (`0.25s`) afterward so post-blink iris recovery never triggers false scroll events.

## 9. Phase 1 Rebuild: Trustworthy Evaluation
- **Per-session timestamped traces (`calibration/traces/trace_<UTC>.json`):** Instead of overwriting a single `calibration/calibration_trace.json` file on every run, `CalibrationTraceStore` saves each session into a unique UTC-timestamped JSON file containing anonymized features, `recenter_enabled`, and `recenter_offset`. Keeping the history intact makes across-session variance measurable.
- **Unified candidate builder and regularization (`gaze/estimator.py` + `gaze/benchmark.py`):** Previously `benchmark.py` defaulted `--alpha` to `4.0` (while the app used `1.5`), gave `avg_iris_poly2_ridge` a higher penalty (`max(alpha * 3, 10.0)` vs app `max(0.8, alpha * 0.8)`), and ignored the head-confounding filter. Both modules now call shared helpers (`build_ridge_candidate_specs`, `build_homography_candidate_specs`, `should_evaluate_blend_candidate`, `feature_min_scales`) and share `CalibrationConfig` defaults (`ridge_alpha = 1.5`, `head_confound_corr_threshold = 0.50`).
- **Multi-session reporting:** `evaluate_traces()` aggregates per-model `mean`, `median`, `p95`, and `worst session` (by pixel error on unseen held-out targets when available, plus CV) across every trace in a directory, preventing cherry-picking a single lucky session.
- **Fixed baseline model (`CalibrationConfig.fixed_model_name = "avg_iris_poly2_ridge"`):** Fixing one deterministic low-parameter model isolates hardware/geometry improvements from CV winner-switching noise across runs; setting `fixed_model_name = None` re-enables CV selection.
- **Unclamped 3D gaze-ray vertical projection (`FEATURE_SCHEMA_VERSION = 4`):** In `v3`, `project_gaze_to_screen_plane()` clipped `proj_gaze_y` to `[0.0, 1.0]`, collapsing top-row calibration samples where rays intersected above the top monitor bezel into constant `0.0` (58/58 top-row samples saturated in earlier `v3` data). Passing `clip_output=False` preserves continuous negative values down to `-0.75`, and bumping `FEATURE_SCHEMA_VERSION = 4` prevents silently mixing `v3` traces with `v4` geometry. Uncalibrated preview coordinates still clamp to `[0.0, 1.0]`.
- **Re-center gating & logging (`allow_recenter`):** Diagnostics and the tray let the user disable 1-point re-centering during clean evaluation runs (`calibration_recenter_disabled` logged when blocked), and both accepted/rejected offsets are recorded to `events.jsonl` and trace metadata.




