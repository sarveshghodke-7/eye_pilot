# 4. Implementation Roadmap

Build in vertical slices and keep every phase runnable. Do not implement all features simultaneously.

## Phase 0 — Repository and environment
Deliver:
- Python 3.11 virtual environment.
- Dependency manifest and lock/pinned versions after verification.
- App entry point, structured logging, typed config, basic test runner.
- Dependency/model download documented.
- `--diagnostics` mode that reports Python/package versions, camera availability, display geometry, DPI scaling, and model status.
Acceptance:
- Clean setup from README on Windows 10/11.
- App exits cleanly when camera is unavailable.

## Phase 1 — Alert-only perception prototype
Deliver:
- Webcam feed and MediaPipe face tracking.
- Face/eye landmarks and blink blendshape debug view.
- Blink event state machine.
- PySide6 alert overlay and status/tray UI.
- Gaze zones and both scroll-mode candidate events.
- Event log; no raw video recording.
- All real pointer/scroll/click/open/close actions disabled.
Acceptance:
- Demonstrate `BLINK`, `DOUBLE_BLINK`, `SCROLL_UP_CANDIDATE`, `SCROLL_DOWN_CANDIDATE`, `SWITCH_PREVIOUS_CANDIDATE`, and `SWITCH_NEXT_CANDIDATE` alerts in controlled tests.
- Ordinary blinks do not create repeated events at frame rate.
- No OS actions occur in preview mode.

## Phase 2 — Calibration and gaze pointer preview
Deliver:
- Nine-point calibration UI.
- Feature capture, data quality checks, regression baseline, persisted calibration.
- Gaze point overlay and filtering.
- Confidence and calibration error report.
Acceptance:
- Held-out target evaluation exists and is reported.
- Pointer preview is usable at large target scale; no unsupported pixel-precision claims.
- Low confidence suppresses pointer updates.

## Phase 3 — Existing desktop target detection
Deliver:
- Windows UI Automation target resolver.
- Target bounds and labels where available.
- Hover candidate highlight overlay.
- Dwell timer and target confidence.
- Diagnostics for unsupported controls/taskbar cases.
Acceptance:
- Correctly resolve and highlight a test set of accessible desktop/window controls.
- Low-confidence target does not create an open candidate.
- Overlay does not steal focus or block target interactions.

## Phase 4 — Gesture-to-intent integration
Deliver:
- Single-blink confirmation intent for a hovered eligible target.
- Double-blink close candidate.
- Directional gaze navigation candidates.
- Scroll-zone and scroll-movement candidates.
- Cooldowns, neutral-zone reset, intent precedence.
Acceptance:
- Single and double blink sequences are not ambiguously double-fired.
- Dwell and cooldown behavior is covered by unit tests.
- All alerts include event name, target if relevant, and confidence.

## Phase 5 — Opt-in action adapters (LOCKED behind Phase 4 release gates)
Only after Phase 1–4 preview verification passes all three pre-action release gates AND the user explicitly opts in:
- Real pointer movement behind explicit setting.
- Scroll actions behind explicit setting.
- Click/open action behind explicit setting.
- App switching behind explicit setting.
- Window close last, separately enabled and with a safety warning.
- Normal Windows close request only; never force-kill processes.
Acceptance:
- Each action can be individually disabled.
- Preview mode can never execute actions, even if a config file is manually edited incorrectly.
- Pause/stop immediately blocks further action events.

## Phase 6 — Startup integration and packaging
Deliver:
- Windows tray app and installer/packaging.
- Optional launch-at-user-sign-in toggle, off by default until user opts in.
- Startup failure recovery and easy uninstall/disable instructions.
- Performance, usability, and false-trigger report.
Acceptance:
- Startup is per-user-session and does not require admin rights.
- User can stop the app without navigating settings.
- App behaves safely after sleep/resume and camera reconnect.

---

## Precision & Interaction Rebuild Phases (All Implemented in `PREVIEW` Mode)

Following initial real-webcam measurements (`~90–132 px` unseen steady-head error), the interaction layer was rebuilt into 4 sequential `PREVIEW`-only phases before any OS execution is considered:

1. **Phase 1 — Trustworthy evaluation (`Done`, pushed):**
   - Timestamped session trace archiving (`calibration/traces/trace_<UTC>.json`), unified `benchmark.py` (`ridge_alpha = 1.5`, shared candidate & confounding filters), multi-session `mean/median/p95/worst` stats, fixed baseline `avg_iris_poly2_ridge`, unclamped `proj_gaze_y` (`FEATURE_SCHEMA_VERSION = 4`, fixing 58/58 top-row saturation in legacy `v3` data), and `allow_recenter` logging/toggle.
2. **Phase 2 — 3×2 Region & Large-Tile Selector + Multi-Blink Stabilization (`Done`, pushed):**
   - Gaze picks 1 of 6 screen regions (`3×2`), STA UIA traversal enumerates all actionable controls intersecting the region (`WindowsUIABackend.enum_in_region`), up to 6 large non-focus-stealing tiles are rendered with lossless `Previous`/`Next` paging and easy `DOUBLE_BLINK` / `Esc` / `Back` cancel, `TileTrialManager` logs prompted trials (`tile_trial_result`), and `CoordinateFilter` freezes across `1.60 s` multi-blinks while skipping `2` recovery frames.
3. **Phase 3 — Deliberate gestures & Timed Reading Monitor (`Done`, pushed):**
   - Confirmation defaults to deliberate `0.40–0.80 s` long blink (`LONG_BLINK`) while ordinary spontaneous blinks do nothing; `>= 1.50 s` sustained eye closure (`PAUSE_CLOSURE`) safely toggles `PAUSED <-> PREVIEW`; `ReadingSessionMonitor` tracks 1m / 5m / 30m reading baselines and logs accidental activations (`reading_false_activation`, `reading_session_summary`).
4. **Phase 4 — Pre-Action Release Gate Evaluator (`Done`, pushed):**
   - Exact one-sided 95% Clopper-Pearson binomial lower bound check (`core/gates.py`, `scripts/evaluate_gates.py`, Diagnostics **Check Gates** & live `Release Gates:` label) remaining strictly in `PREVIEW` mode until all gates pass on real webcam data and the user asks to unlock actions.
