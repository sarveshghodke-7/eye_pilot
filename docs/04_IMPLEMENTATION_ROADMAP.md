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

## Phase 5 — Opt-in action adapters (not part of initial preview release)
Only after Phase 1–4 acceptance:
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
