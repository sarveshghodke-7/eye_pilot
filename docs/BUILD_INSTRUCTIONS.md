# 7. Instructions for AntiGravity

You are implementing EyeControl according to the documents in this directory. Treat these documents as the requirements source of truth.

## Work style
1. Inspect the existing repository before changing it. If empty, create a clean Python project.
2. Read `01_PROJECT_BRIEF.md` through `06_SAFETY_PRIVACY_AND_RISKS.md` before coding.
3. Implement only Phase 0 and Phase 1 first. Do not jump ahead to real desktop actions.
4. Create small modules with explicit interfaces and type hints. Keep camera perception independent from intent recognition and OS actions.
5. Add unit tests for the gesture state machine before wiring it to webcam events.
6. Use configuration for thresholds, dwell, cooldown, camera index, scroll mode, and action policy.
7. Use safe defaults in code and config. `PREVIEW` must block all execution at a central policy gate, not merely by hiding UI controls.
8. Do not save or transmit webcam frames. Log only timestamps, event labels, confidence values, and non-sensitive diagnostics.
9. Verify MediaPipe APIs and landmark/blendshape names against the official current documentation; don't guess indices or API signatures.
10. Run tests, report actual results, and list known limitations. Never claim a feature works if it is only stubbed.

## Phase 0/1 deliverables
- `pyproject.toml` or pinned requirements file.
- `README.md` with Windows PowerShell setup instructions.
- `src/eyecontrol/` package with camera source, face tracker, blink detector, intent/state machine, preview policy, alert UI, config, and logging.
- `tests/` with deterministic tests for blink recognition, cooldown, mode transitions, and safety gate.
- A runnable preview application using the built-in webcam.
- A visible alert overlay or equivalent UI that displays predicted actions without stealing focus.
- A diagnostics screen showing tracking state, blink scores, selected scroll mode, and current mode.
- A `DESIGN_DECISIONS.md` explaining trade-offs and unsupported desktop targets.

## Explicitly do NOT do in Phase 0/1
- Do not send Alt+F4.
- Do not synthesize clicks or keypresses.
- Do not actually scroll the desktop.
- Do not move the real cursor by default.
- Do not create a separate launcher.
- Do not add cloud inference or analytics.
- Do not implement a Windows service.
- Do not claim calibrated gaze pointer support until calibration and held-out evaluation exist.

## Phase 1 done means
- The app opens the built-in camera or gives a clear actionable error.
- Face and blink signals appear in a diagnostic view.
- Controlled blink patterns emit the expected event labels.
- Top/bottom zone and vertical movement modes emit preview events.
- Alerts show action names such as `Scroll Down`, `Scroll Up`, `Open Candidate`, `Close Candidate`, `Switch Previous`, `Switch Next`.
- No real OS action can occur in preview mode.
- Tests pass and the limitations are documented.

After Phase 1, stop and summarize: files changed, tests run and results, manual verification instructions, current limitations, and the next recommended milestone. Do not continue into Phase 2 without explicit user direction.
