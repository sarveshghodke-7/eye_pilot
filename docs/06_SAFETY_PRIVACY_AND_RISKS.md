# 6. Safety, Privacy, and Risk Register

## Safe defaults
- Initial mode is `PREVIEW`; it emits alerts only.
- No real mouse movement, click, scrolling, app launch, app switch, or window close in Phase 1.
- No raw camera recording or cloud upload.
- Visible camera-active indicator and easy pause/exit.
- On uncertainty, do nothing.
- Face loss, camera failure, invalid calibration, low confidence, or UI target ambiguity suppresses commands.
- Never force-kill a process.
- Close-window behavior is last to enable because unsaved work can be lost.

## Key risks and mitigations
1. **False blink events:** calibrate per user, use onset/offset and cooldown, distinguish single vs double sequences, log scores.
2. **Gaze accuracy insufficient for icons:** use multi-point calibration, larger target bounds, UI Automation, confidence thresholds, honest limitations.
3. **Ordinary eye movements trigger scrolling:** dwell zones, neutral reset, mode toggle, cooldown, preview-only testing.
4. **Overlay steals focus or blocks click:** implement non-activating/click-through overlay and test on real desktop.
5. **Windows UI target not exposed:** expose unsupported status; use lower-confidence OCR only as fallback; never silently invent target geometry.
6. **Startup process feels intrusive:** launch only after explicit user opt-in, provide tray pause/exit and disable-at-sign-in instructions.
7. **Webcam privacy concern:** local processing, indicator, no recordings by default.
8. **Action executes on wrong app:** preview first, verify active window and target identity at execution time, separate per-action switches.
9. **Sleep/resume or camera reconnect bug:** detect stale frames and reset gesture state.
10. **Model/dependency licensing or version drift:** document licenses, pin dependencies, verify upstream documentation before releases.

## Windows startup terminology
This app should be a normal desktop/tray process launched at user sign-in, not a Windows service. Services generally run outside the interactive user's desktop session and are a poor fit for camera UI and visible overlays. Use the Windows Startup apps mechanism or a per-user Task Scheduler logon task after explicit consent.

## Safety review before enabling any real action
- Is the intent confidence high enough?
- Is the selected target still under gaze and still the same target?
- Is the user in `ENABLED` mode?
- Is the relevant action specifically enabled?
- Has the cooldown expired?
- Is the camera/face/gaze state healthy?
- Is the action reversible/low risk?
If any check fails, show an alert or do nothing.
