# 5. Testing and Acceptance Criteria

## Testing principle
A demo that works once is not a validated interaction system. Record intended gestures, recognized events, false activations, missed detections, latency, and gaze-target error.

## Unit tests (no camera required)
- Blink state transitions: open → closed → open produces one blink.
- Multiple closed frames produce one blink, not many.
- Two completed blinks within window produce one double-blink.
- Blink outside the time window does not form a double-blink.
- Cooldown suppresses repeated event emission.
- Single-blink confirmation waits until the double-blink ambiguity window is resolved.
- Zone scroll triggers only after dwell and stops on neutral gaze.
- Movement scroll triggers only above threshold and respects cooldown.
- Low confidence and face loss suppress intents.
- Preview mode always blocks execution.
- Paused/error state blocks all commands.
- Target resolver rejects low-confidence/unknown targets.

## Manual test matrix
Run each test under:
- Daylight and indoor lighting.
- Normal sitting position and modest head movement.
- With/without glasses if relevant to test operator.
- Different screen brightness/backgrounds.
- Normal reading and normal spontaneous blinking for at least 10 minutes.
- Browser, editor, desktop, taskbar, and multiple-window contexts.
- Single monitor first; multi-monitor later.
- 100%, 125%, and 150% display scaling where possible.

## Metrics
- Blink precision = correctly recognized intended blink events / all recognized blink events.
- Gesture recall = recognized intended gestures / all intended gestures performed.
- False activation rate = unintended action-intent events per hour of ordinary use.
- Target-selection success = correctly highlighted target / selection attempts.
- Gaze error = distance between estimated point and known calibration/test target in pixels and normalized display units.
- End-to-end latency = time from gesture completion/target dwell to alert display.
- CPU/RAM usage and frame processing rate.

## Initial acceptance gates (engineering targets, not claims)
- Preview-only: zero real OS actions in automated tests and during normal preview testing.
- At least 95% of synthetic state-machine test cases pass.
- No repeated blink event from a single long closure.
- All actions suppressed when face tracking is unavailable or confidence is below threshold.
- For gaze selection, establish a baseline with large targets first; do not promise precise small-icon selection until measured.
- Report false activations from a fixed ordinary-use test session; don't hide failures.
- Do not switch on real actions merely because the alert looks plausible. Require a written test report and per-action opt-in.

## Test data and privacy
- Prefer synthetic feature traces and timestamped event logs.
- If camera clips are collected for debugging, make it explicit, opt-in, local-only, and easy to delete. Default is no recording.
