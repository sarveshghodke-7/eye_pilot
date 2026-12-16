# 2. Requirements

## Functional requirements

### FR-01 — Camera and tracking
- Open the built-in webcam with an adjustable camera index and resolution.
- Detect a face and track facial landmarks continuously.
- Extract eye landmarks, iris-related landmarks where available, blink blendshape scores, and head pose features.
- Display tracking status and confidence in a diagnostic panel.
- If the face is lost, freeze actions and mark the system as unavailable.

### FR-02 — Calibration and gaze mapping
- Provide a multi-point calibration flow, initially 9 screen targets.
- Collect feature samples only while the user confirms they are looking at a target.
- Fit a baseline mapping from eye/head features to normalized screen coordinates.
- Store calibration locally and allow recalibration/deletion.
- Smooth coordinates with a configurable filter; avoid unbounded drift.
- Display a calibration quality summary and reject obviously poor calibration.
- Do not claim precise gaze estimation until validated against held-out points.

### FR-03 — Pointer
- In preview mode, render a gaze cursor/marker in a transparent overlay or show predicted cursor coordinates.
- Do not move the real OS pointer during Phase 1 by default.
- Add a configuration flag for real pointer movement only after preview validation.
- Support a pause/resume shortcut and emergency disable.
- Avoid pointer movement when face/gaze confidence is low.

### FR-04 — Target detection/highlighting
- Identify likely targets under gaze using a layered strategy:
  1. Windows UI Automation / accessibility tree when available.
  2. Window geometry and known control bounds.
  3. Optional OCR/image-based fallback with lower confidence.
- Show a highlight around a candidate target without stealing focus.
- Support taskbar and desktop shortcut exploration as a goal, but document unsupported or ambiguous targets.
- Never launch a target from a low-confidence match.
- Use dwell time before candidate selection; make it configurable.
- For the first implementation, target detection may be a research spike and must expose confidence and limitations.

### FR-05 — Blink gesture engine
- Detect blink onset/offset rather than counting closed-eye video frames.
- Support configurable single-blink and double-blink patterns.
- Require the eyes to return to an open state between blink events.
- Add a cooldown and event de-duplication.
- In Phase 1, blink events only create alert events.
- Do not allow single blink and double blink recognizers to trigger contradictory actions for the same sequence. Define precedence and wait-window behavior explicitly.

### FR-06 — Scroll modes
- `zone`: sustained gaze in top/bottom screen zones emits `SCROLL_UP_CANDIDATE` / `SCROLL_DOWN_CANDIDATE`; neutral/center gaze stops the candidate.
- `movement`: a vertical gaze-coordinate change over a configurable threshold emits a discrete scroll candidate with cooldown.
- Both modes must be selectable in settings.
- Phase 1 alerts only; no actual scrolling.
- Do not use nose/head movement as a permanent substitute for gaze movement.

### FR-07 — Directional navigation
- Sustained gaze at left/right screen zones emits previous/next navigation candidates.
- Use dwell, a neutral-zone reset, and cooldown to prevent repeated actions.
- A deliberate confirmation gesture is required before any real navigation action in an enabled phase.
- Phase 1 only displays alerts.

### FR-08 — Close-window request
- Double blink emits `CLOSE_CANDIDATE`.
- Identify the active window and show its title in the alert when available.
- Phase 1 must never send Alt+F4 or terminate a process.
- Later execution must be separately enabled, require a second safety check, and use normal window-close semantics rather than force-killing a process.

### FR-09 — Alerts and modes
- Provide a visible, non-modal, non-focus-stealing overlay/toast.
- Show predicted event name, confidence, and reason/target where available.
- Provide clear modes: `CALIBRATION`, `PREVIEW`, `ENABLED`, `PAUSED`, `ERROR`.
- Phase 1 starts in `PREVIEW`.
- Provide a persistent camera-active indicator and obvious pause/stop control.
- Add an event log with timestamps and confidence, but no saved video by default.

### FR-10 — Windows integration
- Run in the interactive user's session.
- Add optional launch-at-sign-in support only after user opt-in.
- Prefer a startup app or Task Scheduler logon task; do not implement as a Windows service.
- Provide tray controls: Open settings, Pause/Resume, Preview/Enabled mode, Exit.
- Do not require administrator rights for normal use.

## Non-functional requirements
- Local processing by default; no webcam frames uploaded.
- Stable behavior during normal laptop use.
- Responsive alerts; measure latency instead of claiming a target without testing.
- Graceful handling of camera missing/permission denied, model loading failure, display scaling, multiple monitors, sleep/resume, and face loss.
- Configurable thresholds and cooldowns.
- Unit tests for gesture state machines independent of camera.
- Logs must not contain raw images or unnecessary sensitive data.
- Dependencies and model licensing must be reviewed before distribution.
