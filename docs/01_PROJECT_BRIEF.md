# 1. Project Brief

## Working name
EyeControl — a local-first, gaze-driven Windows interaction layer.

## One-sentence summary
EyeControl estimates where a user is looking on a Windows screen, moves a gaze pointer, highlights existing desktop targets, and recognizes deliberate eye gestures to predict or eventually execute actions such as opening an app, scrolling, switching windows, and closing a window.

## Problem statement
Hands-free interaction with a laptop can help users with temporary or permanent motor limitations, reduce dependence on a mouse in selected workflows, and provide an experimental alternative input method. Standard webcams are not dedicated eye trackers, so precision and false activations are central engineering challenges.

## Product direction
Build a system that fits into the existing Windows environment:
- Gaze-controlled pointer movement.
- Hover/highlight of existing taskbar icons, desktop shortcuts, and ordinary UI targets where their geometry can be identified.
- Blink confirmation for a hovered target.
- Top/bottom gaze-zone scrolling and gaze-movement scrolling as selectable modes.
- Directional gaze gestures for navigation, with a deliberate confirmation gesture.
- On-screen alerts during early development, with actual execution gated behind settings.
- Start at user sign-in, show a system-tray icon, and provide pause/disable controls.

## Core interaction model
1. **Perceive:** webcam frames produce facial/eye landmarks, blink scores, head pose, and gaze features.
2. **Estimate:** calibration maps gaze features to screen coordinates; filtering reduces jitter.
3. **Target:** the pointer/overlay identifies the likely target under the estimated gaze point.
4. **Interpret:** a state machine distinguishes ordinary looking/blinking from a deliberate command.
5. **Preview:** display an alert such as `Pointer moved`, `Open candidate`, `Confirm candidate`, `Scroll up`, `Scroll down`, `Switch previous`, `Switch next`, or `Close candidate`.
6. **Execute:** only in a later enabled mode, invoke a specific OS action after safety checks.

## Gestures and intended meanings
- **Gaze:** continuous pointer movement; no action by itself.
- **Single deliberate blink:** confirm a currently eligible target. During Phase 1, only show `CONFIRM / OPEN CANDIDATE`; do not click.
- **Double blink:** request close-window action. During Phase 1, show `CLOSE CANDIDATE`; do not send Alt+F4.
- **Look/hold at left or right navigation zone:** propose previous/next app or window. Require dwell and then a confirmation gesture; avoid firing on a brief glance.
- **Top/bottom gaze zone:** propose scroll up/down while held; center gaze releases the proposal.
- **Vertical gaze movement mode:** a sufficiently large vertical gaze delta proposes a short scroll event, subject to cooldown.
- **Emergency pause:** keyboard shortcut and tray control always available. Camera failure, face loss, low confidence, or app focus changes must not cause an action.

## No separate launcher
Do not build a standalone app launcher as the primary interaction surface. Use existing Windows UI targets. A small diagnostic/calibration/settings window is allowed. If a Windows target cannot be identified robustly, report that limitation instead of silently substituting a separate launcher.

## Camera assumption
Initial hardware: built-in 720p laptop camera. Start at 640x480 or another measured resolution for speed; retain a configurable camera index and capture size. The system must handle variable frame rates and camera permission failures.

## Honest positioning
This is a challenging applied computer-vision/HCI project. The novel value is not “blink detection” alone; it is reliable calibrated gaze interaction, false-activation control, transparent dry-run predictions, OS integration, and measured usability. Do not claim medical-grade eye tracking or universal accessibility support without evidence.
