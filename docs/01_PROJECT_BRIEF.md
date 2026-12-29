# 1. Project Brief

## Working name
EyeControl — a local-first, gaze-and-blink Windows interaction layer.

## One-sentence summary
EyeControl estimates where a user is looking from a built-in 720p laptop webcam, selects coarse 3×2 desktop regions and enumerated UI Automation controls as large non-focus-stealing overlay tiles, and requires deliberate eye gestures (`0.40–0.80 s` long blink) while keeping real OS actions strictly locked in `PREVIEW` mode until release gates pass.

## Problem statement
Hands-free interaction with a laptop can assist users with temporary or permanent motor limitations and reduce mouse dependence in focused workflows. A standard built-in 720p webcam, however, has ~`6%–9.6%` vertical eye-box iris travel across the full screen height and `~90–132 px` unseen error under steady posture (growing when leaning forward/back), plus frequent spontaneous natural blinks (~15–20/min). Therefore precision at small-icon scale and false-activation immunity are the two defining engineering problems.

## Product direction
Build a system that integrates cleanly with the user's existing Windows 10/11 desktop without replacing it:
- Multi-session 9-point calibration + 5-point unseen evaluation storing timestamped anonymized feature traces (`v4` schema).
- Two-stage **3×2 region → large-tile selector** (`TileSelectorController`, up to 6 tiles per page with lossless paging across any number of UI Automation controls inside that region).
- Deliberate **`0.40–0.80 s` long-blink confirmation** so ordinary spontaneous blinks do nothing, paired with a clearly separated **`>= 1.50 s` eye closure** to pause and resume safely.
- **Zero-execution `PREVIEW` gate (`PreviewPolicy`):** all confirmations, scroll/nav proposals, trial benchmarks, and timed reading sessions run without clicking, scrolling, switching, or closing OS windows.
- System-tray controls, non-focus-stealing overlays (`WindowTransparentForInput`, `WindowDoesNotAcceptFocus`), and quantitative gate reporting (`scripts/evaluate_gates.py`).

## Core interaction model
1. **Perceive:** `CameraSource` (requested `1280×720`) + `FaceTracker` (MediaPipe `FaceLandmarker`) + optional async `AppearanceWorker` (`mobilenetv2_gaze.onnx`) extract rigid eye-corner iris ratios, 3D projected screen gaze (`proj_gaze_x`, `proj_gaze_y`), blendshape blink scores, and head pose (`FEATURE_SCHEMA_VERSION = 4`).
2. **Estimate & Smooth:** `GazeEstimator` (`avg_iris_poly2_ridge` fixed baseline by default, with optional CV selection across Ridge + binocular homographies) maps features to `[0, 1]`; `CoordinateFilter` combines a sliding median, One Euro low-pass filter, fixation lock, and a `1.60 s` blink-hold freeze so multiple blinks never jerk the pointer.
3. **Select Region & Tiles (Phase 2):** Gaze highlights one of 6 screen regions (`Top-Left`..`Bottom-Right`); confirming enumerates all actionable UIA controls inside that region via bounded STA traversal and shows up to 6 large tiles with lossless `Previous` / `Next` paging and easy `DOUBLE_BLINK` / `Esc` / `Back` cancel.
4. **Interpret Deliberately (Phase 3):** Default `long_blink` confirmation mode requires `0.40–0.80 s` eye closure to confirm targets/tiles while ignoring ordinary blinks (`< 0.40 s`); `>= 1.50 s` sustained closure toggles `PAUSED <-> PREVIEW`.
5. **Preview & Evaluate (Phase 4):** `PreviewPolicy` converts every `IntentEvent` into a non-executing `AlertEvent` (`executed=False`); `ReadingSessionMonitor` and `TileTrialManager` log trials and false activations into `logs/events.jsonl` for offline and UI gate checking (`evaluate_gate_log`).

## Gestures and intended meanings (Current Default Config)
- **Natural spontaneous blink (`0.05–0.399 s`):** ignored for confirmations in default `long_blink` mode; tracked during timed reading sessions as `ordinary_blinks_observed`.
- **Deliberate long blink (`0.40–0.80 s`):** locks gazed 3×2 region, confirms highlighted tile / page turn, confirms eligible hovered UIA target (`OPEN_CANDIDATE`), or confirms pending left/right directional navigation (`CONFIRM_CANDIDATE`).
- **Double blink:** cancels open tile grid back to 3×2 regions (`TILE_CANCELLED`) or emits preview-only `CLOSE_CANDIDATE` over normal desktop.
- **Sustained eye closure (`>= 1.50 s`):** toggles `PREVIEW <-> PAUSED` safely without firing any confirm action upon reopen.
- **Top / bottom / left / right gaze zones (when tile selector is off):** emit preview-only scroll (`zone` or `movement`) and directional nav proposals with dwell, neutral reset, cooldown, and post-blink motion suppression.

## No separate launcher
EyeControl never substitutes a custom app launcher for the Windows desktop; UIA controls are discovered directly from existing visible, non-cloaked Windows applications. Any unsupported/elevated surface reports an explicit diagnostic reason rather than synthetic bounds.

## Hardware & honest positioning
Target hardware: built-in 720p laptop camera without infrared or dedicated eye-tracking hardware. No medical-grade accuracy or pixel-level small-icon precision is claimed; release readiness is measured empirically through `evaluate_gaze.py`, prompted `TileTrialManager` runs, and 30-minute normal-reading sessions in `evaluate_gates.py`.
