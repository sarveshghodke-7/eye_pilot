# EyeControl (Phase 0–4 — Gesture-to-Intent Preview Prototype)

EyeControl is a local-first Windows 10/11 gaze-and-blink interaction layer built around an explicit separation between perception, intent recognition, and action execution.

**Phase 0–4 Status:** Strictly **observe, calibrate, detect targets, and emit preview intent alerts (`PREVIEW` / `CALIBRATION` modes)**. EyeControl highlights eligible desktop targets, disambiguates single/double blinks with target latching and directional navigation confirmation, and does **not** move the real OS cursor, click, scroll the desktop, switch windows, close windows, or save/upload webcam frames.

## Requirements

- Windows 10 or Windows 11
- Python **3.10**, **3.11**, or **3.12** (64-bit) — *Python 3.13 is not supported by MediaPipe prebuilt wheels*
- Built-in or USB webcam (720p laptop camera; capture requests 1280×720 and falls back gracefully)
- Internet access once during setup to install Python packages and download the official MediaPipe `face_landmarker.task` model

## Setup (Windows PowerShell)

```powershell
# 1. Create a virtual environment using Python 3.10 / 3.11 / 3.12
py -3.10 -m venv .venv

# 2. Upgrade packaging tools and install EyeControl with dev dependencies
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 3. Download the MediaPipe Face Landmarker model and MobileNetV2 ONNX gaze model
.\.venv\Scripts\python.exe -m eyecontrol --download-model
```

## Run Diagnostics (Phase 0)

Verify Python/package versions, camera availability, display geometry/DPI scaling, and model status:

```powershell
.\.venv\Scripts\python.exe -m eyecontrol --diagnostics
```

## Run the Preview App (Phase 1–4)

```powershell
.\.venv\Scripts\python.exe -m eyecontrol
```

Optional flags:
- `--camera-index 0` — choose a specific webcam index
- `--scroll-mode zone|movement` — choose initial scroll prediction mode (`zone` by default)
- `--config path\to\settings.json` — load custom thresholds/cooldowns
- `--no-ui-preview` — hide live video canvas inside the diagnostics window (tracking still runs locally in memory)

### Controls, Calibration & Trustworthy Evaluation
- **9-Point Calibration + 5-Point Unseen Held-Out Test**: Click **Run 9-Point Calibration** in Diagnostics (or from the tray menu), look at each dot (`5%` screen margins), and hold **`Space`** (or **Hold to Capture Target**) until samples fill. EyeControl saves each session as a separate timestamped JSON file under `calibration/traces/trace_<UTC>.json` (schema `v4`, keeping zero raw images) along with whether 1-point re-centering was enabled and its applied offset. By default, live calibration fixes the candidate model to `avg_iris_poly2_ridge` (`CalibrationConfig.fixed_model_name`) so changes across sessions reflect data and geometry rather than model-selection noise.
- **Quick 1-Point Re-Center (`Ctrl+Alt+C`) & Evaluation Lock**: If your chair posture shifts during a session, press **`Ctrl+Alt+C`** (or click **Re-Center 1-Pt** in Diagnostics / **Quick Re-Center (1-Point)** in Tray), look at the Center dot for ~0.5s, and re-zero residual drift bias without redoing all 9 targets. Uncheck **Allow 1-pt re-center** in Diagnostics during baseline evaluation sessions so re-centering cannot mask drift. All accepted/rejected offsets and toggles are logged in `logs/events.jsonl`.
- **Offline Gaze Benchmark (`scripts/evaluate_gaze.py`)**: Shares the exact `CalibrationConfig` (`ridge_alpha = 1.5`), candidate hyperparameters, and confounding filter (`head_confound_corr_threshold = 0.50`) as the live app, and aggregates `mean`, `median`, `p95`, and `worst session` per model across all compatible traces in `calibration/traces/` (or `--synthetic` without a webcam):
  ```powershell
  .\.venv\Scripts\python.exe scripts\evaluate_gaze.py --traces-dir calibration\traces
  ```
- **Delete / Recalibrate**: Use **Delete Calibration** in Diagnostics or the tray menu to clear `calibration/gaze_calibration.json`.
- **Live UIA Target Detection, Magnetic Snap & Highlight**: Toggle **Live UIA target detection** and **Highlight hovered target** in Diagnostics. EyeControl resolves accessible desktop controls under gaze (`Windows UI Automation -> 42 px magnetic UIA snap -> Win32 geometry`), requires sustained dwell (`0.55s` default) and confidence (`>= 0.60`), and highlights eligible targets without stealing focus or clicking.
- **UIA Capability Probe**: Click **Run UIA Probe** in Diagnostics (or run `--diagnostics`) to inspect foreground window, Taskbar (`Shell_TrayWnd`), and Desktop (`Progman`) UIA accessibility and DPI awareness.
- **Gaze Cursor Preview**: Toggle **Show gaze cursor overlay** in Diagnostics to render a non-activating preview ring without moving the real OS cursor.
- **3×2 Region & Large-Tile Selector (Preview Only, `Ctrl+Alt+T`)**: Toggle **Tile Selector 3x2** in Diagnostics (or the tray menu) to pick one of 6 screen regions by gaze + deliberate long blink (`0.40–0.80s` configurable; ordinary blinks do nothing), enumerate all actionable UIA targets inside that region via bounded STA traversal, and choose among up to 6 large tiles (lossless `Previous`/`Next` paging guarantees zero targets are dropped; `Double-Blink`, `Esc`, or **Back** cancels cleanly without stealing focus).
- **Random-Target Trial Test Mode**: Click **Start Tile Trial Test** in Diagnostics (or tray) to prompt a random on-screen actionable UIA target, record intended vs. selected target, time taken, page turns, and cancels in `logs/events.jsonl` (`tile_trial_result`), and track live accuracy and median selection time.
- **Deliberate Long-Blink Confirm, Eye-Closure Pause/Resume & Reading Test**: Confirmation requires holding eyes closed for `0.40–0.80s` (`BlinkConfig.long_blink_min_s` / `long_blink_max_s`, ordinary blinks ignored); holding eyes closed for `>= 1.50s` (`pause_closure_min_s`) safely toggles `PAUSED <-> PREVIEW` without firing confirm actions. Use **Reading 1m / 5m / 30m** + **Start Reading Test** in Diagnostics to count natural blinks and log any accidental activations (`reading_false_activation` and `reading_session_summary` in `logs/events.jsonl`).
- **Pre-Action Release Gate Evaluator (Phase 4 — PREVIEW Only)**: Click **Check Gates** in Diagnostics (or run `.\.venv\Scripts\python.exe scripts\evaluate_gates.py --logs logs\events.jsonl`) to check progress toward the three release gates before any real OS action is ever permitted:
  1. `>= 99%` confirmed selection accuracy AND `>= 99%` one-sided `95%` exact binomial lower bound (~300 error-free trials)
  2. `0` false activations over a completed `>= 30 min` (`1800s`) normal reading session
  3. Median initial-target selection time `< 3.0s`
- **System tray icon**: Open Diagnostics, Run/Delete Calibration, Pause/Resume Tracking, switch Scroll Mode (`Zone` / `Vertical Movement`), Exit.
- **Emergency Pause shortcut** inside Diagnostics window: `Ctrl+Alt+P` (or Pause/Resume button).
- **Alert overlay**: Non-focus-stealing, click-through toast anchored **top-center** (below the laptop webcam) showing predicted actions (`Single Blink`, `Open Candidate`, `Close Candidate`, `Confirm Navigation`, `Scroll Up`, `Scroll Down`, `Switch Previous`, `Switch Next`) with target label and confidence.
- **Gesture precedence & confirmation (Phase 4)**: Dwelling on an eligible target latches it across a blink so a deliberate single blink emits `Open Candidate`; looking left/right arms `Switch Previous` / `Switch Next` for single-blink confirmation (`Confirm Navigation`); double blink resolves unambiguously to `Close Candidate`.

## Run Unit Tests

```powershell
.\.venv\Scripts\pytest.exe
```

All `78` headless tests verify perception features, blink/long-blink/pause state machines, coordinate filtering, gaze calibration/benchmarking, UIA region enumeration, lossless tile paging, non-activating overlays, timed reading monitoring, and Phase 4 release gate checks without requiring a webcam.

## Documentation Pack & Troubleshooting

- Start with [docs/README.md](file:///d:/EyePilot/eye_pilot/docs/README.md), [docs/08_TESTING_RUNBOOK.md](file:///d:/EyePilot/eye_pilot/docs/08_TESTING_RUNBOOK.md) (step-by-step live webcam evaluation checklist), [docs/09_CONFIGURATION_REFERENCE.md](file:///d:/EyePilot/eye_pilot/docs/09_CONFIGURATION_REFERENCE.md) (all `EyeControlSettings` fields & shortcuts), and [DESIGN_DECISIONS.md](file:///d:/EyePilot/eye_pilot/DESIGN_DECISIONS.md).
- **Camera busy or permission error:** Close other webcam apps (Zoom/Teams/Camera), check Windows Settings -> Privacy & security -> Camera, or pass `--camera-index 1`.
- **UIA target shows `Ineligible` or `Blocked`:** Elevated (Administrator / UAC) apps cannot be inspected by a non-admin process due to Windows UIPI; custom/canvas apps may fall back to window geometry or report `unsupported_reason`.
- **Posture change shifts top/bottom reach:** Press `Ctrl+Alt+C` (**Re-Center 1-Pt**, with **Allow 1-pt re-center** enabled) when changing chair distance; keep **Allow 1-pt re-center** unchecked only during controlled multi-session baseline traces.

## Privacy & Safety Guarantees

- All inference runs locally; no webcam frames are saved to disk or transmitted over the network (`save_raw_video = False`).
- `logs/events.jsonl` and `calibration/traces/` record only timestamps, mode, feature vectors, trial/reading metadata, and anonymized labels/confidences.
- `PREVIEW` mode blocks all OS execution at a central policy gate (`PreviewPolicy`). Real desktop action adapters stay locked until Phase 4 release gates pass and you explicitly opt in.

