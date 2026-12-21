# EyeControl (Phase 0–4 — Gesture-to-Intent Preview Prototype)

EyeControl is a local-first Windows 10/11 gaze-and-blink interaction layer built around an explicit separation between perception, intent recognition, and action execution.

**Phase 0–4 Status:** Strictly **observe, calibrate, detect targets, and emit preview intent alerts (`PREVIEW` / `CALIBRATION` modes)**. EyeControl highlights eligible desktop targets, disambiguates single/double blinks with target latching and directional navigation confirmation, and does **not** move the real OS cursor, click, scroll the desktop, switch windows, close windows, or save/upload webcam frames.

## Requirements

- Windows 10 or Windows 11
- Python **3.10**, **3.11**, or **3.12** (64-bit) — *Python 3.13 is not supported by MediaPipe prebuilt wheels*
- Built-in or USB webcam (720p laptop camera; capture defaults to 640×480)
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

### Controls, Calibration & Target Detection (Phase 2 & Phase 3)
- **9-Point Calibration + 5-Point Unseen Held-Out Test**: Click **Run 9-Point Calibration** in Diagnostics (or from the tray menu), look at each dot, and hold **`Space`** (or **Hold to Capture Target**) until samples fill. After fitting via leave-one-target-out CV, EyeControl optionally captures **5 unseen test dots** (you can also click **Skip Unseen Test**), reports unseen mean pixel error and $R^2$ (`x`/`y`), and writes an anonymized feature-only trace (`calibration/calibration_trace.json`, zero raw frames) for offline model benchmarking.
- **Offline Gaze Benchmark (`scripts/evaluate_gaze.py`)**: Benchmark multiple candidate models (`iris_linear_ridge`, `iris_poly2_ridge`, `appearance_linear_ridge`, `appearance_iris_linear_ridge`, `fused_head_linear_ridge`) against your saved `calibration/calibration_trace.json` (or `--synthetic` without a webcam):
  ```powershell
  .\.venv\Scripts\python.exe scripts\evaluate_gaze.py --trace calibration\calibration_trace.json
  ```
- **Delete / Recalibrate**: Use **Delete Calibration** in Diagnostics or the tray menu to clear `calibration/gaze_calibration.json`.
- **Live UIA Target Detection & Highlight**: Toggle **Live UIA target detection** and **Highlight hovered target** in Diagnostics. EyeControl resolves accessible desktop controls under gaze (`Windows UI Automation -> Win32 geometry`), requires sustained dwell (`0.55s` default) and confidence (`>= 0.60`), and highlights eligible targets without stealing focus or clicking.
- **UIA Capability Probe**: Click **Run UIA Probe** in Diagnostics (or run `--diagnostics`) to inspect foreground window, Taskbar (`Shell_TrayWnd`), and Desktop (`Progman`) UIA accessibility and DPI awareness.
- **Gaze Cursor Preview**: Toggle **Show gaze cursor overlay** in Diagnostics to render a non-activating preview ring without moving the real OS cursor.
- **System tray icon**: Open Diagnostics, Run/Delete Calibration, Pause/Resume Tracking, switch Scroll Mode (`Zone` / `Vertical Movement`), Exit.
- **Emergency Pause shortcut** inside Diagnostics window: `Ctrl+Alt+P` (or Pause/Resume button).
- **Alert overlay**: Non-focus-stealing, click-through toast anchored **top-center** (below the laptop webcam) showing predicted actions (`Single Blink`, `Open Candidate`, `Close Candidate`, `Confirm Navigation`, `Scroll Up`, `Scroll Down`, `Switch Previous`, `Switch Next`) with target label and confidence.
- **Gesture precedence & confirmation (Phase 4)**: Dwelling on an eligible target latches it across a blink so a deliberate single blink emits `Open Candidate`; looking left/right arms `Switch Previous` / `Switch Next` for single-blink confirmation (`Confirm Navigation`); double blink resolves unambiguously to `Close Candidate`.

## Run Unit Tests

```powershell
.\.venv\Scripts\pytest.exe
```

## Privacy & Safety Guarantees (Phase 0/1)

- All inference runs locally; no webcam frames are saved to disk or transmitted over the network.
- `logs/events.jsonl` records only timestamps, mode, intent/action labels, confidence values, and non-sensitive reasons.
- `PREVIEW` mode blocks all OS execution at a central policy gate (`PreviewPolicy`). Real desktop action adapters are not enabled in Phase 0/1.

