# EyeControl (Phase 0 & Phase 1 — Preview / Alert-Only Prototype)

EyeControl is a local-first Windows 10/11 gaze-and-blink interaction layer built around an explicit separation between perception, intent recognition, and action execution.

**Phase 0/1 Status:** Strictly **observe and alert-only (`PREVIEW` mode)**. EyeControl does **not** move the OS cursor, click, scroll the desktop, switch windows, close windows, or save/upload webcam frames.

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

# 3. Download the official MediaPipe Face Landmarker model (float16)
.\.venv\Scripts\python.exe -m eyecontrol --download-model
```

## Run Diagnostics (Phase 0)

Verify Python/package versions, camera availability, display geometry/DPI scaling, and model status:

```powershell
.\.venv\Scripts\python.exe -m eyecontrol --diagnostics
```

## Run the Preview App (Phase 1)

```powershell
.\.venv\Scripts\python.exe -m eyecontrol
```

Optional flags:
- `--camera-index 0` — choose a specific webcam index
- `--scroll-mode zone|movement` — choose initial scroll prediction mode (`zone` by default)
- `--config path\to\settings.json` — load custom thresholds/cooldowns
- `--no-ui-preview` — hide live video canvas inside the diagnostics window (tracking still runs locally in memory)

### Controls in Phase 1
- **System tray icon**: Open Diagnostics, Pause/Resume Tracking, switch Scroll Mode (`Zone` / `Vertical Movement`), Exit.
- **Emergency Pause shortcut** inside Diagnostics window: `Ctrl+Alt+P` (or Pause/Resume button).
- **Alert overlay**: Non-focus-stealing, click-through toast showing predicted actions (`Single Blink`, `Open Candidate`, `Close Candidate`, `Scroll Up`, `Scroll Down`, `Switch Previous`, `Switch Next`) and confidence.

## Run Unit Tests

```powershell
.\.venv\Scripts\pytest.exe
```

## Privacy & Safety Guarantees (Phase 0/1)

- All inference runs locally; no webcam frames are saved to disk or transmitted over the network.
- `logs/events.jsonl` records only timestamps, mode, intent/action labels, confidence values, and non-sensitive reasons.
- `PREVIEW` mode blocks all OS execution at a central policy gate (`PreviewPolicy`). Real desktop action adapters are not enabled in Phase 0/1.

