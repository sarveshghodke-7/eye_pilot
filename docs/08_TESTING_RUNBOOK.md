# 8. Live Webcam Testing Runbook (Phases 1–4, PREVIEW Only)

Use this step-by-step runbook to verify gaze calibration stability, multi-blink cursor holding, 3×2 tile selection, deliberate gestures, and release gate readiness on a built-in Windows 720p webcam.

---

## 1. Pre-flight Check (Headless / Diagnostics)
Run the automated suite and hardware diagnostics before opening the live GUI:

```powershell
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\python.exe -m eyecontrol --diagnostics
```

Confirm in diagnostics output:
- `"policy": {"initial_mode": "PREVIEW", "allow_execution_phase": false, "save_raw_video": false}`
- `"model.exists": true` (`models\face_landmarker.task`)
- `"appearance_gaze_model.exists": true` (`models\mobilenetv2_gaze.onnx`)
- `"camera.available": true`

If models are missing, download them locally once:
```powershell
.\.venv\Scripts\python.exe -m eyecontrol --download-model
```

---

## 2. Launch Preview App
```powershell
.\.venv\Scripts\python.exe -m eyecontrol
```
Expected UI behavior:
- Top-right `StatusIndicatorPill` shows `PREVIEW • CAM ON • FACE OK` once lighting is steady.
- Top-center `AlertOverlay` renders toast alerts strictly below the laptop camera without stealing keyboard focus.
- Diagnostics window displays live tracking confidence, left/right blink bars, gaze estimate, calibration metrics, UIA target status, tile selector status, reading timer, and release gates.

---

## 3. Multi-Session Gaze Evaluation (Phase 1)
To measure true baseline gaze error without 1-point drift masking:
1. In Diagnostics, **uncheck `Allow 1-pt re-center`** (`Re-Center 1-Pt` button disables).
2. Click **`Run 9-Point Calibration`**, fix your eyes naturally on each **cyan** target (`5%` margins), and hold **`Space`** (or **`Hold to Capture Target`**) until all 9 dots finish.
3. Immediately complete all **5 unseen amber test dots** (do **not** click `Skip Held-Out Test`).
4. Repeat 3–5 sessions (each writes a unique `v4` file under `calibration/traces/trace_<UTC>.json`).
5. Run the multi-session offline benchmark:
```powershell
.\.venv\Scripts\python.exe scripts\evaluate_gaze.py --traces-dir calibration\traces
```
6. Re-enable **`Allow 1-pt re-center`** afterwards (`Ctrl+Alt+C`) if you adjust chair posture or distance during normal testing.

---

## 4. Tile Selector & Multi-Blink Cursor Stability (Phase 2)
Open an accessible desktop window (e.g. File Explorer, Notepad, or Edge/VS Code) behind Diagnostics:
1. Toggle **`Tile Selector 3x2`** (`Ctrl+Alt+T`).
2. Verify all 6 screen regions (`Top-Left` .. `Bottom-Right`) highlight as you look across them without stealing focus from your open app.
3. Hold a deliberate blink (`0.40–0.80 s`) to lock a dense region (`> 6` controls).
   - Confirm **`Next Page`** / **`Previous Page`** tiles cycle cleanly so **zero** controls are dropped.
   - Verify a rapid **`DOUBLE_BLINK`** or **`Esc`** cancels back to the 3×2 region grid, and notice the preview cursor holds steady across blinks rather than jumping on half-open eyelid recovery frames.
4. Click **`Start Tile Trial Test`** and run prompted random-target trials (`tile_trial_result` logs to `logs/events.jsonl`).
   - Goal gate: **300 error-free confirmed trials** (`>= 99%` empirical and `>= 99%` one-sided 95% binomial lower bound) with median initial selection time **`< 3.0 s`**.

---

## 5. Deliberate Gestures & Timed Reading Baseline (Phase 3)
1. **Ordinary blinks ignored:** Look at a region, tile, or hovered target and blink normally (`< 0.40 s`) — nothing should trigger.
2. **Deliberate long blink (`0.40–0.80 s`):** Hold closed comfortably for ~half a second and reopen — confirms immediately on reopen.
3. **Pause / Resume (`>= 1.50 s`):** Hold eyes closed `~1.6 s` → mode switches to `PAUSED` (`PAUSE_TOGGLED` alert shown); natural blinks and glances do nothing while paused; hold closed `~1.6 s` again → resumes `PREVIEW`.
4. **Timed normal reading:** Select **`Reading 5m`** (practice) and then **`Reading 30m`**, click **`Start Reading Test`**, and read normally without trying to issue commands. Inspect `reading_false_activation` and `reading_session_summary` in `logs/events.jsonl`.

---

## 6. Release Gate Verification (Phase 4)
Click **`Check Gates`** in Diagnostics (or in the system tray) or run:
```powershell
.\.venv\Scripts\python.exe scripts\evaluate_gates.py --logs logs\events.jsonl
```
Only when `evaluate_gates.py` exits `0` (`ALL PASSED (READY)`) should enabling real OS actions ever be considered in a future Phase 5.
