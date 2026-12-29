# 7. Contributor & Maintenance Guide

Treat [README.md](file:///d:/EyePilot/eye_pilot/docs/README.md) and `docs/01_*.md`–`docs/09_*.md` as the engineering source of truth.

## Engineering Rules
1. Keep perception (`camera/`, `vision/`), geometry & calibration (`gaze/`), desktop UIA (`targets/`), gesture recognizers (`gestures/`, `core/`), overlays (`ui/`), and execution gating (`actions/preview.py`) strictly decoupled via frozen dataclasses in `core/events.py`.
2. **Never bypass `PREVIEW` safety invariants:** `allow_execution_phase` remains `False`, `PreviewPolicy.evaluate()` always returns `executed=False`, and `load_settings()` coerces tampered configs back to `PREVIEW`.
3. **Never substitute head movement for eye gaze** and never tune models on leaked adjacent video frames — keep `LeaveOneGroupOut` grouped by target index and check `detect_head_target_confounding`.
4. **Never store or upload webcam frames:** `save_raw_video` stays `False`; `calibration/traces/` stores only anonymized `v4` feature floats (`FEATURE_NAMES`) and `logs/events.jsonl` records only non-sensitive metadata.
5. **Verify exact MediaPipe indices/blendshapes and PySide6 flags** against the installed packages; run `.\.venv\Scripts\pytest.exe` and `python -m eyecontrol --diagnostics` after changes and report only measured outputs.

## Current Deliverables Implemented (`Phases 1–4`, `PREVIEW` Only)
- [pyproject.toml](file:///d:/EyePilot/eye_pilot/pyproject.toml) targeting Python `>=3.10,<3.13` with `pytest>=8.0.0,<9.0.0`.
- `src/eyecontrol/`: modular pipeline including timestamped `v4` calibration traces (`calibration/traces/`), unified offline evaluator (`scripts/evaluate_gaze.py`), 3×2 UIA region tile selector + lossless paging + trial manager, multi-blink cursor freeze, `0.40–0.80 s` long-blink confirm + `>= 1.50 s` closure pause/resume, timed reading monitor, and statistical gate evaluator (`scripts/evaluate_gates.py`).
- `tests/`: `78` headless deterministic tests covering blink hysteresis, deliberate long-blink/pause separation, coordinate filtering, gaze geometry & regression, multi-session benchmarking, STA UIA region filtering, lossless paging, non-activating overlays, trial logging, reading sessions, and release gate checks.
- [DESIGN_DECISIONS.md](file:///d:/EyePilot/eye_pilot/DESIGN_DECISIONS.md) documenting all trade-offs, UIA limitations, and Phase 1–4 rebuild rationales.

## Explicitly Deferred Behind Phase 4 Release Gates
Real OS actions (`Phase 5`: `move_os_cursor`, mouse clicks, OS scrolling, app switching, `Alt+F4`/window close) and Windows sign-in startup (`Phase 6`) stay disabled until live webcam logs pass all three `evaluate_gates.py` criteria (`>= 99%` accuracy with `>= 99%` one-sided 95% binomial LB, `0` false activations in 30 min reading, `< 3.0 s` initial median) and the user explicitly requests activation.
