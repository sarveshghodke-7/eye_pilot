# 5. Testing and Acceptance Criteria

## Testing principle
A demo that works once is not a validated interaction system. Every change must keep `PREVIEW` safety locked, pass deterministic unit/UI tests without a webcam, and verify real gaze/gesture reliability quantitatively through offline traces, prompted tile trials, and timed reading logs.

## Automated headless suite (`.\.venv\Scripts\pytest.exe`, 78 tests)
- **Blink & pause gestures (`test_blink_detector.py`, `test_phase3_gestures.py`):**
  - Open -> closed -> open produces one blink; multiple closed frames collapse to one event; noise spikes (`< min_blink_duration_s`) ignored.
  - Rapid double blinks detect 2nd onset within `double_blink_window_s` even under partial reopen (`open_threshold = 0.38`).
  - Default `long_blink` mode confirms `0.40–0.80 s` closures immediately as `LONG_BLINK`, ignores ordinary short blinks (`< 0.40 s`), enforces a silent `(0.80 s, 1.50 s)` deadband, and toggles `PAUSE_CLOSURE` at `>= 1.50 s`.
- **Gaze geometry, calibration & benchmark (`test_gaze_geometry.py`, `test_calibration.py`, `test_gaze_estimator.py`, `test_evaluate_gaze.py`):**
  - Unclamped `proj_gaze_y` (`FEATURE_SCHEMA_VERSION = 4`) preserves top-row vertical resolution below `0.0`.
  - Unique timestamped trace archiving (`calibration/traces/trace_<UTC>.json`), incompatible `v3` skipping, fixed baseline `avg_iris_poly2_ridge`, confounding filters (`head_confound_corr_threshold = 0.50`), and multi-session `mean/median/p95/worst` CLI reports (`evaluate_gaze.py`).
- **Filtering (`test_gaze_filtering.py`):**
  - Dead-zone and One Euro smoothing, fixation lock hysteresis, `1.60 s` multi-blink cursor freeze (`hold_only=True`), and `post_blink_settle_frames` recovery skip.
- **Desktop target resolution & tile selector (`test_target_resolver.py`, `test_target_dwell.py`, `test_tile_selector.py`, `test_ui_smoke.py`):**
  - DPI scaling roundtrip, `42 px` magnetic UIA snap, container/self-PID rejection, `enum_in_region()` traversal, lossless paging across `0..25` targets (zero dropped), prompt trial logging, and `WindowDoesNotAcceptFocus | WindowTransparentForInput` checks.
- **Safety gate & release readiness (`test_state_machine_and_policy.py`, `test_gates.py`, `test_gate_cli.py`, `test_phase4_integration.py`):**
  - Tampered configs stay locked in `PREVIEW`; `PAUSED`/`ERROR` block all intents; metadata-only JSONL logging (no images); `binomial_lower_bound(300, 300, 0.95) >= 0.99`; `evaluate_gates.py` returns exit code `2` when unmet and `0` when all three gates pass.

## Measured baselines (Recorded in this workspace)
- **Automated suite (`2026-12-28`, headless):** `78 passed, 1 warning in 50.68s` (`pywinauto` STA COM warning).
- **Real webcam 720p calibration across 4 `v4` sessions (`1536×864`, `alpha=1.5`, `allow_recenter=False`):**
  - `avg_iris_poly2_ridge` unseen 5-point error: `118.7 px` mean (`116.7 px` median, `129.8 px` p95, `131.7 px` worst session); top-row `proj_gaze_y == 0.0` saturation dropped from `100%` (`v3`) to `0%` (`v4`).
  - Cross-head-position generalization across leaned-back vs. leaned-forward poses without re-centering: `220.9 px` mean (`286.2 px` worst pair); simulated 1-point center re-center improved cross-pose error to `153.1 px` mean (`185.3 px` worst).
- **Post-Phase 3 live trial & reading gates (`logs/events.jsonl`):** `0` completed trials and `0` timed reading sessions recorded so far (`PREVIEW LOCKED`).

## Pre-Action Release Gates (Must Pass Before Real OS Actions)
Evaluated continuously via `.\.venv\Scripts\python.exe scripts\evaluate_gates.py --logs logs\events.jsonl` or **Check Gates** in Diagnostics:
1. **Confirmed selection accuracy:** `>= 99%` empirical accuracy AND `>= 99%` one-sided `95%` exact binomial lower bound (`~300` error-free confirmed trials; cancels counted separately).
2. **Reading false-activation immunity:** `0` accidental activations over a completed `>= 30 min` (`1800 s`) normal-reading session.
3. **Selection speed:** `< 3.0 s` median selection time on initial-page targets (`page_turns == 0`).

## Manual test matrix (Run during webcam evaluation)
- Daylight and evening indoor lighting, with/without glasses.
- Normal reading for 5 min practice followed by a full 30 min timed session (`Reading 30m`).
- Multiple desktop apps (`File Explorer`, browser, editor) testing multi-page (`> 6` controls) and sparse regions.
- Verify UIA capability probe (`--diagnostics`) and non-focus-stealing behavior across windows.
