# 6. Safety, Privacy, and Risk Register

## Enforceable safe defaults (`PREVIEW`-only invariant)
- Initial mode is `AppMode.PREVIEW` with `policy.allow_execution_phase = False`.
- `load_settings()` and `InteractionStateMachine.request_mode()` fail closed: tampered JSON configs setting `initial_mode = "ENABLED"` or `allow_click/scroll/app_switch/close_window = True` are coerced back to `PREVIEW` / `False`.
- `PreviewPolicy.evaluate()` returns `executed=False` for every alert (`BLINK`, `LONG_BLINK_CONFIRM`, `OPEN_CANDIDATE`, `CLOSE_CANDIDATE`, `TILE_*`, `PAUSE_TOGGLED`, scroll/nav candidates).
- `save_raw_video = False`: raw camera frames remain strictly in memory. `logs/events.jsonl` and `calibration/traces/trace_<UTC>.json` store only metadata, timestamps, feature floats, and anonymized target metadata.
- Persistent top-right `StatusIndicatorPill` shows live mode + camera + face state, and `Ctrl+Alt+P` / `>= 1.50 s` sustained closure / Tray Pause immediately halt gesture emission.

## Observed Risks & Implemented Mitigations
1. **Spontaneous blinks causing false triggers:** Natural blinks (`< 0.40 s`) occur every few seconds while reading. Default `confirm_gesture_mode = "long_blink"` requires `0.40–0.80 s` deliberate closure (`LONG_BLINK`), ignoring ordinary blinks, with a `(0.80 s, 1.50 s)` deadband before `PAUSE_CLOSURE` (`>= 1.50 s`).
2. **Cursor jump / fidget across consecutive blinks:** Clearing the coordinate filter after short holds (`0.25 s`) exposed distorted half-shut eyelid frames (`0.35–0.54` blink score) on reopening. `CoordinateFilter.update(hold_only=True)` freezes cursor coordinates for `blink_hold_s = 1.60 s` and skips `post_blink_settle_frames = 2` recovery frames.
3. **Webcam accuracy vs. small desktop icons:** Measured steady-head unseen error (`~90–132 px`) is larger than toolbar icons (`24–40 px`). Phase 2 replaces raw cursor clicking with `3×2` coarse regions (`512×432 px` at `1536×864`) and up to 6 large paged overlay tiles with lossless `Previous`/`Next` navigation and easy `DOUBLE_BLINK`/`Esc` cancel.
4. **Chair posture / pitch shift across sessions:** Vertical iris travel across the full monitor is small (`~0.06–0.10`), so leaning forward vs. back shifts eye-box baseline (`220.9 px` cross-pose error without compensation). Head-target confounding is detected (`detect_head_target_confounding`, threshold `0.50`) and 1-point center re-centering (`Ctrl+Alt+C`, bounded by `max_recenter_offset_norm`) can be enabled in daily use or disabled (`allow_recenter = False`) during clean benchmarks.
5. **Top-row feature projection clipping (`v3 -> v4`):** Upward gaze rays above the webcam bezel saturated at `0.0` in `v3`. `project_gaze_to_screen_plane(..., clip_output=False)` preserves negative values down to `-0.75`, isolated under `FEATURE_SCHEMA_VERSION = 4`.
6. **Focus stealing or self-window UIA feedback loops:** All overlays set `WindowTransparentForInput`, `WindowDoesNotAcceptFocus`, and `WA_ShowWithoutActivating`. `TargetResolver` and `WindowsUIABackend.enum_in_region()` exclude EyeControl's own `pid`, DWM-cloaked (`DWMWA_CLOAKED`) hidden windows, occluded lower-Z windows, unlabeled elements, tiny bounds (`< 10 px`), and oversized containers (`> 55%`).
7. **UIA / elevated-window accessibility gaps (Windows UIPI):** Standard user-session processes cannot inspect elevated Administrator/UAC windows or some custom GPU/game/canvas surfaces. EyeControl surfaces explicit `unsupported_reason` diagnostics and `run_target_capability_probe()` results instead of inventing fake targets.
8. **Premature unlock of OS actions:** Release gates in `core/gates.py` mathematically check `binomial_lower_bound >= 0.99` (`300/300` error-free confirmed trials), `< 3.0 s` initial median latency, and a completed `>= 30 min` zero-false reading session before reporting readiness — and even after passing, execution stays disabled until an explicit future opt-in phase.

## Windows startup terminology
EyeControl must run only as a normal user-session desktop/tray application launched interactively or via user-session Startup Apps / per-user logon task after explicit consent — never as a Session-0 Windows service (which lacks interactive desktop and webcam access).

## Safety checklist before enabling any real action (Future Phase 5)
- Have all three `evaluate_gates.py` release gates passed (`ALL PASSED (READY)`) with written logs?
- Did the user explicitly opt in per action category (`click`, `scroll`, `app_switch`, and `close_window` last)?
- Is the active mode `ENABLED` (never `PREVIEW`, `PAUSED`, `CALIBRATION`, or `ERROR`)?
- Are camera/face tracking healthy, target confidence above threshold, and selected target identity verified at execution time?
If any check fails, do nothing and fail closed.
