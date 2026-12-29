# EyeControl — Project Documentation Pack

This folder documents the design, architecture, safety guarantees, testing protocol, and configuration of EyeControl — a local-first Windows 10/11 gaze-and-blink interaction layer.

## Read in this order
1. [01_PROJECT_BRIEF.md](file:///d:/EyePilot/eye_pilot/docs/01_PROJECT_BRIEF.md) — problem statement, 720p webcam constraints, and 3×2 tile interaction model.
2. [02_REQUIREMENTS.md](file:///d:/EyePilot/eye_pilot/docs/02_REQUIREMENTS.md) — functional, non-functional, and release-gate requirements.
3. [03_ARCHITECTURE.md](file:///d:/EyePilot/eye_pilot/docs/03_ARCHITECTURE.md) — modules, `v4` feature schema, dual-detector state machine, and UIA region pipeline.
4. [04_IMPLEMENTATION_ROADMAP.md](file:///d:/EyePilot/eye_pilot/docs/04_IMPLEMENTATION_ROADMAP.md) — original roadmap plus the Phase 1–4 `PREVIEW`-only rebuild status.
5. [05_TESTING_AND_ACCEPTANCE.md](file:///d:/EyePilot/eye_pilot/docs/05_TESTING_AND_ACCEPTANCE.md) — automated tests, offline evaluation, and pre-action release gates.
6. [06_SAFETY_PRIVACY_AND_RISKS.md](file:///d:/EyePilot/eye_pilot/docs/06_SAFETY_PRIVACY_AND_RISKS.md) — safety boundaries, privacy invariants, and risk register.
7. [BUILD_INSTRUCTIONS.md](file:///d:/EyePilot/eye_pilot/docs/BUILD_INSTRUCTIONS.md) — contributor build & architecture invariants.
8. [08_TESTING_RUNBOOK.md](file:///d:/EyePilot/eye_pilot/docs/08_TESTING_RUNBOOK.md) — step-by-step live webcam test procedure and log verification guide.
9. [09_CONFIGURATION_REFERENCE.md](file:///d:/EyePilot/eye_pilot/docs/09_CONFIGURATION_REFERENCE.md) — validated `EyeControlSettings` schema, defaults, bounds, and shortcuts.

## Current Status & Non-Negotiable Principles
- **Current status:** **Phases 1–4 (`PREVIEW`-only)** are implemented and covered by `78` automated unit/UI tests; all real OS actions remain disabled (`allow_execution_phase = False`).
- **Windows 10/11 desktop layer:** Runs locally in the logged-in user's desktop session using a built-in 720p webcam; no separate app launcher or Windows service.
- **No head-pointing substitution:** Head pose (`head_yaw_rad`, `head_pitch_rad`) is logged and monitored against target confounding (`detect_head_target_confounding`) rather than replacing eye gaze.
- **Coarse-region ergonomics:** Built-in 720p webcam calibration shows `~90–132 px` steady-head error on unseen points, so Phase 2–4 selection targets 3×2 large screen regions and up to 6 large overlay tiles rather than dense pixel icons.
- **Zero raw video storage:** Camera frames stay strictly in memory (`save_raw_video = False`); only anonymized feature traces (`calibration/traces/`) and metadata JSONL logs (`logs/events.jsonl`) are written locally.
- **Gated execution:** Real clicks, scrolling, window switching, and window closing remain locked behind `PreviewPolicy` until all three quantitative release gates pass during live testing and the user explicitly enables execution.
