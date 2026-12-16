# EyeControl — AntiGravity Project Pack

This pack is the source of truth for building EyeControl, a Windows 10/11 gaze-and-blink interaction layer.

## Read in this order
1. `01_PROJECT_BRIEF.md` — problem, goals, scope, interaction model.
2. `02_REQUIREMENTS.md` — functional and non-functional requirements.
3. `03_ARCHITECTURE.md` — components, data flow, technology choices.
4. `04_IMPLEMENTATION_ROADMAP.md` — milestones and work order.
5. `05_TESTING_AND_ACCEPTANCE.md` — measurable completion criteria.
6. `06_SAFETY_PRIVACY_AND_RISKS.md` — safety boundaries and failure handling.
7. `07_ANTIGRAVITY_BUILD_INSTRUCTIONS.md` — direct instructions for the coding agent.

## Non-negotiable project principles
- Windows 10/11 desktop application; local-first; built-in 720p webcam is the initial camera.
- No separate launcher and no replacement desktop. Integrate with the user's existing desktop.
- Phase 1 is **observe/alert-only**: infer a predicted action and show a visible notification; do not click, open, close, or scroll the real desktop.
- Keep perception, intent recognition, and action execution separate.
- Never call head movement "eye gaze". A head-position proxy is acceptable for early camera debugging, but the real pointer must use calibrated gaze features.
- Startup means a normal user-session app launched at sign-in, not a Windows service. Camera access and interactive desktop control belong in the logged-in user's session.
- All real actions remain disabled by default until explicit, per-action opt-in and passing acceptance tests.
