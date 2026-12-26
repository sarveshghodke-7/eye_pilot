"""Phase 4 gesture-to-intent integration tests (precedence, blink latch, nav confirm, alerts)."""

from eyecontrol.actions.preview import PreviewPolicy
from eyecontrol.config.settings import (
    BlinkConfig,
    EyeControlSettings,
    GazeZoneConfig,
    TargetConfig,
)
from eyecontrol.core.events import AppMode, ScrollMode, TargetBounds, TargetCandidate, TrackingSample
from eyecontrol.core.state_machine import InteractionStateMachine
from eyecontrol.targets.dwell import TargetDwellTracker


def _settings(scroll_mode: ScrollMode = ScrollMode.ZONE) -> EyeControlSettings:
    return EyeControlSettings(
        blink=BlinkConfig(
            close_threshold=0.55,
            open_threshold=0.30,
            min_blink_duration_s=0.05,
            max_blink_duration_s=0.50,
            double_blink_window_s=0.40,
            cooldown_s=0.60,
            post_blink_suppress_s=0.25,
            confirm_gesture_mode="single_blink",
        ),
        zones=GazeZoneConfig(
            scroll_dwell_s=0.35,
            nav_dwell_s=0.40,
            nav_confirm_window_s=2.0,
            scroll_cooldown_s=0.50,
            nav_cooldown_s=0.80,
            movement_delta_threshold=0.18,
            movement_window_s=0.35,
            movement_cooldown_s=0.60,
        ),
        targets=TargetConfig(dwell_s=0.30, grace_period_s=0.15, blink_latch_s=1.20),
        scroll_mode=scroll_mode,
        min_tracking_confidence=0.60,
    )


def _target(label: str = "Save File") -> TargetCandidate:
    return TargetCandidate(
        target_id="uia:10:Button:Save",
        label=label,
        control_type="Button",
        bounds=TargetBounds(120, 120, 240, 165),
        confidence=0.90,
        source="uia",
        is_actionable=True,
    )


def _sample(
    ts: float,
    blink: float = 0.05,
    gaze_x: float = 0.50,
    gaze_y: float = 0.50,
    gaze_valid: bool = True,
    confidence: float = 0.90,
    active_window: str = "Editor",
    has_eligible: bool = False,
    target_id: str = "",
    target_label: str = "",
) -> TrackingSample:
    return TrackingSample(
        timestamp=ts,
        face_detected=True,
        confidence=confidence,
        eye_blink_left=blink,
        eye_blink_right=blink,
        gaze_x=gaze_x,
        gaze_y=gaze_y,
        gaze_valid=gaze_valid,
        active_window_title=active_window,
        has_eligible_target=has_eligible,
        target_id=target_id,
        target_label=target_label,
    )


def test_single_blink_over_dwelled_target_latches_across_gaze_drop_and_emits_open_candidate() -> None:
    cfg = _settings()
    sm = InteractionStateMachine(cfg)
    dwell = TargetDwellTracker(cfg.targets)
    policy = PreviewPolicy(cfg.policy)
    btn = _target("Open Settings")

    # Dwell for 0.35s so target becomes eligible
    dwell.update(0.00, btn)
    st = dwell.update(0.35, btn)
    assert st.eligible is True

    emitted = []
    emitted.extend(
        sm.process_sample(
            _sample(0.35, has_eligible=True, target_id=btn.target_id, target_label=btn.label)
        )
    )
    # Eyes close -> gaze_valid drops to False during blink, dwell tracker keeps target latched
    for ts in (0.40, 0.45, 0.50):
        st_b = dwell.update(ts, None, tracking_ok=True, blink_active=True)
        assert st_b.eligible is True
        emitted.extend(
            sm.process_sample(
                _sample(
                    ts,
                    blink=0.88,
                    gaze_valid=False,
                    has_eligible=st_b.eligible,
                    target_id=btn.target_id,
                    target_label=btn.label,
                )
            )
        )
    # Eyes reopen -> ambiguity window counts down (0.40s)
    emitted.extend(sm.process_sample(_sample(0.55, blink=0.05, gaze_valid=True)))
    emitted.extend(sm.process_sample(_sample(1.00, blink=0.05, gaze_valid=True)))

    assert [e.name for e in emitted] == ["OPEN_CANDIDATE"]
    assert emitted[0].target_label == "Open Settings"
    alert = policy.evaluate(AppMode.PREVIEW, emitted[0])
    assert alert is not None
    assert alert.action_label == "Open Candidate"
    assert alert.target_label == "Open Settings"
    assert alert.confidence > 0.6
    assert alert.executed is False
    assert sm.intent_counts == {"OPEN_CANDIDATE": 1}


def test_double_blink_on_eligible_target_emits_only_close_candidate() -> None:
    cfg = _settings()
    sm = InteractionStateMachine(cfg)
    policy = PreviewPolicy(cfg.policy)
    btn = _target("Run")

    emitted = []
    emitted.extend(
        sm.process_sample(
            _sample(0.00, has_eligible=True, target_id=btn.target_id, target_label=btn.label)
        )
    )
    # Blink 1: 0.05..0.15
    emitted.extend(sm.process_sample(_sample(0.05, blink=0.85, gaze_valid=False)))
    emitted.extend(sm.process_sample(_sample(0.15, blink=0.05, gaze_valid=True)))
    # Blink 2 within 0.40s window: 0.25..0.35
    emitted.extend(sm.process_sample(_sample(0.25, blink=0.90, gaze_valid=False)))
    emitted.extend(
        sm.process_sample(_sample(0.35, blink=0.05, gaze_valid=True, active_window="Notes.txt"))
    )
    # Wait past window to confirm no stray OPEN_CANDIDATE or BLINK
    emitted.extend(sm.process_sample(_sample(1.00, blink=0.05, gaze_valid=True)))

    assert [e.name for e in emitted] == ["CLOSE_CANDIDATE"]
    alert = policy.evaluate(AppMode.PREVIEW, emitted[0])
    assert alert is not None
    assert alert.action_label == "Close Candidate"
    assert alert.target_label == "Notes.txt"
    assert alert.high_risk is True
    assert alert.executed is False


def test_directional_nav_arms_single_blink_confirmation_and_expires() -> None:
    cfg = _settings()
    sm = InteractionStateMachine(cfg)
    policy = PreviewPolicy(cfg.policy)

    emitted = []
    # Dwell in right zone -> SWITCH_NEXT_CANDIDATE
    emitted.extend(sm.process_sample(_sample(0.00, gaze_x=0.88)))
    emitted.extend(sm.process_sample(_sample(0.45, gaze_x=0.88)))
    assert [e.name for e in emitted] == ["SWITCH_NEXT_CANDIDATE"]
    assert sm.pending_nav_label == "Switch Next"

    # Holding right zone does not spam without neutral reset
    assert sm.process_sample(_sample(1.50, gaze_x=0.88)) == []

    # Return to neutral center and blink once within nav_confirm_window_s -> CONFIRM_CANDIDATE
    emitted.clear()
    emitted.extend(sm.process_sample(_sample(1.60, gaze_x=0.50)))
    emitted.extend(sm.process_sample(_sample(1.70, blink=0.85, gaze_valid=False)))
    emitted.extend(sm.process_sample(_sample(1.80, blink=0.05, gaze_valid=True)))
    emitted.extend(sm.process_sample(_sample(2.25, blink=0.05, gaze_valid=True)))

    assert [e.name for e in emitted] == ["CONFIRM_CANDIDATE"]
    assert emitted[0].target_label == "Switch Next"
    assert sm.pending_nav_label is None
    alert = policy.evaluate(AppMode.PREVIEW, emitted[0])
    assert alert is not None
    assert alert.action_label == "Confirm Navigation"
    assert alert.target_label == "Switch Next"


def test_post_blink_suppression_prevents_false_movement_scroll() -> None:
    cfg = _settings(scroll_mode=ScrollMode.MOVEMENT)
    sm = InteractionStateMachine(cfg)

    emitted = []
    emitted.extend(sm.process_sample(_sample(0.00, gaze_y=0.45)))
    # Blink closes & reopens; immediately after reopening, iris bounces from 0.25 -> 0.65
    emitted.extend(sm.process_sample(_sample(0.05, blink=0.85, gaze_valid=False, gaze_y=0.25)))
    emitted.extend(sm.process_sample(_sample(0.15, blink=0.05, gaze_valid=True, gaze_y=0.25)))
    emitted.extend(sm.process_sample(_sample(0.20, blink=0.05, gaze_valid=True, gaze_y=0.65)))
    emitted.extend(sm.process_sample(_sample(0.60, blink=0.05, gaze_valid=True, gaze_y=0.50)))

    # Should only emit the deliberate single blink, NOT a false SCROLL_DOWN_CANDIDATE
    assert [e.name for e in emitted] == ["BLINK"]
