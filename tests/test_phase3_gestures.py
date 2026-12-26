"""Unit tests for Phase 3 deliberate gestures, eye-closure pause/resume, and reading monitor."""

from eyecontrol.actions.preview import PreviewPolicy
from eyecontrol.config.settings import BlinkConfig, EyeControlSettings, GazeZoneConfig
from eyecontrol.core.events import (
    AppMode,
    BlinkEvent,
    BlinkPattern,
    IntentEvent,
    ScrollMode,
    TargetBounds,
    TargetCandidate,
    TrackingSample,
)
from eyecontrol.core.reading_session import ReadingSessionMonitor
from eyecontrol.core.state_machine import InteractionStateMachine


def _sample(
    ts: float,
    blink: float = 0.05,
    gx: float = 0.50,
    gy: float = 0.50,
    has_eligible: bool = False,
    target_id: str = "",
    target_label: str = "",
) -> TrackingSample:
    return TrackingSample(
        timestamp=ts,
        face_detected=True,
        confidence=0.92,
        eye_blink_left=blink,
        eye_blink_right=blink,
        gaze_x=gx,
        gaze_y=gy,
        gaze_valid=blink < 0.55,
        has_eligible_target=has_eligible,
        target_id=target_id,
        target_label=target_label,
    )


def test_default_long_blink_required_ordinary_blinks_do_nothing() -> None:
    cfg = EyeControlSettings(zones=GazeZoneConfig(scroll_dwell_s=3.0, nav_dwell_s=3.0))
    assert cfg.blink.confirm_gesture_mode == "long_blink"
    assert cfg.blink.long_blink_min_s == 0.40
    assert cfg.blink.long_blink_max_s == 0.80

    sm = InteractionStateMachine(cfg)
    btn = TargetCandidate(
        target_id="uia:1:Button:Save",
        label="Save",
        control_type="Button",
        bounds=TargetBounds(100, 100, 220, 145),
        confidence=0.90,
        source="uia",
        is_actionable=True,
    )

    emitted = []
    # Natural 0.14s ordinary blink over an eligible target -> must do nothing
    emitted.extend(sm.process_sample(_sample(0.00, 0.05, has_eligible=True, target_id=btn.target_id, target_label=btn.label)))
    emitted.extend(sm.process_sample(_sample(0.10, 0.88, has_eligible=True, target_id=btn.target_id, target_label=btn.label)))
    emitted.extend(sm.process_sample(_sample(0.24, 0.05, has_eligible=True, target_id=btn.target_id, target_label=btn.label)))
    emitted.extend(sm.process_sample(_sample(1.10, 0.05, has_eligible=True, target_id=btn.target_id, target_label=btn.label)))
    assert emitted == []

    # Deliberate 0.55s long blink confirms OPEN_CANDIDATE in PREVIEW only
    sm.process_sample(_sample(1.50, 0.88, has_eligible=True, target_id=btn.target_id, target_label=btn.label))
    intents = sm.process_sample(_sample(2.05, 0.05, has_eligible=True, target_id=btn.target_id, target_label=btn.label))
    assert [i.name for i in intents] == ["OPEN_CANDIDATE"]
    alert = PreviewPolicy(cfg.policy).evaluate(AppMode.PREVIEW, intents[0])
    assert alert is not None and alert.executed is False


def test_sustained_eye_closure_pauses_and_resumes_cleanly() -> None:
    cfg = EyeControlSettings(
        blink=BlinkConfig(long_blink_min_s=0.40, long_blink_max_s=0.80, pause_closure_min_s=1.50),
        scroll_mode=ScrollMode.ZONE,
    )
    sm = InteractionStateMachine(cfg)

    # Close eyes at 1.00 -> reach 1.50s closure at 2.52s -> emits PAUSE_CLOSURE
    assert sm.poll_pause_closure(_sample(1.00, 0.90)) is None
    assert sm.poll_pause_closure(_sample(2.00, 0.90)) is None
    pause_ev = sm.poll_pause_closure(_sample(2.55, 0.90))
    assert pause_ev is not None and pause_ev.pattern == BlinkPattern.PAUSE_CLOSURE

    sm.pause()
    assert sm.mode == AppMode.PAUSED

    # Still closed or brief ordinary blink while paused -> blocks all intents & does not resume
    assert sm.poll_pause_closure(_sample(2.70, 0.90)) is None
    assert sm.poll_pause_closure(_sample(2.85, 0.05)) is None
    assert sm.process_sample(_sample(3.00, 0.85, gy=0.10)) == []

    # Fresh >= 1.50s closure resumes safely back to PREVIEW
    assert sm.poll_pause_closure(_sample(4.00, 0.90)) is None
    resume_ev = sm.poll_pause_closure(_sample(5.55, 0.90))
    assert resume_ev is not None and resume_ev.pattern == BlinkPattern.PAUSE_CLOSURE
    sm.resume()
    assert sm.mode == AppMode.PREVIEW


def test_reading_session_monitor_counts_blinks_and_logs_false_activations() -> None:
    mon = ReadingSessionMonitor()
    mon.start(duration_s=10.0, started_at=0.0)
    assert mon.active is True

    # Normal blinks during reading count as ordinary blinks with zero false activations
    ord_blink = BlinkEvent(
        pattern=BlinkPattern.SINGLE_BLINK,
        timestamp=2.0,
        confidence=0.85,
        duration_ms=140.0,
        reason="Ordinary blink",
    )
    false1, summary1 = mon.update(2.0, blink_event=ord_blink, intents=(), pause_toggled=False)
    assert false1 == []
    assert summary1 is None
    assert "Blinks: 1 | False: 0" in mon.status_text(2.0)

    # Unexpected activation is recorded with elapsed & breakdown
    false_intent = IntentEvent(
        name="SCROLL_UP_CANDIDATE",
        confidence=0.80,
        timestamp=5.0,
        source="gaze_zone",
        reason="Top glance",
    )
    false2, summary2 = mon.update(5.0, blink_event=None, intents=[false_intent])
    assert len(false2) == 1
    assert false2[0]["intent"] == "SCROLL_UP_CANDIDATE"
    assert false2[0]["false_activations_total"] == 1
    assert summary2 is None

    # Completion at duration_s produces summary
    _, summary_done = mon.update(10.0, blink_event=None, intents=())
    assert summary_done is not None
    assert summary_done.completed_full_duration is True
    assert summary_done.ordinary_blinks_observed == 1
    assert summary_done.false_activations == 1
    assert summary_done.false_by_intent == {"SCROLL_UP_CANDIDATE": 1}
