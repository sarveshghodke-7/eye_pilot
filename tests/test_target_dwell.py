"""Unit tests for TargetDwellTracker and InteractionStateMachine open-candidate gating."""

import pytest

from eyecontrol.config.settings import BlinkConfig, EyeControlSettings, TargetConfig
from eyecontrol.core.events import TargetBounds, TargetCandidate, TrackingSample
from eyecontrol.core.state_machine import InteractionStateMachine
from eyecontrol.targets.dwell import TargetDwellTracker


def _candidate(
    target_id: str = "uia:1:Button:Open",
    label: str = "Open",
    confidence: float = 0.88,
    actionable: bool = True,
) -> TargetCandidate:
    return TargetCandidate(
        target_id=target_id,
        label=label,
        control_type="Button",
        bounds=TargetBounds(100, 100, 220, 140),
        confidence=confidence,
        source="uia",
        is_actionable=actionable,
    )


def test_dwell_requires_sustained_hover_and_resets_on_target_switch() -> None:
    tracker = TargetDwellTracker(TargetConfig(dwell_s=0.50, grace_period_s=0.15, min_target_confidence=0.60))
    btn_a = _candidate("uia:1:Button:A", "Button A")
    btn_b = _candidate("uia:1:Button:B", "Button B")

    s0 = tracker.update(0.0, btn_a)
    assert s0.eligible is False and s0.progress == 0.0

    s1 = tracker.update(0.25, btn_a)
    assert s1.eligible is False and s1.progress == pytest.approx(0.5)

    # Brief miss within grace_period_s retains candidate without falsely advancing
    s_miss = tracker.update(0.32, None)
    assert s_miss.candidate is not None and s_miss.eligible is False

    s2 = tracker.update(0.55, btn_a)
    assert s2.eligible is True and s2.progress == 1.0

    # Switching to another target resets dwell
    s3 = tracker.update(0.60, btn_b)
    assert s3.eligible is False and s3.progress == 0.0


def test_low_confidence_or_face_loss_prevents_eligible_target() -> None:
    tracker = TargetDwellTracker(TargetConfig(dwell_s=0.20, min_target_confidence=0.65))
    low = _candidate(confidence=0.45, actionable=True)
    st = tracker.update(0.0, low)
    st2 = tracker.update(0.5, low)
    assert st.eligible is False and st2.eligible is False

    high = _candidate(confidence=0.90, actionable=True)
    tracker.update(1.0, high)
    assert tracker.update(1.25, high).eligible is True

    # Face loss clears dwell immediately
    lost = tracker.update(1.30, high, tracking_ok=False)
    assert lost.eligible is False and lost.candidate is None
    assert tracker.update(1.35, high, tracking_ok=True).eligible is False


def test_eligible_target_preserved_across_blink_up_to_latch_timeout() -> None:
    tracker = TargetDwellTracker(
        TargetConfig(dwell_s=0.30, blink_latch_s=1.0, min_target_confidence=0.65)
    )
    high = _candidate(confidence=0.90, actionable=True)
    tracker.update(0.0, high)
    assert tracker.update(0.35, high).eligible is True

    # During active blink (gaze_valid=False, face still detected), eligible target stays latched
    during_blink = tracker.update(0.50, None, tracking_ok=True, blink_active=True)
    assert during_blink.eligible is True
    assert during_blink.candidate is not None and during_blink.candidate.label == "Open"

    # Past blink_latch_s, stale latch clears safely
    expired = tracker.update(1.50, None, tracking_ok=True, blink_active=True)
    assert expired.eligible is False and expired.candidate is None


def test_state_machine_emits_open_candidate_only_when_dwell_eligible() -> None:
    settings = EyeControlSettings(
        blink=BlinkConfig(
            min_blink_duration_s=0.05,
            max_blink_duration_s=0.50,
            double_blink_window_s=0.35,
            cooldown_s=0.50,
            confirm_gesture_mode="single_blink",
        ),
        targets=TargetConfig(dwell_s=0.30, min_target_confidence=0.65),
    )
    sm = InteractionStateMachine(settings)
    dwell = TargetDwellTracker(settings.targets)
    low_target = _candidate(confidence=0.40, actionable=False)
    high_target = _candidate(confidence=0.90, actionable=True)

    # Low-confidence target + single blink emits plain BLINK, never OPEN_CANDIDATE
    d_low = dwell.update(0.0, low_target)
    assert d_low.eligible is False
    sm.process_sample(
        TrackingSample(0.0, True, 0.9, 0.05, 0.05, 0.5, 0.5, has_eligible_target=d_low.eligible)
    )
    sm.process_sample(
        TrackingSample(0.10, True, 0.9, 0.85, 0.85, 0.5, 0.5, has_eligible_target=d_low.eligible)
    )
    sm.process_sample(
        TrackingSample(0.20, True, 0.9, 0.05, 0.05, 0.5, 0.5, has_eligible_target=d_low.eligible)
    )
    intents_low = sm.process_sample(
        TrackingSample(0.60, True, 0.9, 0.05, 0.05, 0.5, 0.5, has_eligible_target=d_low.eligible)
    )
    assert [i.name for i in intents_low] == ["BLINK"]

    # High-confidence target after dwell + single blink emits OPEN_CANDIDATE
    dwell.update(1.20, high_target)
    d_ready = dwell.update(1.55, high_target)
    assert d_ready.eligible is True
    assert d_ready.candidate is not None

    sm.process_sample(
        TrackingSample(
            1.55, True, 0.9, 0.85, 0.85, 0.5, 0.5,
            has_eligible_target=d_ready.eligible,
            target_id=d_ready.candidate.target_id,
            target_label=d_ready.candidate.label,
        )
    )
    sm.process_sample(
        TrackingSample(
            1.65, True, 0.9, 0.05, 0.05, 0.5, 0.5,
            has_eligible_target=d_ready.eligible,
            target_id=d_ready.candidate.target_id,
            target_label=d_ready.candidate.label,
        )
    )
    intents_ready = sm.process_sample(
        TrackingSample(
            2.05, True, 0.9, 0.05, 0.05, 0.5, 0.5,
            has_eligible_target=d_ready.eligible,
            target_id=d_ready.candidate.target_id,
            target_label=d_ready.candidate.label,
        )
    )
    assert [i.name for i in intents_ready] == ["OPEN_CANDIDATE"]
    assert intents_ready[0].target_label == "Open"
