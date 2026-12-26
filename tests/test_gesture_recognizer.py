"""Deterministic unit tests for gaze zone and vertical movement recognizers."""

from eyecontrol.config.settings import GazeZoneConfig
from eyecontrol.core.events import BlinkEvent, BlinkPattern, ScrollMode, TrackingSample
from eyecontrol.gestures.recognizer import GestureRecognizer


def _sample(
    ts: float,
    gaze_x: float = 0.5,
    gaze_y: float = 0.5,
    confidence: float = 0.9,
    face_detected: bool = True,
    has_eligible_target: bool = False,
    target_label: str = "",
    active_window_title: str = "",
) -> TrackingSample:
    return TrackingSample(
        timestamp=ts,
        face_detected=face_detected,
        confidence=confidence,
        eye_blink_left=0.05,
        eye_blink_right=0.05,
        gaze_x=gaze_x,
        gaze_y=gaze_y,
        gaze_valid=True,
        has_eligible_target=has_eligible_target,
        target_label=target_label,
        active_window_title=active_window_title,
    )


def test_zone_scroll_requires_dwell_and_stops_on_neutral() -> None:
    rec = GestureRecognizer(
        zone_config=GazeZoneConfig(
            top_zone_max_y=0.25,
            bottom_zone_min_y=0.75,
            scroll_dwell_s=0.40,
            scroll_cooldown_s=0.60,
        ),
        scroll_mode=ScrollMode.ZONE,
    )
    # Enter top zone -> no immediate emit before dwell
    assert rec.process(_sample(0.0, gaze_y=0.15)) == []
    assert rec.process(_sample(0.30, gaze_y=0.15)) == []
    # Dwell reached at 0.45s
    intents = rec.process(_sample(0.45, gaze_y=0.15))
    assert [i.name for i in intents] == ["SCROLL_UP_CANDIDATE"]
    # Cooldown prevents immediate re-emit at 0.60s
    assert rec.process(_sample(0.60, gaze_y=0.15)) == []
    # Neutral gaze resets and emits nothing
    assert rec.process(_sample(1.20, gaze_y=0.50)) == []
    # Enter bottom zone -> requires dwell again before SCROLL_DOWN_CANDIDATE
    assert rec.process(_sample(1.30, gaze_y=0.85)) == []
    intents_down = rec.process(_sample(1.75, gaze_y=0.85))
    assert [i.name for i in intents_down] == ["SCROLL_DOWN_CANDIDATE"]


def test_movement_scroll_requires_threshold_and_respects_cooldown() -> None:
    rec = GestureRecognizer(
        zone_config=GazeZoneConfig(
            movement_delta_threshold=0.20,
            movement_window_s=0.40,
            movement_cooldown_s=0.80,
        ),
        scroll_mode=ScrollMode.MOVEMENT,
    )
    # Small movement within center -> nothing
    assert rec.process(_sample(0.00, gaze_y=0.45)) == []
    assert rec.process(_sample(0.10, gaze_y=0.55)) == []
    # Large downward movement (0.45 -> 0.70 = +0.25 within 0.20s) -> SCROLL_DOWN_CANDIDATE
    intents = rec.process(_sample(0.20, gaze_y=0.70))
    assert [i.name for i in intents] == ["SCROLL_DOWN_CANDIDATE"]
    # Rapid upward movement inside cooldown (0.20..1.00) -> suppressed
    assert rec.process(_sample(0.40, gaze_y=0.70)) == []
    assert rec.process(_sample(0.50, gaze_y=0.35)) == []
    # After cooldown -> large upward movement emits SCROLL_UP_CANDIDATE
    assert rec.process(_sample(1.05, gaze_y=0.65)) == []
    intents_up = rec.process(_sample(1.20, gaze_y=0.35))
    assert [i.name for i in intents_up] == ["SCROLL_UP_CANDIDATE"]


def test_directional_navigation_requires_dwell_and_neutral_reset() -> None:
    rec = GestureRecognizer(
        zone_config=GazeZoneConfig(
            left_zone_max_x=0.20,
            right_zone_min_x=0.80,
            nav_dwell_s=0.50,
            nav_cooldown_s=0.50,
        )
    )
    assert rec.process(_sample(0.00, gaze_x=0.10)) == []
    intents_left = rec.process(_sample(0.55, gaze_x=0.10))
    assert [i.name for i in intents_left] == ["SWITCH_PREVIOUS_CANDIDATE"]
    # Holding in left zone after cooldown still requires returning to center first
    assert rec.process(_sample(1.20, gaze_x=0.10)) == []
    # Return to center, then look right
    assert rec.process(_sample(1.30, gaze_x=0.50)) == []
    assert rec.process(_sample(1.40, gaze_x=0.90)) == []
    intents_right = rec.process(_sample(1.95, gaze_x=0.90))
    assert [i.name for i in intents_right] == ["SWITCH_NEXT_CANDIDATE"]


def test_blink_events_emit_open_and_close_candidates() -> None:
    rec = GestureRecognizer()
    single = BlinkEvent(
        pattern=BlinkPattern.SINGLE_BLINK,
        timestamp=1.0,
        confidence=0.9,
        duration_ms=140.0,
        reason="Single blink",
    )
    # Without eligible target -> BLINK
    res_no_target = rec.process(_sample(1.0), blink_event=single)
    assert [i.name for i in res_no_target] == ["BLINK"]

    # With eligible target -> OPEN_CANDIDATE
    res_target = rec.process(
        _sample(1.0, has_eligible_target=True, target_label="Notepad"),
        blink_event=single,
    )
    assert [i.name for i in res_target] == ["OPEN_CANDIDATE"]
    assert res_target[0].target_label == "Notepad"

    # Double blink -> CLOSE_CANDIDATE with active window title
    double = BlinkEvent(
        pattern=BlinkPattern.DOUBLE_BLINK,
        timestamp=2.0,
        confidence=0.92,
        duration_ms=130.0,
        reason="Double blink",
    )
    res_close = rec.process(
        _sample(2.0, active_window_title="Untitled - Notepad"),
        blink_event=double,
    )
    assert [i.name for i in res_close] == ["CLOSE_CANDIDATE"]
    assert res_close[0].target_label == "Untitled - Notepad"


def test_long_blink_confirm_mode_ignores_ordinary_blinks() -> None:
    rec = GestureRecognizer(confirm_gesture_mode="long_blink")
    ordinary = BlinkEvent(
        pattern=BlinkPattern.SINGLE_BLINK,
        timestamp=1.0,
        confidence=0.9,
        duration_ms=140.0,
        reason="Ordinary blink",
    )
    assert (
        rec.process(_sample(1.0, has_eligible_target=True, target_label="Save"), blink_event=ordinary)
        == []
    )

    deliberate = BlinkEvent(
        pattern=BlinkPattern.LONG_BLINK,
        timestamp=2.0,
        confidence=0.92,
        duration_ms=550.0,
        reason="Long blink",
    )
    res = rec.process(
        _sample(2.0, has_eligible_target=True, target_label="Save"),
        blink_event=deliberate,
    )
    assert [i.name for i in res] == ["OPEN_CANDIDATE"]
    assert res[0].target_label == "Save"

