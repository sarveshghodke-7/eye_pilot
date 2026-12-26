"""Deterministic unit tests for BlinkDetector onset/offset and disambiguation."""

from eyecontrol.config.settings import BlinkConfig
from eyecontrol.core.events import BlinkPattern
from eyecontrol.gestures.blink_detector import BlinkDetector


def _make_detector() -> BlinkDetector:
    return BlinkDetector(
        BlinkConfig(
            close_threshold=0.55,
            open_threshold=0.30,
            min_blink_duration_s=0.06,
            max_blink_duration_s=0.60,
            double_blink_window_s=0.50,
            cooldown_s=0.80,
            confirm_gesture_mode="single_blink",
            require_both_eyes=True,
        )
    )


def test_single_blink_open_closed_open_waits_for_double_window() -> None:
    detector = _make_detector()
    # Open baseline
    assert detector.update(0.00, 0.05, 0.05) is None
    # Multiple closed frames -> still no blink emitted mid-closure
    assert detector.update(0.10, 0.85, 0.88) is None
    assert detector.update(0.15, 0.90, 0.92) is None
    assert detector.update(0.20, 0.80, 0.82) is None
    # Re-open at 0.25 -> blink completed (duration 0.15s), waits for double-blink window
    assert detector.update(0.25, 0.10, 0.10) is None
    assert detector.has_pending_single
    # Still within 0.50s window (0.25 + 0.45 = 0.70)
    assert detector.update(0.70, 0.05, 0.05) is None
    # Past 0.50s ambiguity window -> resolves to exactly one SINGLE_BLINK
    ev = detector.update(0.76, 0.05, 0.05)
    assert ev is not None
    assert ev.pattern == BlinkPattern.SINGLE_BLINK
    assert not detector.has_pending_single
    # Subsequent open frames emit nothing
    assert detector.update(0.80, 0.05, 0.05) is None


def test_multiple_closed_frames_produce_only_one_blink() -> None:
    detector = _make_detector()
    events = []
    # 10 consecutive closed frames (~0.30s)
    t = 0.0
    events.append(detector.update(t, 0.05, 0.05))
    for i in range(1, 11):
        events.append(detector.update(i * 0.03, 0.90, 0.90))
    # Re-open and pass double-blink window
    events.append(detector.update(0.35, 0.10, 0.10))
    events.append(detector.update(0.90, 0.05, 0.05))
    emitted = [e for e in events if e is not None]
    assert len(emitted) == 1
    assert emitted[0].pattern == BlinkPattern.SINGLE_BLINK


def test_two_blinks_within_window_produce_single_double_blink() -> None:
    detector = _make_detector()
    emitted = []
    # First blink: closed 0.10..0.22, open at 0.25
    emitted.append(detector.update(0.05, 0.05, 0.05))
    emitted.append(detector.update(0.10, 0.85, 0.85))
    emitted.append(detector.update(0.25, 0.10, 0.10))
    # Second blink: closed 0.35..0.45, open at 0.50 (0.25s after first -> within 0.50s)
    emitted.append(detector.update(0.35, 0.90, 0.90))
    ev = detector.update(0.50, 0.10, 0.10)
    emitted.append(ev)
    # Wait past window to confirm no stray SINGLE_BLINK follows
    emitted.append(detector.update(1.20, 0.05, 0.05))

    non_none = [e for e in emitted if e is not None]
    assert len(non_none) == 1
    assert non_none[0].pattern == BlinkPattern.DOUBLE_BLINK


def test_two_blinks_outside_window_do_not_form_double_blink() -> None:
    detector = _make_detector()
    # First blink completes at t=0.20
    detector.update(0.05, 0.05, 0.05)
    detector.update(0.10, 0.90, 0.90)
    assert detector.update(0.20, 0.10, 0.10) is None

    # Window expires at t=0.71 -> emits SINGLE_BLINK and starts 0.80s cooldown (until 1.51)
    ev1 = detector.update(0.71, 0.05, 0.05)
    assert ev1 is not None
    assert ev1.pattern == BlinkPattern.SINGLE_BLINK

    # Blink during cooldown (t=0.90..1.05) is suppressed
    detector.update(0.90, 0.90, 0.90)
    assert detector.update(1.05, 0.10, 0.10) is None
    assert detector.update(1.60, 0.05, 0.05) is None

    # Blink after cooldown (t=1.65..1.80) produces another SINGLE_BLINK (not DOUBLE_BLINK)
    detector.update(1.65, 0.90, 0.90)
    assert detector.update(1.80, 0.10, 0.10) is None
    ev2 = detector.update(2.35, 0.05, 0.05)
    assert ev2 is not None
    assert ev2.pattern == BlinkPattern.SINGLE_BLINK


def test_long_closure_and_noise_spike_ignored() -> None:
    detector = _make_detector()
    # Noise spike (0.02s < 0.06s)
    detector.update(0.00, 0.05, 0.05)
    detector.update(0.10, 0.90, 0.90)
    assert detector.update(0.12, 0.05, 0.05) is None
    assert not detector.has_pending_single

    # Long closure (0.90s > 0.60s)
    detector.update(1.00, 0.90, 0.90)
    assert detector.update(1.90, 0.05, 0.05) is None
    assert not detector.has_pending_single


def test_face_loss_resets_blink_state() -> None:
    detector = _make_detector()
    detector.update(0.00, 0.05, 0.05)
    detector.update(0.10, 0.90, 0.90)
    assert detector.is_closed
    assert detector.update(0.20, 0.05, 0.05, tracking_ok=False) is None
    assert not detector.is_closed
    assert not detector.has_pending_single


def test_rapid_double_blink_partial_reopen_and_late_second_finish_detected() -> None:
    detector = BlinkDetector(BlinkConfig())
    # Default config allows partial reopen (~0.35) between rapid blinks and checks 2nd onset
    detector.update(0.00, 0.05, 0.05)
    detector.update(0.10, 0.85, 0.85)
    # Eyes reopen between blinks to ~0.35 (above 0.30, below 0.38 default open_threshold)
    assert detector.update(0.22, 0.34, 0.35) is None
    assert detector.has_pending_single
    # Second closure starts inside double_blink_window_s (0.85 - 0.22 = 0.63s <= 0.72s)
    # and finishes after window (1.02s), still resolving to DOUBLE_BLINK
    detector.update(0.85, 0.88, 0.88)
    ev = detector.update(1.02, 0.15, 0.15)
    assert ev is not None
    assert ev.pattern == BlinkPattern.DOUBLE_BLINK


def test_long_blink_and_distinct_pause_closure_with_deadband() -> None:
    detector = BlinkDetector(
        BlinkConfig(
            close_threshold=0.55,
            open_threshold=0.38,
            long_blink_min_s=0.40,
            long_blink_max_s=0.80,
            pause_closure_min_s=1.50,
            cooldown_s=0.30,
        )
    )
    # 0.14s ordinary blink emits SINGLE_BLINK only after double window; never LONG_BLINK
    detector.update(0.00, 0.05, 0.05)
    detector.update(0.10, 0.85, 0.85)
    assert detector.update(0.24, 0.10, 0.10) is None
    ev_ord = detector.update(1.05, 0.05, 0.05)
    assert ev_ord is not None and ev_ord.pattern == BlinkPattern.SINGLE_BLINK

    # 0.55s deliberate blink (within 0.40..0.80s) emits LONG_BLINK immediately on reopen
    detector.update(1.45, 0.90, 0.90)
    assert detector.update(1.85, 0.90, 0.90) is None
    ev_long = detector.update(2.00, 0.10, 0.10)
    assert ev_long is not None and ev_long.pattern == BlinkPattern.LONG_BLINK

    # 1.00s closure sits in [0.80, 1.50) deadband -> emits nothing
    detector.update(2.40, 0.90, 0.90)
    assert detector.update(3.40, 0.10, 0.10) is None

    # >= 1.50s sustained closure emits PAUSE_CLOSURE once while still closed, nothing on reopen
    detector.update(4.00, 0.92, 0.92)
    assert detector.update(5.40, 0.92, 0.92) is None
    ev_pause = detector.update(5.55, 0.92, 0.92)
    assert ev_pause is not None and ev_pause.pattern == BlinkPattern.PAUSE_CLOSURE
    assert detector.update(5.80, 0.92, 0.92) is None
    assert detector.update(5.90, 0.10, 0.10) is None

