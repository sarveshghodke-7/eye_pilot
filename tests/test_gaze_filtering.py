"""Unit tests for One Euro coordinate filter, dead zone, outlier spike damping, and face-loss reset."""

import pytest

from eyecontrol.config.settings import FilterConfig
from eyecontrol.gaze.filtering import CoordinateFilter


def test_filter_smooths_jitter_and_respects_dead_zone() -> None:
    flt = CoordinateFilter(
        FilterConfig(
            min_cutoff=1.0,
            beta=0.05,
            dead_zone_norm=0.015,
            max_jump_norm=0.40,
        )
    )
    p0 = flt.update(0.00, 0.50, 0.50, valid=True)
    assert p0 == (0.50, 0.50)

    # Small micro-jitter within dead zone keeps coordinate rock-steady
    p1 = flt.update(0.03, 0.505, 0.496, valid=True)
    assert p1 == (0.50, 0.50)

    # Sustained shift moves smoothly without overshooting target
    prev_x = 0.50
    for i in range(1, 15):
        out = flt.update(i * 0.03, 0.70, 0.50, valid=True)
        assert out is not None
        assert prev_x <= out[0] <= 0.70
        prev_x = out[0]
    assert prev_x > 0.62


def test_filter_rejects_single_frame_spike_and_resets_on_face_loss() -> None:
    flt = CoordinateFilter(
        FilterConfig(
            dead_zone_norm=0.0,
            max_jump_norm=0.30,
            face_loss_hold_s=0.20,
        )
    )
    assert flt.update(0.00, 0.50, 0.50, valid=True) == (0.50, 0.50)

    # Single-frame spike > 0.30 is suppressed
    assert flt.update(0.03, 0.95, 0.95, valid=True) == (0.50, 0.50)
    # Normal frame resumes at 0.50
    out = flt.update(0.06, 0.51, 0.50, valid=True)
    assert out is not None and out[0] == pytest.approx(0.50, abs=0.02)

    # Brief invalid frame holds last valid coordinate within face_loss_hold_s
    held = flt.update(0.15, 0.0, 0.0, valid=False)
    assert held == out

    # Prolonged face loss clears output (no unbounded drift)
    assert flt.update(0.40, 0.0, 0.0, valid=False) is None
    assert flt.last_output is None


def test_filter_fixation_lock_holds_steady_under_jitter_and_unlocks_on_saccade() -> None:
    flt = CoordinateFilter(
        FilterConfig(
            median_window=5,
            min_cutoff=0.80,
            beta=0.06,
            dead_zone_norm=0.014,
            fixation_radius_norm=0.036,
            saccade_unlock_norm=0.055,
            fixation_smoothing_alpha=0.14,
        )
    )
    assert flt.update(0.00, 0.50, 0.50, valid=True) == (0.50, 0.50)

    # Settle into fixation lock with repeated near-anchor readings
    for i in range(1, 6):
        pos = flt.update(i * 0.033, 0.502, 0.499, valid=True)
    assert pos is not None
    locked_pos = pos

    # 30 px webcam-like jitter (+/- 0.022 norm) stays dead-still once fixation locked
    for j in range(6, 16):
        jitter_x = locked_pos[0] + (0.022 if j % 2 == 0 else -0.022)
        jitter_y = locked_pos[1] + (-0.018 if j % 2 == 0 else 0.018)
        out = flt.update(j * 0.033, jitter_x, jitter_y, valid=True)
        assert out == locked_pos

    # Deliberate saccade beyond saccade_unlock_norm breaks lock and moves to target
    for k in range(16, 31):
        out = flt.update(k * 0.033, 0.78, 0.75, valid=True)
    assert out is not None and out[0] > 0.70 and out[1] > 0.68


def test_filter_freezes_cursor_across_multi_blink_and_skips_recovery_frames() -> None:
    flt = CoordinateFilter(
        FilterConfig(
            dead_zone_norm=0.0,
            face_loss_hold_s=0.25,
            blink_hold_s=1.50,
            post_blink_settle_frames=2,
        )
    )
    assert flt.update(0.00, 0.42, 0.30, valid=True) == (0.42, 0.30)

    # Prolonged multi-blink sequence (0.90s > face_loss_hold_s=0.25s) stays frozen when hold_only=True
    for step in range(1, 10):
        held = flt.update(step * 0.10, 0.0, 0.0, valid=False, hold_only=True)
        assert held == (0.42, 0.30)

    # First 2 recovery frames while eyelids finish opening do not drag cursor to distorted gaze
    assert flt.update(0.95, 0.85, 0.85, valid=True, hold_only=False) == (0.42, 0.30)
    assert flt.update(0.98, 0.85, 0.85, valid=True, hold_only=False) == (0.42, 0.30)

    # Subsequent steady gaze resumes filtering smoothly
    resumed = flt.update(1.02, 0.42, 0.30, valid=True, hold_only=False)
    assert resumed == pytest.approx((0.42, 0.30), abs=0.01)
