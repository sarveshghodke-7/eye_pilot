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
