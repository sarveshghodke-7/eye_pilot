"""Unit tests for 3D gaze-ray monitor-plane projection geometry."""

import math

import numpy as np
import pytest

from eyecontrol.gaze.geometry import gaze_angles_to_vector, project_gaze_to_screen_plane


def test_gaze_angles_to_vector_unit_length() -> None:
    vx, vy, vz = gaze_angles_to_vector(0.2, -0.1)
    assert math.sqrt(vx * vx + vy * vy + vz * vz) == pytest.approx(1.0, abs=1e-6)


def test_project_gaze_to_screen_plane_shifts_with_angles_and_head_origin() -> None:
    mat_center = np.eye(4, dtype=np.float64)
    mat_center[0, 3] = 0.0
    mat_center[1, 3] = -9.0
    mat_center[2, 3] = -55.0

    # Straight toward webcam center horizontally, level vertically
    cx, cy = project_gaze_to_screen_plane(0.0, 0.0, mat_center)
    assert cx == pytest.approx(0.5, abs=0.05)
    assert 0.3 <= cy <= 0.7

    # Looking right (negative yaw in camera +X -> positive dx when yaw < 0) vs left
    rx, _ = project_gaze_to_screen_plane(-0.22, 0.0, mat_center)
    lx, _ = project_gaze_to_screen_plane(0.22, 0.0, mat_center)
    assert rx > cx > lx

    # Looking downward (positive pitch -> negative dy) increases screen y
    _, down_y = project_gaze_to_screen_plane(0.0, 0.14, mat_center)
    _, up_y = project_gaze_to_screen_plane(0.0, -0.10, mat_center)
    assert down_y > up_y

