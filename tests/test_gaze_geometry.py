"""Unit tests for 3D gaze-ray monitor-plane projection geometry."""

import math

import numpy as np
import pytest

from eyecontrol.gaze.geometry import gaze_angles_to_vector, project_gaze_to_screen_plane
from eyecontrol.vision.features import FEATURE_SCHEMA_VERSION


def test_gaze_angles_to_vector_unit_length() -> None:
    vx, vy, vz = gaze_angles_to_vector(0.2, -0.1)
    assert math.sqrt(vx * vx + vy * vy + vz * vz) == pytest.approx(1.0, abs=1e-6)


def test_project_gaze_to_screen_plane_shifts_with_angles_and_head_origin() -> None:
    mat_center = np.eye(4, dtype=np.float64)
    mat_center[0, 3] = 0.0
    mat_center[1, 3] = -9.0
    mat_center[2, 3] = -55.0

    # Straight toward webcam center horizontally, level vertically
    cx, cy = project_gaze_to_screen_plane(0.0, 0.0, mat_center, mirror_horizontal=True)
    assert cx == pytest.approx(0.5, abs=0.05)
    assert 0.3 <= cy <= 0.7

    # Gaze360: +yaw = subject looks right (screen right when mirrored -> proj_x > cx)
    rx, _ = project_gaze_to_screen_plane(0.22, 0.0, mat_center, mirror_horizontal=True)
    lx, _ = project_gaze_to_screen_plane(-0.22, 0.0, mat_center, mirror_horizontal=True)
    assert rx > cx > lx

    # Unmirrored flips horizontal mapping consistently
    ux, _ = project_gaze_to_screen_plane(0.22, 0.0, mat_center, mirror_horizontal=False)
    assert ux > cx

    # Gaze360: +pitch = looking UP (smaller screen y), -pitch = looking DOWN (larger screen y)
    _, down_y = project_gaze_to_screen_plane(0.0, -0.14, mat_center, mirror_horizontal=True)
    _, up_y = project_gaze_to_screen_plane(0.0, 0.12, mat_center, mirror_horizontal=True)
    assert down_y > cy > up_y

    # Head translation toward right side of screen (negative camera X) shifts mirrored proj_x right
    mat_shifted = mat_center.copy()
    mat_shifted[0, 3] = -5.0
    sx, _ = project_gaze_to_screen_plane(0.0, 0.0, mat_shifted, mirror_horizontal=True)
    assert sx > cx


def test_project_gaze_does_not_saturate_top_row_by_default() -> None:
    assert FEATURE_SCHEMA_VERSION == 4
    mat = np.eye(4, dtype=np.float64)
    mat[1, 3] = -9.0
    mat[2, 3] = -55.0

    # Looking steadily higher above the top bezel produces distinct negative normalized Y values
    _, y_top_mid = project_gaze_to_screen_plane(0.0, 0.22, mat, mirror_horizontal=True)
    _, y_top_high = project_gaze_to_screen_plane(0.0, 0.30, mat, mirror_horizontal=True)
    assert y_top_high < y_top_mid < 0.0

    # Optional preview clamping still pins to [0.0, 1.0] when requested
    _, y_clipped = project_gaze_to_screen_plane(0.0, 0.30, mat, mirror_horizontal=True, clip_output=True)
    assert y_clipped == 0.0

