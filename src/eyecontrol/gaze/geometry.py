"""3D head-pose and gaze-ray screen-plane projection geometry."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


def gaze_angles_to_vector(yaw_rad: float, pitch_rad: float) -> tuple[float, float, float]:
    """Convert Gaze360 angles into a unit 3D vector in MediaPipe's +X-right-img/+Y-up/-Z frame.

    Gaze360 convention:
      - yaw_rad > 0: looking toward subject's right (-X in camera space, +screen_x when mirrored)
      - pitch_rad > 0: looking up (+Y in camera space, top of screen)
    """
    cos_p = math.cos(pitch_rad)
    dx = -cos_p * math.sin(yaw_rad)
    dy = math.sin(pitch_rad)
    dz = -cos_p * math.cos(yaw_rad)
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    if norm < 1e-6:
        return (0.0, 0.0, -1.0)
    return (dx / norm, dy / norm, dz / norm)


def project_gaze_to_screen_plane(
    gaze_yaw_rad: float,
    gaze_pitch_rad: float,
    facial_transform: Optional[np.ndarray],
    screen_width_cm: float = 34.5,
    screen_height_cm: float = 19.4,
    default_distance_cm: float = 55.0,
    mirror_horizontal: bool = True,
    clip_output: bool = False,
) -> tuple[float, float]:
    """Project a camera-space 3D gaze ray onto a normalized laptop monitor plane.

    Assumes the webcam sits near the top-center of the laptop bezel (x=0, y=0 in camera space,
    with screen extending downward from y=0 to y=-screen_height_cm in MediaPipe's +Y-up frame).
    Returns bounded (proj_x, proj_y) in [0.0, 1.0] when clip_output=True, or unclamped
    [-0.75, 1.75] feature-space coordinates when clip_output=False so top-row upward rays
    do not saturate flat at 0.0.
    """
    cam_yaw = gaze_yaw_rad if mirror_horizontal else -gaze_yaw_rad
    dx, dy, dz = gaze_angles_to_vector(cam_yaw, gaze_pitch_rad)

    # MediaPipe transformation matrix translation is in centimeters (z < 0 in front of camera).
    if facial_transform is not None and facial_transform.shape == (4, 4):
        ox = float(facial_transform[0, 3])
        oy = float(facial_transform[1, 3])
        oz = float(facial_transform[2, 3])
        if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(oz)) or abs(oz) < 10.0:
            ox, oy, oz = 0.0, -6.0, -default_distance_cm
    else:
        ox, oy, oz = 0.0, -6.0, -default_distance_cm

    # Intersect ray with camera plane z=0 using stable positive path distance t.
    if oz < 0.0 and dz > 0.15:
        t = -oz / dz
    elif oz > 0.0 and dz < -0.15:
        t = -oz / dz
    else:
        t = abs(oz) / max(0.35, abs(dz))

    t = min(140.0, max(15.0, t))
    hit_x_cm = ox + t * dx
    hit_y_cm = oy + t * dy

    # When mirrored for the user, -X_cam maps to screen right (x -> 1.0).
    if mirror_horizontal:
        proj_x = 0.5 - hit_x_cm / max(10.0, screen_width_cm)
    else:
        proj_x = 0.5 + hit_x_cm / max(10.0, screen_width_cm)
    proj_y = -hit_y_cm / max(8.0, screen_height_cm)
    if clip_output:
        return (max(0.0, min(1.0, proj_x)), max(0.0, min(1.0, proj_y)))
    return (max(-0.75, min(1.75, proj_x)), max(-0.75, min(1.75, proj_y)))

