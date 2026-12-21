"""3D head-pose and gaze-ray screen-plane projection geometry."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


def gaze_angles_to_vector(yaw_rad: float, pitch_rad: float) -> tuple[float, float, float]:
    """Convert Gaze360 spherical angles (yaw, pitch) into a unit 3D direction vector."""
    cos_p = math.cos(pitch_rad)
    dx = -cos_p * math.sin(yaw_rad)
    dy = -math.sin(pitch_rad)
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
) -> tuple[float, float]:
    """Project a camera-space 3D gaze ray onto a normalized [0, 1] laptop monitor plane.

    Assumes the webcam sits near the top-center of the laptop bezel (x=0, y=0 in camera space,
    with screen extending downward from y=0 to y=-screen_height_cm in MediaPipe's +Y-up frame).
    Returns bounded (proj_x, proj_y) in [0.0, 1.0].
    """
    dx, dy, dz = gaze_angles_to_vector(gaze_yaw_rad, gaze_pitch_rad)

    # MediaPipe transformation matrix translation is in centimeters (z < 0 in front of camera).
    if facial_transform is not None and facial_transform.shape == (4, 4):
        ox = float(facial_transform[0, 3])
        oy = float(facial_transform[1, 3])
        oz = float(facial_transform[2, 3])
        if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(oz)) or abs(oz) < 10.0:
            ox, oy, oz = 0.0, -6.0, -default_distance_cm
    else:
        ox, oy, oz = 0.0, -6.0, -default_distance_cm

    # Ensure ray points toward the camera plane (z=0) so intersection stays finite.
    if oz < 0.0 and dz > 0.15:
        t = -oz / dz
    elif oz > 0.0 and dz < -0.15:
        t = -oz / dz
    else:
        t = abs(oz) / max(0.35, abs(dz))

    t = min(140.0, max(15.0, t))
    hit_x_cm = ox + t * dx
    hit_y_cm = oy + t * dy

    # Map screen [-width/2, +width/2] -> [0, 1] and [0, -height] -> [0, 1]
    proj_x = 0.5 + hit_x_cm / max(10.0, screen_width_cm)
    proj_y = -hit_y_cm / max(8.0, screen_height_cm)
    return (max(0.0, min(1.0, proj_x)), max(0.0, min(1.0, proj_y)))

