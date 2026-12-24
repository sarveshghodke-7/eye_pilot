"""Feature extraction from MediaPipe face landmarks, iris positions, and transformation matrix."""

from __future__ import annotations

import math
from typing import Iterable, Optional

import cv2
import numpy as np
from mediapipe.tasks.python import vision

from eyecontrol.core.events import TrackingSample
from eyecontrol.gaze.geometry import project_gaze_to_screen_plane
from eyecontrol.vision.appearance_gaze import AppearanceGazePrediction
from eyecontrol.vision.face_tracker import FaceObservation


def _unique_indices(connections: Iterable[object]) -> tuple[int, ...]:
    """Extract sorted unique landmark indices from MediaPipe Connection objects."""
    indices: set[int] = set()
    for conn in connections:
        indices.add(int(conn.start))  # type: ignore[attr-defined]
        indices.add(int(conn.end))  # type: ignore[attr-defined]
    return tuple(sorted(indices))


LEFT_IRIS_INDICES = _unique_indices(vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS)
RIGHT_IRIS_INDICES = _unique_indices(vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS)
LEFT_EYE_INDICES = _unique_indices(vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE)
RIGHT_EYE_INDICES = _unique_indices(vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE)

# Rigid horizontal eye corner indices verified from MediaPipe FACE_LANDMARKS_LEFT_EYE / RIGHT_EYE.
LEFT_EYE_CORNERS = (362, 263)   # (inner, outer)
RIGHT_EYE_CORNERS = (33, 133)   # (outer, inner)


FEATURE_SCHEMA_VERSION = 4
FEATURE_NAMES: tuple[str, ...] = (
    "left_iris_x",
    "left_iris_y",
    "right_iris_x",
    "right_iris_y",
    "avg_iris_x",
    "avg_iris_y",
    "app_gaze_yaw_rad",
    "app_gaze_pitch_rad",
    "proj_gaze_x",
    "proj_gaze_y",
    "head_yaw_rad",
    "head_pitch_rad",
)


def _mean_xy(landmarks: list[object], indices: tuple[int, ...]) -> Optional[tuple[float, float]]:
    if not indices or max(indices) >= len(landmarks):
        return None
    xs = [float(landmarks[i].x) for i in indices]  # type: ignore[attr-defined]
    ys = [float(landmarks[i].y) for i in indices]  # type: ignore[attr-defined]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _eye_metrics(
    landmarks: list[object],
    eye_indices: tuple[int, ...],
    iris_indices: tuple[int, ...],
    corner_indices: tuple[int, int],
    mirror_horizontal: bool = True,
) -> Optional[tuple[float, float]]:
    """Return (iris_rx, iris_ry) projected onto the rigid eye-corner coordinate frame.

    Using rigid eye corners instead of eyelid bounding boxes prevents eyelid blinking/squint
    from distorting vertical gaze and automatically compensates slight head roll.
    """
    if not eye_indices or max(eye_indices) >= len(landmarks):
        return None
    iris_center = _mean_xy(landmarks, iris_indices)
    if iris_center is None:
        return None

    c_left_idx, c_right_idx = corner_indices
    if max(c_left_idx, c_right_idx) < len(landmarks):
        p0 = landmarks[c_left_idx]
        p1 = landmarks[c_right_idx]
        x0, y0 = float(p0.x), float(p0.y)  # type: ignore[attr-defined]
        x1, y1 = float(p1.x), float(p1.y)  # type: ignore[attr-defined]
        if x0 > x1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        dx, dy = x1 - x0, y1 - y0
        eye_width = math.hypot(dx, dy)
        if eye_width >= 1e-4:
            ux, uy = dx / eye_width, dy / eye_width
            # Perpendicular downward vector in image coordinates (y grows downward)
            vx, vy = -uy, ux
            if vy < 0:
                vx, vy = -vx, -vy
            mid_x, mid_y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            off_x = iris_center[0] - mid_x
            off_y = iris_center[1] - mid_y
            rx = max(0.0, min(1.0, 0.5 + (off_x * ux + off_y * uy) / eye_width))
            if mirror_horizontal:
                rx = 1.0 - rx
            # Vertical iris travel is roughly +/- 0.25 of eye width; scale cleanly around 0.5
            ry = max(0.0, min(1.0, 0.5 + ((off_x * vx + off_y * vy) / eye_width) * 2.0))
            return (rx, ry)

    eye_xs = [float(landmarks[i].x) for i in eye_indices]  # type: ignore[attr-defined]
    eye_ys = [float(landmarks[i].y) for i in eye_indices]  # type: ignore[attr-defined]
    min_x, max_x = min(eye_xs), max(eye_xs)
    min_y, max_y = min(eye_ys), max(eye_ys)
    span_x = max_x - min_x
    span_y = max_y - min_y
    if span_x < 1e-4 or span_y < 1e-4:
        return None

    rx = max(0.0, min(1.0, (iris_center[0] - min_x) / span_x))
    if mirror_horizontal:
        rx = 1.0 - rx
    ry = max(0.0, min(1.0, (iris_center[1] - min_y) / span_y))
    return (rx, ry)


def _head_euler_deg(matrix: Optional[np.ndarray]) -> tuple[float, float, float]:
    """Extract approximate (yaw, pitch, roll) in degrees from a 4x4 facial transform matrix."""
    if matrix is None or matrix.shape != (4, 4):
        return (0.0, 0.0, 0.0)
    rot = matrix[:3, :3]
    sy = math.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(rot[2, 1], rot[2, 2])
        yaw = math.atan2(-rot[2, 0], sy)
        roll = math.atan2(rot[1, 0], rot[0, 0])
    else:
        pitch = math.atan2(-rot[1, 2], rot[1, 1])
        yaw = math.atan2(-rot[2, 0], sy)
        roll = 0.0
    return (math.degrees(yaw), math.degrees(pitch), math.degrees(roll))


def _active_window_title_windows() -> str:
    """Best-effort active window title on Windows via ctypes (read-only, no actions)."""
    try:
        import ctypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value
    except Exception:
        return ""


class FeatureExtractor:
    """Converts FaceObservation into a normalized TrackingSample for Phase 1 preview.

    Note: Phase 1 does NOT claim calibrated screen-gaze coordinates; `gaze_x` and `gaze_y`
    reflect uncalibrated iris-in-eye normalized ratios (mirrored horizontally for user screen
    left/right) and are gated off when both eyes are closing so blinks don't skew gaze zones.
    """

    def __init__(self, mirror_horizontal: bool = True, include_window_title: bool = True) -> None:
        self._mirror_horizontal = mirror_horizontal
        self._include_window_title = include_window_title

    @property
    def mirror_horizontal(self) -> bool:
        return self._mirror_horizontal

    @mirror_horizontal.setter
    def mirror_horizontal(self, value: bool) -> None:
        self._mirror_horizontal = bool(value)

    def extract(
        self,
        obs: FaceObservation,
        appearance_pred: Optional[AppearanceGazePrediction] = None,
    ) -> TrackingSample:
        """Convert one FaceObservation (plus optional ONNX appearance gaze) into a TrackingSample."""
        if not obs.face_detected or not obs.landmarks:
            return TrackingSample(
                timestamp=obs.timestamp,
                face_detected=False,
                confidence=0.0,
                eye_blink_left=0.0,
                eye_blink_right=0.0,
                gaze_x=0.5,
                gaze_y=0.5,
                gaze_valid=False,
            )

        blink_left = float(obs.blendshapes.get("eyeBlinkLeft", 0.0))
        blink_right = float(obs.blendshapes.get("eyeBlinkRight", 0.0))

        left_m = _eye_metrics(
            obs.landmarks,
            LEFT_EYE_INDICES,
            LEFT_IRIS_INDICES,
            LEFT_EYE_CORNERS,
            self._mirror_horizontal,
        )
        right_m = _eye_metrics(
            obs.landmarks,
            RIGHT_EYE_INDICES,
            RIGHT_IRIS_INDICES,
            RIGHT_EYE_CORNERS,
            self._mirror_horizontal,
        )

        yaw_deg, pitch_deg, roll_deg = _head_euler_deg(obs.transformation_matrix)
        active_title = _active_window_title_windows() if self._include_window_title else ""

        valid_eyes = [m for m in (left_m, right_m) if m is not None]
        if valid_eyes:
            avg_x = sum(m[0] for m in valid_eyes) / len(valid_eyes)
            avg_y = sum(m[1] for m in valid_eyes) / len(valid_eyes)
            lx, ly = left_m if left_m is not None else (avg_x, avg_y)
            rx, ry = right_m if right_m is not None else (avg_x, avg_y)
            head_yaw_rad = math.radians(yaw_deg)
            head_pitch_rad = math.radians(pitch_deg)

            if appearance_pred is not None:
                app_yaw_rad = appearance_pred.yaw_rad
                app_pitch_rad = appearance_pred.pitch_rad
            else:
                # Fallback angle approximation consistent with Gaze360 (+yaw=right, +pitch=up).
                app_yaw_rad = (avg_x - 0.50) * 0.65
                app_pitch_rad = (0.36 - avg_y) * 0.65

            proj_x, proj_y = project_gaze_to_screen_plane(
                gaze_yaw_rad=app_yaw_rad,
                gaze_pitch_rad=app_pitch_rad,
                facial_transform=obs.transformation_matrix,
                mirror_horizontal=self._mirror_horizontal,
                clip_output=False,
            )

            feature_vector: tuple[float, ...] = (
                lx,
                ly,
                rx,
                ry,
                avg_x,
                avg_y,
                app_yaw_rad,
                app_pitch_rad,
                proj_x,
                proj_y,
                head_yaw_rad,
                head_pitch_rad,
            )

            # Scale uncalibrated iris proxy to match typical laptop eye-corner travel (~+/- 0.05).
            iris_gx = max(0.0, min(1.0, 0.5 + (avg_x - 0.50) * 7.5))
            iris_gy = max(0.0, min(1.0, 0.5 + (avg_y - 0.36) * 8.5))
            if appearance_pred is not None:
                proj_gx = max(0.0, min(1.0, 0.5 + (proj_x - 0.5) * 1.25))
                proj_gy = max(0.0, min(1.0, 0.5 + (proj_y - 0.42) * 1.30))
                gaze_x = max(0.0, min(1.0, 0.72 * proj_gx + 0.28 * iris_gx))
                gaze_y = max(0.0, min(1.0, 0.72 * proj_gy + 0.28 * iris_gy))
                base_conf = 0.85 if len(valid_eyes) == 2 else 0.72
                confidence = min(0.95, max(0.55, 0.6 * base_conf + 0.4 * appearance_pred.confidence))
            else:
                gaze_x, gaze_y = iris_gx, iris_gy
                confidence = 0.85 if len(valid_eyes) == 2 else 0.70

            gaze_valid = max(blink_left, blink_right) < 0.55
        else:
            feature_vector = ()
            gaze_x, gaze_y = 0.5, 0.5
            gaze_valid = False
            confidence = 0.50

        return TrackingSample(
            timestamp=obs.timestamp,
            face_detected=True,
            confidence=confidence,
            eye_blink_left=blink_left,
            eye_blink_right=blink_right,
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            gaze_valid=gaze_valid,
            gaze_calibrated=False,
            has_appearance_gaze=(appearance_pred is not None),
            feature_vector=feature_vector,
            head_yaw_deg=yaw_deg,
            head_pitch_deg=pitch_deg,
            head_roll_deg=roll_deg,
            active_window_title=active_title,
        )


def _draw_iris_reticle(
    overlay: np.ndarray,
    landmarks: list[object],
    iris_indices: tuple[int, ...],
    corner_indices: tuple[int, int],
    width: int,
    height: int,
) -> None:
    """Draw a subtle anti-aliased teal iris reticle and minimal eye-corner anchors (BGR)."""
    center = _mean_xy(landmarks, iris_indices)
    if center is None:
        return
    cx, cy = int(round(center[0] * width)), int(round(center[1] * height))

    iris_xs = [float(landmarks[i].x) * width for i in iris_indices if i < len(landmarks)]  # type: ignore[attr-defined]
    iris_ys = [float(landmarks[i].y) * height for i in iris_indices if i < len(landmarks)]  # type: ignore[attr-defined]
    if iris_xs and iris_ys:
        rad = int(round(max(4.0, min(14.0, max(max(iris_xs) - min(iris_xs), max(iris_ys) - min(iris_ys)) * 0.55))))
    else:
        rad = 7

    # BGR soft cyan-teal ring + crisp center dot (never yellow)
    ring_bgr = (240, 205, 80)
    dot_bgr = (180, 235, 110)
    cv2.circle(overlay, (cx, cy), rad, ring_bgr, 1, cv2.LINE_AA)
    cv2.circle(overlay, (cx, cy), 2, dot_bgr, -1, cv2.LINE_AA)

    for c_idx in corner_indices:
        if c_idx < len(landmarks):
            pt = landmarks[c_idx]
            px, py = int(round(pt.x * width)), int(round(pt.y * height))  # type: ignore[attr-defined]
            cv2.circle(overlay, (px, py), 2, (200, 180, 120), -1, cv2.LINE_AA)


def draw_debug_landmarks(
    frame_bgr: np.ndarray,
    obs: FaceObservation,
    mirror_horizontal: bool = True,
) -> np.ndarray:
    """Draw clean, translucent iris reticles onto a copy of the frame for local diagnostics."""
    canvas = frame_bgr.copy()
    if obs.face_detected and obs.landmarks:
        h, w = canvas.shape[:2]
        overlay = canvas.copy()
        _draw_iris_reticle(overlay, obs.landmarks, LEFT_IRIS_INDICES, LEFT_EYE_CORNERS, w, h)
        _draw_iris_reticle(overlay, obs.landmarks, RIGHT_IRIS_INDICES, RIGHT_EYE_CORNERS, w, h)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, dst=canvas)
    if mirror_horizontal:
        canvas = cv2.flip(canvas, 1)
    return canvas

