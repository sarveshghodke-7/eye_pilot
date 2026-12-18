"""Feature extraction from MediaPipe face landmarks, iris positions, and transformation matrix."""

from __future__ import annotations

import math
from typing import Iterable, Optional

import cv2
import numpy as np
from mediapipe.tasks.python import vision

from eyecontrol.core.events import TrackingSample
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


FEATURE_SCHEMA_VERSION = 1
FEATURE_NAMES: tuple[str, ...] = (
    "left_iris_x",
    "left_iris_y",
    "right_iris_x",
    "right_iris_y",
    "avg_iris_x",
    "avg_iris_y",
    "eye_aspect_left",
    "eye_aspect_right",
    "head_yaw_rad",
    "head_pitch_rad",
    "head_roll_rad",
    "inter_ocular_dist",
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
    mirror_horizontal: bool = True,
) -> Optional[tuple[float, float, float, tuple[float, float]]]:
    """Return (iris_rx, iris_ry, aspect_ratio, eye_center_xy) normalized to the eye contour."""
    if not eye_indices or max(eye_indices) >= len(landmarks):
        return None
    iris_center = _mean_xy(landmarks, iris_indices)
    if iris_center is None:
        return None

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
    aspect = span_y / span_x
    center = ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0)
    return (rx, ry, aspect, center)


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

    def extract(self, obs: FaceObservation) -> TrackingSample:
        """Convert one FaceObservation into a TrackingSample."""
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

        left_m = _eye_metrics(obs.landmarks, LEFT_EYE_INDICES, LEFT_IRIS_INDICES, self._mirror_horizontal)
        right_m = _eye_metrics(obs.landmarks, RIGHT_EYE_INDICES, RIGHT_IRIS_INDICES, self._mirror_horizontal)

        yaw_deg, pitch_deg, roll_deg = _head_euler_deg(obs.transformation_matrix)
        active_title = _active_window_title_windows() if self._include_window_title else ""

        valid_eyes = [m for m in (left_m, right_m) if m is not None]
        if valid_eyes:
            avg_x = sum(m[0] for m in valid_eyes) / len(valid_eyes)
            avg_y = sum(m[1] for m in valid_eyes) / len(valid_eyes)
            lx, ly, la = (left_m[0], left_m[1], left_m[2]) if left_m is not None else (avg_x, avg_y, valid_eyes[0][2])
            rx, ry, ra = (right_m[0], right_m[1], right_m[2]) if right_m is not None else (avg_x, avg_y, valid_eyes[0][2])
            if left_m is not None and right_m is not None:
                iod = math.hypot(left_m[3][0] - right_m[3][0], left_m[3][1] - right_m[3][1])
            else:
                iod = 0.0

            feature_vector: tuple[float, ...] = (
                lx,
                ly,
                rx,
                ry,
                avg_x,
                avg_y,
                la,
                ra,
                math.radians(yaw_deg),
                math.radians(pitch_deg),
                math.radians(roll_deg),
                iod,
            )

            # Uncalibrated center-gain proxy used before Phase 2 calibration is present.
            gaze_x = max(0.0, min(1.0, 0.5 + (avg_x - 0.5) * 2.2))
            gaze_y = max(0.0, min(1.0, 0.5 + (avg_y - 0.5) * 2.5))
            gaze_valid = max(blink_left, blink_right) < 0.45
            confidence = 0.85 if len(valid_eyes) == 2 else 0.70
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
            feature_vector=feature_vector,
            head_yaw_deg=yaw_deg,
            head_pitch_deg=pitch_deg,
            head_roll_deg=roll_deg,
            active_window_title=active_title,
        )


def draw_debug_landmarks(frame_bgr: np.ndarray, obs: FaceObservation) -> np.ndarray:
    """Draw eye contours and iris points onto a copy of the frame for local diagnostics UI."""
    canvas = frame_bgr.copy()
    if not obs.face_detected or not obs.landmarks:
        return canvas

    h, w = canvas.shape[:2]
    for idx in LEFT_EYE_INDICES + RIGHT_EYE_INDICES:
        if idx < len(obs.landmarks):
            pt = obs.landmarks[idx]
            cv2.circle(canvas, (int(pt.x * w), int(pt.y * h)), 1, (56, 189, 248), -1)

    for idx in LEFT_IRIS_INDICES + RIGHT_IRIS_INDICES:
        if idx < len(obs.landmarks):
            pt = obs.landmarks[idx]
            cv2.circle(canvas, (int(pt.x * w), int(pt.y * h)), 2, (52, 211, 153), -1)
    return canvas

