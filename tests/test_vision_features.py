"""Unit tests for FeatureExtractor and FaceTracker error handling (no webcam required)."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from eyecontrol.vision.appearance_gaze import AppearanceGazePrediction
from eyecontrol.vision.face_tracker import FaceObservation, FaceTracker, FaceTrackerError
from eyecontrol.vision.features import (
    FEATURE_NAMES,
    LEFT_EYE_CORNERS,
    LEFT_EYE_INDICES,
    LEFT_IRIS_INDICES,
    RIGHT_EYE_CORNERS,
    RIGHT_EYE_INDICES,
    RIGHT_IRIS_INDICES,
    FeatureExtractor,
)


@dataclass
class _Pt:
    x: float
    y: float
    z: float = 0.0


def _synthetic_landmarks(iris_x_ratio: float = 0.5, iris_y_ratio: float = 0.5) -> list[_Pt]:
    pts = [_Pt(0.5, 0.5) for _ in range(478)]
    # Left eye box [0.6..0.7] x [0.4..0.5], corners horizontally at outer/inner midline y=0.45
    for i, idx in enumerate(LEFT_EYE_INDICES):
        pts[idx] = _Pt(0.6 if i % 2 == 0 else 0.7, 0.4 if i < len(LEFT_EYE_INDICES) // 2 else 0.5)
    pts[LEFT_EYE_CORNERS[0]] = _Pt(0.6, 0.45)
    pts[LEFT_EYE_CORNERS[1]] = _Pt(0.7, 0.45)
    for idx in LEFT_IRIS_INDICES:
        pts[idx] = _Pt(0.6 + 0.1 * iris_x_ratio, 0.4 + 0.1 * iris_y_ratio)

    # Right eye box [0.3..0.4] x [0.4..0.5], corners horizontally at outer/inner midline y=0.45
    for i, idx in enumerate(RIGHT_EYE_INDICES):
        pts[idx] = _Pt(0.3 if i % 2 == 0 else 0.4, 0.4 if i < len(RIGHT_EYE_INDICES) // 2 else 0.5)
    pts[RIGHT_EYE_CORNERS[0]] = _Pt(0.3, 0.45)
    pts[RIGHT_EYE_CORNERS[1]] = _Pt(0.4, 0.45)
    for idx in RIGHT_IRIS_INDICES:
        pts[idx] = _Pt(0.3 + 0.1 * iris_x_ratio, 0.4 + 0.1 * iris_y_ratio)
    return pts


def test_feature_extractor_handles_no_face() -> None:
    ext = FeatureExtractor(include_window_title=False)
    sample = ext.extract(FaceObservation(timestamp=1.0, face_detected=False))
    assert not sample.face_detected
    assert sample.confidence == 0.0
    assert not sample.gaze_valid


def test_feature_extractor_extracts_blink_and_suppresses_gaze_during_blink() -> None:
    ext = FeatureExtractor(mirror_horizontal=True, include_window_title=False)
    obs_open = FaceObservation(
        timestamp=1.0,
        face_detected=True,
        landmarks=_synthetic_landmarks(iris_x_ratio=0.5, iris_y_ratio=0.2),
        blendshapes={"eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.07},
        transformation_matrix=np.eye(4),
    )
    sample_open = ext.extract(obs_open)
    assert sample_open.face_detected
    assert sample_open.gaze_valid
    assert sample_open.eye_blink_left == pytest.approx(0.05)
    assert sample_open.eye_blink_right == pytest.approx(0.07)
    assert sample_open.gaze_y < 0.40  # Looking up
    assert len(sample_open.feature_vector) == len(FEATURE_NAMES)
    assert sample_open.feature_vector[-2] == pytest.approx(0.0)  # head_yaw_rad
    assert sample_open.gaze_calibrated is False

    obs_closed = FaceObservation(
        timestamp=1.1,
        face_detected=True,
        landmarks=_synthetic_landmarks(iris_x_ratio=0.5, iris_y_ratio=0.2),
        blendshapes={"eyeBlinkLeft": 0.80, "eyeBlinkRight": 0.82},
    )
    sample_closed = ext.extract(obs_closed)
    assert not sample_closed.gaze_valid


def test_face_tracker_raises_actionable_error_when_model_missing(tmp_path: Path) -> None:
    tracker = FaceTracker(model_path=tmp_path / "missing.task")
    with pytest.raises(FaceTrackerError, match="download-model"):
        tracker.open()


def test_feature_extractor_mirror_horizontal_flips_lr() -> None:
    obs = FaceObservation(
        timestamp=1.0,
        face_detected=True,
        landmarks=_synthetic_landmarks(iris_x_ratio=0.75, iris_y_ratio=0.5),
        blendshapes={"eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.05},
    )
    mirrored = FeatureExtractor(mirror_horizontal=True, include_window_title=False).extract(obs)
    unmirrored = FeatureExtractor(mirror_horizontal=False, include_window_title=False).extract(obs)
    assert mirrored.gaze_x < 0.5
    assert unmirrored.gaze_x > 0.5
    assert mirrored.has_appearance_gaze is False


def test_feature_extractor_uses_appearance_pred_and_keeps_droop_gaze_valid() -> None:
    ext = FeatureExtractor(mirror_horizontal=True, include_window_title=False)
    mat = np.eye(4, dtype=np.float64)
    mat[1, 3] = -9.0
    mat[2, 3] = -55.0
    obs = FaceObservation(
        timestamp=2.0,
        face_detected=True,
        landmarks=_synthetic_landmarks(iris_x_ratio=0.5, iris_y_ratio=0.5),
        # Slight eyelid droop when looking toward bottom taskbar (below close_threshold=0.55)
        blendshapes={"eyeBlinkLeft": 0.48, "eyeBlinkRight": 0.49},
        transformation_matrix=mat,
    )
    pred = AppearanceGazePrediction(
        pitch_deg=-10.0,
        yaw_deg=12.0,
        pitch_rad=-0.1745,
        yaw_rad=0.2094,
        confidence=0.90,
    )
    sample = ext.extract(obs, appearance_pred=pred)
    assert sample.has_appearance_gaze is True
    assert sample.gaze_valid is True
    assert sample.gaze_x > 0.60
    assert sample.gaze_y > 0.60

