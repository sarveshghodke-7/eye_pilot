"""Unit tests for AppearanceGazeModel preprocessing, logit decoding, and face cropping."""

from dataclasses import dataclass

import numpy as np
import pytest

from eyecontrol.config.settings import AppearanceGazeConfig
from eyecontrol.vision.appearance_gaze import (
    AppearanceGazeModel,
    decode_binned_gaze,
    extract_face_crop_bgr,
    preprocess_gaze_crop,
)


@dataclass
class _Pt:
    x: float
    y: float


class _StubIO:
    def __init__(self, name: str) -> None:
        self.name = name


class _StubSession:
    def get_inputs(self) -> list[_StubIO]:
        return [_StubIO("input")]

    def get_outputs(self) -> list[_StubIO]:
        return [_StubIO("yaw"), _StubIO("pitch")]

    def run(self, _output_names, feed_dict):
        tensor = feed_dict["input"]
        assert tensor.shape == (1, 3, 448, 448)
        yaw = np.full((1, 90), -10.0, dtype=np.float32)
        pitch = np.full((1, 90), -10.0, dtype=np.float32)
        # Bin 45 corresponds to 45*4 - 180 = 0 deg; bin 50 = +20 deg, bin 40 = -20 deg
        yaw[0, 50] = 10.0
        pitch[0, 40] = 10.0
        return [yaw, pitch]


def test_extract_face_crop_and_preprocess_shapes() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    landmarks = [_Pt(0.4, 0.3), _Pt(0.6, 0.3), _Pt(0.4, 0.7), _Pt(0.6, 0.7)]
    crop = extract_face_crop_bgr(frame, landmarks, margin=0.2)
    assert crop is not None
    assert crop.shape[0] > 100 and crop.shape[1] > 100

    tensor = preprocess_gaze_crop(crop, input_size=448)
    assert tensor.shape == (1, 3, 448, 448)
    assert tensor.dtype == np.float32


def test_decode_binned_gaze_and_model_wrapper() -> None:
    pitch = np.full((1, 90), -12.0, dtype=np.float32)
    yaw = np.full((1, 90), -12.0, dtype=np.float32)
    pitch[0, 45] = 12.0  # 0 deg
    yaw[0, 48] = 12.0    # +12 deg
    pred = decode_binned_gaze(pitch, yaw)
    assert pred.pitch_deg == pytest.approx(0.0, abs=0.1)
    assert pred.yaw_deg == pytest.approx(12.0, abs=0.1)
    assert pred.confidence > 0.8

    model = AppearanceGazeModel(AppearanceGazeConfig(), session=_StubSession())
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    landmarks = [_Pt(0.4, 0.3), _Pt(0.6, 0.3), _Pt(0.4, 0.7), _Pt(0.6, 0.7)]
    out = model.predict_from_bgr(frame, landmarks, mirror_horizontal=True)
    assert out is not None
    assert out.pitch_deg == pytest.approx(-20.0, abs=0.1)
    assert out.yaw_deg == pytest.approx(20.0, abs=0.1)
    out_unmirrored = model.predict_from_bgr(frame, landmarks, mirror_horizontal=False)
    assert out_unmirrored is not None
    assert out_unmirrored.yaw_deg == pytest.approx(-20.0, abs=0.1)

