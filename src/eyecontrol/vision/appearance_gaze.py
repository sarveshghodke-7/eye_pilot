"""Pretrained ONNX appearance-based gaze estimator (MobileNetV2 Gaze360 / L2CS-style)."""

from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from eyecontrol.config.settings import AppearanceGazeConfig

OFFICIAL_GAZE_ONNX_URL = (
    "https://github.com/yakhyo/gaze-estimation/releases/download/weights/mobilenetv2_gaze.onnx"
)

_IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


class AppearanceGazeError(RuntimeError):
    """Raised when downloading or loading the ONNX gaze model fails."""


@dataclass(frozen=True)
class AppearanceGazePrediction:
    """Continuous 3D gaze angle prediction from a face crop."""

    pitch_deg: float
    yaw_deg: float
    pitch_rad: float
    yaw_rad: float
    confidence: float


def download_appearance_gaze_model(destination: str | Path) -> Path:
    """Download the MIT-licensed MobileNetV2 Gaze360 ONNX model."""
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(OFFICIAL_GAZE_ONNX_URL, dest)
    if not dest.exists() or dest.stat().st_size == 0:
        raise AppearanceGazeError(f"Downloaded ONNX gaze model at {dest} is empty.")
    return dest


def extract_face_crop_bgr(
    frame_bgr: np.ndarray,
    landmarks: Sequence[object],
    margin: float = 0.22,
) -> Optional[np.ndarray]:
    """Extract a padded square BGR face crop from MediaPipe face landmarks."""
    if frame_bgr is None or frame_bgr.size == 0 or not landmarks:
        return None
    h, w = frame_bgr.shape[:2]
    xs = [float(pt.x) * w for pt in landmarks]  # type: ignore[attr-defined]
    ys = [float(pt.y) * h for pt in landmarks]  # type: ignore[attr-defined]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    bw = max_x - min_x
    bh = max_y - min_y
    if bw < 16.0 or bh < 16.0:
        return None

    side = max(bw, bh) * (1.0 + 2.0 * max(0.0, margin))
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0

    x0 = max(0, int(round(cx - side / 2.0)))
    y0 = max(0, int(round(cy - side / 2.0)))
    x1 = min(w, int(round(cx + side / 2.0)))
    y1 = min(h, int(round(cy + side / 2.0)))

    if (x1 - x0) < 16 or (y1 - y0) < 16:
        return None
    return frame_bgr[y0:y1, x0:x1]


def preprocess_gaze_crop(face_bgr: np.ndarray, input_size: int = 448) -> np.ndarray:
    """Resize and ImageNet-normalize a BGR face crop to NCHW float32 (1, 3, H, W)."""
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    flat = np.asarray(logits, dtype=np.float64).reshape(-1)
    shifted = flat - np.max(flat)
    exps = np.exp(shifted)
    total = float(np.sum(exps))
    if total <= 0.0 or not math.isfinite(total):
        return np.full_like(flat, 1.0 / max(1, len(flat)))
    return exps / total


def decode_binned_gaze(
    pitch_logits: np.ndarray,
    yaw_logits: np.ndarray,
    bins: int = 90,
    bin_width_deg: float = 4.0,
    angle_offset_deg: float = 180.0,
) -> AppearanceGazePrediction:
    """Decode binned classification logits into continuous pitch/yaw angles & confidence."""
    p_prob = _softmax_1d(pitch_logits)
    y_prob = _softmax_1d(yaw_logits)

    bin_centers = np.arange(bins, dtype=np.float64) * bin_width_deg - angle_offset_deg
    if len(p_prob) != bins:
        bin_centers_p = np.arange(len(p_prob), dtype=np.float64) * bin_width_deg - angle_offset_deg
    else:
        bin_centers_p = bin_centers
    if len(y_prob) != bins:
        bin_centers_y = np.arange(len(y_prob), dtype=np.float64) * bin_width_deg - angle_offset_deg
    else:
        bin_centers_y = bin_centers

    pitch_deg = float(np.sum(p_prob * bin_centers_p))
    yaw_deg = float(np.sum(y_prob * bin_centers_y))

    # Confidence from peak probability concentration (sharp distribution = higher confidence).
    p_peak = float(np.max(p_prob))
    y_peak = float(np.max(y_prob))
    confidence = max(0.35, min(0.98, 0.45 + 0.53 * min(1.0, (p_peak + y_peak))))

    return AppearanceGazePrediction(
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
        pitch_rad=math.radians(pitch_deg),
        yaw_rad=math.radians(yaw_deg),
        confidence=confidence,
    )


class AppearanceGazeModel:
    """Local CPU ONNX runtime wrapper for appearance-based 3D gaze angle prediction."""

    def __init__(
        self,
        config: AppearanceGazeConfig | None = None,
        session: Optional[Any] = None,
    ) -> None:
        self._cfg = config or AppearanceGazeConfig()
        self._session: Optional[Any] = session
        self._input_name: Optional[str] = None
        self._yaw_index: int = 0
        self._pitch_index: int = 1
        if session is not None:
            self._bind_session_metadata(session)

    def _bind_session_metadata(self, session: Any) -> None:
        inputs = session.get_inputs()
        self._input_name = inputs[0].name if inputs else "input"
        outputs = session.get_outputs() if hasattr(session, "get_outputs") else []
        for idx, out in enumerate(outputs):
            name = str(getattr(out, "name", "")).lower()
            if "yaw" in name:
                self._yaw_index = idx
            elif "pitch" in name:
                self._pitch_index = idx

    @property
    def is_available(self) -> bool:
        return self._session is not None and self._input_name is not None

    def open(self) -> bool:
        """Load the ONNX model if enabled and present on disk; returns True if ready."""
        if self._session is not None:
            return True
        if not self._cfg.enabled:
            return False
        model_path = Path(self._cfg.model_path)
        if not model_path.exists():
            return False

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 4
        session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inputs = session.get_inputs()
        if not inputs:
            raise AppearanceGazeError(f"ONNX model {model_path} exposes no inputs.")
        self._session = session
        self._bind_session_metadata(session)
        return True

    def predict_from_bgr(
        self,
        frame_bgr: np.ndarray,
        landmarks: Sequence[object],
        mirror_horizontal: bool = True,
    ) -> Optional[AppearanceGazePrediction]:
        """Run appearance gaze inference on the face crop extracted from frame_bgr."""
        if not self.is_available or self._session is None or self._input_name is None:
            return None
        crop = extract_face_crop_bgr(frame_bgr, landmarks, margin=self._cfg.face_crop_margin)
        if crop is None:
            return None

        tensor = preprocess_gaze_crop(crop, input_size=self._cfg.input_size)
        outputs = self._session.run(None, {self._input_name: tensor})
        if len(outputs) < 2:
            return None

        pred = decode_binned_gaze(
            pitch_logits=outputs[self._pitch_index],
            yaw_logits=outputs[self._yaw_index],
            bins=self._cfg.bins,
            bin_width_deg=self._cfg.bin_width_deg,
            angle_offset_deg=self._cfg.angle_offset_deg,
        )
        # Keep sign convention consistent with screen-mirror configuration.
        if not mirror_horizontal:
            return AppearanceGazePrediction(
                pitch_deg=pred.pitch_deg,
                yaw_deg=-pred.yaw_deg,
                pitch_rad=pred.pitch_rad,
                yaw_rad=-pred.yaw_rad,
                confidence=pred.confidence,
            )
        return pred

    def close(self) -> None:
        self._session = None
        self._input_name = None

