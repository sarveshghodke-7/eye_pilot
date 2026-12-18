"""MediaPipe Face Landmarker wrapper and model downloader (perception only)."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

OFFICIAL_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


class FaceTrackerError(RuntimeError):
    """Raised when the Face Landmarker model is missing or cannot be initialized."""


@dataclass
class FaceObservation:
    """Raw MediaPipe observation for a single frame (landmarks, blendshapes, pose)."""

    timestamp: float
    face_detected: bool
    landmarks: list[Any] = field(default_factory=list)
    blendshapes: dict[str, float] = field(default_factory=dict)
    transformation_matrix: Optional[np.ndarray] = None


def download_face_landmarker_model(destination: str | Path) -> Path:
    """Download the official MediaPipe float16 face_landmarker.task bundle."""
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(OFFICIAL_MODEL_URL, dest)
    if not dest.exists() or dest.stat().st_size == 0:
        raise FaceTrackerError(f"Downloaded model file at {dest} is empty.")
    return dest


class FaceTracker:
    """Wraps MediaPipe FaceLandmarker in VIDEO mode with blendshapes & pose enabled."""

    def __init__(
        self,
        model_path: str | Path,
        min_confidence: float = 0.5,
    ) -> None:
        self._model_path = Path(model_path)
        self._min_confidence = min_confidence
        self._landmarker: Optional[vision.FaceLandmarker] = None
        self._last_timestamp_ms: int = -1

    def open(self) -> None:
        """Initialize MediaPipe FaceLandmarker from the local .task asset."""
        if self._landmarker is not None:
            return
        if not self._model_path.exists():
            raise FaceTrackerError(
                f"Face Landmarker model not found at '{self._model_path}'. "
                "Run: .\\.venv\\Scripts\\python.exe -m eyecontrol --download-model"
            )
        try:
            options = vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self._model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=self._min_confidence,
                min_face_presence_confidence=self._min_confidence,
                min_tracking_confidence=self._min_confidence,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            raise FaceTrackerError(f"Failed to initialize MediaPipe FaceLandmarker: {exc}") from exc

    def process_bgr(self, frame_bgr: np.ndarray, timestamp: float, timestamp_ms: int) -> FaceObservation:
        """Run FaceLandmarker on one BGR frame without mutating or saving the image."""
        if self._landmarker is None:
            raise FaceTrackerError("FaceTracker is not open.")

        # MediaPipe VIDEO mode requires strictly increasing integer millisecond timestamps.
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.face_landmarks:
            return FaceObservation(timestamp=timestamp, face_detected=False)

        landmarks = list(result.face_landmarks[0])
        blendshapes: dict[str, float] = {}
        if result.face_blendshapes:
            for category in result.face_blendshapes[0]:
                blendshapes[category.category_name] = float(category.score)

        matrix: Optional[np.ndarray] = None
        if result.facial_transformation_matrixes:
            matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)

        return FaceObservation(
            timestamp=timestamp,
            face_detected=True,
            landmarks=landmarks,
            blendshapes=blendshapes,
            transformation_matrix=matrix,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

