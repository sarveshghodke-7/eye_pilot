"""OpenCV webcam capture wrapper with timestamping and stale-frame detection."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np

from eyecontrol.config.settings import CameraConfig


@dataclass
class FramePacket:
    """Timestamped RGB/BGR frame returned by CameraSource."""

    timestamp: float
    timestamp_ms: int
    frame_bgr: np.ndarray
    width: int
    height: int


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or loses frames past timeout."""


class CameraSource:
    """Manages local webcam capture via OpenCV without persisting or uploading frames."""

    def __init__(self, config: CameraConfig | None = None) -> None:
        self._cfg = config or CameraConfig()
        self._cap: Optional[cv2.VideoCapture] = None
        self._last_frame_ts: float = 0.0

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> None:
        """Open the configured webcam index or raise an actionable CameraError."""
        if self.is_open:
            return
        # On Windows, CAP_DSHOW avoids long MSMF startup stalls and opens built-in webcams reliably.
        backend = getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)
        cap = cv2.VideoCapture(self._cfg.index, backend)
        if not cap or not cap.isOpened():
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(self._cfg.index)
        if not cap or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise CameraError(
                f"Could not open webcam at index {self._cfg.index}. "
                "Check Windows Camera privacy permissions and verify no other app is locking the camera."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._cfg.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._cfg.height))
        cap.set(cv2.CAP_PROP_FPS, float(self._cfg.fps))
        self._cap = cap
        self._last_frame_ts = time.monotonic()

    def read(self) -> Optional[FramePacket]:
        """Read one frame, returning None on transient miss or raising CameraError if stale."""
        if not self.is_open or self._cap is None:
            raise CameraError("Camera is not open.")

        ok, frame = self._cap.read()
        now = time.monotonic()
        if not ok or frame is None or frame.size == 0:
            if (now - self._last_frame_ts) > self._cfg.stale_frame_timeout_s:
                raise CameraError(
                    f"Camera index {self._cfg.index} stopped delivering frames for > "
                    f"{self._cfg.stale_frame_timeout_s:.1f}s."
                )
            return None

        self._last_frame_ts = now
        h, w = frame.shape[:2]
        return FramePacket(
            timestamp=now,
            timestamp_ms=int(now * 1000),
            frame_bgr=frame,
            width=w,
            height=h,
        )

    def close(self) -> None:
        """Release the underlying VideoCapture cleanly."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @staticmethod
    def probe_camera(index: int = 0) -> dict[str, Any]:
        """Probe whether a camera index can be opened and read a frame."""
        src = CameraSource(CameraConfig(index=index))
        try:
            src.open()
            pkt = src.read()
            if pkt is None:
                return {"available": False, "index": index, "error": "Opened camera but failed to read frame."}
            return {
                "available": True,
                "index": index,
                "width": pkt.width,
                "height": pkt.height,
            }
        except Exception as exc:
            return {"available": False, "index": index, "error": str(exc)}
        finally:
            src.close()

