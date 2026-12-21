"""Phase 0 --diagnostics reporter for environment, camera, display DPI, and model status."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication

from eyecontrol.camera.source import CameraSource
from eyecontrol.config.settings import EyeControlSettings
from eyecontrol.gaze.calibration import CalibrationStore
from eyecontrol.targets.probe import run_target_capability_probe


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def collect_diagnostics(settings: EyeControlSettings) -> dict[str, Any]:
    """Gather environment, camera, display geometry/DPI scaling, and model diagnostics."""
    model_path = Path(settings.model_path)
    model_exists = model_path.exists()
    model_size = model_path.stat().st_size if model_exists else 0

    gaze_onnx_path = Path(settings.appearance_gaze.model_path)
    gaze_onnx_exists = gaze_onnx_path.exists()
    gaze_onnx_size = gaze_onnx_path.stat().st_size if gaze_onnx_exists else 0

    # Query display geometry and DPI scaling via Qt (non-destructive, headless-safe if existing app).
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication([])

    screens_info: list[dict[str, Any]] = []
    for idx, screen in enumerate(app.screens()):
        geo = screen.geometry()
        avail = screen.availableGeometry()
        screens_info.append(
            {
                "index": idx,
                "name": screen.name(),
                "geometry": {"x": geo.x(), "y": geo.y(), "width": geo.width(), "height": geo.height()},
                "available_geometry": {
                    "x": avail.x(),
                    "y": avail.y(),
                    "width": avail.width(),
                    "height": avail.height(),
                },
                "device_pixel_ratio": screen.devicePixelRatio(),
                "logical_dpi": round(screen.logicalDotsPerInch(), 2),
                "scaling_percent_approx": round(screen.devicePixelRatio() * (screen.logicalDotsPerInch() / 96.0) * 100),
            }
        )

    if owns_app:
        app.quit()

    camera_probe = CameraSource.probe_camera(settings.camera.index)
    cal_store = CalibrationStore(settings.calibration_path)
    persisted_cal = cal_store.load()
    cal_info: dict[str, Any] = {
        "path": str(cal_store.path),
        "exists": cal_store.exists(),
        "valid": persisted_cal is not None,
    }
    if persisted_cal is not None:
        cal_info["model_name"] = persisted_cal.report.model_name
        cal_info["quality_passed"] = persisted_cal.report.quality_passed
        cal_info["mean_error_px"] = persisted_cal.report.mean_error_px
        cal_info["mean_error_norm"] = persisted_cal.report.mean_error_norm

    probe = run_target_capability_probe(max_children_scan=15)
    probe_info = {
        "uia_available": probe.uia_available,
        "backend_name": probe.backend_name,
        "dpi_aware": probe.dpi_aware,
        "surfaces": [
            {
                "surface": item.surface,
                "accessible": item.accessible,
                "detail": item.detail,
                "control_count": item.control_count,
            }
            for item in probe.items
        ],
    }

    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "packages": {
            "mediapipe": _pkg_version("mediapipe"),
            "onnxruntime": _pkg_version("onnxruntime"),
            "opencv-python": _pkg_version("opencv-python"),
            "numpy": _pkg_version("numpy"),
            "scikit-learn": _pkg_version("scikit-learn"),
            "PySide6": _pkg_version("PySide6"),
            "pydantic": _pkg_version("pydantic"),
            "pytest": _pkg_version("pytest"),
        },
        "policy": {
            "initial_mode": settings.policy.initial_mode.value,
            "allow_execution_phase": settings.policy.allow_execution_phase,
            "save_raw_video": settings.save_raw_video,
        },
        "model": {
            "path": str(model_path),
            "exists": model_exists,
            "size_bytes": model_size,
        },
        "appearance_gaze_model": {
            "enabled": settings.appearance_gaze.enabled,
            "path": str(gaze_onnx_path),
            "exists": gaze_onnx_exists,
            "size_bytes": gaze_onnx_size,
        },
        "calibration": cal_info,
        "targets_probe": probe_info,
        "camera": camera_probe,
        "displays": screens_info,
    }


def print_diagnostics(settings: EyeControlSettings) -> int:
    """Print diagnostics as readable JSON and return 0 if model+camera look usable, else 1."""
    report = collect_diagnostics(settings)
    print(json.dumps(report, indent=2))
    ok = bool(report["model"]["exists"]) and bool(report["camera"]["available"])
    return 0 if ok else 1

