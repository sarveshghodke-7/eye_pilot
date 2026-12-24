"""Nine-point calibration workflow, sample quality filtering, and local JSON persistence."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from eyecontrol.config.settings import CalibrationConfig
from eyecontrol.core.events import (
    CalibrationReport,
    CalibrationSample,
    CalibrationTarget,
    CalibrationTargetMetrics,
    TrackingSample,
)
from eyecontrol.vision.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION

_TARGET_LABELS = (
    "Top-Left",
    "Top-Center",
    "Top-Right",
    "Middle-Left",
    "Center",
    "Middle-Right",
    "Bottom-Left",
    "Bottom-Center",
    "Bottom-Right",
)


_TEST_TARGETS: tuple[tuple[str, float, float], ...] = (
    ("Test Upper-Left", 0.28, 0.28),
    ("Test Upper-Right", 0.72, 0.28),
    ("Test Upper-Mid", 0.50, 0.30),
    ("Test Lower-Left", 0.28, 0.72),
    ("Test Lower-Right", 0.72, 0.72),
)


def generate_nine_point_targets(margin_norm: float = 0.10) -> tuple[CalibrationTarget, ...]:
    """Generate the canonical 3x3 normalized screen calibration grid."""
    m = max(0.04, min(0.25, float(margin_norm)))
    coords = (m, 0.5, 1.0 - m)
    targets: list[CalibrationTarget] = []
    idx = 0
    for y in coords:
        for x in coords:
            targets.append(
                CalibrationTarget(
                    index=idx,
                    label=_TARGET_LABELS[idx],
                    norm_x=round(x, 4),
                    norm_y=round(y, 4),
                )
            )
            idx += 1
    return tuple(targets)


def generate_five_point_test_targets() -> tuple[CalibrationTarget, ...]:
    """Generate 5 unseen interior test targets distinct from the 9 calibration grid points."""
    return tuple(
        CalibrationTarget(index=idx, label=label, norm_x=x, norm_y=y)
        for idx, (label, x, y) in enumerate(_TEST_TARGETS)
    )


def filter_target_outliers(
    samples: list[CalibrationSample],
    max_mad_z: float = 3.2,
) -> list[CalibrationSample]:
    """Discard per-target frames whose iris features deviate strongly from target median."""
    if len(samples) < 4:
        return list(samples)

    # Use avg_iris_x (idx 4) and avg_iris_y (idx 5) from FEATURE_NAMES for robust MAD gating.
    pts = np.asarray([[s.features[4], s.features[5]] for s in samples], dtype=np.float64)
    med = np.median(pts, axis=0)
    dists = np.linalg.norm(pts - med, axis=1)
    med_dist = float(np.median(dists))
    mad = float(np.median(np.abs(dists - med_dist)))
    scale = max(1e-4, 1.4826 * mad)

    kept: list[CalibrationSample] = []
    for sample, dist in zip(samples, dists):
        z = abs(float(dist) - med_dist) / scale
        if z <= max_mad_z:
            kept.append(sample)
    return kept if kept else list(samples)


class CalibrationCollector:
    """Collects confirmed calibration samples across the 9 targets with quality checks."""

    def __init__(
        self,
        config: CalibrationConfig | None = None,
        min_confidence: float = 0.55,
        targets: Optional[tuple[CalibrationTarget, ...]] = None,
        samples_per_target: Optional[int] = None,
        min_samples_per_target: Optional[int] = None,
    ) -> None:
        self._cfg = config or CalibrationConfig()
        self._min_confidence = min_confidence
        self._targets = targets if targets is not None else generate_nine_point_targets(self._cfg.margin_norm)
        self._samples_per_target = samples_per_target or self._cfg.samples_per_target
        self._min_samples_per_target = min_samples_per_target or self._cfg.min_samples_per_target
        self._current_idx: int = 0
        self._confirming: bool = False
        self._confirm_started_at: Optional[float] = None
        self._samples_by_target: dict[int, list[CalibrationSample]] = {
            t.index: [] for t in self._targets
        }

    @property
    def targets(self) -> tuple[CalibrationTarget, ...]:
        return self._targets

    @property
    def current_target_index(self) -> int:
        return self._current_idx

    @property
    def current_target(self) -> CalibrationTarget:
        return self._targets[self._current_idx]

    @property
    def is_confirming(self) -> bool:
        return self._confirming

    @property
    def is_complete(self) -> bool:
        return all(
            len(self._samples_by_target[t.index]) >= self._min_samples_per_target
            for t in self._targets
        )

    @property
    def samples_per_target(self) -> int:
        return self._samples_per_target

    @property
    def min_samples_per_target(self) -> int:
        return self._min_samples_per_target

    def target_sample_count(self, target_index: Optional[int] = None) -> int:
        idx = self._current_idx if target_index is None else target_index
        return len(self._samples_by_target.get(idx, ()))

    def begin_confirmation(self, timestamp: float) -> None:
        """Start collecting samples for the current target after user confirmation."""
        self._confirming = True
        self._confirm_started_at = timestamp

    def end_confirmation(self) -> None:
        """Stop collecting samples when user releases confirmation."""
        self._confirming = False
        self._confirm_started_at = None

    def retry_current_target(self) -> None:
        """Clear samples collected so far for the active target."""
        self._samples_by_target[self._current_idx].clear()
        self.end_confirmation()

    def advance_target(self) -> bool:
        """Move to the next target; returns False if already on the final target."""
        self.end_confirmation()
        if self._current_idx + 1 < len(self._targets):
            self._current_idx += 1
            return True
        return False

    def reset(self) -> None:
        """Reset the entire 9-point collection session."""
        self._current_idx = 0
        self.end_confirmation()
        for bucket in self._samples_by_target.values():
            bucket.clear()

    def add_sample(self, sample: TrackingSample) -> tuple[bool, str]:
        """Attempt to record one frame's features for the current confirmed target."""
        if not self._confirming or self._confirm_started_at is None:
            return (False, "Not confirming")
        if (sample.timestamp - self._confirm_started_at) < self._cfg.settle_discard_s:
            return (False, "Settling after target focus")
        if not sample.face_detected or not sample.gaze_valid:
            return (False, "Face lost or blink active")
        if sample.confidence < self._min_confidence:
            return (False, "Tracking confidence below threshold")
        if len(sample.feature_vector) != len(FEATURE_NAMES):
            return (False, "Incomplete feature vector")
        if not all(math.isfinite(v) for v in sample.feature_vector):
            return (False, "Non-finite feature values")

        bucket = self._samples_by_target[self._current_idx]
        if len(bucket) >= self._samples_per_target:
            return (False, "Target sample quota reached")

        target = self.current_target
        bucket.append(
            CalibrationSample(
                target_index=target.index,
                target_x=target.norm_x,
                target_y=target.norm_y,
                features=sample.feature_vector,
                timestamp=sample.timestamp,
                confidence=sample.confidence,
            )
        )
        return (True, "Recorded")

    def build_clean_dataset(self) -> tuple[list[CalibrationSample], list[str]]:
        """Apply outlier filtering per target and return clean samples plus any quality warnings."""
        clean: list[CalibrationSample] = []
        warnings: list[str] = []
        for target in self._targets:
            raw = self._samples_by_target[target.index]
            filtered = filter_target_outliers(raw, max_mad_z=self._cfg.max_feature_mad_z)
            if len(filtered) < self._min_samples_per_target:
                warnings.append(
                    f"{target.label}: only {len(filtered)}/{self._min_samples_per_target} valid samples"
                )
            clean.extend(filtered)
        return (clean, warnings)


@dataclass(frozen=True)
class PersistedCalibration:
    """Versioned calibration artifact stored locally in JSON (no raw images)."""

    schema_version: int
    feature_names: tuple[str, ...]
    model_payload: dict[str, Any]
    report: CalibrationReport
    saved_at_utc: str


class CalibrationStore:
    """Handles local persistence, loading, and deletion of calibration data."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def exists(self) -> bool:
        return self._path.exists() and self._path.is_file()

    def save(self, model_payload: dict[str, Any], report: CalibrationReport) -> Path:
        """Persist model parameters and evaluation report to local JSON."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_payload": model_payload,
            "report": asdict(report),
        }
        self._path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self._path

    def load(self) -> Optional[PersistedCalibration]:
        """Load persisted calibration if present and schema-compatible; otherwise None."""
        if not self.exists():
            return None
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if int(raw.get("schema_version", -1)) != FEATURE_SCHEMA_VERSION:
                return None
            if tuple(raw.get("feature_names", ())) != FEATURE_NAMES:
                return None
            rep_raw = raw["report"]
            per_target = tuple(
                CalibrationTargetMetrics(**item) for item in rep_raw.get("per_target", ())
            )
            report = CalibrationReport(
                model_name=str(rep_raw["model_name"]),
                sample_count=int(rep_raw["sample_count"]),
                target_count=int(rep_raw["target_count"]),
                mean_error_norm=float(rep_raw["mean_error_norm"]),
                median_error_norm=float(rep_raw["median_error_norm"]),
                p95_error_norm=float(rep_raw["p95_error_norm"]),
                mean_error_px=float(rep_raw["mean_error_px"]),
                median_error_px=float(rep_raw["median_error_px"]),
                screen_width_px=int(rep_raw["screen_width_px"]),
                screen_height_px=int(rep_raw["screen_height_px"]),
                quality_passed=bool(rep_raw["quality_passed"]),
                rejection_reason=str(rep_raw.get("rejection_reason", "")),
                per_target=per_target,
            )
            return PersistedCalibration(
                schema_version=int(raw["schema_version"]),
                feature_names=tuple(raw["feature_names"]),
                model_payload=dict(raw["model_payload"]),
                report=report,
                saved_at_utc=str(raw.get("saved_at_utc", "")),
            )
        except Exception:
            return None

    def delete(self) -> bool:
        """Delete local calibration file if it exists; returns True if deleted."""
        if self._path.exists():
            self._path.unlink()
            return True
        return False


@dataclass(frozen=True)
class CalibrationTrace:
    """Anonymized feature-only calibration + unseen test trace (zero raw images)."""

    schema_version: int
    feature_names: tuple[str, ...]
    screen_width_px: int
    screen_height_px: int
    calibration_samples: list[CalibrationSample]
    test_samples: list[CalibrationSample]
    saved_at_utc: str
    trace_path: str = ""
    recenter_enabled: bool = True
    recenter_offset: tuple[float, float] = (0.0, 0.0)


class CalibrationTraceStore:
    """Saves and loads feature-only calibration/evaluation traces for offline benchmarking."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    @staticmethod
    def _build_payload(
        calibration_samples: list[CalibrationSample],
        test_samples: list[CalibrationSample],
        screen_width_px: int,
        screen_height_px: int,
        recenter_enabled: bool = True,
        recenter_offset: tuple[float, float] = (0.0, 0.0),
    ) -> dict[str, object]:
        return {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "screen_width_px": int(screen_width_px),
            "screen_height_px": int(screen_height_px),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "recenter_enabled": bool(recenter_enabled),
            "recenter_offset": [float(recenter_offset[0]), float(recenter_offset[1])],
            "calibration_samples": [asdict(s) for s in calibration_samples],
            "test_samples": [asdict(s) for s in test_samples],
        }

    def save(
        self,
        calibration_samples: list[CalibrationSample],
        test_samples: list[CalibrationSample],
        screen_width_px: int,
        screen_height_px: int,
        recenter_enabled: bool = True,
        recenter_offset: tuple[float, float] = (0.0, 0.0),
    ) -> Path:
        if self._path.suffix.lower() != ".json":
            return self.save_timestamped(
                calibration_samples=calibration_samples,
                test_samples=test_samples,
                screen_width_px=screen_width_px,
                screen_height_px=screen_height_px,
                recenter_enabled=recenter_enabled,
                recenter_offset=recenter_offset,
            )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._build_payload(
            calibration_samples=calibration_samples,
            test_samples=test_samples,
            screen_width_px=screen_width_px,
            screen_height_px=screen_height_px,
            recenter_enabled=recenter_enabled,
            recenter_offset=recenter_offset,
        )
        self._path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self._path

    def save_timestamped(
        self,
        calibration_samples: list[CalibrationSample],
        test_samples: list[CalibrationSample],
        screen_width_px: int,
        screen_height_px: int,
        recenter_enabled: bool = True,
        recenter_offset: tuple[float, float] = (0.0, 0.0),
    ) -> Path:
        target_dir = self._path.parent if self._path.suffix.lower() == ".json" else self._path
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        out_path = target_dir / f"trace_{stamp}.json"
        counter = 1
        while out_path.exists():
            out_path = target_dir / f"trace_{stamp}_{counter}.json"
            counter += 1
        payload = self._build_payload(
            calibration_samples=calibration_samples,
            test_samples=test_samples,
            screen_width_px=screen_width_px,
            screen_height_px=screen_height_px,
            recenter_enabled=recenter_enabled,
            recenter_offset=recenter_offset,
        )
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @staticmethod
    def load_file(path: str | Path) -> Optional[CalibrationTrace]:
        trace_file = Path(path)
        if not trace_file.exists() or not trace_file.is_file():
            return None
        try:
            raw = json.loads(trace_file.read_text(encoding="utf-8"))
            if int(raw.get("schema_version", -1)) != FEATURE_SCHEMA_VERSION:
                return None
            if tuple(raw.get("feature_names", ())) != FEATURE_NAMES:
                return None
            cal = [
                CalibrationSample(
                    target_index=int(item["target_index"]),
                    target_x=float(item["target_x"]),
                    target_y=float(item["target_y"]),
                    features=tuple(float(v) for v in item["features"]),
                    timestamp=float(item["timestamp"]),
                    confidence=float(item["confidence"]),
                )
                for item in raw.get("calibration_samples", ())
            ]
            tst = [
                CalibrationSample(
                    target_index=int(item["target_index"]),
                    target_x=float(item["target_x"]),
                    target_y=float(item["target_y"]),
                    features=tuple(float(v) for v in item["features"]),
                    timestamp=float(item["timestamp"]),
                    confidence=float(item["confidence"]),
                )
                for item in raw.get("test_samples", ())
            ]
            raw_offset = raw.get("recenter_offset", (0.0, 0.0))
            offset = (
                (float(raw_offset[0]), float(raw_offset[1]))
                if isinstance(raw_offset, (list, tuple)) and len(raw_offset) >= 2
                else (0.0, 0.0)
            )
            return CalibrationTrace(
                schema_version=int(raw["schema_version"]),
                feature_names=tuple(raw["feature_names"]),
                screen_width_px=int(raw.get("screen_width_px", 1536)),
                screen_height_px=int(raw.get("screen_height_px", 864)),
                calibration_samples=cal,
                test_samples=tst,
                saved_at_utc=str(raw.get("saved_at_utc", "")),
                trace_path=str(trace_file),
                recenter_enabled=bool(raw.get("recenter_enabled", True)),
                recenter_offset=offset,
            )
        except Exception:
            return None

    @classmethod
    def scan_directory(cls, directory: str | Path) -> tuple[list[CalibrationTrace], list[Path]]:
        root = Path(directory)
        if not root.exists():
            return ([], [])
        if root.is_file():
            loaded = cls.load_file(root)
            return ([loaded], []) if loaded is not None else ([], [root])
        traces: list[CalibrationTrace] = []
        skipped: list[Path] = []
        for candidate in sorted(root.glob("*.json")):
            loaded = cls.load_file(candidate)
            if loaded is None:
                skipped.append(candidate)
            else:
                traces.append(loaded)
        return (traces, skipped)

    @classmethod
    def list_traces(cls, directory: str | Path) -> list[CalibrationTrace]:
        traces, _ = cls.scan_directory(directory)
        return traces

    def load(self) -> Optional[CalibrationTrace]:
        if self._path.is_dir():
            traces = self.list_traces(self._path)
            return traces[-1] if traces else None
        return self.load_file(self._path)
