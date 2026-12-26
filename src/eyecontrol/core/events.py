"""Typed events, modes, and tracking contracts for EyeControl."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class AppMode(str, Enum):
    """Operating modes of the EyeControl interaction state machine."""

    STARTING = "STARTING"
    CALIBRATION = "CALIBRATION"
    PREVIEW = "PREVIEW"
    ENABLED = "ENABLED"
    PAUSED = "PAUSED"
    ERROR = "ERROR"


class ScrollMode(str, Enum):
    """Selectable gaze scroll-prediction modes."""

    ZONE = "zone"
    MOVEMENT = "movement"


class BlinkPattern(str, Enum):
    """Recognized deliberate blink and eye-closure patterns."""

    SINGLE_BLINK = "BLINK"
    DOUBLE_BLINK = "DOUBLE_BLINK"
    LONG_BLINK = "LONG_BLINK"
    PAUSE_CLOSURE = "PAUSE_CLOSURE"


class GazeZone(str, Enum):
    """Coarse screen zones for Phase 1 directional and scroll predictions."""

    CENTER = "center"
    TOP = "top"
    BOTTOM = "bottom"
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True)
class BlinkEvent:
    """Event emitted by the blink state machine after onset/offset resolution."""

    pattern: BlinkPattern
    timestamp: float
    confidence: float
    duration_ms: float
    reason: str = ""


@dataclass(frozen=True)
class TrackingSample:
    """Normalized perception output from a single camera frame (no raw image data)."""

    timestamp: float
    face_detected: bool
    confidence: float
    eye_blink_left: float
    eye_blink_right: float
    gaze_x: float  # Normalized [0.0, 1.0] horizontal estimate (left=0, right=1)
    gaze_y: float  # Normalized [0.0, 1.0] vertical estimate (top=0, bottom=1)
    gaze_valid: bool = True
    gaze_calibrated: bool = False
    has_appearance_gaze: bool = False
    feature_vector: tuple[float, ...] = ()
    head_yaw_deg: float = 0.0
    head_pitch_deg: float = 0.0
    head_roll_deg: float = 0.0
    active_window_title: str = ""
    has_eligible_target: bool = False
    target_id: str = ""
    target_label: str = ""


@dataclass(frozen=True)
class CalibrationTarget:
    """One screen calibration point in normalized [0.0, 1.0] display coordinates."""

    index: int
    label: str
    norm_x: float
    norm_y: float


@dataclass(frozen=True)
class CalibrationSample:
    """Single accepted feature observation paired with a confirmed calibration target."""

    target_index: int
    target_x: float
    target_y: float
    features: tuple[float, ...]
    timestamp: float
    confidence: float


@dataclass(frozen=True)
class CalibrationTargetMetrics:
    """Held-out evaluation metrics for a single calibration target region."""

    target_index: int
    label: str
    target_x: float
    target_y: float
    sample_count: int
    mean_error_norm: float
    mean_error_px: float


@dataclass(frozen=True)
class CalibrationReport:
    """Summary of held-out calibration validation and quality gating."""

    model_name: str
    sample_count: int
    target_count: int
    mean_error_norm: float
    median_error_norm: float
    p95_error_norm: float
    mean_error_px: float
    median_error_px: float
    screen_width_px: int
    screen_height_px: int
    quality_passed: bool
    rejection_reason: str = ""
    head_confound_warning: str = ""
    per_target: tuple[CalibrationTargetMetrics, ...] = ()


@dataclass(frozen=True)
class HeldOutEvaluationResult:
    """Metrics measured on unseen held-out test targets after calibration."""

    model_name: str
    sample_count: int
    target_count: int
    mean_error_norm: float
    median_error_norm: float
    p95_error_norm: float
    mean_error_px: float
    median_error_px: float
    r2_x: float
    r2_y: float
    per_target: tuple[CalibrationTargetMetrics, ...] = ()


@dataclass(frozen=True)
class TargetBounds:
    """Screen-space bounding rectangle in physical/logical pixels."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[int, int]:
        return ((self.left + self.right) // 2, (self.top + self.bottom) // 2)

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x <= self.right and self.top <= y <= self.bottom

    def intersects(self, other: "TargetBounds") -> bool:
        return (
            self.right > other.left
            and other.right > self.left
            and self.bottom > other.top
            and other.bottom > self.top
        )

    def distance_to_point(self, x: int, y: int) -> float:
        """Euclidean distance in pixels from (x, y) to the closest point in bounds."""
        cx = max(self.left, min(self.right, x))
        cy = max(self.top, min(self.bottom, y))
        return math.hypot(float(x - cx), float(y - cy))


@dataclass(frozen=True)
class TargetCandidate:
    """Resolved desktop UI candidate under gaze (never directly triggers OS actions)."""

    target_id: str
    label: str
    control_type: str
    bounds: TargetBounds
    confidence: float
    source: str  # e.g. "uia", "window_geometry", "ocr_fallback", "unsupported"
    is_actionable: bool = True
    process_id: int = 0
    class_name: str = ""
    unsupported_reason: str = ""
    snapped_from_px: float = 0.0


@dataclass(frozen=True)
class TargetProbeItem:
    """One probed desktop surface entry returned by UIA capability diagnostics."""

    surface: str
    accessible: bool
    detail: str
    control_count: int = 0
    bounds: Optional[TargetBounds] = None


@dataclass(frozen=True)
class TargetProbeReport:
    """Diagnostic summary of Windows UI Automation support and known limitations."""

    uia_available: bool
    backend_name: str
    dpi_aware: bool
    items: tuple[TargetProbeItem, ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class IntentEvent:
    """Hypothesis emitted by gesture recognizers; never directly executes OS actions."""

    name: str
    confidence: float
    timestamp: float
    source: str
    reason: str = ""
    target_id: str = ""
    target_label: str = ""


@dataclass(frozen=True)
class AlertEvent:
    """User-visible preview notification produced by PreviewPolicy."""

    action_label: str
    intent_name: str
    confidence: float
    timestamp: float
    reason: str
    target_label: str = ""
    high_risk: bool = False
    executed: bool = field(default=False)

