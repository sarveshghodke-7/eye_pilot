"""Validated configuration with safe Phase 0/1 defaults."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

from eyecontrol.core.events import AppMode, ScrollMode


class CameraConfig(BaseModel):
    """Webcam capture configuration."""

    index: int = Field(default=0, ge=0, description="OpenCV camera index.")
    width: int = Field(default=1280, ge=160, le=3840)
    height: int = Field(default=720, ge=120, le=2160)
    fps: int = Field(default=30, ge=5, le=120)
    stale_frame_timeout_s: float = Field(default=2.0, gt=0.1)
    mirror_horizontal: bool = Field(
        default=True,
        description="Mirror webcam horizontal coordinates so screen left/right matches user gaze.",
    )


class BlinkConfig(BaseModel):
    """Thresholds and timing windows for deliberate blink and pause-closure recognition."""

    close_threshold: float = Field(default=0.55, ge=0.1, le=0.99)
    open_threshold: float = Field(default=0.38, ge=0.01, le=0.9)
    min_blink_duration_s: float = Field(default=0.05, ge=0.01, le=1.0)
    max_blink_duration_s: float = Field(default=0.65, ge=0.1, le=2.0)
    long_blink_min_s: float = Field(default=0.40, ge=0.20, le=1.20)
    long_blink_max_s: float = Field(default=0.80, ge=0.40, le=2.00)
    pause_closure_min_s: float = Field(default=1.50, ge=1.00, le=5.00)
    confirm_gesture_mode: Literal["long_blink", "single_blink"] = Field(default="long_blink")
    double_blink_window_s: float = Field(default=0.72, ge=0.15, le=1.5)
    cooldown_s: float = Field(default=0.45, ge=0.1, le=5.0)
    post_blink_suppress_s: float = Field(default=0.25, ge=0.0, le=1.5)
    require_both_eyes: bool = Field(default=True)


class GazeZoneConfig(BaseModel):
    """Thresholds, dwell times, and cooldowns for gaze zones and movement scroll."""

    top_zone_max_y: float = Field(default=0.18, ge=0.05, le=0.45)
    bottom_zone_min_y: float = Field(default=0.82, ge=0.55, le=0.95)
    left_zone_max_x: float = Field(default=0.18, ge=0.05, le=0.45)
    right_zone_min_x: float = Field(default=0.82, ge=0.55, le=0.95)
    neutral_margin: float = Field(default=0.05, ge=0.0, le=0.2)
    scroll_dwell_s: float = Field(default=0.45, ge=0.1, le=3.0)
    nav_dwell_s: float = Field(default=0.60, ge=0.1, le=3.0)
    nav_confirm_window_s: float = Field(default=2.50, ge=0.4, le=8.0)
    scroll_cooldown_s: float = Field(default=0.70, ge=0.1, le=5.0)
    nav_cooldown_s: float = Field(default=1.20, ge=0.1, le=5.0)
    movement_delta_threshold: float = Field(default=0.18, ge=0.05, le=0.8)
    movement_window_s: float = Field(default=0.40, ge=0.1, le=2.0)
    movement_cooldown_s: float = Field(default=0.75, ge=0.1, le=5.0)


class ActionPolicyConfig(BaseModel):
    """Execution policy flags. Phase 0/1 enforces PREVIEW-only with all real actions disabled."""

    initial_mode: AppMode = Field(default=AppMode.PREVIEW)
    allow_execution_phase: bool = Field(
        default=False,
        description="Must remain False in Phase 0/1; OS action adapters are not enabled.",
    )
    move_os_cursor: bool = Field(default=False)
    allow_click: bool = Field(default=False)
    allow_scroll: bool = Field(default=False)
    allow_app_switch: bool = Field(default=False)
    allow_close_window: bool = Field(default=False)


class AppearanceGazeConfig(BaseModel):
    """Configuration for optional pretrained ONNX appearance gaze estimation."""

    enabled: bool = Field(default=True)
    model_path: str = Field(default="models/mobilenetv2_gaze.onnx")
    input_size: int = Field(default=448, ge=112, le=640)
    face_crop_margin: float = Field(default=0.22, ge=0.05, le=0.6)
    bins: int = Field(default=90, ge=10, le=360)
    bin_width_deg: float = Field(default=4.0, gt=0.1, le=20.0)
    angle_offset_deg: float = Field(default=180.0)
    inference_interval_ms: int = Field(default=30, ge=10, le=500)
    run_every_n_frames: int = Field(default=1, ge=1, le=5)


class CalibrationConfig(BaseModel):
    """Configuration for 9-point gaze calibration and held-out validation."""

    margin_norm: float = Field(default=0.04, ge=0.03, le=0.25)
    samples_per_target: int = Field(default=22, ge=6, le=100)
    min_samples_per_target: int = Field(default=8, ge=4, le=60)
    settle_discard_s: float = Field(default=0.35, ge=0.0, le=1.5)
    max_acceptable_mean_error_norm: float = Field(default=0.22, ge=0.05, le=0.6)
    ridge_alpha: float = Field(default=1.5, ge=0.01, le=100.0)
    max_feature_mad_z: float = Field(default=2.4, ge=1.5, le=8.0)
    enable_homography: bool = Field(default=True)
    head_confound_corr_threshold: float = Field(default=0.50, ge=0.35, le=0.99)
    refine_with_held_out_targets: bool = Field(default=True)
    max_recenter_offset_norm: float = Field(default=0.24, ge=0.03, le=0.35)
    fixed_model_name: Optional[str] = Field(
        default="avg_iris_poly2_ridge",
        description="Optional fixed model name (e.g. 'avg_iris_poly2_ridge'); None runs full CV selection.",
    )
    allow_recenter: bool = Field(
        default=True,
        description="Allow 1-point drift re-centering; set False during controlled evaluation.",
    )


class FilterConfig(BaseModel):
    """One Euro-style coordinate smoothing, median, dead-zone, and fixation-lock config."""

    enabled: bool = Field(default=True)
    median_window: int = Field(default=3, ge=1, le=15)
    min_cutoff: float = Field(default=1.15, ge=0.05, le=20.0)
    beta: float = Field(default=0.08, ge=0.0, le=5.0)
    d_cutoff: float = Field(default=1.0, ge=0.05, le=20.0)
    dead_zone_norm: float = Field(default=0.010, ge=0.0, le=0.1)
    fixation_radius_norm: float = Field(default=0.022, ge=0.0, le=0.2)
    saccade_unlock_norm: float = Field(default=0.036, ge=0.01, le=0.3)
    fixation_smoothing_alpha: float = Field(default=0.22, ge=0.02, le=1.0)
    max_jump_norm: float = Field(default=0.45, ge=0.05, le=1.0)
    face_loss_hold_s: float = Field(default=0.25, ge=0.0, le=2.0)
    blink_hold_s: float = Field(default=1.60, ge=0.2, le=5.0)
    post_blink_settle_frames: int = Field(default=2, ge=0, le=6)


class TargetConfig(BaseModel):
    """Configuration for desktop target detection, dwell selection, and highlight overlay."""

    enabled: bool = Field(default=True)
    dwell_s: float = Field(default=0.55, ge=0.1, le=3.0)
    grace_period_s: float = Field(default=0.18, ge=0.0, le=1.0)
    blink_latch_s: float = Field(default=1.60, ge=0.2, le=4.0)
    min_target_confidence: float = Field(default=0.60, ge=0.1, le=0.99)
    probe_interval_ms: int = Field(default=120, ge=40, le=1000)
    max_area_ratio: float = Field(default=0.55, ge=0.05, le=0.95)
    min_control_size_px: int = Field(default=10, ge=2, le=100)
    magnetic_snap_radius_px: int = Field(default=42, ge=0, le=120)
    enable_ocr_fallback: bool = Field(default=False)


class TileSelectorConfig(BaseModel):
    """Configuration for Phase 2 two-step 3x2 region -> large tile selector (PREVIEW only)."""

    enabled: bool = Field(default=False)
    region_cols: int = Field(default=3, ge=2, le=4)
    region_rows: int = Field(default=2, ge=2, le=3)
    max_tiles_per_page: int = Field(default=6, ge=4, le=6)
    region_hysteresis_norm: float = Field(default=0.03, ge=0.0, le=0.10)
    tile_hysteresis_norm: float = Field(default=0.025, ge=0.0, le=0.10)
    hover_latch_s: float = Field(default=1.60, ge=0.2, le=4.0)
    max_region_scan_nodes: int = Field(default=260, ge=50, le=1000)


class ReadingSessionConfig(BaseModel):
    """Configuration for timed normal-reading false-activation tests."""

    default_duration_s: float = Field(default=1800.0, ge=10.0, le=7200.0)


class GateConfig(BaseModel):
    """Thresholds defining the pre-execution readiness gates (evaluated in PREVIEW mode)."""

    min_accuracy: float = Field(default=0.99, ge=0.50, le=1.0)
    confidence_level: float = Field(default=0.95, ge=0.80, le=0.999)
    max_reading_false_activations: int = Field(default=0, ge=0, le=100)
    min_reading_duration_s: float = Field(default=1800.0, ge=10.0, le=7200.0)
    max_median_selection_s: float = Field(default=3.0, ge=0.2, le=30.0)


class UIConfig(BaseModel):
    """Overlay and diagnostics UI configuration."""

    alert_duration_ms: int = Field(default=2200, ge=400, le=10000)
    high_risk_alert_duration_ms: int = Field(default=3500, ge=500, le=15000)
    alert_rate_limit_s: float = Field(default=0.35, ge=0.0, le=5.0)
    emergency_pause_shortcut: str = Field(default="Ctrl+Alt+P")
    recenter_shortcut: str = Field(default="Ctrl+Alt+C")
    tile_selector_shortcut: str = Field(default="Ctrl+Alt+T")
    show_gaze_cursor_overlay: bool = Field(default=True)
    show_target_highlight_overlay: bool = Field(default=True)
    gaze_cursor_radius_px: int = Field(default=14, ge=6, le=40)


class EyeControlSettings(BaseModel):
    """Top-level configuration object for EyeControl."""

    camera: CameraConfig = Field(default_factory=CameraConfig)
    blink: BlinkConfig = Field(default_factory=BlinkConfig)
    zones: GazeZoneConfig = Field(default_factory=GazeZoneConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    appearance_gaze: AppearanceGazeConfig = Field(default_factory=AppearanceGazeConfig)
    filtering: FilterConfig = Field(default_factory=FilterConfig)
    targets: TargetConfig = Field(default_factory=TargetConfig)
    tile_selector: TileSelectorConfig = Field(default_factory=TileSelectorConfig)
    reading: ReadingSessionConfig = Field(default_factory=ReadingSessionConfig)
    gates: GateConfig = Field(default_factory=GateConfig)
    policy: ActionPolicyConfig = Field(default_factory=ActionPolicyConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    scroll_mode: ScrollMode = Field(default=ScrollMode.ZONE)
    min_tracking_confidence: float = Field(default=0.55, ge=0.1, le=0.99)
    model_path: str = Field(default="models/face_landmarker.task")
    calibration_path: str = Field(default="calibration/gaze_calibration.json")
    calibration_trace_path: str = Field(default="calibration/calibration_trace.json")
    calibration_traces_dir: str = Field(default="calibration/traces")
    event_log_path: str = Field(default="logs/events.jsonl")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")
    save_raw_video: bool = Field(
        default=False,
        description="Raw webcam frames must never be saved or transmitted by default.",
    )


def load_settings(path: Path | None = None) -> EyeControlSettings:
    """Load settings from JSON if provided and present; otherwise return safe defaults."""
    if path is None or not path.exists():
        return EyeControlSettings()
    data = json.loads(path.read_text(encoding="utf-8"))
    settings = EyeControlSettings.model_validate(data)
    # Phase 0/1 hard safety invariant: never allow execution flags or raw video saving silently.
    if not settings.policy.allow_execution_phase:
        settings.policy.initial_mode = AppMode.PREVIEW
        settings.policy.move_os_cursor = False
        settings.policy.allow_click = False
        settings.policy.allow_scroll = False
        settings.policy.allow_app_switch = False
        settings.policy.allow_close_window = False
    return settings

