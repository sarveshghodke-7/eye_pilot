"""Unit tests for 9-point calibration target layout, sample quality checks, and storage."""

from pathlib import Path

from eyecontrol.config.settings import CalibrationConfig
from eyecontrol.core.events import (
    CalibrationReport,
    CalibrationTargetMetrics,
    TrackingSample,
)
from eyecontrol.gaze.calibration import (
    CalibrationCollector,
    CalibrationStore,
    generate_nine_point_targets,
)
from eyecontrol.vision.features import FEATURE_NAMES


def _tracking_sample(
    ts: float,
    iris_x: float = 0.5,
    iris_y: float = 0.5,
    face_detected: bool = True,
    gaze_valid: bool = True,
    confidence: float = 0.9,
) -> TrackingSample:
    vec = (
        iris_x,
        iris_y,
        iris_x,
        iris_y,
        iris_x,
        iris_y,
        0.0,
        0.0,
        iris_x,
        iris_y,
        0.0,
        0.0,
    )
    assert len(vec) == len(FEATURE_NAMES)
    return TrackingSample(
        timestamp=ts,
        face_detected=face_detected,
        confidence=confidence,
        eye_blink_left=0.05 if gaze_valid else 0.85,
        eye_blink_right=0.05 if gaze_valid else 0.85,
        gaze_x=iris_x,
        gaze_y=iris_y,
        gaze_valid=gaze_valid,
        feature_vector=vec,
    )


def test_nine_point_targets_span_active_display() -> None:
    targets = generate_nine_point_targets(margin_norm=0.10)
    assert len(targets) == 9
    assert targets[0].norm_x == 0.1 and targets[0].norm_y == 0.1
    assert targets[4].norm_x == 0.5 and targets[4].norm_y == 0.5
    assert targets[8].norm_x == 0.9 and targets[8].norm_y == 0.9


def test_collector_only_captures_confirmed_valid_samples_and_filters_outliers() -> None:
    cfg = CalibrationConfig(
        samples_per_target=10,
        min_samples_per_target=4,
        settle_discard_s=0.15,
        max_feature_mad_z=3.0,
    )
    collector = CalibrationCollector(cfg, min_confidence=0.6)

    # Unconfirmed sample is ignored
    ok, _ = collector.add_sample(_tracking_sample(0.0))
    assert not ok

    collector.begin_confirmation(1.0)
    # Within settle_discard_s (1.05 < 1.15) -> ignored
    ok, _ = collector.add_sample(_tracking_sample(1.05))
    assert not ok
    # Blink / invalid gaze / low confidence -> ignored
    ok, _ = collector.add_sample(_tracking_sample(1.20, gaze_valid=False))
    assert not ok
    ok, _ = collector.add_sample(_tracking_sample(1.25, confidence=0.3))
    assert not ok
    ok, _ = collector.add_sample(_tracking_sample(1.30, face_detected=False))
    assert not ok

    # Record 5 clean samples + 1 large outlier
    for i in range(5):
        ok, _ = collector.add_sample(_tracking_sample(1.40 + i * 0.05, iris_x=0.20, iris_y=0.20))
        assert ok
    ok, _ = collector.add_sample(_tracking_sample(1.70, iris_x=0.95, iris_y=0.95))
    assert ok
    assert collector.target_sample_count(0) == 6

    clean, warnings = collector.build_clean_dataset()
    t0_clean = [s for s in clean if s.target_index == 0]
    assert len(t0_clean) == 5
    assert all(s.features[4] == 0.20 for s in t0_clean)
    # Remaining targets 1..8 have 0 samples -> warnings generated
    assert len(warnings) == 8


def test_calibration_store_save_load_and_delete(tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path / "cal.json")
    assert not store.exists()
    assert store.load() is None

    report = CalibrationReport(
        model_name="polynomial_ridge_deg2",
        sample_count=90,
        target_count=9,
        mean_error_norm=0.045,
        median_error_norm=0.040,
        p95_error_norm=0.080,
        mean_error_px=72.0,
        median_error_px=64.0,
        screen_width_px=1536,
        screen_height_px=864,
        quality_passed=True,
        per_target=(
            CalibrationTargetMetrics(
                target_index=0,
                label="Top-Left",
                target_x=0.1,
                target_y=0.1,
                sample_count=10,
                mean_error_norm=0.04,
                mean_error_px=65.0,
            ),
        ),
    )
    payload = {"model_type": "ridge_poly2", "weights": [1, 2, 3]}
    store.save(payload, report)
    assert store.exists()

    loaded = store.load()
    assert loaded is not None
    assert loaded.report.quality_passed is True
    assert loaded.report.mean_error_px == 72.0
    assert loaded.model_payload == payload

    assert store.delete() is True
    assert not store.exists()
    assert store.delete() is False
