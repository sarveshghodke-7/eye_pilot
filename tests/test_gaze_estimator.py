"""Unit tests for GazeEstimator leave-one-target-out CV, quality rejection, and serialization."""

import numpy as np
import pytest

from eyecontrol.config.settings import CalibrationConfig
from eyecontrol.core.events import CalibrationSample
from eyecontrol.gaze.calibration import generate_nine_point_targets
from eyecontrol.gaze.estimator import GazeEstimator


def _make_synthetic_dataset(noise: float = 0.004, seed: int = 42) -> tuple[list[CalibrationSample], tuple]:
    rng = np.random.default_rng(seed)
    targets = generate_nine_point_targets(margin_norm=0.10)
    samples: list[CalibrationSample] = []
    for t in targets:
        for i in range(12):
            # Clean monotonic mapping from screen target to iris features + slight nonlinearity
            ix = 0.30 + 0.40 * t.norm_x + 0.03 * (t.norm_x - 0.5) ** 2 + float(rng.normal(0, noise))
            iy = 0.32 + 0.36 * t.norm_y + float(rng.normal(0, noise))
            feat = (ix, iy, ix, iy, ix, iy, 0.0, 0.0, t.norm_x, t.norm_y, 0.0, 0.0)
            samples.append(
                CalibrationSample(
                    target_index=t.index,
                    target_x=t.norm_x,
                    target_y=t.norm_y,
                    features=feat,
                    timestamp=float(t.index * 10 + i),
                    confidence=0.9,
                )
            )
    return (samples, targets)


def test_gaze_estimator_fits_and_reports_held_out_accuracy() -> None:
    samples, targets = _make_synthetic_dataset()
    est, report = GazeEstimator.fit_and_evaluate(
        samples=samples,
        targets=targets,
        screen_width_px=1536,
        screen_height_px=864,
        config=CalibrationConfig(max_acceptable_mean_error_norm=0.15),
    )
    assert est is not None
    assert report.quality_passed is True
    assert report.target_count == 9
    assert len(report.per_target) == 9
    assert report.mean_error_norm < 0.06
    assert report.mean_error_px < 90.0

    # Round-trip JSON payload preserves predictions identically
    payload = est.to_payload()
    restored = GazeEstimator.from_payload(payload, report=report)
    probe_feat = (0.30 + 0.40 * 0.5, 0.32 + 0.36 * 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0)
    p1 = est.predict(probe_feat)
    p2 = restored.predict(probe_feat)
    assert p1 is not None and p2 is not None
    assert p1[0] == pytest.approx(p2[0], abs=1e-6)
    assert p1[1] == pytest.approx(p2[1], abs=1e-6)

    # Large head tilt after calibration does not explode cursor or hide it below 0.55 confidence
    tilted_feat = (0.30 + 0.40 * 0.5, 0.32 + 0.36 * 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.25, -0.25)
    p3 = est.predict(tilted_feat, base_confidence=0.85)
    assert p3 is not None
    assert p3[2] >= 0.55

    # Unseen 5-point held-out evaluation reports R2 and pixel errors
    test_targets = generate_nine_point_targets(margin_norm=0.25)
    test_samples = [
        CalibrationSample(
            target_index=t.index,
            target_x=t.norm_x,
            target_y=t.norm_y,
            features=(
                0.30 + 0.40 * t.norm_x,
                0.32 + 0.36 * t.norm_y,
                0.30 + 0.40 * t.norm_x,
                0.32 + 0.36 * t.norm_y,
                0.30 + 0.40 * t.norm_x,
                0.32 + 0.36 * t.norm_y,
                0.0,
                0.0,
                t.norm_x,
                t.norm_y,
                0.0,
                0.0,
            ),
            timestamp=float(t.index),
            confidence=0.9,
        )
        for t in test_targets
    ]
    held = est.evaluate_held_out(test_samples, test_targets, 1536, 864)
    assert held.r2_x > 0.90 and held.r2_y > 0.90
    assert held.mean_error_norm < 0.05


def test_gaze_estimator_rejects_poor_or_random_calibration() -> None:
    rng = np.random.default_rng(7)
    targets = generate_nine_point_targets(margin_norm=0.10)
    bad_samples: list[CalibrationSample] = []
    for t in targets:
        for i in range(10):
            feat = tuple(float(rng.uniform(0.0, 1.0)) for _ in range(12))
            bad_samples.append(
                CalibrationSample(
                    target_index=t.index,
                    target_x=t.norm_x,
                    target_y=t.norm_y,
                    features=feat,
                    timestamp=float(i),
                    confidence=0.9,
                )
            )

    est, report = GazeEstimator.fit_and_evaluate(
        samples=bad_samples,
        targets=targets,
        config=CalibrationConfig(max_acceptable_mean_error_norm=0.20),
    )
    assert est is None
    assert report.quality_passed is False
    assert "exceeds threshold" in report.rejection_reason


def test_gaze_estimator_supports_perspective_homography_and_roundtrip() -> None:
    targets = generate_nine_point_targets(margin_norm=0.05)
    # Apply subtle perspective trapezoid distortion typical of a top-bezel laptop webcam
    samples: list[CalibrationSample] = []
    for t in targets:
        denom = 1.0 + 0.12 * t.norm_y
        ix = (0.32 + 0.36 * t.norm_x + 0.04 * t.norm_y) / denom
        iy = (0.28 + 0.38 * t.norm_y) / denom
        for i in range(6):
            samples.append(
                CalibrationSample(
                    target_index=t.index,
                    target_x=t.norm_x,
                    target_y=t.norm_y,
                    features=(ix, iy, ix, iy, ix, iy),
                    timestamp=float(i),
                    confidence=0.9,
                )
            )
    est, report = GazeEstimator.fit_and_evaluate(
        samples=samples,
        targets=targets,
        screen_width_px=1536,
        screen_height_px=864,
        config=CalibrationConfig(enable_homography=True, fixed_model_name=None),
    )
    assert est is not None and report.quality_passed
    assert "homography" in report.model_name
    assert report.mean_error_norm < 0.03

    restored = GazeEstimator.from_payload(est.to_payload(), report=report)
    probe = (
        (0.32 + 0.36 * 0.72 + 0.04 * 0.28) / (1.0 + 0.12 * 0.28),
        (0.28 + 0.38 * 0.28) / (1.0 + 0.12 * 0.28),
    )
    p = restored.predict((probe[0], probe[1], probe[0], probe[1], probe[0], probe[1]))
    assert p is not None
    assert p[0] == pytest.approx(0.72, abs=0.02)
    assert p[1] == pytest.approx(0.28, abs=0.02)


def test_gaze_estimator_guards_head_confounding_and_applies_recenter_offset() -> None:
    targets = generate_nine_point_targets(margin_norm=0.05)
    rng = np.random.default_rng(99)
    cal_samples: list[CalibrationSample] = []
    for t in targets:
        for i in range(8):
            ix = 0.35 + 0.30 * t.norm_x + float(rng.normal(0, 0.002))
            iy = 0.30 + 0.32 * t.norm_y + float(rng.normal(0, 0.002))
            # Head pitch moves strongly WITH vertical targets during calibration (confounded!)
            head_pitch = 0.10 + 0.12 * t.norm_y
            cal_samples.append(
                CalibrationSample(
                    target_index=t.index,
                    target_x=t.norm_x,
                    target_y=t.norm_y,
                    features=(ix, iy, ix, iy, ix, iy, 0.0, -head_pitch, t.norm_x, t.norm_y, 0.0, head_pitch),
                    timestamp=float(i),
                    confidence=0.9,
                )
            )

    est, report = GazeEstimator.fit_and_evaluate(cal_samples, targets, 1536, 864)
    assert est is not None and report.quality_passed
    assert report.head_confound_warning != ""
    assert "head" not in report.model_name

    # Unseen targets captured with a 0.08 rad posture shift in head pitch still generalize cleanly
    test_targets = generate_nine_point_targets(margin_norm=0.25)
    test_samples = [
        CalibrationSample(
            target_index=t.index,
            target_x=t.norm_x,
            target_y=t.norm_y,
            features=(
                0.35 + 0.30 * t.norm_x,
                0.30 + 0.32 * t.norm_y,
                0.35 + 0.30 * t.norm_x,
                0.30 + 0.32 * t.norm_y,
                0.35 + 0.30 * t.norm_x,
                0.30 + 0.32 * t.norm_y,
                0.0,
                -0.28,
                0.5,
                0.8,
                0.0,
                0.28,
            ),
            timestamp=float(t.index),
            confidence=0.9,
        )
        for t in test_targets
    ]
    held = est.evaluate_held_out(test_samples, test_targets, 1536, 864)
    assert held.r2_y > 0.90

    # 1-point drift recentering adjusts offset cleanly and round-trips through JSON
    off = est.recenter_from_samples(
        [(0.35 + 0.30 * 0.44, 0.30 + 0.32 * 0.42, 0.35 + 0.30 * 0.44, 0.30 + 0.32 * 0.42, 0.35 + 0.30 * 0.44, 0.30 + 0.32 * 0.42)],
        target_x=0.5,
        target_y=0.5,
    )
    assert off is not None and off[0] == pytest.approx(0.06, abs=0.01) and off[1] == pytest.approx(0.08, abs=0.01)
    restored = GazeEstimator.from_payload(est.to_payload(), report=report)
    assert restored.bias_offset[0] == pytest.approx(off[0], abs=1e-6)
    assert restored.bias_offset[1] == pytest.approx(off[1], abs=1e-6)

    # Extreme > max_offset_norm glance is rejected cleanly without overwriting offset
    bad_off = est.recenter_from_samples(
        [(0.95, 0.95, 0.95, 0.95, 0.95, 0.95)],
        target_x=0.5,
        target_y=0.5,
        max_offset_norm=0.14,
    )
    assert bad_off is None
    assert est.bias_offset[0] == pytest.approx(off[0], abs=1e-6)


def test_gaze_estimator_blend_homography_app_iris_roundtrip() -> None:
    targets = generate_nine_point_targets(margin_norm=0.05)
    samples: list[CalibrationSample] = []
    for t in targets:
        for i in range(6):
            ix = 0.30 + 0.40 * t.norm_x
            iy = 0.30 + 0.40 * t.norm_y
            samples.append(
                CalibrationSample(
                    target_index=t.index,
                    target_x=t.norm_x,
                    target_y=t.norm_y,
                    features=(ix, iy, ix, iy, ix, iy, t.norm_x - 0.5, t.norm_y - 0.5, t.norm_x, t.norm_y, 0.0, 0.0),
                    timestamp=float(i),
                    confidence=0.9,
                )
            )
    est, report = GazeEstimator.fit_and_evaluate(
        samples,
        targets,
        1536,
        864,
        config=CalibrationConfig(fixed_model_name=None),
    )
    assert est is not None and report.quality_passed
    # Force blend serialization check cleanly
    est._model_name = "blend_homography_app_iris"
    if est._pipeline is None:
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        from eyecontrol.gaze.estimator import _fit_floored_pipeline
        import numpy as np
        x_sub = np.asarray([s.features[:10] for s in samples], dtype=np.float64)
        y_arr = np.asarray([[s.target_x, s.target_y] for s in samples], dtype=np.float64)
        ms = np.full(10, 0.025, dtype=np.float64)
        est._pipeline = _fit_floored_pipeline(x_sub, y_arr, 1, 2.5, ms)
        est._feature_indices = tuple(range(10))
    payload = est.to_payload()
    assert payload["estimator_type"] == "blend"
    restored = GazeEstimator.from_payload(payload, report=report)
    p1 = est.predict(samples[0].features)
    p2 = restored.predict(samples[0].features)
    assert p1 is not None and p2 is not None
    assert p1[0] == pytest.approx(p2[0], abs=1e-6)
    assert p1[1] == pytest.approx(p2[1], abs=1e-6)


def test_gaze_estimator_defaults_to_fixed_avg_iris_poly2_ridge() -> None:
    cfg = CalibrationConfig()
    assert cfg.fixed_model_name == "avg_iris_poly2_ridge"

    targets = generate_nine_point_targets(margin_norm=0.05)
    samples: list[CalibrationSample] = []
    for t in targets:
        for i in range(6):
            ix = 0.30 + 0.40 * t.norm_x
            iy = 0.30 + 0.40 * t.norm_y
            samples.append(
                CalibrationSample(
                    target_index=t.index,
                    target_x=t.norm_x,
                    target_y=t.norm_y,
                    features=(ix, iy, ix, iy, ix, iy, t.norm_x - 0.5, t.norm_y - 0.5, t.norm_x, t.norm_y, 0.0, 0.0),
                    timestamp=float(i),
                    confidence=0.9,
                )
            )
    est, report = GazeEstimator.fit_and_evaluate(samples, targets, 1536, 864, config=cfg)
    assert est is not None and report.quality_passed
    assert report.model_name == "avg_iris_poly2_ridge"
