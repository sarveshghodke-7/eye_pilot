"""Tests for offline gaze benchmark evaluation and multi-trace aggregation."""

from pathlib import Path

from eyecontrol.config.settings import CalibrationConfig
from eyecontrol.core.events import CalibrationSample
from eyecontrol.gaze.benchmark import (
    benchmark_cli_main,
    evaluate_trace,
    evaluate_traces,
    make_synthetic_trace,
)
from eyecontrol.gaze.calibration import (
    CalibrationTrace,
    CalibrationTraceStore,
    generate_nine_point_targets,
)
from eyecontrol.vision.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION


def test_evaluate_trace_reports_correlations_models_and_app_config() -> None:
    trace = make_synthetic_trace()
    report = evaluate_trace(trace)
    assert report["calibration_samples"] == 90
    assert report["test_samples"] == 30
    assert report["config"]["ridge_alpha"] == CalibrationConfig().ridge_alpha == 1.5
    assert report["feature_correlations"]["proj_gaze_x"]["corr_x"] > 0.90
    assert report["feature_correlations"]["proj_gaze_y"]["corr_y"] > 0.90
    names = {m["model"] for m in report["models"]}
    assert "homography_avg_iris" in names
    assert "homography_binocular_blend" in names
    assert len(report["models"]) >= 7
    best_unseen = min(m["unseen_mean_px"] for m in report["models"])
    assert best_unseen < 50.0


def test_evaluate_trace_filters_confounded_models_like_app() -> None:
    targets = generate_nine_point_targets(margin_norm=0.05)
    cal_samples: list[CalibrationSample] = []
    for t in targets:
        for i in range(6):
            ix = 0.35 + 0.30 * t.norm_x
            iy = 0.30 + 0.32 * t.norm_y
            # Strong collinear head pitch triggers app-identical confounding filter
            pitch = 0.10 + 0.15 * t.norm_y
            cal_samples.append(
                CalibrationSample(
                    target_index=t.index,
                    target_x=t.norm_x,
                    target_y=t.norm_y,
                    features=(ix, iy, ix, iy, ix, iy, 0.0, -pitch, t.norm_x, t.norm_y, 0.0, pitch),
                    timestamp=float(i),
                    confidence=0.9,
                )
            )
    confounded_trace = CalibrationTrace(
        schema_version=FEATURE_SCHEMA_VERSION,
        feature_names=FEATURE_NAMES,
        screen_width_px=1536,
        screen_height_px=864,
        calibration_samples=cal_samples,
        test_samples=[],
        saved_at_utc="confounded",
    )
    report = evaluate_trace(confounded_trace)
    assert report["head_confound_warning"] != ""
    names = {m["model"] for m in report["models"]}
    assert "avg_iris_poly2_ridge" in names
    assert "appearance_linear_ridge" not in names
    assert "fused_head_linear_ridge" not in names
    assert "blend_homography_app_iris" not in names


def test_evaluate_traces_and_cli_aggregate_sessions(tmp_path: Path, capsys) -> None:
    t1 = make_synthetic_trace(seed=101)
    t2 = make_synthetic_trace(seed=202)
    store = CalibrationTraceStore(tmp_path / "traces")
    store.save_timestamped(t1.calibration_samples, t1.test_samples, 1536, 864)
    store.save_timestamped(t2.calibration_samples, t2.test_samples, 1536, 864)

    traces = CalibrationTraceStore.list_traces(tmp_path / "traces")
    multi = evaluate_traces(traces)
    assert multi["trace_count"] == 2
    row = next(r for r in multi["summary_by_model"] if r["model"] == "avg_iris_poly2_ridge")
    assert row["sessions_evaluated"] == 2
    assert row["unseen_worst_session_px"] >= row["unseen_p95_px"] >= row["unseen_median_px"]

    rc_syn = benchmark_cli_main(["--synthetic", "--json"])
    assert rc_syn == 0
    assert "appearance_linear_ridge" in capsys.readouterr().out

    rc_dir = benchmark_cli_main(["--traces-dir", str(tmp_path / "traces")])
    assert rc_dir == 0
    out_dir = capsys.readouterr().out
    assert "Evaluated 2 compatible v4 session(s)" in out_dir
    assert "worst=" in out_dir
