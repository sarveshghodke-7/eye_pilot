"""Tests for offline gaze benchmark evaluation and synthetic trace CLI."""

from eyecontrol.gaze.benchmark import benchmark_cli_main, evaluate_trace, make_synthetic_trace


def test_evaluate_trace_reports_correlations_and_models() -> None:
    trace = make_synthetic_trace()
    report = evaluate_trace(trace)
    assert report["calibration_samples"] == 90
    assert report["test_samples"] == 30
    assert report["feature_correlations"]["proj_gaze_x"]["corr_x"] > 0.90
    assert report["feature_correlations"]["proj_gaze_y"]["corr_y"] > 0.90
    names = {m["model"] for m in report["models"]}
    assert "homography_avg_iris" in names
    assert "homography_binocular_blend" in names
    assert len(report["models"]) >= 7
    best_unseen = min(m["unseen_mean_px"] for m in report["models"])
    assert best_unseen < 50.0


def test_evaluate_gaze_cli_synthetic_succeeds(capsys) -> None:
    rc = benchmark_cli_main(["--synthetic", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "appearance_linear_ridge" in out
