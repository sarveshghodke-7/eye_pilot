"""Offline gaze evaluation benchmark comparing feature sets on calibration & unseen traces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut

from eyecontrol.core.events import CalibrationSample
from eyecontrol.gaze.calibration import (
    CalibrationTrace,
    CalibrationTraceStore,
    generate_five_point_test_targets,
    generate_nine_point_targets,
)
from eyecontrol.gaze.estimator import (
    _fit_floored_pipeline,
    detect_head_target_confounding,
    fit_homography_ensemble,
    predict_homography_ensemble,
)
from eyecontrol.vision.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or float(np.std(a)) < 1e-8 or float(np.std(b)) < 1e-8:
        return 0.0
    val = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if np.isnan(val) else round(val, 4)


def evaluate_trace(trace: CalibrationTrace, ridge_alpha: float = 2.0) -> dict[str, Any]:
    """Benchmark candidate gaze models and feature correlations on a CalibrationTrace."""
    x_cal = np.asarray([s.features for s in trace.calibration_samples], dtype=np.float64)
    y_cal = np.asarray([[s.target_x, s.target_y] for s in trace.calibration_samples], dtype=np.float64)
    groups_cal = np.asarray([s.target_index for s in trace.calibration_samples], dtype=np.int64)

    w_px = float(max(1, trace.screen_width_px))
    h_px = float(max(1, trace.screen_height_px))

    correlations: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(trace.feature_names):
        col = x_cal[:, idx]
        correlations[name] = {
            "corr_x": _safe_corr(col, y_cal[:, 0]),
            "corr_y": _safe_corr(col, y_cal[:, 1]),
            "std": round(float(np.std(col)), 5),
        }

    n_cols = x_cal.shape[1]
    base_alpha = max(0.5, float(ridge_alpha))
    candidates: list[tuple[str, int, float, tuple[int, ...]]] = [
        ("iris_linear_ridge", 1, base_alpha, tuple(range(min(6, n_cols)))),
    ]
    if n_cols >= 6:
        candidates.append(("avg_iris_poly2_ridge", 2, max(base_alpha * 3.0, 10.0), (4, 5)))
    if n_cols >= 10:
        candidates.append(("appearance_linear_ridge", 1, base_alpha, (6, 7, 8, 9)))
        candidates.append(("appearance_iris_linear_ridge", 1, base_alpha, tuple(range(10))))
        candidates.append(("fused_compact_linear_ridge", 1, base_alpha, (4, 5, 6, 7, 8, 9)))
    if n_cols >= 12:
        candidates.append(("iris_head_linear_ridge", 1, max(base_alpha, 2.0), (0, 1, 2, 3, 4, 5, 10, 11)))
        candidates.append(("avg_iris_app_head_linear_ridge", 1, max(base_alpha, 2.0), (4, 5, 6, 7, 10, 11)))
        candidates.append(("fused_head_compact_linear_ridge", 1, max(base_alpha, 2.5), (4, 5, 6, 7, 8, 9, 10, 11)))
        candidates.append(("fused_head_linear_ridge", 1, max(base_alpha, 3.0), tuple(range(12))))

    has_test = len(trace.test_samples) >= 3
    if has_test:
        x_tst = np.asarray([s.features for s in trace.test_samples], dtype=np.float64)
        y_tst = np.asarray([[s.target_x, s.target_y] for s in trace.test_samples], dtype=np.float64)
    else:
        x_tst = np.empty((0, n_cols), dtype=np.float64)
        y_tst = np.empty((0, 2), dtype=np.float64)

    logo = LeaveOneGroupOut()
    model_results: list[dict[str, Any]] = []
    confound_warning = detect_head_target_confounding(x_cal, y_cal)

    def _summarize_model(name: str, cv_preds: np.ndarray, tst_preds: Optional[np.ndarray]) -> dict[str, Any]:
        cv_err_norm = np.linalg.norm(cv_preds - y_cal, axis=1)
        cv_err_px = np.linalg.norm(
            np.column_stack([(cv_preds[:, 0] - y_cal[:, 0]) * w_px, (cv_preds[:, 1] - y_cal[:, 1]) * h_px]),
            axis=1,
        )
        entry: dict[str, Any] = {
            "model": name,
            "cv_mean_norm": round(float(np.mean(cv_err_norm)), 4),
            "cv_mean_px": round(float(np.mean(cv_err_px)), 1),
            "cv_median_px": round(float(np.median(cv_err_px)), 1),
            "cv_p95_px": round(float(np.percentile(cv_err_px, 95)), 1),
            "cv_r2_x": round(float(r2_score(y_cal[:, 0], cv_preds[:, 0])), 3),
            "cv_r2_y": round(float(r2_score(y_cal[:, 1], cv_preds[:, 1])), 3),
        }
        if tst_preds is not None:
            tst_err_norm = np.linalg.norm(tst_preds - y_tst, axis=1)
            tst_err_px = np.linalg.norm(
                np.column_stack([(tst_preds[:, 0] - y_tst[:, 0]) * w_px, (tst_preds[:, 1] - y_tst[:, 1]) * h_px]),
                axis=1,
            )
            entry["unseen_mean_norm"] = round(float(np.mean(tst_err_norm)), 4)
            entry["unseen_mean_px"] = round(float(np.mean(tst_err_px)), 1)
            entry["unseen_median_px"] = round(float(np.median(tst_err_px)), 1)
            entry["unseen_r2_x"] = round(float(r2_score(y_tst[:, 0], tst_preds[:, 0])), 3)
            entry["unseen_r2_y"] = round(float(r2_score(y_tst[:, 1], tst_preds[:, 1])), 3)
        return entry

    for name, deg, alpha, indices in candidates:
        x_sub = x_cal[:, list(indices)]
        min_scale = np.array(
            [0.04 if idx >= 10 else (0.04 if idx in (8, 9) else (0.025 if idx in (6, 7) else 0.020)) for idx in indices],
            dtype=np.float64,
        )

        cv_preds = np.zeros_like(y_cal)
        for tr, te in logo.split(x_sub, y_cal, groups_cal):
            pipe = _fit_floored_pipeline(x_sub[tr], y_cal[tr], deg, alpha, min_scale)
            cv_preds[te] = pipe.predict(x_sub[te])
        cv_preds = np.clip(cv_preds, 0.0, 1.0)

        tst_preds: Optional[np.ndarray] = None
        if has_test:
            full_pipe = _fit_floored_pipeline(x_sub, y_cal, deg, alpha, min_scale)
            tst_preds = np.clip(full_pipe.predict(x_tst[:, list(indices)]), 0.0, 1.0)

        model_results.append(_summarize_model(name, cv_preds, tst_preds))

    if n_cols >= 6:
        hom_candidates: list[tuple[str, tuple[tuple[int, int], ...]]] = [
            ("homography_avg_iris", ((4, 5),)),
            ("homography_binocular_blend", ((0, 1), (2, 3), (4, 5))),
        ]
        for h_name, col_pairs in hom_candidates:
            cv_preds = np.zeros_like(y_cal)
            failed = False
            for tr, te in logo.split(x_cal, y_cal, groups_cal):
                mats = fit_homography_ensemble(x_cal[tr], y_cal[tr], groups_cal[tr], col_pairs)
                if mats is None:
                    failed = True
                    break
                cv_preds[te] = predict_homography_ensemble(x_cal[te], mats)
            if failed:
                continue
            cv_preds = np.clip(cv_preds, 0.0, 1.0)
            tst_preds = None
            if has_test:
                full_mats = fit_homography_ensemble(x_cal, y_cal, groups_cal, col_pairs)
                if full_mats is not None:
                    tst_preds = np.clip(predict_homography_ensemble(x_tst, full_mats), 0.0, 1.0)
            model_results.append(_summarize_model(h_name, cv_preds, tst_preds))

    if n_cols >= 10:
        blend_ridge_idx = list(range(10))
        blend_alpha = max(base_alpha, 2.5)
        blend_ms = np.array(
            [0.04 if idx in (8, 9) else (0.025 if idx in (6, 7) else 0.020) for idx in blend_ridge_idx],
            dtype=np.float64,
        )
        cv_preds = np.zeros_like(y_cal)
        failed = False
        for tr, te in logo.split(x_cal, y_cal, groups_cal):
            mats = fit_homography_ensemble(x_cal[tr], y_cal[tr], groups_cal[tr], ((4, 5),))
            if mats is None:
                failed = True
                break
            pipe = _fit_floored_pipeline(x_cal[tr][:, blend_ridge_idx], y_cal[tr], 1, blend_alpha, blend_ms)
            cv_preds[te] = 0.5 * predict_homography_ensemble(x_cal[te], mats) + 0.5 * pipe.predict(
                x_cal[te][:, blend_ridge_idx]
            )
        if not failed:
            cv_preds = np.clip(cv_preds, 0.0, 1.0)
            tst_preds = None
            if has_test:
                full_mats = fit_homography_ensemble(x_cal, y_cal, groups_cal, ((4, 5),))
                full_pipe = _fit_floored_pipeline(x_cal[:, blend_ridge_idx], y_cal, 1, blend_alpha, blend_ms)
                if full_mats is not None:
                    tst_preds = np.clip(
                        0.5 * predict_homography_ensemble(x_tst, full_mats)
                        + 0.5 * full_pipe.predict(x_tst[:, blend_ridge_idx]),
                        0.0,
                        1.0,
                    )
            model_results.append(_summarize_model("blend_homography_app_iris", cv_preds, tst_preds))

    return {
        "schema_version": trace.schema_version,
        "screen_px": [trace.screen_width_px, trace.screen_height_px],
        "calibration_samples": len(trace.calibration_samples),
        "test_samples": len(trace.test_samples),
        "head_confound_warning": confound_warning,
        "feature_correlations": correlations,
        "models": model_results,
    }


def make_synthetic_trace(seed: int = 123) -> CalibrationTrace:
    """Create a synthetic CalibrationTrace for smoke-testing the offline benchmark."""
    rng = np.random.default_rng(seed)

    def _sample_for(t_idx: int, nx: float, ny: float, ts: float) -> CalibrationSample:
        ix = 0.30 + 0.40 * nx + float(rng.normal(0, 0.005))
        iy = 0.32 + 0.36 * ny + float(rng.normal(0, 0.005))
        yaw = (0.5 - nx) * 0.45 + float(rng.normal(0, 0.01))
        pitch = (ny - 0.5) * 0.35 + float(rng.normal(0, 0.01))
        px = nx + float(rng.normal(0, 0.015))
        py = ny + float(rng.normal(0, 0.015))
        return CalibrationSample(
            target_index=t_idx,
            target_x=nx,
            target_y=ny,
            features=(ix, iy, ix, iy, ix, iy, yaw, pitch, px, py, 0.0, 0.0),
            timestamp=ts,
            confidence=0.9,
        )

    cal_samples = [
        _sample_for(t.index, t.norm_x, t.norm_y, float(t.index * 10 + i))
        for t in generate_nine_point_targets()
        for i in range(10)
    ]
    test_samples = [
        _sample_for(t.index, t.norm_x, t.norm_y, float(100 + t.index * 10 + i))
        for t in generate_five_point_test_targets()
        for i in range(6)
    ]
    return CalibrationTrace(
        schema_version=FEATURE_SCHEMA_VERSION,
        feature_names=FEATURE_NAMES,
        screen_width_px=1536,
        screen_height_px=864,
        calibration_samples=cal_samples,
        test_samples=test_samples,
        saved_at_utc="synthetic",
    )


def benchmark_cli_main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point for offline gaze evaluation on saved or synthetic traces."""
    parser = argparse.ArgumentParser(description="Evaluate gaze models on a saved CalibrationTrace.")
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("calibration/calibration_trace.json"),
        help="Path to calibration trace JSON.",
    )
    parser.add_argument("--synthetic", action="store_true", help="Run on a synthetic trace.")
    parser.add_argument("--alpha", type=float, default=4.0, help="Ridge regularization alpha.")
    parser.add_argument("--json", action="store_true", help="Print full JSON report.")
    args = parser.parse_args(argv)

    if args.synthetic:
        trace = make_synthetic_trace()
    else:
        trace = CalibrationTraceStore(args.trace).load()
        if trace is None:
            print(
                f"No compatible v3 trace found at '{args.trace}'. "
                "Run 9-point calibration + 5-point unseen test in EyeControl first, or pass --synthetic.",
                file=sys.stderr,
            )
            return 1

    report = evaluate_trace(trace, ridge_alpha=args.alpha)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(
        f"Trace: {report['calibration_samples']} cal samples, {report['test_samples']} unseen test samples "
        f"({report['screen_px'][0]}x{report['screen_px'][1]} px)"
    )
    if report.get("head_confound_warning"):
        print(f"Confounding note: {report['head_confound_warning']}")
    print("\nFeature correlations with screen target:")
    for fname, stats in report["feature_correlations"].items():
        print(
            f"  {fname:20s}  corr_x={stats['corr_x']:+.3f}  corr_y={stats['corr_y']:+.3f}  std={stats['std']:.5f}"
        )
    print("\nModel comparison:")
    for m in report["models"]:
        unseen = (
            f" | Unseen mean={m['unseen_mean_px']}px, med={m['unseen_median_px']}px, "
            f"R2=({m['unseen_r2_x']}, {m['unseen_r2_y']})"
            if "unseen_mean_px" in m
            else ""
        )
        print(
            f"  {m['model']:30s}  CV mean={m['cv_mean_px']}px (med={m['cv_median_px']}px, "
            f"R2=({m['cv_r2_x']}, {m['cv_r2_y']})){unseen}"
        )
    return 0
