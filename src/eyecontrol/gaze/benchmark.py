"""Offline gaze evaluation benchmark comparing feature sets on calibration & unseen traces."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut

from eyecontrol.config.settings import CalibrationConfig
from eyecontrol.core.events import CalibrationSample
from eyecontrol.gaze.calibration import (
    CalibrationTrace,
    CalibrationTraceStore,
    generate_five_point_test_targets,
    generate_nine_point_targets,
)
from eyecontrol.gaze.estimator import (
    _fit_floored_pipeline,
    blend_candidate_alpha,
    build_homography_candidate_specs,
    build_ridge_candidate_specs,
    detect_head_target_confounding,
    feature_min_scales,
    fit_homography_ensemble,
    predict_homography_ensemble,
    should_evaluate_blend_candidate,
)
from eyecontrol.vision.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or float(np.std(a)) < 1e-8 or float(np.std(b)) < 1e-8:
        return 0.0
    val = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if np.isnan(val) else round(val, 4)


def evaluate_trace(
    trace: CalibrationTrace,
    ridge_alpha: Optional[float] = None,
    config: Optional[CalibrationConfig] = None,
) -> dict[str, Any]:
    """Benchmark candidate gaze models and feature correlations using app-identical config."""
    cfg = config or CalibrationConfig()
    if ridge_alpha is not None:
        cfg = replace(cfg, ridge_alpha=float(ridge_alpha))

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
    confound_warning = detect_head_target_confounding(
        x_cal, y_cal, threshold=cfg.head_confound_corr_threshold
    )
    candidates = build_ridge_candidate_specs(
        n_cols=n_cols,
        config=cfg,
        confound_warning=confound_warning,
        allow_appearance_candidates=True,
        respect_fixed_model=False,
    )
    hom_candidates = build_homography_candidate_specs(
        n_cols=n_cols,
        config=cfg,
        respect_fixed_model=False,
    )
    use_blend = should_evaluate_blend_candidate(
        n_cols=n_cols,
        config=cfg,
        confound_warning=confound_warning,
        allow_appearance_candidates=True,
        respect_fixed_model=False,
    )

    has_test = len(trace.test_samples) >= 3
    if has_test:
        x_tst = np.asarray([s.features for s in trace.test_samples], dtype=np.float64)
        y_tst = np.asarray([[s.target_x, s.target_y] for s in trace.test_samples], dtype=np.float64)
    else:
        x_tst = np.empty((0, n_cols), dtype=np.float64)
        y_tst = np.empty((0, 2), dtype=np.float64)

    logo = LeaveOneGroupOut()
    model_results: list[dict[str, Any]] = []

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
            entry["unseen_p95_px"] = round(float(np.percentile(tst_err_px, 95)), 1)
            entry["unseen_r2_x"] = round(float(r2_score(y_tst[:, 0], tst_preds[:, 0])), 3)
            entry["unseen_r2_y"] = round(float(r2_score(y_tst[:, 1], tst_preds[:, 1])), 3)
        return entry

    for name, deg, alpha, indices in candidates:
        x_sub = x_cal[:, list(indices)]
        min_scale = feature_min_scales(indices)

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

    if use_blend:
        blend_ridge_idx = tuple(range(10))
        blend_alpha = blend_candidate_alpha(cfg)
        blend_ms = feature_min_scales(blend_ridge_idx)
        cv_preds = np.zeros_like(y_cal)
        failed = False
        for tr, te in logo.split(x_cal, y_cal, groups_cal):
            mats = fit_homography_ensemble(x_cal[tr], y_cal[tr], groups_cal[tr], ((4, 5),))
            if mats is None:
                failed = True
                break
            pipe = _fit_floored_pipeline(x_cal[tr][:, list(blend_ridge_idx)], y_cal[tr], 1, blend_alpha, blend_ms)
            cv_preds[te] = 0.5 * predict_homography_ensemble(x_cal[te], mats) + 0.5 * pipe.predict(
                x_cal[te][:, list(blend_ridge_idx)]
            )
        if not failed:
            cv_preds = np.clip(cv_preds, 0.0, 1.0)
            tst_preds = None
            if has_test:
                full_mats = fit_homography_ensemble(x_cal, y_cal, groups_cal, ((4, 5),))
                full_pipe = _fit_floored_pipeline(x_cal[:, list(blend_ridge_idx)], y_cal, 1, blend_alpha, blend_ms)
                if full_mats is not None:
                    tst_preds = np.clip(
                        0.5 * predict_homography_ensemble(x_tst, full_mats)
                        + 0.5 * full_pipe.predict(x_tst[:, list(blend_ridge_idx)]),
                        0.0,
                        1.0,
                    )
            model_results.append(_summarize_model("blend_homography_app_iris", cv_preds, tst_preds))

    return {
        "schema_version": trace.schema_version,
        "trace_path": trace.trace_path,
        "saved_at_utc": trace.saved_at_utc,
        "recenter_enabled": trace.recenter_enabled,
        "recenter_offset": [round(trace.recenter_offset[0], 4), round(trace.recenter_offset[1], 4)],
        "config": {
            "ridge_alpha": cfg.ridge_alpha,
            "head_confound_corr_threshold": cfg.head_confound_corr_threshold,
            "enable_homography": cfg.enable_homography,
            "fixed_model_name": cfg.fixed_model_name,
        },
        "screen_px": [trace.screen_width_px, trace.screen_height_px],
        "calibration_samples": len(trace.calibration_samples),
        "test_samples": len(trace.test_samples),
        "head_confound_warning": confound_warning,
        "feature_correlations": correlations,
        "models": model_results,
    }


def evaluate_traces(
    traces: list[CalibrationTrace],
    ridge_alpha: Optional[float] = None,
    config: Optional[CalibrationConfig] = None,
) -> dict[str, Any]:
    """Evaluate all traces and aggregate mean, median, p95, and worst session per model."""
    cfg = config or CalibrationConfig()
    if ridge_alpha is not None:
        cfg = replace(cfg, ridge_alpha=float(ridge_alpha))

    sessions = [evaluate_trace(t, config=cfg) for t in traces]
    by_model: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for idx, sess in enumerate(sessions):
        label = Path(sess["trace_path"]).name if sess.get("trace_path") else f"session_{idx + 1}"
        for m in sess["models"]:
            by_model.setdefault(m["model"], []).append((label, m))

    summary_by_model: list[dict[str, Any]] = []
    for model_name, entries in by_model.items():
        cv_means = [e["cv_mean_px"] for _, e in entries]
        cv_worst_idx = int(np.argmax(cv_means))
        unseen_entries = [(lbl, e) for lbl, e in entries if "unseen_mean_px" in e]
        row: dict[str, Any] = {
            "model": model_name,
            "sessions_evaluated": len(entries),
            "cv_mean_px": round(float(np.mean(cv_means)), 1),
            "cv_median_px": round(float(np.median(cv_means)), 1),
            "cv_p95_px": round(float(np.percentile(cv_means, 95)), 1),
            "cv_worst_session_px": round(float(cv_means[cv_worst_idx]), 1),
            "cv_worst_session_name": entries[cv_worst_idx][0],
        }
        if unseen_entries:
            u_means = [e["unseen_mean_px"] for _, e in unseen_entries]
            u_worst_idx = int(np.argmax(u_means))
            row["unseen_sessions"] = len(unseen_entries)
            row["unseen_mean_px"] = round(float(np.mean(u_means)), 1)
            row["unseen_median_px"] = round(float(np.median(u_means)), 1)
            row["unseen_p95_px"] = round(float(np.percentile(u_means, 95)), 1)
            row["unseen_worst_session_px"] = round(float(u_means[u_worst_idx]), 1)
            row["unseen_worst_session_name"] = unseen_entries[u_worst_idx][0]
        summary_by_model.append(row)

    summary_by_model.sort(key=lambda r: r.get("unseen_mean_px", r["cv_mean_px"]))
    return {
        "trace_count": len(traces),
        "config": {
            "ridge_alpha": cfg.ridge_alpha,
            "head_confound_corr_threshold": cfg.head_confound_corr_threshold,
            "enable_homography": cfg.enable_homography,
            "fixed_model_name": cfg.fixed_model_name,
        },
        "summary_by_model": summary_by_model,
        "sessions": sessions,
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


def _print_single_report(report: dict[str, Any]) -> None:
    print(
        f"Trace: {report['calibration_samples']} cal samples, {report['test_samples']} unseen test samples "
        f"({report['screen_px'][0]}x{report['screen_px'][1]} px) | alpha={report['config']['ridge_alpha']}"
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


def benchmark_cli_main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point for offline gaze evaluation on saved traces or synthetic data."""
    default_cfg = CalibrationConfig()
    parser = argparse.ArgumentParser(description="Evaluate gaze models across saved CalibrationTraces.")
    parser.add_argument(
        "--trace",
        type=Path,
        default=None,
        help="Optional single trace JSON file to evaluate.",
    )
    parser.add_argument(
        "--traces-dir",
        type=Path,
        default=Path("calibration/traces"),
        help="Directory of timestamped calibration traces (evaluated when --trace is omitted).",
    )
    parser.add_argument("--synthetic", action="store_true", help="Run on a synthetic trace.")
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help=f"Ridge regularization alpha override (defaults to app config {default_cfg.ridge_alpha}).",
    )
    parser.add_argument("--json", action="store_true", help="Print full JSON report.")
    args = parser.parse_args(argv)

    cfg = replace(default_cfg, ridge_alpha=float(args.alpha)) if args.alpha is not None else default_cfg

    if args.synthetic:
        report = evaluate_trace(make_synthetic_trace(), config=cfg)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print_single_report(report)
        return 0

    if args.trace is not None:
        trace = CalibrationTraceStore.load_file(args.trace)
        if trace is None:
            print(
                f"No compatible v{FEATURE_SCHEMA_VERSION} trace found at '{args.trace}'.",
                file=sys.stderr,
            )
            return 1
        report = evaluate_trace(trace, config=cfg)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print_single_report(report)
        return 0

    traces, skipped = CalibrationTraceStore.scan_directory(args.traces_dir)
    if not traces:
        skipped_note = f" (skipped {len(skipped)} incompatible/older schema file(s))" if skipped else ""
        print(
            f"No compatible v{FEATURE_SCHEMA_VERSION} traces found in '{args.traces_dir}'{skipped_note}. "
            "Run 9-point calibration + 5-point unseen test in EyeControl first, or pass --synthetic.",
            file=sys.stderr,
        )
        return 1

    multi = evaluate_traces(traces, config=cfg)
    if args.json:
        print(json.dumps(multi, indent=2))
        return 0

    skipped_note = f" (skipped {len(skipped)} incompatible/older schema file(s))" if skipped else ""
    print(
        f"Evaluated {multi['trace_count']} compatible v{FEATURE_SCHEMA_VERSION} session(s) in '{args.traces_dir}'"
        f"{skipped_note} | alpha={cfg.ridge_alpha} | fixed_app_model={cfg.fixed_model_name}"
    )
    for row in multi["summary_by_model"]:
        unseen_str = ""
        if "unseen_mean_px" in row:
            unseen_str = (
                f" | Unseen mean={row['unseen_mean_px']}px, med={row['unseen_median_px']}px, "
                f"p95={row['unseen_p95_px']}px, worst={row['unseen_worst_session_px']}px ({row['unseen_worst_session_name']})"
            )
        print(
            f"  {row['model']:30s} [{row['sessions_evaluated']}s]  "
            f"CV mean={row['cv_mean_px']}px, med={row['cv_median_px']}px, "
            f"p95={row['cv_p95_px']}px, worst={row['cv_worst_session_px']}px{unseen_str}"
        )
    return 0
