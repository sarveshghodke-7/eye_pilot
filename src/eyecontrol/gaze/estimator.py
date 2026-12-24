"""Baseline and polynomial gaze regression with held-out target evaluation."""

from __future__ import annotations

import math
from typing import Any, Optional

import cv2
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from eyecontrol.config.settings import CalibrationConfig
from eyecontrol.core.events import (
    CalibrationReport,
    CalibrationSample,
    CalibrationTarget,
    CalibrationTargetMetrics,
    HeldOutEvaluationResult,
)


def _fit_floored_pipeline(
    x_sub: np.ndarray,
    y: np.ndarray,
    degree: int,
    alpha: float,
    min_scale: np.ndarray,
) -> Pipeline:
    """Fit StandardScaler (with minimum scale floor) -> [Poly] -> Ridge pipeline."""
    scaler = StandardScaler()
    scaler.fit(x_sub)
    scaler.scale_ = np.maximum(scaler.scale_, min_scale)
    scaler.var_ = scaler.scale_ ** 2

    x_scaled = scaler.transform(x_sub)
    steps: list[tuple[str, Any]] = [("scaler", scaler)]
    if degree > 1:
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        x_feat = poly.fit_transform(x_scaled)
        steps.append(("poly", poly))
    else:
        x_feat = x_scaled

    ridge = Ridge(alpha=alpha)
    ridge.fit(x_feat, y)
    steps.append(("ridge", ridge))
    return Pipeline(steps)


def fit_homography_ensemble(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    col_pairs: tuple[tuple[int, int], ...],
) -> Optional[list[tuple[tuple[int, int], np.ndarray]]]:
    """Fit per-target median planar homographies for one or more (ix, iy) eye pairs."""
    unique_groups = sorted({int(g) for g in groups})
    if len(unique_groups) < 4:
        return None
    dst = np.asarray([y[groups == g][0] for g in unique_groups], dtype=np.float32)

    matrices: list[tuple[tuple[int, int], np.ndarray]] = []
    for cx, cy in col_pairs:
        if max(cx, cy) >= x.shape[1]:
            return None
        src = np.asarray(
            [np.median(x[groups == g][:, (cx, cy)], axis=0) for g in unique_groups],
            dtype=np.float32,
        )
        mat, _ = cv2.findHomography(src, dst, method=0)
        if mat is None or mat.shape != (3, 3) or not np.all(np.isfinite(mat)):
            return None
        if abs(float(np.linalg.det(mat))) < 1e-10:
            return None
        matrices.append(((int(cx), int(cy)), np.asarray(mat, dtype=np.float64)))
    return matrices if matrices else None


def predict_homography_ensemble(
    x_full: np.ndarray,
    matrices: list[tuple[tuple[int, int], np.ndarray]],
) -> np.ndarray:
    """Predict normalized (x, y) coordinates by averaging one or more planar homographies."""
    accum = np.zeros((x_full.shape[0], 2), dtype=np.float64)
    ones = np.ones((x_full.shape[0], 1), dtype=np.float64)
    for (cx, cy), mat in matrices:
        pts = np.hstack([x_full[:, (cx, cy)], ones])
        hom = pts @ mat.T
        denom = hom[:, 2:3]
        safe_denom = np.where(
            np.abs(denom) >= 1e-4,
            denom,
            np.where(denom >= 0.0, 1e-4, -1e-4),
        )
        accum += hom[:, :2] / safe_denom
    return accum / float(len(matrices))


def detect_head_target_confounding(
    x: np.ndarray,
    y: np.ndarray,
    threshold: float = 0.72,
) -> str:
    """Detect whether calibration head yaw/pitch moved collinearly with screen targets."""
    if x.shape[1] < 12 or x.shape[0] < 6:
        return ""
    warnings: list[str] = []
    for label, feat_idx, tgt_idx in (("head_yaw", 10, 0), ("head_pitch", 11, 1)):
        col = x[:, feat_idx]
        tgt = y[:, tgt_idx]
        if float(np.std(col)) < 0.008 or float(np.std(tgt)) < 1e-4:
            continue
        corr = float(np.corrcoef(col, tgt)[0, 1])
        if math.isfinite(corr) and abs(corr) >= threshold:
            warnings.append(f"{label} r={corr:+.2f}")
    if not warnings:
        return ""
    return f"Head motion tracked targets ({', '.join(warnings)}); favoring pose-robust eye mapping."


def _make_empty_pipeline(degree: int, alpha: float) -> Pipeline:
    steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
    if degree > 1:
        steps.append(("poly", PolynomialFeatures(degree=degree, include_bias=False)))
    steps.append(("ridge", Ridge(alpha=alpha)))
    return Pipeline(steps)


def feature_min_scales(indices: tuple[int, ...] | list[int]) -> np.ndarray:
    """Minimum StandardScaler floors preventing low-variance feature noise amplification."""
    return np.array(
        [
            0.04 if idx >= 10 else (0.04 if idx in (8, 9) else (0.025 if idx in (6, 7) else 0.020))
            for idx in indices
        ],
        dtype=np.float64,
    )


def blend_candidate_alpha(config: CalibrationConfig) -> float:
    return max(max(0.5, float(config.ridge_alpha)), 2.5)


def build_ridge_candidate_specs(
    n_cols: int,
    config: CalibrationConfig,
    confound_warning: str = "",
    allow_appearance_candidates: bool = True,
    respect_fixed_model: bool = True,
) -> list[tuple[str, int, float, tuple[int, ...]]]:
    """Return enabled Ridge candidate specs matching CalibrationConfig and confounding checks."""
    base_alpha = max(0.5, float(config.ridge_alpha))
    iris_idx = tuple(range(min(6, n_cols)))
    all_specs: list[tuple[str, int, float, tuple[int, ...]]] = [
        ("iris_linear_ridge", 1, base_alpha, iris_idx),
    ]
    if n_cols >= 6:
        # Compact 2D average-iris quadratic (5 terms) captures upper/lower eyelid curvature without 27-term overfit.
        all_specs.append(("avg_iris_poly2_ridge", 2, max(0.8, base_alpha * 0.8), (4, 5)))
    if not confound_warning and allow_appearance_candidates:
        if n_cols >= 10:
            all_specs.append(("appearance_linear_ridge", 1, base_alpha, (6, 7, 8, 9)))
            all_specs.append(("appearance_iris_linear_ridge", 1, base_alpha, tuple(range(10))))
            all_specs.append(("fused_compact_linear_ridge", 1, base_alpha, (4, 5, 6, 7, 8, 9)))
        if n_cols >= 12:
            all_specs.append(("iris_head_linear_ridge", 1, max(base_alpha, 2.0), (0, 1, 2, 3, 4, 5, 10, 11)))
            all_specs.append(("avg_iris_app_head_linear_ridge", 1, max(base_alpha, 2.0), (4, 5, 6, 7, 10, 11)))
            all_specs.append(
                ("fused_head_compact_linear_ridge", 1, max(base_alpha, 2.5), (4, 5, 6, 7, 8, 9, 10, 11))
            )
            all_specs.append(("fused_head_linear_ridge", 1, max(base_alpha, 3.0), tuple(range(12))))
        elif n_cols > 6:
            all_specs.append(("iris_head_linear_ridge", 1, max(base_alpha, 3.0), tuple(range(n_cols))))

    fixed = config.fixed_model_name if respect_fixed_model else None
    if fixed:
        return [spec for spec in all_specs if spec[0] == fixed]
    return all_specs


def build_homography_candidate_specs(
    n_cols: int,
    config: CalibrationConfig,
    respect_fixed_model: bool = True,
) -> list[tuple[str, tuple[tuple[int, int], ...]]]:
    """Return enabled planar homography candidate specs matching CalibrationConfig."""
    if not config.enable_homography or n_cols < 6:
        return []
    specs: list[tuple[str, tuple[tuple[int, int], ...]]] = [
        ("homography_avg_iris", ((4, 5),)),
        ("homography_binocular_blend", ((0, 1), (2, 3), (4, 5))),
    ]
    fixed = config.fixed_model_name if respect_fixed_model else None
    if fixed:
        return [spec for spec in specs if spec[0] == fixed]
    return specs


def should_evaluate_blend_candidate(
    n_cols: int,
    config: CalibrationConfig,
    confound_warning: str = "",
    allow_appearance_candidates: bool = True,
    respect_fixed_model: bool = True,
) -> bool:
    """Return True when the 50/50 homography+appearance Ridge blend is eligible."""
    if not (not confound_warning and allow_appearance_candidates and config.enable_homography and n_cols >= 10):
        return False
    fixed = config.fixed_model_name if respect_fixed_model else None
    if fixed and fixed != "blend_homography_app_iris":
        return False
    return True


class GazeEstimator:
    """Maps normalized eye/head feature vectors to normalized [0..1] screen coordinates."""

    def __init__(
        self,
        degree: int = 1,
        alpha: float = 4.0,
        feature_indices: tuple[int, ...] = (0, 1, 2, 3, 4, 5),
        model_name: str = "iris_linear_ridge",
        report: Optional[CalibrationReport] = None,
    ) -> None:
        self._degree = degree
        self._alpha = alpha
        self._feature_indices = tuple(feature_indices)
        self._model_name = model_name
        self._pipeline: Optional[Pipeline] = None
        self._homographies: Optional[list[tuple[tuple[int, int], np.ndarray]]] = None
        self._edge_scale: tuple[float, float, float, float] = (1.0, 0.0, 1.0, 1.0)  # (sx, bx, sy_top, sy_bot)
        self._bias_offset: tuple[float, float] = (0.0, 0.0)
        self._report = report

    @property
    def bias_offset(self) -> tuple[float, float]:
        return self._bias_offset

    def set_bias_offset(self, offset_x: float, offset_y: float) -> tuple[float, float]:
        """Set bounded 1-point drift correction offset applied to raw predictions."""
        ox = max(-0.25, min(0.25, float(offset_x)))
        oy = max(-0.25, min(0.25, float(offset_y)))
        self._bias_offset = (ox, oy)
        return self._bias_offset

    def recenter_from_samples(
        self,
        feature_vectors: list[tuple[float, ...]],
        target_x: float = 0.5,
        target_y: float = 0.5,
        max_offset_norm: float = 0.14,
    ) -> Optional[tuple[float, float]]:
        """Update bias offset from steady gaze samples at a known screen point (default Center)."""
        if not self.is_fitted or not self._feature_indices or not feature_vectors:
            return None
        valid_rows = [
            vec
            for vec in feature_vectors
            if len(vec) > max(self._feature_indices)
            and all(math.isfinite(vec[i]) for i in self._feature_indices)
        ]
        if not valid_rows:
            return None
        raw = self._predict_batch_unadjusted(np.asarray(valid_rows, dtype=np.float64))
        if raw is None or len(raw) == 0:
            return None
        med_x = float(np.median(raw[:, 0]))
        med_y = float(np.median(raw[:, 1]))
        dx = target_x - med_x
        dy = target_y - med_y
        if max(abs(dx), abs(dy)) > max(0.03, float(max_offset_norm)):
            return None
        return self.set_bias_offset(dx, dy)

    @property
    def is_fitted(self) -> bool:
        return self._pipeline is not None or bool(self._homographies)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def feature_indices(self) -> tuple[int, ...]:
        return self._feature_indices

    @property
    def report(self) -> Optional[CalibrationReport]:
        return self._report

    @classmethod
    def fit_and_evaluate(
        cls,
        samples: list[CalibrationSample],
        targets: tuple[CalibrationTarget, ...],
        screen_width_px: int = 1536,
        screen_height_px: int = 864,
        config: CalibrationConfig | None = None,
        allow_appearance_candidates: bool = True,
    ) -> tuple[Optional["GazeEstimator"], CalibrationReport]:
        """Compare linear and polynomial Ridge models via leave-one-target-out CV."""
        cfg = config or CalibrationConfig()
        target_map = {t.index: t for t in targets}
        unique_groups = sorted({s.target_index for s in samples})

        if len(unique_groups) < 6 or len(samples) < len(unique_groups) * 2:
            report = CalibrationReport(
                model_name="none",
                sample_count=len(samples),
                target_count=len(unique_groups),
                mean_error_norm=1.0,
                median_error_norm=1.0,
                p95_error_norm=1.0,
                mean_error_px=float(max(screen_width_px, screen_height_px)),
                median_error_px=float(max(screen_width_px, screen_height_px)),
                screen_width_px=screen_width_px,
                screen_height_px=screen_height_px,
                quality_passed=False,
                rejection_reason=(
                    f"Insufficient calibration coverage ({len(unique_groups)} targets, {len(samples)} samples)."
                ),
            )
            return (None, report)

        x = np.asarray([s.features for s in samples], dtype=np.float64)
        y = np.asarray([[s.target_x, s.target_y] for s in samples], dtype=np.float64)
        groups = np.asarray([s.target_index for s in samples], dtype=np.int64)

        n_cols = x.shape[1]
        confound_warning = detect_head_target_confounding(
            x, y, threshold=cfg.head_confound_corr_threshold
        )
        candidates = build_ridge_candidate_specs(
            n_cols=n_cols,
            config=cfg,
            confound_warning=confound_warning,
            allow_appearance_candidates=allow_appearance_candidates,
            respect_fixed_model=True,
        )
        hom_candidates = build_homography_candidate_specs(
            n_cols=n_cols,
            config=cfg,
            respect_fixed_model=True,
        )
        use_blend = should_evaluate_blend_candidate(
            n_cols=n_cols,
            config=cfg,
            confound_warning=confound_warning,
            allow_appearance_candidates=allow_appearance_candidates,
            respect_fixed_model=True,
        )
        if not candidates and not hom_candidates and not use_blend:
            # Guard against an unavailable fixed_model_name (e.g. confounded or disabled homography)
            candidates = build_ridge_candidate_specs(
                n_cols=n_cols,
                config=cfg,
                confound_warning=confound_warning,
                allow_appearance_candidates=allow_appearance_candidates,
                respect_fixed_model=False,
            )[:1]

        logo = LeaveOneGroupOut()
        best_kind = "ridge"
        best_name = "iris_linear_ridge"
        best_deg = 1
        best_alpha = max(0.5, float(cfg.ridge_alpha))
        best_indices: tuple[int, ...] = tuple(range(min(6, n_cols)))
        best_col_pairs: tuple[tuple[int, int], ...] = ()
        best_preds: Optional[np.ndarray] = None
        best_mean_err = float("inf")

        for name, deg, alpha, indices in candidates:
            x_sub = x[:, list(indices)]
            min_scale = feature_min_scales(indices)

            preds = np.zeros_like(y)
            for train_idx, test_idx in logo.split(x_sub, y, groups):
                pipe = _fit_floored_pipeline(x_sub[train_idx], y[train_idx], deg, alpha, min_scale)
                preds[test_idx] = pipe.predict(x_sub[test_idx])

            clipped = np.clip(preds, 0.0, 1.0)
            errs = np.linalg.norm(clipped - y, axis=1)
            mean_err = float(np.mean(errs))
            if mean_err < best_mean_err:
                best_kind = "ridge"
                best_mean_err = mean_err
                best_name = name
                best_deg = deg
                best_alpha = alpha
                best_indices = indices
                best_col_pairs = ()
                best_preds = clipped

        for h_name, col_pairs in hom_candidates:
            preds = np.zeros_like(y)
            failed = False
            for train_idx, test_idx in logo.split(x, y, groups):
                mats = fit_homography_ensemble(x[train_idx], y[train_idx], groups[train_idx], col_pairs)
                if mats is None:
                    failed = True
                    break
                preds[test_idx] = predict_homography_ensemble(x[test_idx], mats)
            if failed:
                continue
            clipped = np.clip(preds, 0.0, 1.0)
            errs = np.linalg.norm(clipped - y, axis=1)
            mean_err = float(np.mean(errs))
            if mean_err < best_mean_err:
                best_kind = "homography"
                best_mean_err = mean_err
                best_name = h_name
                best_col_pairs = col_pairs
                best_indices = tuple(sorted({c for pair in col_pairs for c in pair}))
                best_preds = clipped

        # Evaluate 50/50 homography + appearance-iris Ridge blend when enabled & unconfounded
        if use_blend:
            blend_col_pairs: tuple[tuple[int, int], ...] = ((4, 5),)
            blend_ridge_idx = tuple(range(10))
            blend_alpha = blend_candidate_alpha(cfg)
            blend_ms = feature_min_scales(blend_ridge_idx)
            preds = np.zeros_like(y)
            failed = False
            for train_idx, test_idx in logo.split(x, y, groups):
                mats = fit_homography_ensemble(x[train_idx], y[train_idx], groups[train_idx], blend_col_pairs)
                if mats is None:
                    failed = True
                    break
                pipe = _fit_floored_pipeline(
                    x[train_idx][:, list(blend_ridge_idx)], y[train_idx], 1, blend_alpha, blend_ms
                )
                p_hom = predict_homography_ensemble(x[test_idx], mats)
                p_app = pipe.predict(x[test_idx][:, list(blend_ridge_idx)])
                preds[test_idx] = 0.5 * p_hom + 0.5 * p_app
            if not failed:
                clipped = np.clip(preds, 0.0, 1.0)
                errs = np.linalg.norm(clipped - y, axis=1)
                mean_err = float(np.mean(errs))
                if mean_err < best_mean_err:
                    best_kind = "blend"
                    best_mean_err = mean_err
                    best_name = "blend_homography_app_iris"
                    best_deg = 1
                    best_alpha = blend_alpha
                    best_col_pairs = blend_col_pairs
                    best_indices = blend_ridge_idx
                    best_preds = clipped

        assert best_preds is not None
        errs_norm = np.linalg.norm(best_preds - y, axis=1)
        px_diffs = np.column_stack(
            [
                (best_preds[:, 0] - y[:, 0]) * float(screen_width_px),
                (best_preds[:, 1] - y[:, 1]) * float(screen_height_px),
            ]
        )
        errs_px = np.linalg.norm(px_diffs, axis=1)

        per_target_metrics: list[CalibrationTargetMetrics] = []
        for g in unique_groups:
            mask = groups == g
            t = target_map.get(int(g))
            label = t.label if t is not None else f"Target-{g}"
            tx = t.norm_x if t is not None else float(y[mask, 0][0])
            ty = t.norm_y if t is not None else float(y[mask, 1][0])
            per_target_metrics.append(
                CalibrationTargetMetrics(
                    target_index=int(g),
                    label=label,
                    target_x=tx,
                    target_y=ty,
                    sample_count=int(np.sum(mask)),
                    mean_error_norm=round(float(np.mean(errs_norm[mask])), 4),
                    mean_error_px=round(float(np.mean(errs_px[mask])), 1),
                )
            )

        mean_norm = float(np.mean(errs_norm))
        median_norm = float(np.median(errs_norm))
        p95_norm = float(np.percentile(errs_norm, 95))
        mean_px = float(np.mean(errs_px))
        median_px = float(np.median(errs_px))

        quality_passed = mean_norm <= cfg.max_acceptable_mean_error_norm
        rejection_reason = ""
        if not quality_passed:
            rejection_reason = (
                f"Held-out mean error {mean_norm:.3f} ({mean_px:.0f} px) exceeds threshold "
                f"{cfg.max_acceptable_mean_error_norm:.3f}. Try steadier head/lighting and recalibrate."
            )

        report = CalibrationReport(
            model_name=best_name,
            sample_count=len(samples),
            target_count=len(unique_groups),
            mean_error_norm=round(mean_norm, 4),
            median_error_norm=round(median_norm, 4),
            p95_error_norm=round(p95_norm, 4),
            mean_error_px=round(mean_px, 1),
            median_error_px=round(median_px, 1),
            screen_width_px=screen_width_px,
            screen_height_px=screen_height_px,
            quality_passed=quality_passed,
            rejection_reason=rejection_reason,
            head_confound_warning=confound_warning,
            per_target=tuple(per_target_metrics),
        )

        if not quality_passed:
            return (None, report)

        if best_kind == "homography":
            final_mats = fit_homography_ensemble(x, y, groups, best_col_pairs)
            if final_mats is not None:
                est = cls(
                    degree=1,
                    alpha=0.0,
                    feature_indices=best_indices,
                    model_name=best_name,
                    report=report,
                )
                est._homographies = final_mats
                est._fit_asymmetric_edge_scale(x, y, groups)
                return (est, report)

        if best_kind == "blend":
            final_mats = fit_homography_ensemble(x, y, groups, best_col_pairs)
            min_scale_blend = feature_min_scales(best_indices)
            final_pipe = _fit_floored_pipeline(x[:, list(best_indices)], y, 1, best_alpha, min_scale_blend)
            if final_mats is not None:
                est = cls(
                    degree=1,
                    alpha=best_alpha,
                    feature_indices=best_indices,
                    model_name=best_name,
                    report=report,
                )
                est._homographies = final_mats
                est._pipeline = final_pipe
                est._fit_asymmetric_edge_scale(x, y, groups)
                return (est, report)

        x_best = x[:, list(best_indices)]
        min_scale_best = feature_min_scales(best_indices)

        final_pipe = _fit_floored_pipeline(x_best, y, best_deg, best_alpha, min_scale_best)
        est = cls(
            degree=best_deg,
            alpha=best_alpha,
            feature_indices=best_indices,
            model_name=best_name,
            report=report,
        )
        est._pipeline = final_pipe
        est._fit_asymmetric_edge_scale(x, y, groups)
        return (est, report)

    def _fit_asymmetric_edge_scale(self, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> None:
        """Fit bounded horizontal and upper/lower vertical reach scaling on target medians."""
        raw = self._predict_batch_unscaled(x)
        if raw is None or len(raw) == 0:
            return
        unique_g = sorted({int(g) for g in groups})
        if len(unique_g) < 6:
            return
        pm = np.asarray([np.median(raw[groups == g], axis=0) for g in unique_g], dtype=np.float64)
        ym = np.asarray([y[groups == g][0] for g in unique_g], dtype=np.float64)

        def _bounded_slope_intercept(px: np.ndarray, tx: np.ndarray) -> tuple[float, float]:
            if float(np.std(px)) < 0.05:
                return (1.0, 0.0)
            p_mean, t_mean = float(np.mean(px)), float(np.mean(tx))
            denom = float(np.sum((px - p_mean) ** 2))
            if denom < 1e-6:
                return (1.0, 0.0)
            slope = float(np.sum((px - p_mean) * (tx - t_mean)) / denom)
            slope = max(0.88, min(1.28, slope))
            return (slope, t_mean - slope * p_mean)

        sx, bx = _bounded_slope_intercept(pm[:, 0], ym[:, 0])
        top_mask = ym[:, 1] <= 0.52
        bot_mask = ym[:, 1] >= 0.48
        # Separate upper vs lower gain pinned cleanly through y=0.50 so top corners don't saturate early
        sy_top = 1.0
        sy_bot = 1.0
        if int(np.sum(top_mask)) >= 2:
            denom_t = float(np.sum((pm[top_mask, 1] - 0.5) ** 2))
            if denom_t > 1e-4:
                sy_top = max(0.90, min(1.32, float(np.sum((pm[top_mask, 1] - 0.5) * (ym[top_mask, 1] - 0.5)) / denom_t)))
        if int(np.sum(bot_mask)) >= 2:
            denom_b = float(np.sum((pm[bot_mask, 1] - 0.5) ** 2))
            if denom_b > 1e-4:
                sy_bot = max(0.90, min(1.32, float(np.sum((pm[bot_mask, 1] - 0.5) * (ym[bot_mask, 1] - 0.5)) / denom_b)))
        self._edge_scale = (sx, bx, sy_top, sy_bot)

    def _predict_batch_unscaled(self, x_full: np.ndarray) -> Optional[np.ndarray]:
        if self._homographies and self._pipeline is not None:
            p_hom = predict_homography_ensemble(x_full, self._homographies)
            p_pipe = self._pipeline.predict(x_full[:, list(self._feature_indices)])
            return 0.5 * p_hom + 0.5 * p_pipe
        if self._homographies:
            return predict_homography_ensemble(x_full, self._homographies)
        if self._pipeline is not None:
            return self._pipeline.predict(x_full[:, list(self._feature_indices)])
        return None

    def _predict_batch_unadjusted(self, x_full: np.ndarray) -> Optional[np.ndarray]:
        raw = self._predict_batch_unscaled(x_full)
        if raw is None:
            return None
        sx, bx, sy_top, sy_bot = self._edge_scale
        if (sx, bx, sy_top, sy_bot) == (1.0, 0.0, 1.0, 1.0):
            return raw
        out_x = sx * raw[:, 0] + bx
        dy = raw[:, 1] - 0.5
        out_y = np.where(dy < 0.0, 0.5 + sy_top * dy, 0.5 + sy_bot * dy)
        return np.column_stack([out_x, out_y])

    def _predict_batch_raw(self, x_full: np.ndarray) -> Optional[np.ndarray]:
        raw = self._predict_batch_unadjusted(x_full)
        if raw is None:
            return None
        ox, oy = self._bias_offset
        if ox != 0.0 or oy != 0.0:
            raw = raw + np.asarray([[ox, oy]], dtype=np.float64)
        return raw

    def evaluate_held_out(
        self,
        samples: list[CalibrationSample],
        targets: tuple[CalibrationTarget, ...],
        screen_width_px: int = 1536,
        screen_height_px: int = 864,
    ) -> HeldOutEvaluationResult:
        """Evaluate the fitted model on unseen held-out target samples."""
        if not self.is_fitted or not samples:
            return HeldOutEvaluationResult(
                model_name=self._model_name,
                sample_count=len(samples),
                target_count=0,
                mean_error_norm=1.0,
                median_error_norm=1.0,
                p95_error_norm=1.0,
                mean_error_px=float(max(screen_width_px, screen_height_px)),
                median_error_px=float(max(screen_width_px, screen_height_px)),
                r2_x=0.0,
                r2_y=0.0,
            )

        target_map = {t.index: t for t in targets}
        x_full = np.asarray([s.features for s in samples], dtype=np.float64)
        y = np.asarray([[s.target_x, s.target_y] for s in samples], dtype=np.float64)
        groups = np.asarray([s.target_index for s in samples], dtype=np.int64)

        raw_preds = self._predict_batch_raw(x_full)
        assert raw_preds is not None
        preds = np.clip(raw_preds, 0.0, 1.0)
        errs_norm = np.linalg.norm(preds - y, axis=1)
        px_diffs = np.column_stack(
            [
                (preds[:, 0] - y[:, 0]) * float(screen_width_px),
                (preds[:, 1] - y[:, 1]) * float(screen_height_px),
            ]
        )
        errs_px = np.linalg.norm(px_diffs, axis=1)

        r2_x = float(r2_score(y[:, 0], preds[:, 0])) if len(np.unique(y[:, 0])) > 1 else 0.0
        r2_y = float(r2_score(y[:, 1], preds[:, 1])) if len(np.unique(y[:, 1])) > 1 else 0.0

        unique_groups = sorted({int(g) for g in groups})
        per_target: list[CalibrationTargetMetrics] = []
        for g in unique_groups:
            mask = groups == g
            t = target_map.get(g)
            per_target.append(
                CalibrationTargetMetrics(
                    target_index=g,
                    label=t.label if t is not None else f"Test-{g}",
                    target_x=t.norm_x if t is not None else float(y[mask, 0][0]),
                    target_y=t.norm_y if t is not None else float(y[mask, 1][0]),
                    sample_count=int(np.sum(mask)),
                    mean_error_norm=round(float(np.mean(errs_norm[mask])), 4),
                    mean_error_px=round(float(np.mean(errs_px[mask])), 1),
                )
            )

        return HeldOutEvaluationResult(
            model_name=self._model_name,
            sample_count=len(samples),
            target_count=len(unique_groups),
            mean_error_norm=round(float(np.mean(errs_norm)), 4),
            median_error_norm=round(float(np.median(errs_norm)), 4),
            p95_error_norm=round(float(np.percentile(errs_norm, 95)), 4),
            mean_error_px=round(float(np.mean(errs_px)), 1),
            median_error_px=round(float(np.median(errs_px)), 1),
            r2_x=round(r2_x, 3),
            r2_y=round(r2_y, 3),
            per_target=tuple(per_target),
        )

    def predict(
        self,
        feature_vector: tuple[float, ...],
        base_confidence: float = 0.85,
    ) -> Optional[tuple[float, float, float]]:
        """Predict (norm_x, norm_y, confidence) or return None if unfit/invalid input."""
        if not self.is_fitted or not self._feature_indices:
            return None
        if len(feature_vector) <= max(self._feature_indices):
            return None
        if not all(math.isfinite(feature_vector[i]) for i in self._feature_indices):
            return None

        arr_full = np.asarray([feature_vector], dtype=np.float64)
        raw_batch = self._predict_batch_raw(arr_full)
        if raw_batch is None:
            return None
        pred = raw_batch[0]
        raw_x, raw_y = float(pred[0]), float(pred[1])
        if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
            return None

        # Softly decay confidence on border clamping without hiding the preview cursor.
        overshoot = max(0.0, -raw_x, raw_x - 1.0, -raw_y, raw_y - 1.0)
        conf = max(0.0, min(1.0, base_confidence * max(0.65, 1.0 - overshoot * 0.4)))
        clamped_x = max(0.0, min(1.0, raw_x))
        clamped_y = max(0.0, min(1.0, raw_y))
        return (clamped_x, clamped_y, conf)

    def to_payload(self) -> dict[str, Any]:
        """Serialize fitted estimator parameters to pure JSON-safe dicts/lists."""
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize an unfitted GazeEstimator.")
        if self._homographies and self._pipeline is not None:
            scaler: StandardScaler = self._pipeline.named_steps["scaler"]
            ridge: Ridge = self._pipeline.named_steps["ridge"]
            return {
                "estimator_type": "blend",
                "model_name": self._model_name,
                "degree": self._degree,
                "alpha": self._alpha,
                "feature_indices": list(self._feature_indices),
                "bias_offset": [self._bias_offset[0], self._bias_offset[1]],
                "edge_scale": list(self._edge_scale),
                "homographies": [
                    {"cols": [cx, cy], "matrix": mat.tolist()}
                    for (cx, cy), mat in self._homographies
                ],
                "n_features_in": int(scaler.n_features_in_),
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
                "ridge_coef": ridge.coef_.tolist(),
                "ridge_intercept": ridge.intercept_.tolist(),
            }
        if self._homographies:
            return {
                "estimator_type": "homography",
                "model_name": self._model_name,
                "feature_indices": list(self._feature_indices),
                "bias_offset": [self._bias_offset[0], self._bias_offset[1]],
                "edge_scale": list(self._edge_scale),
                "homographies": [
                    {"cols": [cx, cy], "matrix": mat.tolist()}
                    for (cx, cy), mat in self._homographies
                ],
            }
        assert self._pipeline is not None
        scaler: StandardScaler = self._pipeline.named_steps["scaler"]
        ridge: Ridge = self._pipeline.named_steps["ridge"]
        return {
            "estimator_type": "ridge",
            "model_name": self._model_name,
            "degree": self._degree,
            "alpha": self._alpha,
            "feature_indices": list(self._feature_indices),
            "bias_offset": [self._bias_offset[0], self._bias_offset[1]],
            "edge_scale": list(self._edge_scale),
            "n_features_in": int(scaler.n_features_in_),
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "ridge_coef": ridge.coef_.tolist(),
            "ridge_intercept": ridge.intercept_.tolist(),
        }

    @classmethod
    def from_payload(
        cls,
        payload: dict[str, Any],
        report: Optional[CalibrationReport] = None,
    ) -> "GazeEstimator":
        """Reconstruct a fitted GazeEstimator from JSON payload without pickle."""
        model_name = str(payload.get("model_name", report.model_name if report else "ridge"))
        raw_offset = payload.get("bias_offset", [0.0, 0.0])
        ox = float(raw_offset[0]) if len(raw_offset) >= 2 else 0.0
        oy = float(raw_offset[1]) if len(raw_offset) >= 2 else 0.0
        raw_scale = payload.get("edge_scale", [1.0, 0.0, 1.0, 1.0])
        edge_scale = (
            (float(raw_scale[0]), float(raw_scale[1]), float(raw_scale[2]), float(raw_scale[3]))
            if len(raw_scale) >= 4
            else (1.0, 0.0, 1.0, 1.0)
        )
        if payload.get("estimator_type") == "blend":
            raw_indices = payload.get("feature_indices", list(range(10)))
            feature_indices = tuple(int(i) for i in raw_indices)
            homographies = [
                (
                    (int(item["cols"][0]), int(item["cols"][1])),
                    np.asarray(item["matrix"], dtype=np.float64),
                )
                for item in payload["homographies"]
            ]
            degree = int(payload.get("degree", 1))
            alpha = float(payload.get("alpha", 2.5))
            n_features = int(payload["n_features_in"])
            pipe = _make_empty_pipeline(degree, alpha)
            scaler: StandardScaler = pipe.named_steps["scaler"]
            scaler.mean_ = np.asarray(payload["scaler_mean"], dtype=np.float64)
            scaler.scale_ = np.asarray(payload["scaler_scale"], dtype=np.float64)
            scaler.var_ = scaler.scale_ ** 2
            scaler.n_features_in_ = n_features
            scaler.n_samples_seen_ = 1
            ridge: Ridge = pipe.named_steps["ridge"]
            ridge.coef_ = np.asarray(payload["ridge_coef"], dtype=np.float64)
            ridge.intercept_ = np.asarray(payload["ridge_intercept"], dtype=np.float64)
            ridge.n_features_in_ = ridge.coef_.shape[1]
            est = cls(
                degree=degree,
                alpha=alpha,
                feature_indices=feature_indices,
                model_name=model_name,
                report=report,
            )
            est._homographies = homographies
            est._pipeline = pipe
            est._edge_scale = edge_scale
            est.set_bias_offset(ox, oy)
            return est
        if payload.get("estimator_type") == "homography" or "homographies" in payload:
            raw_indices = payload.get("feature_indices", [0, 1, 2, 3, 4, 5])
            feature_indices = tuple(int(i) for i in raw_indices)
            homographies = [
                (
                    (int(item["cols"][0]), int(item["cols"][1])),
                    np.asarray(item["matrix"], dtype=np.float64),
                )
                for item in payload["homographies"]
            ]
            est = cls(
                degree=1,
                alpha=0.0,
                feature_indices=feature_indices,
                model_name=model_name,
                report=report,
            )
            est._homographies = homographies
            est._edge_scale = edge_scale
            est.set_bias_offset(ox, oy)
            return est

        degree = int(payload["degree"])
        alpha = float(payload["alpha"])
        n_features = int(payload["n_features_in"])
        raw_indices = payload.get("feature_indices")
        feature_indices = (
            tuple(int(i) for i in raw_indices)
            if raw_indices is not None
            else tuple(range(int(payload.get("feature_count", n_features))))
        )

        pipe = _make_empty_pipeline(degree, alpha)
        scaler: StandardScaler = pipe.named_steps["scaler"]
        scaler.mean_ = np.asarray(payload["scaler_mean"], dtype=np.float64)
        scaler.scale_ = np.asarray(payload["scaler_scale"], dtype=np.float64)
        scaler.var_ = scaler.scale_ ** 2
        scaler.n_features_in_ = n_features
        scaler.n_samples_seen_ = 1

        if degree > 1:
            poly: PolynomialFeatures = pipe.named_steps["poly"]
            poly.fit(np.zeros((1, n_features), dtype=np.float64))

        ridge: Ridge = pipe.named_steps["ridge"]
        ridge.coef_ = np.asarray(payload["ridge_coef"], dtype=np.float64)
        ridge.intercept_ = np.asarray(payload["ridge_intercept"], dtype=np.float64)
        ridge.n_features_in_ = ridge.coef_.shape[1]

        est = cls(
            degree=degree,
            alpha=alpha,
            feature_indices=feature_indices,
            model_name=model_name,
            report=report,
        )
        est._pipeline = pipe
        est._edge_scale = edge_scale
        est.set_bias_offset(ox, oy)
        return est
