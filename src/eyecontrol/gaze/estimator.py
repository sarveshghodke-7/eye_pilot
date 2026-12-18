"""Baseline and polynomial gaze regression with held-out target evaluation."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from eyecontrol.config.settings import CalibrationConfig
from eyecontrol.core.events import (
    CalibrationReport,
    CalibrationSample,
    CalibrationTarget,
    CalibrationTargetMetrics,
)


def _make_pipeline(degree: int, alpha: float) -> Pipeline:
    steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
    if degree > 1:
        steps.append(("poly", PolynomialFeatures(degree=degree, include_bias=False)))
    steps.append(("ridge", Ridge(alpha=alpha)))
    return Pipeline(steps)


class GazeEstimator:
    """Maps normalized eye/head feature vectors to normalized [0..1] screen coordinates."""

    def __init__(
        self,
        degree: int = 2,
        alpha: float = 1.5,
        report: Optional[CalibrationReport] = None,
    ) -> None:
        self._degree = degree
        self._alpha = alpha
        self._pipeline: Optional[Pipeline] = None
        self._report = report

    @property
    def is_fitted(self) -> bool:
        return self._pipeline is not None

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

        candidates = [
            ("linear_ridge", 1, cfg.ridge_alpha),
            ("polynomial_ridge_deg2", 2, cfg.ridge_alpha),
        ]

        logo = LeaveOneGroupOut()
        best_name = "linear_ridge"
        best_deg = 1
        best_preds: Optional[np.ndarray] = None
        best_mean_err = float("inf")

        for name, deg, alpha in candidates:
            preds = np.zeros_like(y)
            for train_idx, test_idx in logo.split(x, y, groups):
                pipe = _make_pipeline(deg, alpha)
                pipe.fit(x[train_idx], y[train_idx])
                preds[test_idx] = pipe.predict(x[test_idx])

            clipped = np.clip(preds, 0.0, 1.0)
            errs = np.linalg.norm(clipped - y, axis=1)
            mean_err = float(np.mean(errs))
            if mean_err < best_mean_err:
                best_mean_err = mean_err
                best_name = name
                best_deg = deg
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
            per_target=tuple(per_target_metrics),
        )

        if not quality_passed:
            return (None, report)

        final_pipe = _make_pipeline(best_deg, cfg.ridge_alpha)
        final_pipe.fit(x, y)
        est = cls(degree=best_deg, alpha=cfg.ridge_alpha, report=report)
        est._pipeline = final_pipe
        return (est, report)

    def predict(
        self,
        feature_vector: tuple[float, ...],
        base_confidence: float = 0.85,
    ) -> Optional[tuple[float, float, float]]:
        """Predict (norm_x, norm_y, confidence) or return None if unfit/invalid input."""
        if self._pipeline is None or not feature_vector:
            return None
        if not all(math.isfinite(v) for v in feature_vector):
            return None

        arr = np.asarray([feature_vector], dtype=np.float64)
        pred = self._pipeline.predict(arr)[0]
        raw_x, raw_y = float(pred[0]), float(pred[1])
        if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
            return None

        # Penalize confidence when predicting far outside [0, 1] display bounds.
        overshoot = max(0.0, -raw_x, raw_x - 1.0, -raw_y, raw_y - 1.0)
        conf = max(0.0, min(1.0, base_confidence * max(0.2, 1.0 - overshoot * 1.5)))
        clamped_x = max(0.0, min(1.0, raw_x))
        clamped_y = max(0.0, min(1.0, raw_y))
        return (clamped_x, clamped_y, conf)

    def to_payload(self) -> dict[str, Any]:
        """Serialize fitted sklearn Pipeline parameters to pure JSON-safe dicts/lists."""
        if self._pipeline is None:
            raise RuntimeError("Cannot serialize an unfitted GazeEstimator.")
        scaler: StandardScaler = self._pipeline.named_steps["scaler"]
        ridge: Ridge = self._pipeline.named_steps["ridge"]
        return {
            "degree": self._degree,
            "alpha": self._alpha,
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
        degree = int(payload["degree"])
        alpha = float(payload["alpha"])
        n_features = int(payload["n_features_in"])

        pipe = _make_pipeline(degree, alpha)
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

        est = cls(degree=degree, alpha=alpha, report=report)
        est._pipeline = pipe
        return est
