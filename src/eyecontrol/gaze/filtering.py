"""One Euro coordinate filter with dead zone, outlier spike damping, and face-loss hold."""

from __future__ import annotations

import math
from collections import deque
from statistics import median
from typing import Optional

from eyecontrol.config.settings import FilterConfig


def _smoothing_alpha(dt: float, cutoff: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
    return 1.0 / (1.0 + tau / max(1e-4, dt))


class OneEuroFilter1D:
    """1D adaptive One Euro low-pass filter."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.08,
        d_cutoff: float = 1.0,
    ) -> None:
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def update(self, timestamp: float, value: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = value
            self._dx_prev = 0.0
            self._t_prev = timestamp
            return value

        dt = timestamp - self._t_prev
        if dt <= 1e-5:
            return self._x_prev

        dx = (value - self._x_prev) / dt
        alpha_d = _smoothing_alpha(dt, self._d_cutoff)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        cutoff = self._min_cutoff + self._beta * abs(dx_hat)
        alpha = _smoothing_alpha(dt, cutoff)
        x_hat = alpha * value + (1.0 - alpha) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = timestamp
        return x_hat


class CoordinateFilter:
    """2D gaze smoother with sliding median, One Euro filter, and fixation-lock hysteresis."""

    def __init__(self, config: FilterConfig | None = None) -> None:
        self._cfg = config or FilterConfig()
        self._fx = OneEuroFilter1D(self._cfg.min_cutoff, self._cfg.beta, self._cfg.d_cutoff)
        self._fy = OneEuroFilter1D(self._cfg.min_cutoff, self._cfg.beta, self._cfg.d_cutoff)
        self._win_x: deque[float] = deque(maxlen=max(1, self._cfg.median_window))
        self._win_y: deque[float] = deque(maxlen=max(1, self._cfg.median_window))
        self._last_output: Optional[tuple[float, float]] = None
        self._last_valid_ts: Optional[float] = None
        self._pending_jump_count: int = 0
        self._fixation_locked: bool = False
        self._settle_count: int = 0
        self._unlock_count: int = 0
        self._recover_skip_remaining: int = 0

    @property
    def last_output(self) -> Optional[tuple[float, float]]:
        return self._last_output

    def reset(self) -> None:
        """Clear filter history so future tracking resumes cleanly without drift."""
        self._fx.reset()
        self._fy.reset()
        self._win_x.clear()
        self._win_y.clear()
        self._last_output = None
        self._last_valid_ts = None
        self._pending_jump_count = 0
        self._fixation_locked = False
        self._settle_count = 0
        self._unlock_count = 0
        self._recover_skip_remaining = 0

    def update(
        self,
        timestamp: float,
        x: float,
        y: float,
        valid: bool = True,
        hold_only: bool = False,
    ) -> Optional[tuple[float, float]]:
        """Filter one normalized coordinate or freeze cleanly during blinks/short face loss."""
        if not valid or not (math.isfinite(x) and math.isfinite(y)):
            hold_limit = self._cfg.blink_hold_s if hold_only else self._cfg.face_loss_hold_s
            if (
                self._last_output is not None
                and self._last_valid_ts is not None
                and (timestamp - self._last_valid_ts) <= hold_limit
            ):
                if hold_only:
                    self._recover_skip_remaining = max(
                        self._recover_skip_remaining, int(self._cfg.post_blink_settle_frames)
                    )
                return self._last_output
            self.reset()
            return None

        if hold_only:
            self._recover_skip_remaining = max(
                self._recover_skip_remaining, int(self._cfg.post_blink_settle_frames)
            )
            return self._last_output

        if self._recover_skip_remaining > 0 and self._last_output is not None:
            self._recover_skip_remaining -= 1
            self._last_valid_ts = timestamp
            return self._last_output

        cx = max(0.0, min(1.0, x))
        cy = max(0.0, min(1.0, y))
        self._last_valid_ts = timestamp

        if not self._cfg.enabled:
            self._last_output = (cx, cy)
            return self._last_output

        if self._last_output is not None:
            dist = math.hypot(cx - self._last_output[0], cy - self._last_output[1])
            # Reject single-frame outlier spikes; allow real saccades confirmed on >=2 consecutive frames.
            if dist > self._cfg.max_jump_norm and self._pending_jump_count == 0:
                self._pending_jump_count = 1
                return self._last_output
            self._pending_jump_count = 0

        self._win_x.append(cx)
        self._win_y.append(cy)
        mx = float(median(self._win_x))
        my = float(median(self._win_y))

        fx = max(0.0, min(1.0, self._fx.update(timestamp, mx)))
        fy = max(0.0, min(1.0, self._fy.update(timestamp, my)))

        if self._last_output is not None and self._cfg.dead_zone_norm > 0.0:
            step = math.hypot(fx - self._last_output[0], fy - self._last_output[1])
            med_dist = math.hypot(mx - self._last_output[0], my - self._last_output[1])

            if self._fixation_locked:
                if med_dist >= self._cfg.saccade_unlock_norm:
                    self._unlock_count += 1
                else:
                    self._unlock_count = 0

                if self._unlock_count < 2:
                    lock_dz = max(self._cfg.dead_zone_norm, self._cfg.fixation_radius_norm)
                    if med_dist < lock_dz:
                        return self._last_output
                    # Gentle centroid pull while locked so smooth slow drift works without jitter.
                    a = self._cfg.fixation_smoothing_alpha
                    lx = max(0.0, min(1.0, (1.0 - a) * self._last_output[0] + a * mx))
                    ly = max(0.0, min(1.0, (1.0 - a) * self._last_output[1] + a * my))
                    self._last_output = (lx, ly)
                    return self._last_output

                # Deliberate saccade confirmed: unlock cleanly
                self._fixation_locked = False
                self._settle_count = 0
                self._unlock_count = 0

            if step < self._cfg.dead_zone_norm:
                self._settle_count += 1
                if self._settle_count >= 3:
                    self._fixation_locked = True
                return self._last_output

            if self._cfg.fixation_radius_norm > 0.0 and step < self._cfg.fixation_radius_norm * 0.55:
                self._settle_count += 1
                if self._settle_count >= 4:
                    self._fixation_locked = True
            else:
                self._settle_count = 0

        self._last_output = (fx, fy)
        return self._last_output
