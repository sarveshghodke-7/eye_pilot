"""Dwell timer and confidence gating for desktop target candidate selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from eyecontrol.config.settings import TargetConfig
from eyecontrol.core.events import TargetCandidate


@dataclass(frozen=True)
class DwellState:
    """Current dwell progress and eligibility status for a hovered target."""

    candidate: Optional[TargetCandidate]
    progress: float  # [0.0, 1.0]
    eligible: bool


class TargetDwellTracker:
    """Requires sustained gaze dwell on a high-confidence, actionable target before eligibility."""

    def __init__(self, config: TargetConfig | None = None) -> None:
        self._cfg = config or TargetConfig()
        self._active_candidate: Optional[TargetCandidate] = None
        self._dwell_started_at: Optional[float] = None
        self._last_seen_at: Optional[float] = None

    def reset(self) -> None:
        """Clear active dwell timer (e.g. on face loss, pause, or mode exit)."""
        self._active_candidate = None
        self._dwell_started_at = None
        self._last_seen_at = None

    def update(
        self,
        timestamp: float,
        candidate: Optional[TargetCandidate],
        tracking_ok: bool = True,
        blink_active: bool = False,
    ) -> DwellState:
        """Advance dwell state for the currently resolved target candidate."""
        if not tracking_ok:
            self.reset()
            return DwellState(candidate=None, progress=0.0, eligible=False)

        if blink_active:
            if (
                self._active_candidate is not None
                and self._last_seen_at is not None
                and (timestamp - self._last_seen_at) <= self._cfg.blink_latch_s
            ):
                started = self._last_seen_at if self._dwell_started_at is None else self._dwell_started_at
                elapsed = max(0.0, self._last_seen_at - started)
                progress = min(1.0, elapsed / max(1e-4, self._cfg.dwell_s))
                return DwellState(
                    candidate=self._active_candidate,
                    progress=progress,
                    eligible=progress >= 1.0,
                )
            self.reset()
            return DwellState(candidate=None, progress=0.0, eligible=False)

        if candidate is None:
            if (
                self._active_candidate is not None
                and self._last_seen_at is not None
                and (timestamp - self._last_seen_at) <= self._cfg.grace_period_s
            ):
                # Hold briefly across momentary target resolution misses without advancing dwell.
                started = self._last_seen_at if self._dwell_started_at is None else self._dwell_started_at
                elapsed = max(0.0, self._last_seen_at - started)
                progress = min(1.0, elapsed / max(1e-4, self._cfg.dwell_s))
                return DwellState(
                    candidate=self._active_candidate,
                    progress=progress,
                    eligible=progress >= 1.0,
                )
            self.reset()
            return DwellState(candidate=None, progress=0.0, eligible=False)

        # Low-confidence or non-actionable targets never accumulate dwell eligibility.
        if (
            not candidate.is_actionable
            or candidate.confidence < self._cfg.min_target_confidence
        ):
            self.reset()
            return DwellState(candidate=candidate, progress=0.0, eligible=False)

        if (
            self._active_candidate is not None
            and self._active_candidate.target_id == candidate.target_id
            and self._dwell_started_at is not None
        ):
            self._active_candidate = candidate
            self._last_seen_at = timestamp
            elapsed = max(0.0, timestamp - self._dwell_started_at)
            progress = min(1.0, elapsed / max(1e-4, self._cfg.dwell_s))
            return DwellState(
                candidate=candidate,
                progress=progress,
                eligible=progress >= 1.0,
            )

        self._active_candidate = candidate
        self._dwell_started_at = timestamp
        self._last_seen_at = timestamp
        return DwellState(candidate=candidate, progress=0.0, eligible=False)
