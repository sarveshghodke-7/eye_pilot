"""Blink onset/offset state machine with single/double-blink disambiguation."""

from __future__ import annotations

from enum import Enum, auto
from typing import Optional

from eyecontrol.config.settings import BlinkConfig
from eyecontrol.core.events import BlinkEvent, BlinkPattern


class _EyeClosureState(Enum):
    OPEN = auto()
    CLOSED = auto()


class BlinkDetector:
    """Detects deliberate single and double blinks using onset/offset hysteresis.

    - Multiple consecutive closed frames produce a single blink only after the eyes
      re-open within [min_blink_duration_s, max_blink_duration_s].
    - A single blink waits up to `double_blink_window_s` before emitting `SINGLE_BLINK`
      so a fast second blink resolves unambiguously as `DOUBLE_BLINK` without firing both.
    - Cooldown suppresses rapid re-triggers after an emitted blink event.
    """

    def __init__(self, config: BlinkConfig | None = None) -> None:
        self._cfg = config or BlinkConfig()
        self._state = _EyeClosureState.OPEN
        self._closed_started_at: Optional[float] = None
        self._peak_closed_score: float = 0.0
        self._pause_emitted_for_closure: bool = False
        self._pending_single: Optional[BlinkEvent] = None
        self._cooldown_until: float = 0.0
        self._suppress_motion_until: float = 0.0

    @property
    def is_closed(self) -> bool:
        """Return whether eyes are currently considered closed."""
        return self._state == _EyeClosureState.CLOSED

    @property
    def has_pending_single(self) -> bool:
        """Return whether a first blink is waiting for double-blink disambiguation."""
        return self._pending_single is not None

    def closure_duration_s(self, timestamp: float) -> float:
        if self._state != _EyeClosureState.CLOSED or self._closed_started_at is None:
            return 0.0
        return max(0.0, float(timestamp) - self._closed_started_at)

    def is_motion_suppressed(self, timestamp: float) -> bool:
        """Return True while blinking, resolving double-blink ambiguity, or recovering."""
        return (
            self._state == _EyeClosureState.CLOSED
            or self._pending_single is not None
            or timestamp < self._suppress_motion_until
        )

    def reset(self) -> None:
        """Clear all transient blink state (e.g. on face loss or pause)."""
        self._state = _EyeClosureState.OPEN
        self._closed_started_at = None
        self._peak_closed_score = 0.0
        self._pause_emitted_for_closure = False
        self._pending_single = None
        self._suppress_motion_until = 0.0

    def update(
        self,
        timestamp: float,
        eye_blink_left: float,
        eye_blink_right: float,
        tracking_ok: bool = True,
    ) -> Optional[BlinkEvent]:
        """Advance the blink state machine by one observation frame."""
        if not tracking_ok:
            self.reset()
            return None

        # Resolve a pending single blink once the ambiguity window elapses
        # while the eyes are open.
        emitted_pending: Optional[BlinkEvent] = None
        if (
            self._pending_single is not None
            and self._state == _EyeClosureState.OPEN
            and (timestamp - self._pending_single.timestamp) > self._cfg.double_blink_window_s
        ):
            emitted_pending = self._pending_single
            self._pending_single = None
            if self._cfg.confirm_gesture_mode != "long_blink":
                self._cooldown_until = timestamp + self._cfg.cooldown_s
            self._suppress_motion_until = timestamp + self._cfg.post_blink_suppress_s

        # Compute combined blink score using hysteresis thresholds.
        if self._cfg.require_both_eyes:
            closed_score = min(eye_blink_left, eye_blink_right)
            open_score = max(eye_blink_left, eye_blink_right)
        else:
            closed_score = (eye_blink_left + eye_blink_right) / 2.0
            open_score = closed_score

        if self._state == _EyeClosureState.OPEN:
            if closed_score >= self._cfg.close_threshold:
                if timestamp < self._cooldown_until:
                    return emitted_pending
                self._state = _EyeClosureState.CLOSED
                self._closed_started_at = timestamp
                self._peak_closed_score = closed_score
                self._pause_emitted_for_closure = False
            return emitted_pending

        self._peak_closed_score = max(self._peak_closed_score, closed_score)

        # Emit deliberate pause/resume gesture immediately once closure reaches pause_closure_min_s
        # so the user does not have to guess hold duration before reopening.
        if (
            self._closed_started_at is not None
            and not self._pause_emitted_for_closure
            and (timestamp - self._closed_started_at) >= self._cfg.pause_closure_min_s
        ):
            duration_s = timestamp - self._closed_started_at
            self._pause_emitted_for_closure = True
            self._pending_single = None
            self._cooldown_until = timestamp + self._cfg.cooldown_s
            self._suppress_motion_until = timestamp + self._cfg.post_blink_suppress_s
            confidence = min(1.0, max(0.6, (self._peak_closed_score + 1.0) / 2.0))
            return BlinkEvent(
                pattern=BlinkPattern.PAUSE_CLOSURE,
                timestamp=timestamp,
                confidence=confidence,
                duration_ms=duration_s * 1000.0,
                reason=f"Sustained eye closure ({duration_s:.2f}s >= {self._cfg.pause_closure_min_s:.2f}s)",
            )

        # Currently CLOSED: wait for eyes to return to open state.
        if open_score <= self._cfg.open_threshold:
            started_at = self._closed_started_at
            peak_score = self._peak_closed_score
            already_paused = self._pause_emitted_for_closure
            self._state = _EyeClosureState.OPEN
            self._closed_started_at = None
            self._peak_closed_score = 0.0
            self._pause_emitted_for_closure = False

            if started_at is None or already_paused:
                return emitted_pending

            duration_s = timestamp - started_at
            confidence = min(1.0, max(0.5, (peak_score + 1.0) / 2.0))
            duration_ms = duration_s * 1000.0

            # Deliberate long blink [long_blink_min_s, long_blink_max_s] confirms immediately on reopen.
            if self._cfg.long_blink_min_s <= duration_s <= self._cfg.long_blink_max_s:
                self._pending_single = None
                self._cooldown_until = timestamp + self._cfg.cooldown_s
                self._suppress_motion_until = timestamp + self._cfg.post_blink_suppress_s
                return BlinkEvent(
                    pattern=BlinkPattern.LONG_BLINK,
                    timestamp=timestamp,
                    confidence=confidence,
                    duration_ms=duration_ms,
                    reason=f"Deliberate long blink ({duration_s:.2f}s)",
                )

            ordinary_max = self._cfg.max_blink_duration_s
            if self._cfg.confirm_gesture_mode == "long_blink":
                ordinary_max = min(ordinary_max, max(self._cfg.min_blink_duration_s, self._cfg.long_blink_min_s - 1e-4))
            if not (self._cfg.min_blink_duration_s <= duration_s <= ordinary_max):
                # Too short (noise) or inside deadband between confirm and pause closure -> ignore.
                return emitted_pending

            if self._pending_single is not None:
                # Compare onset of the 2nd blink against 1st blink completion so a second blink
                # that starts inside the double-blink window still resolves cleanly as DOUBLE_BLINK.
                if (started_at - self._pending_single.timestamp) <= self._cfg.double_blink_window_s:
                    self._pending_single = None
                    self._cooldown_until = timestamp + self._cfg.cooldown_s
                    self._suppress_motion_until = timestamp + self._cfg.post_blink_suppress_s
                    return BlinkEvent(
                        pattern=BlinkPattern.DOUBLE_BLINK,
                        timestamp=timestamp,
                        confidence=confidence,
                        duration_ms=duration_ms,
                        reason="Two complete blinks within double-blink window",
                    )
                # Window expired during second closure: emit pending single first,
                # and treat this second blink as a fresh pending single.
                expired = self._pending_single
                self._pending_single = BlinkEvent(
                    pattern=BlinkPattern.SINGLE_BLINK,
                    timestamp=timestamp,
                    confidence=confidence,
                    duration_ms=duration_ms,
                    reason="Single deliberate blink (open-closed-open)",
                )
                return expired

            self._pending_single = BlinkEvent(
                pattern=BlinkPattern.SINGLE_BLINK,
                timestamp=timestamp,
                confidence=confidence,
                duration_ms=duration_ms,
                reason="Single deliberate blink (open-closed-open)",
            )
            self._suppress_motion_until = timestamp + self._cfg.post_blink_suppress_s
            return emitted_pending

        return emitted_pending

