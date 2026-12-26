"""Timed normal-reading session monitor logging false activations without storing video."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from eyecontrol.core.events import BlinkEvent, BlinkPattern, IntentEvent


@dataclass(frozen=True)
class ReadingSessionSummary:
    """Completed or stopped timed normal-reading evaluation summary."""

    session_id: int
    completed_full_duration: bool
    target_duration_s: float
    elapsed_s: float
    ordinary_blinks_observed: int
    false_activations: int
    false_by_intent: dict[str, int]

    def to_log_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "completed_full_duration": self.completed_full_duration,
            "target_duration_s": round(self.target_duration_s, 1),
            "elapsed_s": round(self.elapsed_s, 2),
            "ordinary_blinks_observed": self.ordinary_blinks_observed,
            "false_activations": self.false_activations,
            "false_by_intent": dict(self.false_by_intent),
        }


class ReadingSessionMonitor:
    """Tracks a timed normal-reading baseline to count accidental activations cleanly."""

    def __init__(self) -> None:
        self._active = False
        self._session_id = 0
        self._started_at: float = 0.0
        self._duration_s: float = 1800.0
        self._ordinary_blinks: int = 0
        self._false_activations: int = 0
        self._false_by_intent: dict[str, int] = {}
        self._last_summary: Optional[ReadingSessionSummary] = None

    @property
    def active(self) -> bool:
        return self._active

    @property
    def session_id(self) -> int:
        return self._session_id

    @property
    def last_summary(self) -> Optional[ReadingSessionSummary]:
        return self._last_summary

    def start(self, duration_s: float, started_at: float) -> int:
        self._session_id += 1
        self._active = True
        self._started_at = float(started_at)
        self._duration_s = max(5.0, float(duration_s))
        self._ordinary_blinks = 0
        self._false_activations = 0
        self._false_by_intent.clear()
        return self._session_id

    def stop(self, timestamp: float, completed: bool = False) -> Optional[ReadingSessionSummary]:
        if not self._active:
            return None
        elapsed = max(0.0, float(timestamp) - self._started_at)
        summary = ReadingSessionSummary(
            session_id=self._session_id,
            completed_full_duration=completed,
            target_duration_s=self._duration_s,
            elapsed_s=elapsed,
            ordinary_blinks_observed=self._ordinary_blinks,
            false_activations=self._false_activations,
            false_by_intent=dict(self._false_by_intent),
        )
        self._active = False
        self._last_summary = summary
        return summary

    def update(
        self,
        timestamp: float,
        blink_event: Optional[BlinkEvent] = None,
        intents: tuple[IntentEvent, ...] | list[IntentEvent] = (),
        pause_toggled: bool = False,
    ) -> tuple[list[dict[str, object]], Optional[ReadingSessionSummary]]:
        """Record any ordinary blinks and accidental activations; stop cleanly on timeout."""
        if not self._active:
            return ([], None)

        elapsed = max(0.0, float(timestamp) - self._started_at)
        remaining = max(0.0, self._duration_s - elapsed)

        if blink_event is not None and blink_event.pattern == BlinkPattern.SINGLE_BLINK:
            self._ordinary_blinks += 1

        events: list[IntentEvent] = list(intents)
        if pause_toggled:
            events.append(
                IntentEvent(
                    name="PAUSE_TOGGLED",
                    confidence=blink_event.confidence if blink_event is not None else 0.9,
                    timestamp=float(timestamp),
                    source="pause_closure",
                    reason=(blink_event.reason if blink_event is not None else "Sustained eye closure"),
                )
            )

        false_records: list[dict[str, object]] = []
        for intent in events:
            self._false_activations += 1
            self._false_by_intent[intent.name] = self._false_by_intent.get(intent.name, 0) + 1
            false_records.append(
                {
                    "session_id": self._session_id,
                    "elapsed_s": round(elapsed, 2),
                    "remaining_s": round(remaining, 2),
                    "intent": intent.name,
                    "confidence": round(intent.confidence, 4),
                    "reason": intent.reason,
                    "target_label": intent.target_label,
                    "false_activations_total": self._false_activations,
                    "ordinary_blinks_observed": self._ordinary_blinks,
                }
            )

        summary: Optional[ReadingSessionSummary] = None
        if elapsed >= self._duration_s:
            summary = self.stop(timestamp, completed=True)
        return (false_records, summary)

    @staticmethod
    def _fmt_mmss(seconds: float) -> str:
        secs = max(0, int(round(seconds)))
        return f"{secs // 60:02d}:{secs % 60:02d}"

    def status_text(self, timestamp: Optional[float] = None) -> str:
        if not self._active:
            if self._last_summary is None:
                return "Idle"
            s = self._last_summary
            tag = "Completed" if s.completed_full_duration else "Stopped"
            return (
                f"{tag} {self._fmt_mmss(s.elapsed_s)} | Blinks: {s.ordinary_blinks_observed} "
                f"| False: {s.false_activations}"
            )
        elapsed = 0.0 if timestamp is None else max(0.0, float(timestamp) - self._started_at)
        return (
            f"Reading {self._fmt_mmss(elapsed)}/{self._fmt_mmss(self._duration_s)} "
            f"| Blinks: {self._ordinary_blinks} | False: {self._false_activations}"
        )
