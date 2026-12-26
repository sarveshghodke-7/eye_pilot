"""Timestamped JSONL event logger (strictly metadata-only, no raw video/frames)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eyecontrol.core.events import AlertEvent, AppMode


def configure_python_logging(level: str = "INFO") -> None:
    """Configure standard Python logging with concise console output."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


class EventLogger:
    """Writes non-sensitive event records (timestamps, labels, confidences) to JSONL."""

    def __init__(self, log_path: str | Path) -> None:
        self._path = Path(log_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("eyecontrol.events")

    @property
    def path(self) -> Path:
        return self._path

    def log_alert(self, alert: AlertEvent, mode: AppMode) -> None:
        """Record an AlertEvent without any raw frame or pixel data."""
        record: dict[str, Any] = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "mono_ts": round(alert.timestamp, 4),
            "type": "alert",
            "mode": mode.value,
            "intent": alert.intent_name,
            "action_label": alert.action_label,
            "confidence": round(alert.confidence, 4),
            "reason": alert.reason,
            "target_label": alert.target_label,
            "executed": alert.executed,
        }
        self._write_record(record)

    def log_status(self, event_type: str, mode: AppMode, detail: str = "") -> None:
        """Record lifecycle or error status transitions."""
        record: dict[str, Any] = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "type": event_type,
            "mode": mode.value,
            "detail": detail,
        }
        self._write_record(record)

    def log_tile_trial(self, mode: AppMode, outcome: dict[str, Any]) -> None:
        """Record a Phase 2 tile-selector prompt trial without storing screen imagery."""
        record: dict[str, Any] = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "type": "tile_trial_result",
            "mode": mode.value,
            **outcome,
        }
        self._write_record(record)

    def log_reading_false_activation(self, mode: AppMode, payload: dict[str, Any]) -> None:
        """Record an accidental activation during a timed normal-reading session."""
        record: dict[str, Any] = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "type": "reading_false_activation",
            "mode": mode.value,
            **payload,
        }
        self._write_record(record)

    def log_reading_session_summary(self, mode: AppMode, payload: dict[str, Any]) -> None:
        """Record summary metrics at end of a timed normal-reading baseline session."""
        record: dict[str, Any] = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "type": "reading_session_summary",
            "mode": mode.value,
            **payload,
        }
        self._write_record(record)

    def _write_record(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        self._logger.info("%s", line)

