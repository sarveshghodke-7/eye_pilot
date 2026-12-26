"""Central PreviewPolicy / SafetyGate that blocks OS execution in Phase 0/1."""

from __future__ import annotations

from typing import Optional

from eyecontrol.config.settings import ActionPolicyConfig
from eyecontrol.core.events import AlertEvent, AppMode, IntentEvent

_ACTION_LABELS: dict[str, tuple[str, bool]] = {
    "BLINK": ("Single Blink", False),
    "LONG_BLINK_CONFIRM": ("Long Blink Confirm", False),
    "PAUSE_TOGGLED": ("Pause / Resume Closure", False),
    "OPEN_CANDIDATE": ("Open Candidate", False),
    "CLOSE_CANDIDATE": ("Close Candidate", True),
    "SCROLL_UP_CANDIDATE": ("Scroll Up", False),
    "SCROLL_DOWN_CANDIDATE": ("Scroll Down", False),
    "SWITCH_PREVIOUS_CANDIDATE": ("Switch Previous", False),
    "SWITCH_NEXT_CANDIDATE": ("Switch Next", False),
    "CONFIRM_CANDIDATE": ("Confirm Navigation", False),
    "TILE_REGION_SELECTED": ("Tile Region Locked", False),
    "TILE_PAGE_CHANGED": ("Tile Page Turned", False),
    "TILE_CONFIRMED": ("Tile Selected (Preview)", False),
    "TILE_CANCELLED": ("Tile Cancelled", False),
}


class PreviewPolicy:
    """Central safety gate converting IntentEvents into non-executing AlertEvents.

    In Phase 0/1 (and whenever mode != ENABLED or allow_execution_phase is False),
    this gate strictly prevents any OS execution and returns executed=False alerts.
    """

    def __init__(self, policy_config: ActionPolicyConfig | None = None) -> None:
        self._policy = policy_config or ActionPolicyConfig()

    def can_execute(self, mode: AppMode, intent: IntentEvent) -> bool:
        """Return whether an intent is permitted to trigger a real OS action.

        In Phase 0/1, real OS adapters do not exist and `allow_execution_phase` is False,
        so this always returns False unless explicitly enabled in a future phase.
        """
        if mode != AppMode.ENABLED:
            return False
        if not self._policy.allow_execution_phase:
            return False

        mapping = {
            "OPEN_CANDIDATE": self._policy.allow_click,
            "SCROLL_UP_CANDIDATE": self._policy.allow_scroll,
            "SCROLL_DOWN_CANDIDATE": self._policy.allow_scroll,
            "SWITCH_PREVIOUS_CANDIDATE": self._policy.allow_app_switch,
            "SWITCH_NEXT_CANDIDATE": self._policy.allow_app_switch,
            "CONFIRM_CANDIDATE": self._policy.allow_app_switch,
            "CLOSE_CANDIDATE": self._policy.allow_close_window,
        }
        return mapping.get(intent.name, False)

    def evaluate(self, mode: AppMode, intent: IntentEvent) -> Optional[AlertEvent]:
        """Translate an IntentEvent into a preview AlertEvent; never executes OS actions."""
        if mode in (AppMode.PAUSED, AppMode.ERROR, AppMode.CALIBRATION, AppMode.STARTING):
            return None

        label, high_risk = _ACTION_LABELS.get(intent.name, (intent.name.replace("_", " ").title(), False))

        # Phase 0/1 guarantee: never execute OS actions in PREVIEW (or when phase gate is closed).
        _ = self.can_execute(mode, intent)
        return AlertEvent(
            action_label=label,
            intent_name=intent.name,
            confidence=intent.confidence,
            timestamp=intent.timestamp,
            reason=intent.reason or intent.source,
            target_label=intent.target_label,
            high_risk=high_risk,
            executed=False,
        )

