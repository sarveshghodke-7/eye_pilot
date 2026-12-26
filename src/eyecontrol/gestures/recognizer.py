"""Gaze zone and vertical movement intent recognition (independent of OS actions)."""

from __future__ import annotations

from collections import deque
from typing import Literal, Optional

from eyecontrol.config.settings import GazeZoneConfig
from eyecontrol.core.events import (
    BlinkEvent,
    BlinkPattern,
    GazeZone,
    IntentEvent,
    ScrollMode,
    TrackingSample,
)


class GestureRecognizer:
    """Combines blink events and gaze coordinates into candidate IntentEvents."""

    def __init__(
        self,
        zone_config: GazeZoneConfig | None = None,
        scroll_mode: ScrollMode = ScrollMode.ZONE,
        min_confidence: float = 0.55,
        confirm_gesture_mode: Literal["long_blink", "single_blink"] = "single_blink",
    ) -> None:
        self._cfg = zone_config or GazeZoneConfig()
        self._scroll_mode = scroll_mode
        self._min_confidence = min_confidence
        self._confirm_gesture_mode = confirm_gesture_mode

        self._current_zone: GazeZone = GazeZone.CENTER
        self._zone_entered_at: Optional[float] = None
        self._scroll_cooldown_until: float = 0.0
        self._nav_cooldown_until: float = 0.0
        self._zone_nav_needs_neutral: bool = False

        self._y_history: deque[tuple[float, float]] = deque(maxlen=64)
        self._movement_cooldown_until: float = 0.0

        # Phase 4: latch eligible targets across blink/ambiguity window & track pending nav confirmation.
        self._latched_target: Optional[tuple[str, str, float]] = None
        self._pending_nav: Optional[tuple[str, float, float]] = None

    @property
    def scroll_mode(self) -> ScrollMode:
        return self._scroll_mode

    @scroll_mode.setter
    def scroll_mode(self, mode: ScrollMode) -> None:
        if mode != self._scroll_mode:
            self._scroll_mode = mode
            self._y_history.clear()

    @property
    def current_zone(self) -> GazeZone:
        return self._current_zone

    @property
    def pending_nav_label(self) -> Optional[str]:
        return self._pending_nav[0] if self._pending_nav is not None else None

    def reset(self) -> None:
        """Reset dwell timers and movement history on face loss or mode change."""
        self._current_zone = GazeZone.CENTER
        self._zone_entered_at = None
        self._zone_nav_needs_neutral = False
        self._y_history.clear()
        self._latched_target = None
        self._pending_nav = None

    def classify_zone(self, gaze_x: float, gaze_y: float) -> GazeZone:
        """Classify normalized gaze coordinate into screen zones with neutral hysteresis."""
        margin = self._cfg.neutral_margin

        # Apply hysteresis if already in a non-center zone so boundary jitter does not flap.
        if self._current_zone == GazeZone.TOP and gaze_y <= self._cfg.top_zone_max_y + margin:
            return GazeZone.TOP
        if self._current_zone == GazeZone.BOTTOM and gaze_y >= self._cfg.bottom_zone_min_y - margin:
            return GazeZone.BOTTOM
        if self._current_zone == GazeZone.LEFT and gaze_x <= self._cfg.left_zone_max_x + margin:
            return GazeZone.LEFT
        if self._current_zone == GazeZone.RIGHT and gaze_x >= self._cfg.right_zone_min_x - margin:
            return GazeZone.RIGHT

        if gaze_y <= self._cfg.top_zone_max_y:
            return GazeZone.TOP
        if gaze_y >= self._cfg.bottom_zone_min_y:
            return GazeZone.BOTTOM
        if gaze_x <= self._cfg.left_zone_max_x:
            return GazeZone.LEFT
        if gaze_x >= self._cfg.right_zone_min_x:
            return GazeZone.RIGHT
        return GazeZone.CENTER

    def process(
        self,
        sample: TrackingSample,
        blink_event: Optional[BlinkEvent] = None,
        suppress_motion_intents: bool = False,
    ) -> list[IntentEvent]:
        """Produce zero or more IntentEvents for a tracking frame and optional blink."""
        if not sample.face_detected or sample.confidence < self._min_confidence:
            self.reset()
            return []

        if self._pending_nav is not None and sample.timestamp > self._pending_nav[1]:
            self._pending_nav = None

        if sample.has_eligible_target and sample.target_label:
            self._latched_target = (sample.target_id, sample.target_label, sample.confidence)
        elif sample.gaze_valid and not suppress_motion_intents:
            self._latched_target = None

        intents: list[IntentEvent] = []

        # 1. Blink-driven intents take precedence over zone/movement proposals.
        if blink_event is not None:
            if blink_event.pattern == BlinkPattern.PAUSE_CLOSURE:
                self._latched_target = None
                self._pending_nav = None
                self._y_history.clear()
                return intents

            if blink_event.pattern == BlinkPattern.DOUBLE_BLINK:
                self._latched_target = None
                self._pending_nav = None
                self._y_history.clear()
                intents.append(
                    IntentEvent(
                        name="CLOSE_CANDIDATE",
                        confidence=min(sample.confidence, blink_event.confidence),
                        timestamp=blink_event.timestamp,
                        source="double_blink",
                        reason=blink_event.reason,
                        target_label=sample.active_window_title,
                    )
                )
                return intents

            if blink_event.pattern == BlinkPattern.LONG_BLINK:
                self._y_history.clear()
                intents.append(self._build_confirm_intent(sample, blink_event, "long_blink"))
                return intents

            if blink_event.pattern == BlinkPattern.SINGLE_BLINK:
                self._y_history.clear()
                if self._confirm_gesture_mode == "long_blink":
                    # Phase 3: ordinary single blinks must do nothing.
                    return intents
                intents.append(self._build_confirm_intent(sample, blink_event, "single_blink"))
                return intents

        if not sample.gaze_valid or suppress_motion_intents:
            self._y_history.clear()
            return intents

        # 2. Zone classification and dwell handling.
        zone = self.classify_zone(sample.gaze_x, sample.gaze_y)
        if zone != self._current_zone:
            self._current_zone = zone
            self._zone_entered_at = sample.timestamp
            if zone == GazeZone.CENTER:
                self._zone_nav_needs_neutral = False
                return intents

        dwell = 0.0 if self._zone_entered_at is None else (sample.timestamp - self._zone_entered_at)

        # Scroll zone mode
        if self._scroll_mode == ScrollMode.ZONE and zone in (GazeZone.TOP, GazeZone.BOTTOM):
            if dwell >= self._cfg.scroll_dwell_s and sample.timestamp >= self._scroll_cooldown_until:
                self._scroll_cooldown_until = sample.timestamp + self._cfg.scroll_cooldown_s
                intent_name = "SCROLL_UP_CANDIDATE" if zone == GazeZone.TOP else "SCROLL_DOWN_CANDIDATE"
                intents.append(
                    IntentEvent(
                        name=intent_name,
                        confidence=sample.confidence,
                        timestamp=sample.timestamp,
                        source="gaze_zone",
                        reason=f"Sustained gaze in {zone.value} zone ({dwell:.2f}s)",
                    )
                )
        # Vertical movement scroll mode
        elif self._scroll_mode == ScrollMode.MOVEMENT:
            movement_intent = self._check_vertical_movement(sample)
            if movement_intent is not None:
                intents.append(movement_intent)

        # Directional navigation (left / right zones) with neutral reset
        if zone in (GazeZone.LEFT, GazeZone.RIGHT) and not intents:
            if (
                not self._zone_nav_needs_neutral
                and dwell >= self._cfg.nav_dwell_s
                and sample.timestamp >= self._nav_cooldown_until
            ):
                self._nav_cooldown_until = sample.timestamp + self._cfg.nav_cooldown_s
                self._zone_nav_needs_neutral = True
                intent_name = (
                    "SWITCH_PREVIOUS_CANDIDATE" if zone == GazeZone.LEFT else "SWITCH_NEXT_CANDIDATE"
                )
                nav_label = "Switch Previous" if zone == GazeZone.LEFT else "Switch Next"
                self._pending_nav = (
                    nav_label,
                    sample.timestamp + self._cfg.nav_confirm_window_s,
                    sample.confidence,
                )
                intents.append(
                    IntentEvent(
                        name=intent_name,
                        confidence=sample.confidence,
                        timestamp=sample.timestamp,
                        source="gaze_zone_nav",
                        reason=f"Sustained gaze in {zone.value} zone ({dwell:.2f}s); blink to confirm",
                        target_label=nav_label,
                    )
                )

        return intents

    def _build_confirm_intent(
        self,
        sample: TrackingSample,
        blink_event: BlinkEvent,
        source_prefix: str,
    ) -> IntentEvent:
        target_info = (
            (sample.target_id, sample.target_label, sample.confidence)
            if (sample.has_eligible_target and sample.target_label)
            else self._latched_target
        )
        if target_info is not None:
            self._latched_target = None
            self._pending_nav = None
            return IntentEvent(
                name="OPEN_CANDIDATE",
                confidence=min(target_info[2], blink_event.confidence),
                timestamp=blink_event.timestamp,
                source=f"{source_prefix}_on_target",
                reason=blink_event.reason,
                target_id=target_info[0],
                target_label=target_info[1],
            )
        if self._pending_nav is not None:
            nav_label, _exp, nav_conf = self._pending_nav
            self._pending_nav = None
            return IntentEvent(
                name="CONFIRM_CANDIDATE",
                confidence=min(nav_conf, blink_event.confidence),
                timestamp=blink_event.timestamp,
                source=f"{source_prefix}_nav_confirm",
                reason=f"{source_prefix.replace('_', ' ').title()} confirmed pending {nav_label}",
                target_label=nav_label,
            )
        fallback_name = "LONG_BLINK_CONFIRM" if source_prefix == "long_blink" else "BLINK"
        return IntentEvent(
            name=fallback_name,
            confidence=min(sample.confidence, blink_event.confidence),
            timestamp=blink_event.timestamp,
            source=source_prefix,
            reason=blink_event.reason,
        )

    def _check_vertical_movement(self, sample: TrackingSample) -> Optional[IntentEvent]:
        """Detect rapid vertical gaze delta within the configured time window."""
        self._y_history.append((sample.timestamp, sample.gaze_y))
        cutoff = sample.timestamp - self._cfg.movement_window_s
        while self._y_history and self._y_history[0][0] < cutoff:
            self._y_history.popleft()

        if sample.timestamp < self._movement_cooldown_until or len(self._y_history) < 2:
            return None

        oldest_ts, oldest_y = self._y_history[0]
        delta_y = sample.gaze_y - oldest_y
        if abs(delta_y) < self._cfg.movement_delta_threshold:
            return None

        self._movement_cooldown_until = sample.timestamp + self._cfg.movement_cooldown_s
        self._y_history.clear()
        intent_name = "SCROLL_DOWN_CANDIDATE" if delta_y > 0 else "SCROLL_UP_CANDIDATE"
        return IntentEvent(
            name=intent_name,
            confidence=sample.confidence,
            timestamp=sample.timestamp,
            source="gaze_movement",
            reason=f"Vertical gaze delta {delta_y:+.2f} in {sample.timestamp - oldest_ts:.2f}s",
        )

