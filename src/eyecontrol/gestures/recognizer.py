"""Gaze zone and vertical movement intent recognition (independent of OS actions)."""

from __future__ import annotations

from collections import deque
from typing import Optional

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
    ) -> None:
        self._cfg = zone_config or GazeZoneConfig()
        self._scroll_mode = scroll_mode
        self._min_confidence = min_confidence

        self._current_zone: GazeZone = GazeZone.CENTER
        self._zone_entered_at: Optional[float] = None
        self._scroll_cooldown_until: float = 0.0
        self._nav_cooldown_until: float = 0.0
        self._zone_nav_needs_neutral: bool = False

        self._y_history: deque[tuple[float, float]] = deque(maxlen=64)
        self._movement_cooldown_until: float = 0.0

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

    def reset(self) -> None:
        """Reset dwell timers and movement history on face loss or mode change."""
        self._current_zone = GazeZone.CENTER
        self._zone_entered_at = None
        self._zone_nav_needs_neutral = False
        self._y_history.clear()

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
    ) -> list[IntentEvent]:
        """Produce zero or more IntentEvents for a tracking frame and optional blink."""
        if not sample.face_detected or sample.confidence < self._min_confidence:
            self.reset()
            return []

        intents: list[IntentEvent] = []

        # 1. Blink-driven intents take precedence over zone proposals when present.
        if blink_event is not None:
            if blink_event.pattern == BlinkPattern.DOUBLE_BLINK:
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

            if blink_event.pattern == BlinkPattern.SINGLE_BLINK:
                if sample.has_eligible_target and sample.target_label:
                    intents.append(
                        IntentEvent(
                            name="OPEN_CANDIDATE",
                            confidence=min(sample.confidence, blink_event.confidence),
                            timestamp=blink_event.timestamp,
                            source="single_blink_on_target",
                            reason=blink_event.reason,
                            target_id=sample.target_id,
                            target_label=sample.target_label,
                        )
                    )
                else:
                    intents.append(
                        IntentEvent(
                            name="BLINK",
                            confidence=min(sample.confidence, blink_event.confidence),
                            timestamp=blink_event.timestamp,
                            source="single_blink",
                            reason=blink_event.reason,
                        )
                    )
                return intents

        if not sample.gaze_valid:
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
        if zone in (GazeZone.LEFT, GazeZone.RIGHT):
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
                intents.append(
                    IntentEvent(
                        name=intent_name,
                        confidence=sample.confidence,
                        timestamp=sample.timestamp,
                        source="gaze_zone_nav",
                        reason=f"Sustained gaze in {zone.value} zone ({dwell:.2f}s)",
                    )
                )

        return intents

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

