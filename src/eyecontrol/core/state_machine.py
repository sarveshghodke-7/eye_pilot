"""Interaction state machine enforcing modes, face-loss safety, and fail-closed rules."""

from __future__ import annotations

from typing import Optional

from eyecontrol.config.settings import EyeControlSettings
from eyecontrol.core.events import (
    AppMode,
    BlinkEvent,
    BlinkPattern,
    IntentEvent,
    ScrollMode,
    TrackingSample,
)
from eyecontrol.gestures.blink_detector import BlinkDetector
from eyecontrol.gestures.recognizer import GestureRecognizer


class InteractionStateMachine:
    """Central mode and perception-to-intent state machine.

    Ensures:
    - Phase 0/1 starts in PREVIEW (or transitions STARTING -> PREVIEW).
    - PAUSED / ERROR / CALIBRATION / STARTING never emit interaction intents.
    - Face loss or confidence below threshold resets transient gesture state and blocks intents.
    - Transitioning to ENABLED is rejected in Phase 0/1 unless policy explicitly allows it.
    """

    def __init__(self, settings: EyeControlSettings | None = None) -> None:
        self._settings = settings or EyeControlSettings()
        self._mode: AppMode = AppMode.PREVIEW
        if not self._settings.policy.allow_execution_phase:
            self._mode = AppMode.PREVIEW
        else:
            self._mode = self._settings.policy.initial_mode

        self._blink_detector = BlinkDetector(self._settings.blink)
        self._pause_detector = BlinkDetector(self._settings.blink)
        self._recognizer = GestureRecognizer(
            zone_config=self._settings.zones,
            scroll_mode=self._settings.scroll_mode,
            min_confidence=self._settings.min_tracking_confidence,
            confirm_gesture_mode=self._settings.blink.confirm_gesture_mode,
        )
        self._last_error: Optional[str] = None
        self._intent_counts: dict[str, int] = {}
        self._suppressed_frames: int = 0

    @property
    def mode(self) -> AppMode:
        return self._mode

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def scroll_mode(self) -> ScrollMode:
        return self._recognizer.scroll_mode

    @property
    def pending_nav_label(self) -> Optional[str]:
        return self._recognizer.pending_nav_label

    @property
    def intent_counts(self) -> dict[str, int]:
        return dict(self._intent_counts)

    @property
    def suppressed_frames(self) -> int:
        return self._suppressed_frames

    def set_scroll_mode(self, mode: ScrollMode) -> None:
        self._recognizer.scroll_mode = mode

    def pause(self) -> None:
        """Immediately enter PAUSED mode and clear transient gesture state."""
        if self._mode != AppMode.ERROR:
            self._mode = AppMode.PAUSED
        self._blink_detector.reset()
        self._recognizer.reset()

    def resume(self) -> None:
        """Resume from PAUSED into PREVIEW (Phase 0/1 safe mode)."""
        if self._mode == AppMode.PAUSED:
            self._mode = AppMode.PREVIEW
            self._blink_detector.reset()
            self._recognizer.reset()

    def set_error(self, message: str) -> None:
        """Fail closed into ERROR mode and clear transient state."""
        self._last_error = message
        self._mode = AppMode.ERROR
        self._blink_detector.reset()
        self._pause_detector.reset()
        self._recognizer.reset()

    def clear_error(self) -> None:
        """Recover from ERROR into PREVIEW."""
        self._last_error = None
        self._mode = AppMode.PREVIEW
        self._blink_detector.reset()
        self._pause_detector.reset()
        self._recognizer.reset()

    def request_mode(self, target_mode: AppMode, explicit_user_confirm: bool = False) -> AppMode:
        """Attempt a mode transition; fail closed if policy forbids ENABLED."""
        if target_mode == AppMode.ENABLED:
            if not self._settings.policy.allow_execution_phase or not explicit_user_confirm:
                # Phase 0/1: execution phase is disabled; stay in PREVIEW.
                self._mode = AppMode.PREVIEW
                return self._mode
        if target_mode in (AppMode.PAUSED, AppMode.CALIBRATION, AppMode.STARTING):
            self._blink_detector.reset()
            self._recognizer.reset()
        self._mode = target_mode
        return self._mode

    def process_sample(self, sample: TrackingSample) -> list[IntentEvent]:
        """Process one tracking sample through blink and gaze recognizers."""
        if self._mode in (AppMode.STARTING, AppMode.CALIBRATION, AppMode.PAUSED, AppMode.ERROR):
            self._blink_detector.reset()
            self._recognizer.reset()
            self._suppressed_frames += 1
            return []

        tracking_ok = sample.face_detected and sample.confidence >= self._settings.min_tracking_confidence
        if not tracking_ok:
            self._blink_detector.reset()
            self._recognizer.reset()
            self._suppressed_frames += 1
            return []

        blink_event = self._blink_detector.update(
            timestamp=sample.timestamp,
            eye_blink_left=sample.eye_blink_left,
            eye_blink_right=sample.eye_blink_right,
            tracking_ok=tracking_ok,
        )
        self._last_blink_event = blink_event
        suppress_motion = self._blink_detector.is_motion_suppressed(sample.timestamp)
        intents = self._recognizer.process(
            sample,
            blink_event=blink_event,
            suppress_motion_intents=suppress_motion,
        )
        for intent in intents:
            self._intent_counts[intent.name] = self._intent_counts.get(intent.name, 0) + 1
        return intents

    def poll_pause_closure(self, sample: TrackingSample) -> Optional[BlinkEvent]:
        """Watch only for deliberate long closure (pause_closure_min_s) to pause/resume safely."""
        if self._mode not in (AppMode.PREVIEW, AppMode.PAUSED):
            self._pause_detector.reset()
            return None
        tracking_ok = sample.face_detected and sample.confidence >= self._settings.min_tracking_confidence
        ev = self._pause_detector.update(
            timestamp=sample.timestamp,
            eye_blink_left=sample.eye_blink_left,
            eye_blink_right=sample.eye_blink_right,
            tracking_ok=tracking_ok,
        )
        if ev is not None and ev.pattern == BlinkPattern.PAUSE_CLOSURE:
            self._blink_detector.reset()
            self._recognizer.reset()
            return ev
        return None

    def poll_blink_for_preview(self, sample: TrackingSample) -> Optional[BlinkEvent]:
        """Evaluate safety gates and BlinkDetector when tile selector owns preview intents."""
        if self._mode in (AppMode.STARTING, AppMode.CALIBRATION, AppMode.PAUSED, AppMode.ERROR):
            self._blink_detector.reset()
            self._recognizer.reset()
            self._suppressed_frames += 1
            return None

        tracking_ok = sample.face_detected and sample.confidence >= self._settings.min_tracking_confidence
        if not tracking_ok:
            self._blink_detector.reset()
            self._recognizer.reset()
            self._suppressed_frames += 1
            return None

        self._recognizer.reset()
        return self._blink_detector.update(
            timestamp=sample.timestamp,
            eye_blink_left=sample.eye_blink_left,
            eye_blink_right=sample.eye_blink_right,
            tracking_ok=tracking_ok,
        )

    def record_external_intent(self, intent: IntentEvent) -> None:
        self._intent_counts[intent.name] = self._intent_counts.get(intent.name, 0) + 1

