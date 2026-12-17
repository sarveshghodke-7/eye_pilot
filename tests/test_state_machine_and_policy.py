"""Unit tests for InteractionStateMachine, PreviewPolicy safety gate, and EventLogger."""

import json
from pathlib import Path

from eyecontrol.actions.preview import PreviewPolicy
from eyecontrol.config.settings import (
    ActionPolicyConfig,
    BlinkConfig,
    EyeControlSettings,
    GazeZoneConfig,
    load_settings,
)
from eyecontrol.core.events import AppMode, IntentEvent, TrackingSample
from eyecontrol.core.state_machine import InteractionStateMachine
from eyecontrol.logging.event_log import EventLogger


def _sample(
    ts: float,
    blink: float = 0.05,
    confidence: float = 0.9,
    face_detected: bool = True,
    gaze_x: float = 0.5,
    gaze_y: float = 0.5,
) -> TrackingSample:
    return TrackingSample(
        timestamp=ts,
        face_detected=face_detected,
        confidence=confidence,
        eye_blink_left=blink,
        eye_blink_right=blink,
        gaze_x=gaze_x,
        gaze_y=gaze_y,
    )


def test_preview_mode_blocks_execution_even_when_config_tampered(tmp_path: Path) -> None:
    tampered_cfg = tmp_path / "settings.json"
    tampered_cfg.write_text(
        json.dumps(
            {
                "policy": {
                    "initial_mode": "ENABLED",
                    "allow_execution_phase": False,
                    "move_os_cursor": True,
                    "allow_click": True,
                    "allow_scroll": True,
                    "allow_app_switch": True,
                    "allow_close_window": True,
                }
            }
        ),
        encoding="utf-8",
    )
    settings = load_settings(tampered_cfg)
    assert settings.policy.initial_mode == AppMode.PREVIEW
    assert not settings.policy.allow_click
    assert not settings.policy.allow_close_window

    sm = InteractionStateMachine(settings)
    assert sm.mode == AppMode.PREVIEW
    # Even explicit confirmation cannot switch to ENABLED while allow_execution_phase is False.
    assert sm.request_mode(AppMode.ENABLED, explicit_user_confirm=True) == AppMode.PREVIEW

    policy = PreviewPolicy(
        ActionPolicyConfig(
            allow_execution_phase=False,
            allow_click=True,
            allow_close_window=True,
        )
    )
    intent = IntentEvent(
        name="CLOSE_CANDIDATE",
        confidence=0.95,
        timestamp=1.0,
        source="double_blink",
        target_label="Editor",
    )
    assert not policy.can_execute(AppMode.PREVIEW, intent)
    assert not policy.can_execute(AppMode.ENABLED, intent)
    alert = policy.evaluate(AppMode.PREVIEW, intent)
    assert alert is not None
    assert alert.action_label == "Close Candidate"
    assert alert.executed is False
    assert alert.high_risk is True


def test_paused_and_error_states_block_all_intents_and_alerts() -> None:
    sm = InteractionStateMachine(
        EyeControlSettings(
            zones=GazeZoneConfig(scroll_dwell_s=0.1),
        )
    )
    policy = PreviewPolicy(sm._settings.policy)

    sm.pause()
    assert sm.mode == AppMode.PAUSED
    assert sm.process_sample(_sample(0.0, gaze_y=0.1)) == []
    assert sm.process_sample(_sample(0.5, gaze_y=0.1)) == []

    sm.set_error("Camera disconnected")
    assert sm.mode == AppMode.ERROR
    assert sm.process_sample(_sample(1.0, gaze_y=0.1)) == []
    assert sm.process_sample(_sample(1.5, gaze_y=0.1)) == []

    dummy_intent = IntentEvent(name="SCROLL_UP_CANDIDATE", confidence=0.9, timestamp=1.5, source="test")
    assert policy.evaluate(AppMode.PAUSED, dummy_intent) is None
    assert policy.evaluate(AppMode.ERROR, dummy_intent) is None


def test_low_confidence_and_face_loss_suppress_intents() -> None:
    sm = InteractionStateMachine(
        EyeControlSettings(
            blink=BlinkConfig(
                min_blink_duration_s=0.05,
                max_blink_duration_s=0.6,
                double_blink_window_s=0.4,
            ),
            zones=GazeZoneConfig(scroll_dwell_s=0.2),
            min_tracking_confidence=0.6,
        )
    )
    # Build up dwell in top zone, then lose confidence -> resets dwell
    assert sm.process_sample(_sample(0.0, gaze_y=0.1, confidence=0.9)) == []
    assert sm.process_sample(_sample(0.15, gaze_y=0.1, confidence=0.3)) == []
    # Next high-confidence frame starts dwell fresh, so 0.25s is only 0.0s dwell
    assert sm.process_sample(_sample(0.25, gaze_y=0.1, confidence=0.9)) == []
    # Face loss resets everything
    assert sm.process_sample(_sample(0.40, gaze_y=0.1, face_detected=False)) == []
    assert sm.process_sample(_sample(0.45, gaze_y=0.1, confidence=0.9)) == []


def test_event_logger_records_metadata_without_images(tmp_path: Path) -> None:
    log_file = tmp_path / "events.jsonl"
    logger = EventLogger(log_file)
    policy = PreviewPolicy()
    alert = policy.evaluate(
        AppMode.PREVIEW,
        IntentEvent(
            name="SCROLL_DOWN_CANDIDATE",
            confidence=0.88,
            timestamp=12.34,
            source="gaze_zone",
            reason="Sustained gaze in bottom zone",
        ),
    )
    assert alert is not None
    logger.log_alert(alert, AppMode.PREVIEW)
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["intent"] == "SCROLL_DOWN_CANDIDATE"
    assert payload["action_label"] == "Scroll Down"
    assert payload["executed"] is False
    assert "frame" not in payload
    assert "image" not in payload

