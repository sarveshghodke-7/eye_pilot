"""Headless/offscreen smoke tests for AlertOverlay, StatusIndicatorPill, and DiagnosticsWindow."""

import os

import pytest
from PySide6.QtWidgets import QApplication

from eyecontrol.core.events import AlertEvent, AppMode, GazeZone, ScrollMode, TrackingSample
from eyecontrol.ui.diagnostics import DiagnosticsWindow
from eyecontrol.ui.overlay import AlertOverlay, StatusIndicatorPill


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def test_alert_overlay_and_status_pill_render_without_focus(qapp: QApplication) -> None:
    overlay = AlertOverlay()
    pill = StatusIndicatorPill()
    pill.update_status(AppMode.PREVIEW, camera_active=False, face_detected=False)

    alert = AlertEvent(
        action_label="Scroll Down",
        intent_name="SCROLL_DOWN_CANDIDATE",
        confidence=0.91,
        timestamp=1.0,
        reason="Sustained gaze in bottom zone",
        executed=False,
    )
    shown = overlay.show_alert(alert, bypass_rate_limit=True)
    assert shown is True
    # Rate limiting suppresses an immediate second non-high-risk alert
    assert overlay.show_alert(alert) is False
    # High-risk alert bypasses rate limit by default
    high_risk = AlertEvent(
        action_label="Close Candidate",
        intent_name="CLOSE_CANDIDATE",
        confidence=0.95,
        timestamp=1.1,
        reason="Double blink",
        target_label="Notepad",
        high_risk=True,
        executed=False,
    )
    assert overlay.show_alert(high_risk) is True
    overlay.close()
    pill.close()


def test_diagnostics_window_updates_telemetry_and_alerts(qapp: QApplication) -> None:
    win = DiagnosticsWindow(
        initial_scroll_mode=ScrollMode.ZONE,
        emergency_shortcut="Ctrl+Alt+P",
        on_toggle_pause=lambda: None,
        on_scroll_mode_changed=lambda _m: None,
        on_simulate_target_changed=lambda _b: None,
        on_exit=lambda: None,
        show_video=False,
    )
    sample = TrackingSample(
        timestamp=2.0,
        face_detected=True,
        confidence=0.85,
        eye_blink_left=0.12,
        eye_blink_right=0.14,
        gaze_x=0.5,
        gaze_y=0.82,
        head_yaw_deg=1.5,
        head_pitch_deg=-2.0,
        head_roll_deg=0.3,
    )
    win.update_state(AppMode.PREVIEW, ScrollMode.ZONE, sample, GazeZone.BOTTOM)
    win.append_alert(
        AlertEvent(
            action_label="Scroll Down",
            intent_name="SCROLL_DOWN_CANDIDATE",
            confidence=0.85,
            timestamp=2.0,
            reason="Test",
        )
    )
    assert win._alert_list.count() == 1
    win.close()

