"""Headless/offscreen smoke tests for AlertOverlay, StatusIndicatorPill, and DiagnosticsWindow."""

import os

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from pathlib import Path

from eyecontrol.app import EyeControlAppController
from eyecontrol.config.settings import CalibrationConfig, EyeControlSettings
from eyecontrol.core.events import (
    AlertEvent,
    AppMode,
    CalibrationSample,
    GazeZone,
    ScrollMode,
    TargetBounds,
    TargetCandidate,
    TrackingSample,
)
from eyecontrol.gaze.calibration import generate_nine_point_targets
from eyecontrol.gaze.estimator import GazeEstimator
from eyecontrol.ui.calibration import CalibrationWindow
from eyecontrol.ui.diagnostics import DiagnosticsWindow
from eyecontrol.ui.overlay import (
    AlertOverlay,
    GazeCursorOverlay,
    StatusIndicatorPill,
    TargetHighlightOverlay,
)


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
    screen = qapp.primaryScreen()
    if screen is not None:
        geo = screen.availableGeometry()
        assert overlay.y() <= geo.top() + 30
        assert abs(overlay.geometry().center().x() - geo.center().x()) <= 4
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
    win.update_intent_summary({"OPEN_CANDIDATE": 2, "BLINK": 1}, pending_nav_label="Switch Next")
    assert "Switch Next" in win._intent_stats_label.text()
    assert "Open:2" in win._intent_stats_label.text()
    win.close()


def test_gaze_cursor_overlay_and_calibration_window_smoke(qapp: QApplication) -> None:
    cursor = GazeCursorOverlay(radius_px=12)
    cursor.update_position(0.5, 0.5, confidence=0.9, calibrated=True, visible=True, snapped=True)
    assert cursor.isVisible()
    assert cursor._snapped is True
    cursor.update_position(0.5, 0.5, confidence=0.0, calibrated=True, visible=False)
    assert not cursor.isVisible()
    cursor.close()

    recentered_batches: list[list[CalibrationSample]] = []
    cal_win = CalibrationWindow(
        config=CalibrationConfig(samples_per_target=6, min_samples_per_target=4, settle_discard_s=0.0),
        min_confidence=0.5,
        on_completed=lambda _est, _rep: None,
        on_cancelled=lambda: None,
        on_recenter_completed=lambda samples: recentered_batches.append(samples),
    )
    assert len(cal_win.collector.targets) == 9
    assert cal_win.stage == "calibrate"
    cal_win.start_recenter_session()
    assert cal_win.stage == "recenter"
    assert len(cal_win.collector.targets) == 1
    assert cal_win.collector.current_target.norm_x == 0.5
    cal_win.close()

    highlight = TargetHighlightOverlay()
    good_target = TargetCandidate(
        target_id="uia:1:Button:Save",
        label="Save",
        control_type="Button",
        bounds=TargetBounds(100, 100, 220, 145),
        confidence=0.90,
        source="uia",
        is_actionable=True,
    )
    highlight.update_target(good_target, dwell_progress=1.0, eligible=True, visible=True)
    assert highlight.isVisible()

    # Low-confidence / non-actionable target hides highlight
    bad_target = TargetCandidate(
        target_id="uia:1:Pane:Bg",
        label="Bg",
        control_type="Pane",
        bounds=TargetBounds(0, 0, 1920, 1080),
        confidence=0.30,
        source="uia",
        is_actionable=False,
    )
    highlight.update_target(bad_target, dwell_progress=0.0, eligible=False, visible=True)
    assert not highlight.isVisible()
    highlight.close()


def test_app_controller_applies_calibration_and_suppresses_low_conf_pointer(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    settings = EyeControlSettings(
        calibration_path=str(tmp_path / "cal.json"),
        event_log_path=str(tmp_path / "events.jsonl"),
        min_tracking_confidence=0.6,
    )
    controller = EyeControlAppController(qapp, settings, show_video=False)

    targets = generate_nine_point_targets(margin_norm=0.10)
    cal_samples: list[CalibrationSample] = []
    for t in targets:
        for i in range(8):
            ix = 0.25 + 0.50 * t.norm_x
            iy = 0.25 + 0.50 * t.norm_y
            cal_samples.append(
                CalibrationSample(
                    target_index=t.index,
                    target_x=t.norm_x,
                    target_y=t.norm_y,
                    features=(ix, iy, ix, iy, ix, iy, 0.0, 0.0, t.norm_x, t.norm_y, 0.0, 0.0),
                    timestamp=float(i),
                    confidence=0.9,
                )
            )

    est, report = GazeEstimator.fit_and_evaluate(cal_samples, targets, 1536, 864)
    assert est is not None and report.quality_passed
    controller._cal_trace_store = controller._cal_trace_store.__class__(tmp_path / "trace.json")
    controller._on_calibration_completed(est, report)
    assert (tmp_path / "cal.json").exists()

    held_out = est.evaluate_held_out(cal_samples[:16], targets[:2], 1536, 864)
    controller._on_held_out_completed(held_out, cal_samples, cal_samples[:16], 1536, 864)
    assert (tmp_path / "trace.json").exists()
    assert "Unseen" in controller._diagnostics._calibration_label.text()

    # Quick 1-point recentering updates bias offset and saves cleanly
    recenter_samples = [
        CalibrationSample(
            target_index=0,
            target_x=0.5,
            target_y=0.5,
            features=(
                0.25 + 0.50 * 0.45,
                0.25 + 0.50 * 0.45,
                0.25 + 0.50 * 0.45,
                0.25 + 0.50 * 0.45,
                0.25 + 0.50 * 0.45,
                0.25 + 0.50 * 0.45,
                0.0,
                0.0,
                0.45,
                0.45,
                0.0,
                0.0,
            ),
            timestamp=1.0 + i,
            confidence=0.9,
        )
        for i in range(6)
    ]
    controller._on_recenter_completed(recenter_samples)
    assert controller._estimator is not None
    assert "1-pt offset" in controller._diagnostics._calibration_label.text()
    controller.reset_recenter_offset()
    assert controller._estimator.bias_offset == (0.0, 0.0)
    assert "1-pt offset" not in controller._diagnostics._calibration_label.text()

    # Excessive > max_recenter_offset_norm glance is safely rejected
    wild_samples = [
        CalibrationSample(
            target_index=0,
            target_x=0.5,
            target_y=0.5,
            features=(0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.0, 0.0, 0.85, 0.85, 0.0, 0.0),
            timestamp=10.0 + i,
            confidence=0.9,
        )
        for i in range(6)
    ]
    controller._on_recenter_completed(wild_samples)
    assert controller._estimator.bias_offset == (0.0, 0.0)

    # Disabling 1-pt re-center blocks re-centering cleanly for clean evaluation sessions
    controller.set_allow_recenter(False)
    assert not controller._diagnostics._recenter_btn.isEnabled()
    controller.start_recenter()
    controller._on_recenter_completed(recenter_samples)
    assert controller._estimator.bias_offset == (0.0, 0.0)
    controller.set_allow_recenter(True)
    assert controller._diagnostics._recenter_btn.isEnabled()

    # High-confidence frame updates calibrated gaze and renders preview cursor overlay
    hi = TrackingSample(
        timestamp=10.0,
        face_detected=True,
        confidence=0.9,
        eye_blink_left=0.05,
        eye_blink_right=0.05,
        gaze_x=0.5,
        gaze_y=0.5,
        gaze_valid=True,
        feature_vector=(0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.0, 0.0, 0.8, 0.8, 0.0, 0.0),
    )
    out = controller._apply_gaze_estimation_and_filter(hi)
    assert out.gaze_calibrated is True
    assert 0.7 <= out.gaze_x <= 0.9
    assert controller._gaze_cursor.isVisible()

    # Low-confidence frame suppresses cursor overlay
    lo = TrackingSample(
        timestamp=11.0,
        face_detected=True,
        confidence=0.25,
        eye_blink_left=0.05,
        eye_blink_right=0.05,
        gaze_x=0.5,
        gaze_y=0.5,
        gaze_valid=True,
        feature_vector=hi.feature_vector,
    )
    controller._apply_gaze_estimation_and_filter(lo)
    assert not controller._gaze_cursor.isVisible()

    controller.delete_calibration()
    assert not (tmp_path / "cal.json").exists()

    # Phase 3: target dwell + highlight + low-confidence suppression in controller
    controller._latest_candidate = TargetCandidate(
        target_id="uia:1:Button:Run",
        label="Run",
        control_type="Button",
        bounds=TargetBounds(200, 200, 320, 248),
        confidence=0.90,
        source="uia",
        is_actionable=True,
    )
    t_base = TrackingSample(
        timestamp=20.0,
        face_detected=True,
        confidence=0.9,
        eye_blink_left=0.05,
        eye_blink_right=0.05,
        gaze_x=0.5,
        gaze_y=0.5,
        gaze_valid=True,
    )
    s_before = controller._apply_target_resolution_and_dwell(t_base)
    assert s_before.has_eligible_target is False
    assert controller._target_highlight.isVisible()

    t_after = TrackingSample(
        timestamp=20.7,
        face_detected=True,
        confidence=0.9,
        eye_blink_left=0.05,
        eye_blink_right=0.05,
        gaze_x=0.5,
        gaze_y=0.5,
        gaze_valid=True,
    )
    s_after = controller._apply_target_resolution_and_dwell(t_after)
    assert s_after.has_eligible_target is True
    assert s_after.target_label == "Run"

    controller._overlay.close()
    controller._gaze_cursor.close()
    controller._target_highlight.close()
    controller._tile_overlay.close()
    controller._calibration_window.close()
    controller._pill.close()
    controller._diagnostics.close()


def test_tile_selector_overlay_and_trial_logging_non_activating(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    import json

    settings = EyeControlSettings(
        calibration_path=str(tmp_path / "cal.json"),
        event_log_path=str(tmp_path / "events.jsonl"),
        min_tracking_confidence=0.6,
    )
    controller = EyeControlAppController(qapp, settings, show_video=False)

    # Overlay flags must never steal focus or accept mouse input
    flags = controller._tile_overlay.windowFlags()
    assert flags & Qt.WindowType.WindowDoesNotAcceptFocus
    assert flags & Qt.WindowType.WindowTransparentForInput

    targets = [
        TargetCandidate(
            target_id=f"uia:99:Button:Action{i}:{120 + i * 80},120",
            label=f"Action {i}",
            control_type="Button",
            bounds=TargetBounds(120 + i * 80, 120, 190 + i * 80, 160),
            confidence=0.90,
            source="uia",
            is_actionable=True,
        )
        for i in range(7)
    ]
    intended = controller.start_tile_trial_with_targets(targets)
    assert intended is not None
    assert controller._tile_selector.active
    assert controller._tile_overlay.isVisible()

    # Hover region containing intended target, then complete a single blink -> region lock
    screen = controller._screen_phys_geometry()
    cx, cy = intended.bounds.center
    nx = max(0.05, min(0.95, (cx / screen[4] - screen[0]) / screen[2]))
    ny = max(0.05, min(0.95, (cy / screen[4] - screen[1]) / screen[3]))

    def _frame(ts: float, gx: float, gy: float, blink: float) -> TrackingSample:
        return TrackingSample(
            timestamp=ts,
            face_detected=True,
            confidence=0.92,
            eye_blink_left=blink,
            eye_blink_right=blink,
            gaze_x=gx,
            gaze_y=gy,
            gaze_valid=blink < 0.45,
        )

    controller._on_sample(_frame(1.00, nx, ny, 0.05), None)
    # Ordinary short 0.12s blink must do NOTHING in default Phase 3 long_blink mode
    controller._on_sample(_frame(1.10, nx, ny, 0.85), None)
    controller._on_sample(_frame(1.22, nx, ny, 0.05), None)
    controller._on_sample(_frame(2.10, nx, ny, 0.05), None)
    assert controller._tile_selector.locked_region is None

    # Deliberate 0.55s long blink (past 0.45s cooldown after ordinary blink expired at 2.10) locks region
    controller._on_sample(_frame(2.65, nx, ny, 0.85), None)
    controller._on_sample(_frame(3.20, nx, ny, 0.05), None)

    locked = controller._tile_selector.locked_region
    assert locked is not None
    controller._on_region_targets_ready(locked.index, targets)
    assert controller._tile_selector.snapshot().page_count == 2

    # Confirm tile in slot 0 with a second deliberate 0.55s long blink (past 0.45s cooldown)
    controller._on_sample(_frame(3.80, 0.16, 0.25, 0.05), None)
    controller._on_sample(_frame(3.90, 0.16, 0.25, 0.05), None)
    controller._on_sample(_frame(4.00, 0.16, 0.25, 0.85), None)
    controller._on_sample(_frame(4.55, 0.16, 0.25, 0.05), None)

    # Timed reading session + longer 1.50s pause/resume closure
    controller.toggle_reading_session(duration_s=10.0)
    assert controller._reading_monitor.active
    controller._on_sample(_frame(5.20, 0.50, 0.50, 0.90), None)
    controller._on_sample(_frame(6.80, 0.50, 0.50, 0.90), None)
    assert controller._state_machine.mode == AppMode.PAUSED
    controller._on_sample(_frame(7.00, 0.50, 0.50, 0.05), None)
    controller._on_sample(_frame(7.70, 0.50, 0.50, 0.90), None)
    controller._on_sample(_frame(9.30, 0.50, 0.50, 0.90), None)
    assert controller._state_machine.mode == AppMode.PREVIEW
    controller.toggle_reading_session()

    lines = [
        json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    trial_logs = [r for r in lines if r.get("type") == "tile_trial_result"]
    assert len(trial_logs) == 1
    assert trial_logs[0]["intended_target_id"] == intended.target_id
    assert trial_logs[0]["cancelled"] is False
    assert any(r.get("type") == "reading_false_activation" for r in lines)
    assert any(r.get("type") == "reading_session_summary" for r in lines)
    assert all(r.get("executed") is False for r in lines if r.get("type") == "alert")

    # Phase 4 release gate label updates live without unlocking OS execution
    gate_rep = controller.refresh_gate_status()
    assert gate_rep.confirmed_trials == 1
    assert gate_rep.all_gates_passed is False
    assert "PREVIEW LOCKED" in controller._diagnostics._gate_status_label.text()

    controller.set_tile_selector_enabled(False)
    assert not controller._tile_overlay.isVisible()

    controller._overlay.close()
    controller._gaze_cursor.close()
    controller._target_highlight.close()
    controller._tile_overlay.close()
    controller._calibration_window.close()
    controller._pill.close()
    controller._diagnostics.close()



