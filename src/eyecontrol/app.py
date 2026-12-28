"""Main EyeControl Phase 0/1 application entry point."""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon

from eyecontrol.actions.preview import PreviewPolicy
from eyecontrol.camera.source import CameraError, CameraSource
from eyecontrol.config.settings import EyeControlSettings, load_settings
from eyecontrol.core.events import (
    AppMode,
    BlinkEvent,
    CalibrationReport,
    HeldOutEvaluationResult,
    IntentEvent,
    ScrollMode,
    TargetBounds,
    TargetCandidate,
    TrackingSample,
)
from eyecontrol.core.gates import GateEvaluationReport, evaluate_gate_log
from eyecontrol.core.reading_session import ReadingSessionMonitor
from eyecontrol.core.state_machine import InteractionStateMachine
from eyecontrol.diagnostics_cli import print_diagnostics
from eyecontrol.gaze.calibration import (
    CalibrationSample,
    CalibrationStore,
    CalibrationTraceStore,
)
from eyecontrol.gaze.estimator import GazeEstimator
from eyecontrol.gaze.filtering import CoordinateFilter
from eyecontrol.logging.event_log import EventLogger, configure_python_logging
from eyecontrol.targets.dwell import DwellState, TargetDwellTracker
from eyecontrol.targets.probe import run_target_capability_probe
from eyecontrol.targets.resolver import TargetResolver, normalized_to_physical
from eyecontrol.targets.tile_selector import TileSelectorController
from eyecontrol.ui.calibration import CalibrationWindow
from eyecontrol.ui.diagnostics import DiagnosticsWindow
from eyecontrol.ui.overlay import (
    AlertOverlay,
    GazeCursorOverlay,
    StatusIndicatorPill,
    TargetHighlightOverlay,
)
from eyecontrol.ui.tile_overlay import TileSelectorOverlay
from eyecontrol.ui.tray import EyeControlTray
from eyecontrol.vision.appearance_gaze import (
    AppearanceGazeModel,
    AppearanceGazePrediction,
    download_appearance_gaze_model,
)
from eyecontrol.vision.face_tracker import (
    FaceTracker,
    FaceTrackerError,
    download_face_landmarker_model,
)
from eyecontrol.vision.features import FeatureExtractor, draw_debug_landmarks


class AppearanceWorker(QThread):
    """Asynchronous background worker running MobileNetV2 ONNX appearance gaze inference."""

    status_note = Signal(str, str)  # (event_type, message)

    def __init__(self, settings: EyeControlSettings) -> None:
        super().__init__()
        self._settings = settings
        self._running = True
        self._paused = False
        self._lock = threading.Lock()
        self._pending: Optional[tuple[np.ndarray, list[object], bool]] = None
        self._latest: Optional[tuple[float, AppearanceGazePrediction]] = None

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        if paused:
            self.clear()

    def clear(self) -> None:
        with self._lock:
            self._pending = None
            self._latest = None

    def submit_frame(
        self,
        frame_bgr: np.ndarray,
        landmarks: list[object],
        mirror_horizontal: bool,
    ) -> None:
        if self._paused or not self._running or not self._settings.appearance_gaze.enabled:
            return
        with self._lock:
            self._pending = (frame_bgr.copy(), list(landmarks), bool(mirror_horizontal))

    def get_latest(self, max_age_s: float = 1.0) -> Optional[AppearanceGazePrediction]:
        with self._lock:
            if self._latest is None:
                return None
            ts, pred = self._latest
        if (time.monotonic() - ts) > max_age_s:
            return None
        return pred

    def stop(self) -> None:
        self._running = False
        self.clear()

    def run(self) -> None:
        if not self._settings.appearance_gaze.enabled:
            return
        model = AppearanceGazeModel(self._settings.appearance_gaze)
        try:
            if not model.open():
                self.status_note.emit(
                    "appearance_model_unavailable",
                    f"ONNX gaze model missing or disabled at {self._settings.appearance_gaze.model_path}",
                )
                return
            self.status_note.emit(
                "appearance_model_ready",
                f"Loaded ONNX appearance gaze model {self._settings.appearance_gaze.model_path}",
            )
            interval_ms = max(
                10, int(getattr(self._settings.appearance_gaze, "inference_interval_ms", 30))
            )
            while self._running:
                if self._paused:
                    self.msleep(80)
                    continue
                with self._lock:
                    job = self._pending
                    self._pending = None
                if job is None:
                    self.msleep(15)
                    continue
                frame_bgr, landmarks, mirror_horizontal = job
                pred = model.predict_from_bgr(
                    frame_bgr, landmarks, mirror_horizontal=mirror_horizontal
                )
                if pred is not None and not self._paused:
                    with self._lock:
                        if self._latest is not None:
                            prev = self._latest[1]
                            delta = math.hypot(
                                pred.yaw_rad - prev.yaw_rad,
                                pred.pitch_rad - prev.pitch_rad,
                            )
                            # Velocity-adaptive EMA suppresses 4-deg bin flicker during fixation
                            # while keeping large saccades (> 8 deg) fast and responsive.
                            if delta < 0.07:
                                alpha = 0.25
                            elif delta > 0.14:
                                alpha = 0.72
                            else:
                                t = (delta - 0.07) / 0.07
                                alpha = 0.25 + t * (0.72 - 0.25)
                            yaw_deg = (1.0 - alpha) * prev.yaw_deg + alpha * pred.yaw_deg
                            pitch_deg = (1.0 - alpha) * prev.pitch_deg + alpha * pred.pitch_deg
                            pred = AppearanceGazePrediction(
                                pitch_deg=pitch_deg,
                                yaw_deg=yaw_deg,
                                pitch_rad=math.radians(pitch_deg),
                                yaw_rad=math.radians(yaw_deg),
                                confidence=pred.confidence,
                            )
                        self._latest = (time.monotonic(), pred)
                self.msleep(interval_ms)
        except Exception as exc:
            self.status_note.emit("appearance_model_error", f"{type(exc).__name__}: {exc}")
        finally:
            model.close()


class VisionWorker(QThread):
    """Background capture & MediaPipe inference thread (never touches OS actions or UI directly)."""

    sample_ready = Signal(object, object)  # (TrackingSample, Optional[np.ndarray])
    fatal_error = Signal(str)

    def __init__(
        self,
        settings: EyeControlSettings,
        appearance_worker: Optional[AppearanceWorker] = None,
    ) -> None:
        super().__init__()
        self._settings = settings
        self._appearance_worker = appearance_worker
        self._running = True
        self._paused = False
        self._emit_debug_frame = True
        self._mirror_horizontal = settings.camera.mirror_horizontal

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def set_emit_debug_frame(self, enabled: bool) -> None:
        self._emit_debug_frame = enabled

    def set_mirror_horizontal(self, enabled: bool) -> None:
        self._mirror_horizontal = bool(enabled)

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        camera = CameraSource(self._settings.camera)
        tracker = FaceTracker(
            model_path=self._settings.model_path,
            min_confidence=self._settings.min_tracking_confidence,
        )
        extractor = FeatureExtractor(mirror_horizontal=self._mirror_horizontal)

        try:
            camera.open()
            tracker.open()
        except (CameraError, FaceTrackerError) as exc:
            self.fatal_error.emit(str(exc))
            tracker.close()
            camera.close()
            return

        try:
            while self._running:
                if self._paused:
                    self.msleep(80)
                    continue
                try:
                    pkt = camera.read()
                except CameraError as exc:
                    self.fatal_error.emit(str(exc))
                    break

                if pkt is None:
                    self.msleep(10)
                    continue

                extractor.mirror_horizontal = self._mirror_horizontal
                obs = tracker.process_bgr(pkt.frame_bgr, pkt.timestamp, pkt.timestamp_ms)
                appearance_pred: Optional[AppearanceGazePrediction] = None
                if self._appearance_worker is not None:
                    if obs.face_detected and obs.landmarks:
                        self._appearance_worker.submit_frame(
                            pkt.frame_bgr, obs.landmarks, self._mirror_horizontal
                        )
                        appearance_pred = self._appearance_worker.get_latest()
                    else:
                        self._appearance_worker.clear()
                sample = extractor.extract(obs, appearance_pred=appearance_pred)
                debug_frame: Optional[np.ndarray] = (
                    draw_debug_landmarks(
                        pkt.frame_bgr, obs, mirror_horizontal=self._mirror_horizontal
                    )
                    if self._emit_debug_frame
                    else None
                )
                self.sample_ready.emit(sample, debug_frame)
                self.msleep(5)
        finally:
            tracker.close()
            camera.close()


class TargetWorker(QThread):
    """Throttled background Windows UIA / geometry target lookup and region enumeration thread."""

    target_resolved = Signal(object)  # Optional[TargetCandidate]
    region_targets_ready = Signal(int, object)  # (region_index, list[TargetCandidate])
    trial_pool_ready = Signal(object)  # list[TargetCandidate]

    def __init__(self, settings: EyeControlSettings) -> None:
        super().__init__()
        self._settings = settings
        self._running = True
        self._lock = threading.Lock()
        self._pending: Optional[tuple[int, int, int, int]] = None
        self._pending_region: Optional[tuple[int, TargetBounds, int, int]] = None
        self._pending_trial_pool: Optional[tuple[TargetBounds, int, int]] = None
        self._last_probe_ts: float = 0.0

    def request_lookup(self, phys_x: int, phys_y: int, screen_w: int, screen_h: int) -> None:
        with self._lock:
            self._pending = (phys_x, phys_y, screen_w, screen_h)

    def request_region_enum(
        self,
        region_index: int,
        region_bounds: TargetBounds,
        screen_w: int,
        screen_h: int,
    ) -> None:
        with self._lock:
            self._pending_region = (int(region_index), region_bounds, int(screen_w), int(screen_h))

    def request_trial_pool_enum(
        self,
        screen_bounds: TargetBounds,
        screen_w: int,
        screen_h: int,
    ) -> None:
        with self._lock:
            self._pending_trial_pool = (screen_bounds, int(screen_w), int(screen_h))

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        resolver = TargetResolver(self._settings.targets)
        interval_s = self._settings.targets.probe_interval_ms / 1000.0
        max_scan = int(self._settings.tile_selector.max_region_scan_nodes)
        while self._running:
            with self._lock:
                trial_req = self._pending_trial_pool
                self._pending_trial_pool = None
                region_req = self._pending_region
                self._pending_region = None

            if trial_req is not None:
                cands = resolver.enumerate_region(
                    trial_req[0],
                    screen_width_px=trial_req[1],
                    screen_height_px=trial_req[2],
                    max_scan=max(max_scan, 380),
                )
                self.trial_pool_ready.emit(cands)
                continue

            if region_req is not None:
                cands = resolver.enumerate_region(
                    region_req[1],
                    screen_width_px=region_req[2],
                    screen_height_px=region_req[3],
                    max_scan=max_scan,
                )
                self.region_targets_ready.emit(region_req[0], cands)
                continue

            now = time.monotonic()
            req: Optional[tuple[int, int, int, int]] = None
            if (now - self._last_probe_ts) >= interval_s:
                with self._lock:
                    req = self._pending
                    self._pending = None
            if req is None:
                self.msleep(20)
                continue

            self._last_probe_ts = now
            cand = resolver.resolve_at_point(req[0], req[1], req[2], req[3])
            self.target_resolved.emit(cand)


class EyeControlAppController:
    """Wires VisionWorker, InteractionStateMachine, PreviewPolicy, EventLogger, and Qt UI."""

    def __init__(self, app: QApplication, settings: EyeControlSettings, show_video: bool = True) -> None:
        self._app = app
        self._settings = settings
        self._state_machine = InteractionStateMachine(settings)
        self._policy = PreviewPolicy(settings.policy)
        self._logger = EventLogger(settings.event_log_path)
        self._simulate_target = False
        self._camera_active = True
        self._pointer_preview_enabled = settings.ui.show_gaze_cursor_overlay
        self._target_detection_enabled = settings.targets.enabled
        self._target_highlight_enabled = settings.ui.show_target_highlight_overlay
        self._allow_recenter = bool(settings.calibration.allow_recenter)

        self._cal_store = CalibrationStore(settings.calibration_path)
        trace_target = (
            settings.calibration_trace_path
            if (
                settings.calibration_traces_dir == "calibration/traces"
                and settings.calibration_trace_path != "calibration/calibration_trace.json"
            )
            else settings.calibration_traces_dir
        )
        self._cal_trace_store = CalibrationTraceStore(trace_target)
        self._estimator: Optional[GazeEstimator] = None
        self._latest_cal_report: Optional[CalibrationReport] = None
        self._coord_filter = CoordinateFilter(settings.filtering)
        self._dwell_tracker = TargetDwellTracker(settings.targets)
        self._latest_candidate: Optional[TargetCandidate] = None
        self._tile_selector = TileSelectorController(
            settings.tile_selector,
            confirm_gesture_mode=settings.blink.confirm_gesture_mode,
        )
        self._reading_monitor = ReadingSessionMonitor()
        self._paused_by_eye_closure = False
        if settings.tile_selector.enabled:
            self._tile_selector.activate()

        self._overlay = AlertOverlay(settings.ui)
        self._gaze_cursor = GazeCursorOverlay(radius_px=settings.ui.gaze_cursor_radius_px)
        self._target_highlight = TargetHighlightOverlay()
        self._tile_overlay = TileSelectorOverlay()
        self._pill = StatusIndicatorPill()
        self._calibration_window = CalibrationWindow(
            config=settings.calibration,
            min_confidence=settings.min_tracking_confidence,
            on_completed=self._on_calibration_completed,
            on_held_out_completed=self._on_held_out_completed,
            on_recenter_completed=self._on_recenter_completed,
            on_cancelled=self._on_calibration_cancelled,
        )
        self._diagnostics = DiagnosticsWindow(
            initial_scroll_mode=settings.scroll_mode,
            emergency_shortcut=settings.ui.emergency_pause_shortcut,
            on_toggle_pause=self.toggle_pause,
            on_scroll_mode_changed=self.set_scroll_mode,
            on_simulate_target_changed=self.set_simulate_target,
            on_exit=self.shutdown,
            show_video=show_video,
            initial_pointer_preview=self._pointer_preview_enabled,
            initial_target_detection=self._target_detection_enabled,
            initial_target_highlight=self._target_highlight_enabled,
            initial_mirror_horizontal=settings.camera.mirror_horizontal,
            initial_allow_recenter=self._allow_recenter,
            initial_tile_selector=self._tile_selector.active,
            on_start_calibration=self.start_calibration,
            on_recenter_calibration=self.start_recenter,
            on_reset_recenter_offset=self.reset_recenter_offset,
            on_delete_calibration=self.delete_calibration,
            on_pointer_preview_changed=self.set_pointer_preview,
            on_target_detection_changed=self.set_target_detection,
            on_target_highlight_changed=self.set_target_highlight,
            on_mirror_horizontal_changed=self.set_mirror_horizontal,
            on_allow_recenter_changed=self.set_allow_recenter,
            on_tile_selector_changed=self.set_tile_selector_enabled,
            on_toggle_tile_trial=self.toggle_tile_trial,
            on_cancel_tile_selector=self.cancel_tile_selector,
            on_toggle_reading_session=self.toggle_reading_session,
            on_check_gates=self.show_gate_report,
            on_run_uia_probe=self.run_uia_probe,
            recenter_shortcut=settings.ui.recenter_shortcut,
            tile_selector_shortcut=settings.ui.tile_selector_shortcut,
            gesture_rule_text=(
                f"Confirm: {settings.blink.confirm_gesture_mode} "
                f"({settings.blink.long_blink_min_s:.2f}-{settings.blink.long_blink_max_s:.2f}s) | "
                f"Pause/Resume: >= {settings.blink.pause_closure_min_s:.2f}s closure"
            ),
        )
        self._tray = EyeControlTray(
            parent=self._diagnostics,
            on_open_diagnostics=self.show_diagnostics,
            on_toggle_pause=self.toggle_pause,
            on_scroll_mode_changed=self.set_scroll_mode,
            on_exit=self.shutdown,
            initial_scroll_mode=settings.scroll_mode,
            on_start_calibration=self.start_calibration,
            on_recenter_calibration=self.start_recenter,
            on_reset_recenter_offset=self.reset_recenter_offset,
            on_delete_calibration=self.delete_calibration,
            on_toggle_tile_selector=self.toggle_tile_selector,
            on_toggle_tile_trial=self.toggle_tile_trial,
            on_check_gates=self.show_gate_report,
        )
        self._tray.set_recenter_enabled(self._allow_recenter)
        self._tray.set_tile_selector_checked(self._tile_selector.active)

        self._load_persisted_calibration()
        self.refresh_gate_status()

        self._appearance_worker = AppearanceWorker(settings)
        self._appearance_worker.status_note.connect(self._on_appearance_status)
        self._worker = VisionWorker(settings, appearance_worker=self._appearance_worker)
        self._worker.sample_ready.connect(self._on_sample)
        self._worker.fatal_error.connect(self._on_fatal_error)

        self._target_worker = TargetWorker(settings)
        self._target_worker.target_resolved.connect(self._on_target_resolved)
        self._target_worker.region_targets_ready.connect(self._on_region_targets_ready)
        self._target_worker.trial_pool_ready.connect(self._on_trial_pool_ready)

    def _load_persisted_calibration(self) -> None:
        persisted = self._cal_store.load()
        if persisted is not None and persisted.report.quality_passed:
            try:
                self._estimator = GazeEstimator.from_payload(
                    persisted.model_payload, report=persisted.report
                )
                self._latest_cal_report = persisted.report
                self._diagnostics.update_calibration_report(
                    persisted.report,
                    bias_offset=self._estimator.bias_offset,
                )
                self._logger.log_status(
                    "calibration_loaded",
                    self._state_machine.mode,
                    f"{persisted.report.model_name} mean={persisted.report.mean_error_px:.1f}px",
                )
                return
            except Exception:
                self._estimator = None
        self._latest_cal_report = None
        self._diagnostics.update_calibration_report(None)

    def start(self) -> None:
        self._logger.log_status("startup", self._state_machine.mode, "Phase 1 preview started")
        self._pill.show()
        self._diagnostics.show()
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray.show()
        if self._settings.appearance_gaze.enabled:
            self._appearance_worker.start()
        self._worker.start()
        self._target_worker.start()

    def show_diagnostics(self) -> None:
        self._diagnostics.show()
        self._diagnostics.raise_()
        self._diagnostics.activateWindow()

    def set_simulate_target(self, enabled: bool) -> None:
        self._simulate_target = enabled

    def set_pointer_preview(self, enabled: bool) -> None:
        self._pointer_preview_enabled = enabled
        if not enabled:
            self._gaze_cursor.hide()

    def set_target_detection(self, enabled: bool) -> None:
        self._target_detection_enabled = enabled
        if not enabled:
            self._latest_candidate = None
            self._dwell_tracker.reset()
            self._target_highlight.hide()
            self._diagnostics.update_target_status(None, None)

    def set_target_highlight(self, enabled: bool) -> None:
        self._target_highlight_enabled = enabled
        if not enabled:
            self._target_highlight.hide()

    def set_mirror_horizontal(self, enabled: bool) -> None:
        self._settings.camera.mirror_horizontal = bool(enabled)
        self._worker.set_mirror_horizontal(bool(enabled))
        self._appearance_worker.clear()
        self._coord_filter.reset()
        # Any calibration captured under the opposite horizontal orientation is invalid.
        if self._estimator is not None:
            self.delete_calibration()
        self._logger.log_status(
            "mirror_horizontal_changed",
            self._state_machine.mode,
            f"mirror_horizontal={bool(enabled)}",
        )

    def set_allow_recenter(self, enabled: bool) -> None:
        self._allow_recenter = bool(enabled)
        self._settings.calibration.allow_recenter = self._allow_recenter
        self._tray.set_recenter_enabled(self._allow_recenter)
        self._diagnostics.set_allow_recenter_state(self._allow_recenter)
        self._logger.log_status(
            "recenter_toggled",
            self._state_machine.mode,
            f"allow_recenter={self._allow_recenter}",
        )

    def _screen_phys_geometry(self) -> tuple[int, int, int, int, float]:
        screen = QApplication.primaryScreen()
        if screen is None:
            return (0, 0, 1536, 864, 1.0)
        geo = screen.geometry()
        return (
            geo.left(),
            geo.top(),
            max(1, geo.width()),
            max(1, geo.height()),
            max(1.0, float(screen.devicePixelRatio())),
        )

    def set_tile_selector_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled:
            self._tile_selector.activate()
            self._dwell_tracker.reset()
            self._target_highlight.hide()
        else:
            self._tile_selector.deactivate()
            self._tile_overlay.update_snapshot(None)
        snap = self._tile_selector.snapshot()
        self._tile_overlay.update_snapshot(snap if enabled and self._state_machine.mode == AppMode.PREVIEW else None)
        self._tray.set_tile_selector_checked(enabled)
        self._diagnostics.set_tile_selector_state(enabled, trial_active=snap.trial_active)
        self._diagnostics.update_tile_selector_status(snap)
        self._logger.log_status("tile_selector_toggled", self._state_machine.mode, f"enabled={enabled}")

    def toggle_tile_selector(self) -> None:
        self.set_tile_selector_enabled(not self._tile_selector.active)

    def toggle_tile_trial(self) -> None:
        if self._tile_selector.trial_manager.active:
            stats = self._tile_selector.trial_manager.stats_text()
            self._tile_selector.trial_manager.stop()
            snap = self._tile_selector.snapshot()
            self._tile_overlay.update_snapshot(snap if snap.active else None)
            self._diagnostics.update_tile_selector_status(snap)
            self._logger.log_status("tile_trial_stopped", self._state_machine.mode, stats)
            return
        if not self._tile_selector.active:
            self.set_tile_selector_enabled(True)
        left, top, width, height, dpr = self._screen_phys_geometry()
        phys_w = int(round(width * dpr))
        phys_h = int(round(height * dpr))
        screen_bounds = TargetBounds(
            int(round(left * dpr)),
            int(round(top * dpr)),
            int(round((left + width) * dpr)),
            int(round((top + height) * dpr)),
        )
        self._target_worker.request_trial_pool_enum(screen_bounds, phys_w, phys_h)

    def start_tile_trial_with_targets(self, targets: list[TargetCandidate]) -> Optional[TargetCandidate]:
        if not self._tile_selector.active:
            self.set_tile_selector_enabled(True)
        left, top, width, height, dpr = self._screen_phys_geometry()
        intended = self._tile_selector.trial_manager.start(
            candidate_pool=targets,
            timestamp=time.monotonic(),
            regions=self._tile_selector.regions,
            screen_left_px=left,
            screen_top_px=top,
            screen_width_px=width,
            screen_height_px=height,
            device_pixel_ratio=dpr,
        )
        snap = self._tile_selector.snapshot()
        self._tile_overlay.update_snapshot(snap if self._state_machine.mode == AppMode.PREVIEW else None)
        self._diagnostics.update_tile_selector_status(snap)
        if intended is not None:
            self._logger.log_status(
                "tile_trial_started",
                self._state_machine.mode,
                f"pool={len(targets)} prompt='{intended.label}'",
            )
        else:
            self._logger.log_status(
                "tile_trial_empty",
                self._state_machine.mode,
                "No actionable UIA targets found for trial test",
            )
        return intended

    def _on_trial_pool_ready(self, targets_obj: object) -> None:
        targets = targets_obj if isinstance(targets_obj, list) else []
        self.start_tile_trial_with_targets(targets)

    def _on_region_targets_ready(self, region_index: int, targets_obj: object) -> None:
        targets = targets_obj if isinstance(targets_obj, list) else []
        self._tile_selector.set_region_targets(region_index, targets)
        snap = self._tile_selector.snapshot()
        self._tile_overlay.update_snapshot(snap if self._state_machine.mode == AppMode.PREVIEW else None)
        self._diagnostics.update_tile_selector_status(snap)

    def cancel_tile_selector(self) -> None:
        if not self._tile_selector.active:
            return
        now = time.monotonic()
        intent = self._tile_selector.cancel(now, reason="Easy cancel")
        if (
            intent is not None
            and "trial" in intent.reason.lower()
            and self._tile_selector.trial_manager.active
        ):
            outcome = self._tile_selector.trial_manager.record_cancel(now)
            if outcome is not None:
                self._logger.log_tile_trial(self._state_machine.mode, outcome.to_log_dict())
                self.refresh_gate_status()
        if intent is not None:
            self._emit_preview_intent(intent)
        snap = self._tile_selector.snapshot()
        self._tile_overlay.update_snapshot(snap if self._state_machine.mode == AppMode.PREVIEW else None)
        self._diagnostics.update_tile_selector_status(snap)

    def _emit_preview_intent(self, intent: IntentEvent) -> None:
        self._state_machine.record_external_intent(intent)
        alert = self._policy.evaluate(self._state_machine.mode, intent)
        if alert is not None:
            self._overlay.show_alert(alert)
            self._diagnostics.append_alert(alert)
            self._logger.log_alert(alert, self._state_machine.mode)

    def refresh_gate_status(self) -> GateEvaluationReport:
        traces = CalibrationTraceStore.list_traces(self._settings.calibration_traces_dir)
        report = evaluate_gate_log(
            log_path=self._settings.event_log_path,
            config=self._settings.gates,
            calibration_trace_count=len(traces),
        )
        self._diagnostics.update_gate_status(report)
        return report

    def show_gate_report(self) -> None:
        report = self.refresh_gate_status()
        self._logger.log_status("gate_check", self._state_machine.mode, report.short_status_line())
        self._diagnostics.show_gate_report(report)

    def toggle_reading_session(self, duration_s: Optional[float] = None) -> None:
        now = time.monotonic()
        if self._reading_monitor.active:
            summary = self._reading_monitor.stop(now, completed=False)
            if summary is not None:
                self._logger.log_reading_session_summary(self._state_machine.mode, summary.to_log_dict())
                self.refresh_gate_status()
            self._diagnostics.update_reading_status(self._reading_monitor.status_text(now), active=False)
            return

        target_dur = float(duration_s if duration_s is not None else self._settings.reading.default_duration_s)
        session_id = self._reading_monitor.start(target_dur, started_at=now)
        self._logger.log_status(
            "reading_session_started",
            self._state_machine.mode,
            f"session_id={session_id} duration_s={target_dur:.1f}",
        )
        self._diagnostics.update_reading_status(self._reading_monitor.status_text(now), active=True)

    def _toggle_pause_by_eye_closure(self, pause_ev: BlinkEvent) -> None:
        if self._state_machine.mode == AppMode.PREVIEW:
            self._state_machine.pause()
            self._paused_by_eye_closure = True
            self._coord_filter.reset()
            self._dwell_tracker.reset()
            self._gaze_cursor.hide()
            self._target_highlight.hide()
            self._tile_overlay.update_snapshot(None)
            self._logger.log_status("paused_by_eye_closure", AppMode.PAUSED, pause_ev.reason)
            alert = self._policy.evaluate(
                AppMode.PREVIEW,
                IntentEvent(
                    name="PAUSE_TOGGLED",
                    confidence=pause_ev.confidence,
                    timestamp=pause_ev.timestamp,
                    source="pause_closure",
                    reason="Paused via eye closure (hold closed again to resume)",
                ),
            )
            if alert is not None:
                self._overlay.show_alert(alert, bypass_rate_limit=True)
                self._diagnostics.append_alert(alert)
        elif self._state_machine.mode == AppMode.PAUSED:
            self._state_machine.resume()
            self._paused_by_eye_closure = False
            self._worker.set_paused(False)
            self._appearance_worker.set_paused(False)
            self._logger.log_status("resumed_by_eye_closure", AppMode.PREVIEW, pause_ev.reason)
            alert = self._policy.evaluate(
                AppMode.PREVIEW,
                IntentEvent(
                    name="PAUSE_TOGGLED",
                    confidence=pause_ev.confidence,
                    timestamp=pause_ev.timestamp,
                    source="pause_closure",
                    reason="Resumed PREVIEW via sustained eye closure",
                ),
            )
            if alert is not None:
                self._overlay.show_alert(alert, bypass_rate_limit=True)
                self._diagnostics.append_alert(alert)

        self._tray.update_state(self._state_machine.mode, self._state_machine.scroll_mode)
        self._pill.update_status(self._state_machine.mode, self._camera_active, True)
        self._diagnostics.update_state(
            self._state_machine.mode,
            self._state_machine.scroll_mode,
            None,
            self._state_machine._recognizer.current_zone,
            self._state_machine.last_error,
        )

    def run_uia_probe(self) -> None:
        report = run_target_capability_probe()
        self._logger.log_status(
            "uia_probe",
            self._state_machine.mode,
            f"uia={report.uia_available} surfaces={len(report.items)}",
        )
        self._diagnostics.show_probe_report(report)

    def _on_target_resolved(self, candidate_obj: object) -> None:
        if candidate_obj is None or isinstance(candidate_obj, TargetCandidate):
            self._latest_candidate = candidate_obj

    def _on_appearance_status(self, event_type: str, detail: str) -> None:
        self._logger.log_status(event_type, self._state_machine.mode, detail)

    def start_calibration(self) -> None:
        if self._state_machine.mode == AppMode.ERROR:
            return
        if self._state_machine.mode == AppMode.PAUSED:
            self._worker.set_paused(False)
            self._appearance_worker.set_paused(False)
        self._state_machine.request_mode(AppMode.CALIBRATION)
        self._coord_filter.reset()
        self._dwell_tracker.reset()
        self._gaze_cursor.hide()
        self._target_highlight.hide()
        self._tray.update_state(self._state_machine.mode, self._state_machine.scroll_mode)
        self._logger.log_status("calibration_started", AppMode.CALIBRATION, "9-point calibration")
        self._calibration_window.start_session()

    def start_recenter(self) -> None:
        if self._state_machine.mode == AppMode.ERROR or self._estimator is None:
            return
        if not self._allow_recenter:
            self._logger.log_status(
                "calibration_recenter_disabled",
                self._state_machine.mode,
                "1-pt re-center ignored because allow_recenter is disabled",
            )
            return
        if self._state_machine.mode == AppMode.PAUSED:
            self._worker.set_paused(False)
            self._appearance_worker.set_paused(False)
        self._state_machine.request_mode(AppMode.CALIBRATION)
        self._coord_filter.reset()
        self._dwell_tracker.reset()
        self._gaze_cursor.hide()
        self._target_highlight.hide()
        self._tray.update_state(self._state_machine.mode, self._state_machine.scroll_mode)
        self._logger.log_status("recenter_started", AppMode.CALIBRATION, "Quick 1-point re-center")
        self._calibration_window.start_recenter_session()

    def _on_recenter_completed(self, samples: list[CalibrationSample]) -> None:
        if not self._allow_recenter:
            self._logger.log_status(
                "calibration_recenter_disabled",
                AppMode.PREVIEW,
                "1-pt re-center completion ignored because allow_recenter is disabled",
            )
            self._coord_filter.reset()
            self._state_machine.request_mode(AppMode.PREVIEW)
            self._tray.update_state(self._state_machine.mode, self._state_machine.scroll_mode)
            return
        if self._estimator is not None and self._latest_cal_report is not None and samples:
            offset = self._estimator.recenter_from_samples(
                [s.features for s in samples],
                max_offset_norm=self._settings.calibration.max_recenter_offset_norm,
            )
            if offset is not None:
                self._cal_store.save(self._estimator.to_payload(), self._latest_cal_report)
                self._diagnostics.update_calibration_report(
                    self._latest_cal_report,
                    bias_offset=self._estimator.bias_offset,
                )
                self._logger.log_status(
                    "calibration_recentered",
                    AppMode.PREVIEW,
                    f"1-pt offset=({offset[0]:+.3f},{offset[1]:+.3f})",
                )
            else:
                self._logger.log_status(
                    "calibration_recenter_rejected",
                    AppMode.PREVIEW,
                    "1-pt offset exceeded max_recenter_offset_norm; kept existing calibration",
                )
        self._coord_filter.reset()
        self._state_machine.request_mode(AppMode.PREVIEW)
        self._tray.update_state(self._state_machine.mode, self._state_machine.scroll_mode)

    def reset_recenter_offset(self) -> None:
        if self._estimator is None or self._latest_cal_report is None:
            return
        self._estimator.set_bias_offset(0.0, 0.0)
        self._cal_store.save(self._estimator.to_payload(), self._latest_cal_report)
        self._diagnostics.update_calibration_report(
            self._latest_cal_report,
            bias_offset=(0.0, 0.0),
        )
        self._coord_filter.reset()
        self._logger.log_status("calibration_offset_reset", self._state_machine.mode, "Reset 1-pt offset")

    def _on_calibration_completed(self, estimator: GazeEstimator, report: CalibrationReport) -> None:
        self._estimator = estimator
        self._latest_cal_report = report
        self._coord_filter.reset()
        self._cal_store.save(estimator.to_payload(), report)
        self._diagnostics.update_calibration_report(report)
        self._state_machine.request_mode(AppMode.PREVIEW)
        self._tray.update_state(self._state_machine.mode, self._state_machine.scroll_mode)
        self._logger.log_status(
            "calibration_completed",
            self._state_machine.mode,
            f"{report.model_name} mean={report.mean_error_px:.1f}px median={report.median_error_px:.1f}px",
        )

    def _on_held_out_completed(
        self,
        eval_result: HeldOutEvaluationResult,
        cal_samples: list[CalibrationSample],
        test_samples: list[CalibrationSample],
        screen_w: int,
        screen_h: int,
    ) -> None:
        offset = self._estimator.bias_offset if self._estimator is not None else (0.0, 0.0)
        trace_path = self._cal_trace_store.save(
            cal_samples,
            test_samples,
            screen_w,
            screen_h,
            recenter_enabled=self._allow_recenter,
            recenter_offset=offset,
        )
        self._diagnostics.update_calibration_report(
            self._latest_cal_report,
            eval_result,
            bias_offset=offset,
        )
        self._logger.log_status(
            "held_out_eval",
            self._state_machine.mode,
            f"{eval_result.model_name} unseen_mean={eval_result.mean_error_px:.1f}px "
            f"r2=({eval_result.r2_x:.2f},{eval_result.r2_y:.2f}) "
            f"recenter_enabled={self._allow_recenter} offset=({offset[0]:+.3f},{offset[1]:+.3f}) trace={trace_path}",
        )

    def _on_calibration_cancelled(self) -> None:
        self._coord_filter.reset()
        self._state_machine.request_mode(AppMode.PREVIEW)
        self._tray.update_state(self._state_machine.mode, self._state_machine.scroll_mode)
        self._logger.log_status("calibration_cancelled", self._state_machine.mode, "Cancelled by user")

    def delete_calibration(self) -> None:
        deleted = self._cal_store.delete()
        self._estimator = None
        self._latest_cal_report = None
        self._coord_filter.reset()
        self._gaze_cursor.hide()
        self._diagnostics.update_calibration_report(None, None)
        self._logger.log_status(
            "calibration_deleted",
            self._state_machine.mode,
            "Deleted local calibration" if deleted else "No saved calibration present",
        )

    def set_scroll_mode(self, mode: ScrollMode) -> None:
        self._state_machine.set_scroll_mode(mode)
        self._tray.update_state(self._state_machine.mode, mode)
        self._logger.log_status("scroll_mode_changed", self._state_machine.mode, mode.value)

    def toggle_pause(self) -> None:
        if self._state_machine.mode == AppMode.PAUSED:
            self._state_machine.resume()
            self._paused_by_eye_closure = False
            self._worker.set_paused(False)
            self._appearance_worker.set_paused(False)
            self._logger.log_status("resumed", self._state_machine.mode, "User resumed preview")
        elif self._state_machine.mode != AppMode.ERROR:
            self._state_machine.pause()
            self._paused_by_eye_closure = False
            self._worker.set_paused(True)
            self._appearance_worker.set_paused(True)
            self._coord_filter.reset()
            self._dwell_tracker.reset()
            self._gaze_cursor.hide()
            self._target_highlight.hide()
            self._tile_overlay.update_snapshot(None)
            self._logger.log_status("paused", self._state_machine.mode, "User paused preview")

        self._tray.update_state(self._state_machine.mode, self._state_machine.scroll_mode)
        self._pill.update_status(self._state_machine.mode, self._camera_active, False)
        self._diagnostics.update_state(
            self._state_machine.mode,
            self._state_machine.scroll_mode,
            None,
            self._state_machine._recognizer.current_zone,
            self._state_machine.last_error,
        )

    def _on_sample(self, sample_obj: object, frame_obj: object) -> None:
        if not isinstance(sample_obj, TrackingSample):
            return

        sample = sample_obj

        if self._state_machine.mode == AppMode.CALIBRATION:
            self._gaze_cursor.hide()
            self._target_highlight.hide()
            self._tile_overlay.update_snapshot(None)
            self._calibration_window.process_sample(sample)
            self._pill.update_status(self._state_machine.mode, self._camera_active, sample.face_detected)
            self._diagnostics.update_state(
                self._state_machine.mode,
                self._state_machine.scroll_mode,
                sample,
                self._state_machine._recognizer.current_zone,
                self._state_machine.last_error,
            )
            return

        pause_ev: Optional[BlinkEvent] = None
        if self._state_machine.mode in (AppMode.PREVIEW, AppMode.PAUSED):
            pause_ev = self._state_machine.poll_pause_closure(sample)
            if pause_ev is not None:
                self._toggle_pause_by_eye_closure(pause_ev)

        if self._state_machine.mode == AppMode.PAUSED:
            if self._reading_monitor.active and pause_ev is not None:
                false_recs, summary = self._reading_monitor.update(
                    sample.timestamp, blink_event=pause_ev, pause_toggled=True
                )
                for rec in false_recs:
                    self._logger.log_reading_false_activation(AppMode.PAUSED, rec)
                if summary is not None:
                    self._logger.log_reading_session_summary(AppMode.PAUSED, summary.to_log_dict())
                    self.refresh_gate_status()
                self._diagnostics.update_reading_status(
                    self._reading_monitor.status_text(sample.timestamp),
                    active=self._reading_monitor.active,
                )
            self._pill.update_status(AppMode.PAUSED, self._camera_active, sample.face_detected)
            self._diagnostics.update_state(
                AppMode.PAUSED,
                self._state_machine.scroll_mode,
                sample,
                self._state_machine._recognizer.current_zone,
                self._state_machine.last_error,
            )
            return

        sample = self._apply_gaze_estimation_and_filter(sample)
        frame_blink: Optional[BlinkEvent] = None
        frame_intents: list[IntentEvent] = []

        if self._tile_selector.active:
            self._target_highlight.hide()
            tracking_ok = (
                sample.face_detected
                and sample.confidence >= self._settings.min_tracking_confidence
                and self._state_machine.mode == AppMode.PREVIEW
            )
            self._tile_selector.update_gaze(
                sample.timestamp,
                sample.gaze_x,
                sample.gaze_y,
                gaze_valid=sample.gaze_valid,
                tracking_ok=tracking_ok,
                blink_active=not sample.gaze_valid,
            )
            frame_blink = self._state_machine.poll_blink_for_preview(sample)
            if frame_blink is not None:
                intent, locked_region, outcome = self._tile_selector.handle_blink(
                    frame_blink.pattern,
                    frame_blink.timestamp,
                )
                if locked_region is not None:
                    left, top, width, height, dpr = self._screen_phys_geometry()
                    reg_bounds = locked_region.to_physical_bounds(left, top, width, height, device_pixel_ratio=dpr)
                    self._target_worker.request_region_enum(
                        locked_region.index,
                        reg_bounds,
                        int(round(width * dpr)),
                        int(round(height * dpr)),
                    )
                if outcome is not None:
                    self._logger.log_tile_trial(self._state_machine.mode, outcome.to_log_dict())
                    self.refresh_gate_status()
                if intent is not None:
                    frame_intents.append(intent)
                    self._emit_preview_intent(intent)
            snap = self._tile_selector.snapshot()
            self._tile_overlay.update_snapshot(snap if self._state_machine.mode == AppMode.PREVIEW else None)
            self._diagnostics.update_tile_selector_status(snap)
            self._worker.set_emit_debug_frame(
                self._diagnostics.isVisible() and self._diagnostics.show_video_enabled
            )
        else:
            self._tile_overlay.update_snapshot(None)
            sample = self._apply_target_resolution_and_dwell(sample)

            if self._simulate_target and sample.face_detected:
                sample = TrackingSample(
                    timestamp=sample.timestamp,
                    face_detected=sample.face_detected,
                    confidence=sample.confidence,
                    eye_blink_left=sample.eye_blink_left,
                    eye_blink_right=sample.eye_blink_right,
                    gaze_x=sample.gaze_x,
                    gaze_y=sample.gaze_y,
                    gaze_valid=sample.gaze_valid,
                    gaze_calibrated=sample.gaze_calibrated,
                    has_appearance_gaze=sample.has_appearance_gaze,
                    feature_vector=sample.feature_vector,
                    head_yaw_deg=sample.head_yaw_deg,
                    head_pitch_deg=sample.head_pitch_deg,
                    head_roll_deg=sample.head_roll_deg,
                    active_window_title=sample.active_window_title,
                    has_eligible_target=True,
                    target_id="sim:demo-target",
                    target_label="Simulated Desktop Target",
                )

            self._worker.set_emit_debug_frame(
                self._diagnostics.isVisible() and self._diagnostics.show_video_enabled
            )

            intents = self._state_machine.process_sample(sample)
            frame_blink = getattr(self._state_machine, "_last_blink_event", None)
            frame_intents.extend(intents)
            for intent in intents:
                alert = self._policy.evaluate(self._state_machine.mode, intent)
                if alert is not None:
                    self._overlay.show_alert(alert)
                    self._diagnostics.append_alert(alert)
                    self._logger.log_alert(alert, self._state_machine.mode)

        if self._reading_monitor.active:
            false_recs, summary = self._reading_monitor.update(
                sample.timestamp,
                blink_event=frame_blink,
                intents=frame_intents,
                pause_toggled=(pause_ev is not None),
            )
            for rec in false_recs:
                self._logger.log_reading_false_activation(self._state_machine.mode, rec)
            if summary is not None:
                self._logger.log_reading_session_summary(self._state_machine.mode, summary.to_log_dict())
                self.refresh_gate_status()
            self._diagnostics.update_reading_status(
                self._reading_monitor.status_text(sample.timestamp),
                active=self._reading_monitor.active,
            )

        self._pill.update_status(self._state_machine.mode, self._camera_active, sample.face_detected)
        self._diagnostics.update_intent_summary(
            self._state_machine.intent_counts,
            self._state_machine.pending_nav_label,
        )
        self._diagnostics.update_state(
            self._state_machine.mode,
            self._state_machine.scroll_mode,
            sample,
            self._state_machine._recognizer.current_zone,
            self._state_machine.last_error,
        )
        if isinstance(frame_obj, np.ndarray):
            self._diagnostics.update_video_frame(frame_obj)

    def _apply_gaze_estimation_and_filter(self, sample: TrackingSample) -> TrackingSample:
        """Apply fitted GazeEstimator + CoordinateFilter and update preview cursor overlay."""
        tracking_ok = (
            sample.face_detected
            and sample.gaze_valid
            and sample.confidence >= self._settings.min_tracking_confidence
        )
        raw_x, raw_y = sample.gaze_x, sample.gaze_y
        conf = sample.confidence
        calibrated = False

        if tracking_ok and self._estimator is not None and sample.feature_vector:
            pred = self._estimator.predict(sample.feature_vector, base_confidence=sample.confidence)
            if pred is not None:
                raw_x, raw_y, conf = pred
                calibrated = True

        filtered_valid = tracking_ok and conf >= self._settings.min_tracking_confidence
        blink_hold = bool(
            sample.face_detected
            and sample.confidence >= self._settings.min_tracking_confidence
            and (not sample.gaze_valid or self._state_machine._blink_detector.is_closed)
        )
        filtered = self._coord_filter.update(
            sample.timestamp,
            raw_x,
            raw_y,
            valid=filtered_valid,
            hold_only=blink_hold,
        )

        show_cursor = (
            self._pointer_preview_enabled
            and self._state_machine.mode == AppMode.PREVIEW
            and filtered is not None
            and (filtered_valid or blink_hold)
        )
        if show_cursor and filtered is not None:
            snapped = bool(
                self._target_detection_enabled
                and self._latest_candidate is not None
                and self._latest_candidate.is_actionable
                and self._latest_candidate.source == "uia-snap"
            )
            self._gaze_cursor.update_position(
                filtered[0],
                filtered[1],
                confidence=conf,
                calibrated=calibrated,
                visible=True,
                snapped=snapped,
            )
        else:
            self._gaze_cursor.hide()

        if filtered is None:
            return sample

        return TrackingSample(
            timestamp=sample.timestamp,
            face_detected=sample.face_detected,
            confidence=conf,
            eye_blink_left=sample.eye_blink_left,
            eye_blink_right=sample.eye_blink_right,
            gaze_x=filtered[0],
            gaze_y=filtered[1],
            gaze_valid=sample.gaze_valid and filtered_valid,
            gaze_calibrated=calibrated,
            has_appearance_gaze=sample.has_appearance_gaze,
            feature_vector=sample.feature_vector,
            head_yaw_deg=sample.head_yaw_deg,
            head_pitch_deg=sample.head_pitch_deg,
            head_roll_deg=sample.head_roll_deg,
            active_window_title=sample.active_window_title,
            has_eligible_target=sample.has_eligible_target,
            target_id=sample.target_id,
            target_label=sample.target_label,
        )

    def _apply_target_resolution_and_dwell(self, sample: TrackingSample) -> TrackingSample:
        """Schedule UIA target lookup, advance dwell timer, and update highlight overlay."""
        face_tracking_ok = (
            sample.face_detected
            and sample.confidence >= self._settings.min_tracking_confidence
            and self._state_machine.mode == AppMode.PREVIEW
        )
        if not self._target_detection_enabled or not face_tracking_ok:
            dwell = self._dwell_tracker.update(sample.timestamp, None, tracking_ok=False)
            self._target_highlight.hide()
            self._diagnostics.update_target_status(None, dwell)
            return sample

        blink_active = not sample.gaze_valid
        if not blink_active:
            screen = QApplication.primaryScreen()
            if screen is not None:
                geo = screen.geometry()
                dpr = screen.devicePixelRatio()
                phys_x, phys_y = normalized_to_physical(
                    sample.gaze_x,
                    sample.gaze_y,
                    geo.left(),
                    geo.top(),
                    geo.width(),
                    geo.height(),
                    device_pixel_ratio=dpr,
                )
                self._target_worker.request_lookup(
                    phys_x,
                    phys_y,
                    int(round(geo.width() * dpr)),
                    int(round(geo.height() * dpr)),
                )

        dwell: DwellState = self._dwell_tracker.update(
            sample.timestamp,
            None if blink_active else self._latest_candidate,
            tracking_ok=True,
            blink_active=blink_active,
        )
        self._diagnostics.update_target_status(dwell.candidate, dwell)

        show_highlight = (
            self._target_highlight_enabled
            and dwell.candidate is not None
            and dwell.candidate.is_actionable
        )
        self._target_highlight.update_target(
            dwell.candidate,
            dwell_progress=dwell.progress,
            eligible=dwell.eligible,
            visible=show_highlight,
        )

        if not dwell.eligible or dwell.candidate is None:
            return sample

        return TrackingSample(
            timestamp=sample.timestamp,
            face_detected=sample.face_detected,
            confidence=min(sample.confidence, dwell.candidate.confidence),
            eye_blink_left=sample.eye_blink_left,
            eye_blink_right=sample.eye_blink_right,
            gaze_x=sample.gaze_x,
            gaze_y=sample.gaze_y,
            gaze_valid=sample.gaze_valid,
            gaze_calibrated=sample.gaze_calibrated,
            feature_vector=sample.feature_vector,
            head_yaw_deg=sample.head_yaw_deg,
            head_pitch_deg=sample.head_pitch_deg,
            head_roll_deg=sample.head_roll_deg,
            active_window_title=sample.active_window_title,
            has_eligible_target=True,
            target_id=dwell.candidate.target_id,
            target_label=dwell.candidate.label,
        )

    def _on_fatal_error(self, message: str) -> None:
        self._camera_active = False
        self._coord_filter.reset()
        self._dwell_tracker.reset()
        self._gaze_cursor.hide()
        self._target_highlight.hide()
        self._tile_overlay.update_snapshot(None)
        self._state_machine.set_error(message)
        self._logger.log_status("error", AppMode.ERROR, message)
        self._pill.update_status(AppMode.ERROR, False, False)
        self._tray.update_state(AppMode.ERROR, self._state_machine.scroll_mode)
        self._diagnostics.update_state(
            AppMode.ERROR,
            self._state_machine.scroll_mode,
            None,
            self._state_machine._recognizer.current_zone,
            message,
        )
        QMessageBox.critical(
            self._diagnostics,
            "EyeControl — Camera or Model Error",
            f"{message}\n\nEyeControl entered ERROR mode safely with no desktop actions.",
        )

    def shutdown(self) -> None:
        self._logger.log_status("shutdown", self._state_machine.mode, "Exiting EyeControl")
        self._worker.stop()
        self._worker.wait(2000)
        self._appearance_worker.stop()
        self._appearance_worker.wait(2000)
        self._target_worker.stop()
        self._target_worker.wait(2000)
        self._overlay.close()
        self._gaze_cursor.close()
        self._target_highlight.close()
        self._tile_overlay.close()
        self._calibration_window.close()
        self._pill.close()
        self._tray.hide()
        self._app.quit()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eyecontrol",
        description="EyeControl Phase 0/1 observe-and-alert preview prototype.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to JSON settings file.")
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Print Python, camera, display scaling, and model diagnostics and exit.",
    )
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Download the official MediaPipe face_landmarker.task model and exit.",
    )
    parser.add_argument("--camera-index", type=int, default=None, help="Override camera index.")
    parser.add_argument(
        "--scroll-mode",
        choices=["zone", "movement"],
        default=None,
        help="Override initial scroll prediction mode.",
    )
    parser.add_argument(
        "--no-ui-preview",
        action="store_true",
        help="Start diagnostics window with local video preview hidden.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    settings = load_settings(args.config)
    if args.camera_index is not None:
        settings.camera.index = args.camera_index
    if args.scroll_mode is not None:
        settings.scroll_mode = ScrollMode(args.scroll_mode)

    configure_python_logging(settings.log_level)

    if args.download_model:
        dest = download_face_landmarker_model(settings.model_path)
        print(f"Downloaded Face Landmarker model to: {dest.resolve()} ({dest.stat().st_size} bytes)")
        if settings.appearance_gaze.enabled:
            gaze_dest = download_appearance_gaze_model(settings.appearance_gaze.model_path)
            print(
                f"Downloaded Appearance Gaze ONNX model to: {gaze_dest.resolve()} "
                f"({gaze_dest.stat().st_size} bytes)"
            )
        return 0

    if args.diagnostics:
        return print_diagnostics(settings)

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    controller = EyeControlAppController(app, settings, show_video=not args.no_ui_preview)
    controller.start()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

