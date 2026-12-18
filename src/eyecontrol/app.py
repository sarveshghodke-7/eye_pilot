"""Main EyeControl Phase 0/1 application entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon

from eyecontrol.actions.preview import PreviewPolicy
from eyecontrol.camera.source import CameraError, CameraSource
from eyecontrol.config.settings import EyeControlSettings, load_settings
from eyecontrol.core.events import AppMode, ScrollMode, TrackingSample
from eyecontrol.core.state_machine import InteractionStateMachine
from eyecontrol.diagnostics_cli import print_diagnostics
from eyecontrol.logging.event_log import EventLogger, configure_python_logging
from eyecontrol.ui.diagnostics import DiagnosticsWindow
from eyecontrol.ui.overlay import AlertOverlay, StatusIndicatorPill
from eyecontrol.ui.tray import EyeControlTray
from eyecontrol.vision.face_tracker import (
    FaceTracker,
    FaceTrackerError,
    download_face_landmarker_model,
)
from eyecontrol.vision.features import FeatureExtractor, draw_debug_landmarks


class VisionWorker(QThread):
    """Background capture & MediaPipe inference thread (never touches OS actions or UI directly)."""

    sample_ready = Signal(object, object)  # (TrackingSample, Optional[np.ndarray])
    fatal_error = Signal(str)

    def __init__(self, settings: EyeControlSettings) -> None:
        super().__init__()
        self._settings = settings
        self._running = True
        self._paused = False
        self._emit_debug_frame = True

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def set_emit_debug_frame(self, enabled: bool) -> None:
        self._emit_debug_frame = enabled

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        camera = CameraSource(self._settings.camera)
        tracker = FaceTracker(
            model_path=self._settings.model_path,
            min_confidence=self._settings.min_tracking_confidence,
        )
        extractor = FeatureExtractor()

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

                obs = tracker.process_bgr(pkt.frame_bgr, pkt.timestamp, pkt.timestamp_ms)
                sample = extractor.extract(obs)
                debug_frame: Optional[np.ndarray] = (
                    draw_debug_landmarks(pkt.frame_bgr, obs) if self._emit_debug_frame else None
                )
                self.sample_ready.emit(sample, debug_frame)
                self.msleep(5)
        finally:
            tracker.close()
            camera.close()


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

        self._overlay = AlertOverlay(settings.ui)
        self._pill = StatusIndicatorPill()
        self._diagnostics = DiagnosticsWindow(
            initial_scroll_mode=settings.scroll_mode,
            emergency_shortcut=settings.ui.emergency_pause_shortcut,
            on_toggle_pause=self.toggle_pause,
            on_scroll_mode_changed=self.set_scroll_mode,
            on_simulate_target_changed=self.set_simulate_target,
            on_exit=self.shutdown,
            show_video=show_video,
        )
        self._tray = EyeControlTray(
            parent=self._diagnostics,
            on_open_diagnostics=self.show_diagnostics,
            on_toggle_pause=self.toggle_pause,
            on_scroll_mode_changed=self.set_scroll_mode,
            on_exit=self.shutdown,
            initial_scroll_mode=settings.scroll_mode,
        )

        self._worker = VisionWorker(settings)
        self._worker.sample_ready.connect(self._on_sample)
        self._worker.fatal_error.connect(self._on_fatal_error)

    def start(self) -> None:
        self._logger.log_status("startup", self._state_machine.mode, "Phase 1 preview started")
        self._pill.show()
        self._diagnostics.show()
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray.show()
        self._worker.start()

    def show_diagnostics(self) -> None:
        self._diagnostics.show()
        self._diagnostics.raise_()
        self._diagnostics.activateWindow()

    def set_simulate_target(self, enabled: bool) -> None:
        self._simulate_target = enabled

    def set_scroll_mode(self, mode: ScrollMode) -> None:
        self._state_machine.set_scroll_mode(mode)
        self._tray.update_state(self._state_machine.mode, mode)
        self._logger.log_status("scroll_mode_changed", self._state_machine.mode, mode.value)

    def toggle_pause(self) -> None:
        if self._state_machine.mode == AppMode.PAUSED:
            self._state_machine.resume()
            self._worker.set_paused(False)
            self._logger.log_status("resumed", self._state_machine.mode, "User resumed preview")
        elif self._state_machine.mode != AppMode.ERROR:
            self._state_machine.pause()
            self._worker.set_paused(True)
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
        for intent in intents:
            alert = self._policy.evaluate(self._state_machine.mode, intent)
            if alert is not None:
                self._overlay.show_alert(alert)
                self._diagnostics.append_alert(alert)
                self._logger.log_alert(alert, self._state_machine.mode)

        self._pill.update_status(self._state_machine.mode, self._camera_active, sample.face_detected)
        self._diagnostics.update_state(
            self._state_machine.mode,
            self._state_machine.scroll_mode,
            sample,
            self._state_machine._recognizer.current_zone,
            self._state_machine.last_error,
        )
        if isinstance(frame_obj, np.ndarray):
            self._diagnostics.update_video_frame(frame_obj)

    def _on_fatal_error(self, message: str) -> None:
        self._camera_active = False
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
        self._overlay.close()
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

