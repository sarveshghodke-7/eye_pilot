"""Nine-point calibration UI collecting confirmed gaze samples and reporting held-out error."""

from __future__ import annotations

import time
from typing import Callable, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont, QKeyEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from eyecontrol.config.settings import CalibrationConfig
from eyecontrol.core.events import (
    CalibrationReport,
    CalibrationSample,
    CalibrationTarget,
    HeldOutEvaluationResult,
    TrackingSample,
)
from eyecontrol.gaze.calibration import CalibrationCollector, generate_five_point_test_targets
from eyecontrol.gaze.estimator import GazeEstimator


class CalibrationWindow(QWidget):
    """Active-display 9-point calibration + 5-point unseen held-out verification + 1-pt recenter wizard."""

    def __init__(
        self,
        config: CalibrationConfig,
        min_confidence: float,
        on_completed: Callable[[GazeEstimator, CalibrationReport], None],
        on_cancelled: Callable[[], None],
        enable_held_out_test: bool = True,
        on_held_out_completed: Optional[
            Callable[[HeldOutEvaluationResult, list[CalibrationSample], list[CalibrationSample], int, int], None]
        ] = None,
        on_recenter_completed: Optional[Callable[[list[CalibrationSample]], None]] = None,
    ) -> None:
        super().__init__(None)
        self._cfg = config
        self._min_confidence = min_confidence
        self._cal_collector = CalibrationCollector(config, min_confidence=min_confidence)
        self._test_collector = CalibrationCollector(
            config,
            min_confidence=min_confidence,
            targets=generate_five_point_test_targets(),
            samples_per_target=min(10, config.samples_per_target),
            min_samples_per_target=min(5, config.min_samples_per_target),
        )
        self._recenter_collector = CalibrationCollector(
            config,
            min_confidence=min_confidence,
            targets=(CalibrationTarget(index=0, label="Center (Re-Center)", norm_x=0.5, norm_y=0.5),),
            samples_per_target=12,
            min_samples_per_target=6,
        )
        self._stage = "calibrate"  # "calibrate" -> "held_out_test" or "recenter"
        self._collector = self._cal_collector
        self._on_completed = on_completed
        self._on_cancelled = on_cancelled
        self._enable_held_out_test = enable_held_out_test
        self._on_held_out_completed = on_held_out_completed
        self._on_recenter_completed = on_recenter_completed
        self._fitted_estimator: Optional[GazeEstimator] = None
        self._train_clean: list[CalibrationSample] = []
        self._latest_report: Optional[CalibrationReport] = None
        self._latest_held_out: Optional[HeldOutEvaluationResult] = None
        self._recenter_timer = QTimer(self)
        self._recenter_timer.setInterval(35)
        self._recenter_timer.timeout.connect(self._on_recenter_tick)
        self._recenter_countdown_start: Optional[float] = None
        self._recenter_delay_s = 0.90
        self._status_text = (
            "Look directly at the highlighted cyan target, then HOLD [Space] (or Hold Capture) "
            "until samples fill. Press [Esc] to cancel."
        )

        self.setWindowTitle("EyeControl — 9-Point Gaze Calibration")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 16, 24, 16)

        self._header = QLabel("9-Point Gaze Calibration (Hold Space while looking at the dot)")
        self._header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._header.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        self._header.setStyleSheet("color: #F8FAFC; background: rgba(15, 23, 42, 180); padding: 8px; border-radius: 8px;")

        self._info = QLabel(self._status_text)
        self._info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._info.setFont(QFont("Segoe UI", 10))
        self._info.setWordWrap(True)
        self._info.setStyleSheet("color: #CBD5E1; background: rgba(15, 23, 42, 170); padding: 8px; border-radius: 8px;")

        # Keep top (y=0.04) and bottom (y=0.96) target rows 100% unobstructed by UI banners/buttons.
        root.addStretch(2)
        root.addWidget(self._header)
        root.addWidget(self._info)
        root.addStretch(5)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)

        self._capture_btn = QPushButton("Hold to Capture Target")
        self._capture_btn.pressed.connect(self._start_confirm)
        self._capture_btn.released.connect(self._stop_confirm)

        self._next_btn = QPushButton("Next Target")
        self._next_btn.clicked.connect(self._advance_or_fit)

        self._retry_btn = QPushButton("Retry Target")
        self._retry_btn.clicked.connect(self._retry_target)

        self._reset_btn = QPushButton("Restart All")
        self._reset_btn.clicked.connect(self._restart_all)

        self._skip_test_btn = QPushButton("Skip Held-Out Test")
        self._skip_test_btn.clicked.connect(self._skip_held_out_test)
        self._skip_test_btn.hide()

        self._cancel_btn = QPushButton("Cancel (Esc)")
        self._cancel_btn.clicked.connect(self._cancel)

        for btn in (
            self._capture_btn,
            self._next_btn,
            self._retry_btn,
            self._reset_btn,
            self._skip_test_btn,
            self._cancel_btn,
        ):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setStyleSheet(
                "QPushButton { background-color: #1E293B; color: #F8FAFC; border: 1px solid #475569; "
                "padding: 8px 14px; border-radius: 6px; font-weight: 600; }"
                "QPushButton:hover { background-color: #334155; }"
            )
            btn_row.addWidget(btn)

        btn_row.addStretch(1)
        root.addLayout(btn_row)
        root.addStretch(1)

        self._fit_to_primary_screen()
        self._refresh_labels()

    @property
    def collector(self) -> CalibrationCollector:
        return self._collector

    @property
    def latest_report(self) -> Optional[CalibrationReport]:
        return self._latest_report

    @property
    def latest_held_out(self) -> Optional[HeldOutEvaluationResult]:
        return self._latest_held_out

    @property
    def stage(self) -> str:
        return self._stage

    def _fit_to_primary_screen(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())
        else:
            self.resize(1280, 720)

    def _set_button_visibility(self, recenter: bool) -> None:
        for btn in (self._capture_btn, self._next_btn, self._retry_btn, self._reset_btn):
            btn.setVisible(not recenter)

    def start_session(self) -> None:
        """Reset calibration + held-out test state, fit to active screen, and show window."""
        self._recenter_timer.stop()
        self._recenter_countdown_start = None
        self._stage = "calibrate"
        self._collector = self._cal_collector
        self._cal_collector.reset()
        self._test_collector.reset()
        self._fitted_estimator = None
        self._train_clean = []
        self._latest_report = None
        self._latest_held_out = None
        self._skip_test_btn.hide()
        self._set_button_visibility(recenter=False)
        self._status_text = (
            "Look directly at the highlighted cyan target, then HOLD [Space] (or Hold Capture) "
            "until samples fill. Press [Esc] to cancel."
        )
        self._fit_to_primary_screen()
        self._refresh_labels()
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus()

    def start_recenter_session(self) -> None:
        """Show a hands-free 1-point Center wizard that auto-captures after a brief fixation countdown."""
        self._recenter_timer.stop()
        self._stage = "recenter"
        self._collector = self._recenter_collector
        self._recenter_collector.reset()
        self._skip_test_btn.hide()
        self._set_button_visibility(recenter=True)
        self._recenter_countdown_start = time.monotonic()
        self._status_text = (
            "Hands-free 1-Point Re-Center: keep your eyes on the green Center dot — "
            "auto-capturing in ~1s (or hold Space). Press [Esc] to cancel."
        )
        self._fit_to_primary_screen()
        self._refresh_labels()
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus()
        self._recenter_timer.start()

    def _on_recenter_tick(self) -> None:
        if self._stage != "recenter" or not self.isVisible():
            self._recenter_timer.stop()
            return
        if self._recenter_countdown_start is None:
            return
        elapsed = time.monotonic() - self._recenter_countdown_start
        if not self._collector.is_confirming and elapsed >= self._recenter_delay_s:
            self._start_confirm()
            self._recenter_timer.stop()
            return
        self.update()

    def process_sample(self, sample: TrackingSample) -> None:
        """Feed one TrackingSample during calibration; collects only while user confirms."""
        if not self.isVisible():
            return
        if not self._collector.is_confirming:
            return

        added, reason = self._collector.add_sample(sample)
        count = self._collector.target_sample_count()
        if added:
            self._status_text = (
                f"Target {self._collector.current_target.label}: "
                f"{count}/{self._collector.samples_per_target} samples captured."
            )
        elif reason == "Target sample quota reached":
            self._collector.end_confirmation()
            self._advance_or_fit()
            return
        else:
            self._status_text = f"Waiting for clean frame ({reason})..."
        self._refresh_labels()
        self.update()

    def _start_confirm(self) -> None:
        self._collector.begin_confirmation(time.monotonic())
        self._refresh_labels()
        self.update()

    def _stop_confirm(self) -> None:
        self._collector.end_confirmation()
        count = self._collector.target_sample_count()
        if count >= self._collector.samples_per_target:
            self._advance_or_fit()
        else:
            self._refresh_labels()
            self.update()

    def _retry_target(self) -> None:
        self._collector.retry_current_target()
        self._status_text = f"Cleared samples for {self._collector.current_target.label}. Hold Space to capture."
        self._refresh_labels()
        self.update()

    def _restart_all(self) -> None:
        self._stage = "calibrate"
        self._collector = self._cal_collector
        self._cal_collector.reset()
        self._test_collector.reset()
        self._fitted_estimator = None
        self._train_clean = []
        self._latest_report = None
        self._latest_held_out = None
        self._skip_test_btn.hide()
        self._status_text = "Restarted 9-point calibration. Look at Top-Left and hold Space."
        self._refresh_labels()
        self.update()

    def _advance_or_fit(self) -> None:
        if self._collector.target_sample_count() < self._collector.min_samples_per_target:
            self._status_text = (
                f"Need at least {self._collector.min_samples_per_target} clean samples on "
                f"{self._collector.current_target.label} before advancing."
            )
            self._refresh_labels()
            return

        if self._collector.advance_target():
            self._status_text = (
                f"Look at {self._collector.current_target.label} and hold Space to capture."
            )
            self._refresh_labels()
            self.update()
            return

        if self._stage == "calibrate":
            self.finish_and_fit()
        elif self._stage == "recenter":
            self.finish_recenter()
        else:
            self.finish_held_out_test()

    def finish_recenter(self) -> None:
        """Finish quick 1-point center bias capture and return clean samples."""
        self._recenter_timer.stop()
        self._recenter_countdown_start = None
        self._set_button_visibility(recenter=False)
        clean, _ = self._recenter_collector.build_clean_dataset()
        self.hide()
        if self._on_recenter_completed is not None:
            self._on_recenter_completed(clean)

    def finish_and_fit(self) -> None:
        """Fit GazeEstimator and validate on held-out calibration targets."""
        clean, warnings = self._cal_collector.build_clean_dataset()
        screen = QApplication.primaryScreen()
        geo = screen.geometry() if screen is not None else self.geometry()
        est, report = GazeEstimator.fit_and_evaluate(
            samples=clean,
            targets=self._cal_collector.targets,
            screen_width_px=max(1, geo.width()),
            screen_height_px=max(1, geo.height()),
            config=self._cfg,
        )
        self._latest_report = report

        if est is not None and report.quality_passed:
            self._fitted_estimator = est
            self._train_clean = clean
            if self._enable_held_out_test:
                self._stage = "held_out_test"
                self._collector = self._test_collector
                self._test_collector.reset()
                self._skip_test_btn.show()
                self._status_text = (
                    f"CV passed ({report.model_name}, {report.mean_error_px:.0f} px). "
                    "Now look at the 5 unseen amber test dots and hold Space to measure true accuracy."
                )
                self._refresh_labels()
                self.update()
                return

            self.hide()
            self._on_completed(est, report)
            return

        warn_text = f" Warnings: {'; '.join(warnings)}." if warnings else ""
        self._status_text = (
            f"Calibration rejected ({report.model_name}, mean error {report.mean_error_px:.0f} px / "
            f"{report.mean_error_norm:.3f}): {report.rejection_reason}{warn_text} "
            "Click 'Restart All' to recalibrate or 'Cancel' to return to PREVIEW."
        )
        self._refresh_labels()
        self.update()

    def finish_held_out_test(self) -> None:
        """Evaluate on the 5 unseen targets, then optionally refine jointly across all 14 anchors."""
        if self._fitted_estimator is None or self._latest_report is None:
            return
        test_clean, _ = self._test_collector.build_clean_dataset()
        screen = QApplication.primaryScreen()
        geo = screen.geometry() if screen is not None else self.geometry()
        w, h = max(1, geo.width()), max(1, geo.height())

        held_out = self._fitted_estimator.evaluate_held_out(
            samples=test_clean,
            targets=self._test_collector.targets,
            screen_width_px=w,
            screen_height_px=h,
        )
        self._latest_held_out = held_out

        final_est = self._fitted_estimator
        final_rep = self._latest_report
        use_appearance_for_refine = self._cfg.fixed_model_name is None
        if self._cfg.fixed_model_name is None and len(test_clean) >= 5 and self._train_clean:
            # Compare Stage-1 winner vs pure eye-corner model on the unseen 5 targets;
            # disable ONNX gaze features during refinement if ONNX drifted worse across time/pose.
            eye_est, eye_rep = GazeEstimator.fit_and_evaluate(
                samples=self._train_clean,
                targets=self._cal_collector.targets,
                screen_width_px=w,
                screen_height_px=h,
                config=self._cfg,
                allow_appearance_candidates=False,
            )
            if eye_est is not None and eye_rep.quality_passed:
                eye_eval = eye_est.evaluate_held_out(test_clean, self._test_collector.targets, w, h)
                if eye_eval.mean_error_px <= held_out.mean_error_px + 2.0:
                    use_appearance_for_refine = False
                    if "appearance" in final_rep.model_name or "head" in final_rep.model_name or "blend" in final_rep.model_name:
                        final_est = eye_est
                        final_rep = eye_rep

        if self._cfg.refine_with_held_out_targets and len(test_clean) >= 12 and self._train_clean:
            merged_targets = self._cal_collector.targets + tuple(
                CalibrationTarget(
                    index=len(self._cal_collector.targets) + t.index,
                    label=t.label,
                    norm_x=t.norm_x,
                    norm_y=t.norm_y,
                )
                for t in self._test_collector.targets
            )
            offset_idx = len(self._cal_collector.targets)
            merged_samples = list(self._train_clean) + [
                CalibrationSample(
                    target_index=offset_idx + s.target_index,
                    target_x=s.target_x,
                    target_y=s.target_y,
                    features=s.features,
                    timestamp=s.timestamp,
                    confidence=s.confidence,
                )
                for s in test_clean
            ]
            refined_est, refined_rep = GazeEstimator.fit_and_evaluate(
                samples=merged_samples,
                targets=merged_targets,
                screen_width_px=w,
                screen_height_px=h,
                config=self._cfg,
                allow_appearance_candidates=use_appearance_for_refine,
            )
            if (
                refined_est is not None
                and refined_rep.quality_passed
                and refined_rep.mean_error_norm <= final_rep.mean_error_norm + 0.015
            ):
                final_est = refined_est
                final_rep = refined_rep

        self._fitted_estimator = final_est
        self._latest_report = final_rep
        self.hide()
        self._on_completed(final_est, final_rep)
        if self._on_held_out_completed is not None:
            self._on_held_out_completed(held_out, self._train_clean, test_clean, w, h)

    def _skip_held_out_test(self) -> None:
        if self._fitted_estimator is None or self._latest_report is None:
            return
        screen = QApplication.primaryScreen()
        geo = screen.geometry() if screen is not None else self.geometry()
        w, h = max(1, geo.width()), max(1, geo.height())
        empty_eval = self._fitted_estimator.evaluate_held_out([], self._test_collector.targets, w, h)
        self._latest_held_out = empty_eval
        self.hide()
        self._on_completed(self._fitted_estimator, self._latest_report)
        if self._on_held_out_completed is not None:
            self._on_held_out_completed(empty_eval, self._train_clean, [], w, h)

    def _cancel(self) -> None:
        self._recenter_timer.stop()
        self._recenter_countdown_start = None
        self._set_button_visibility(recenter=False)
        self._collector.end_confirmation()
        self.hide()
        self._on_cancelled()

    def _refresh_labels(self) -> None:
        target = self._collector.current_target
        count = self._collector.target_sample_count()
        total_targets = len(self._collector.targets)
        state = "CAPTURING" if self._collector.is_confirming else "READY"
        if self._stage == "calibrate":
            phase_title = "9-Point Calibration"
        elif self._stage == "recenter":
            phase_title = "Quick 1-Point Re-Center"
        else:
            phase_title = "5-Point Unseen Test"
        if self._stage == "recenter":
            self._header.hide()
            self._info.hide()
        else:
            self._header.show()
            self._info.show()
        self._header.setText(
            f"{phase_title} • Target {target.index + 1}/{total_targets}: {target.label} "
            f"({count}/{self._collector.samples_per_target}) • [{state}]"
        )
        self._info.setText(self._status_text)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._start_confirm()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self._cancel()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._stop_confirm()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(10, 15, 28, 235))

        w = self.width()
        h = self.height()
        active_idx = self._collector.current_target_index

        for target in self._collector.targets:
            px = int(round(target.norm_x * w))
            py = int(round(target.norm_y * h))
            done = self._collector.target_sample_count(target.index) >= self._collector.min_samples_per_target

            if target.index == active_idx:
                if self._collector.is_confirming or self._stage == "recenter":
                    ring_color = QColor("#34D399")
                elif self._stage == "held_out_test":
                    ring_color = QColor("#F59E0B")
                else:
                    ring_color = QColor("#38BDF8")
                painter.setPen(QPen(ring_color, 3))
                painter.setBrush(QColor(ring_color.red(), ring_color.green(), ring_color.blue(), 55))
                painter.drawEllipse(px - 22, py - 22, 44, 44)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(ring_color)
                painter.drawEllipse(px - 7, py - 7, 14, 14)

                if self._stage == "recenter":
                    painter.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
                    if self._collector.is_confirming:
                        progress = self._collector.target_sample_count() / max(
                            1, self._collector.samples_per_target
                        )
                        msg = f"Hold eyes on dot ({int(progress * 100)}%)"
                    elif self._recenter_countdown_start is not None:
                        rem = max(0.0, self._recenter_delay_s - (time.monotonic() - self._recenter_countdown_start))
                        msg = f"Keep eyes on dot... {rem:.1f}s"
                    else:
                        msg = "Keep eyes on dot..."
                    painter.setPen(QColor("#A7F3D0"))
                    painter.drawText(px - 140, py + 32, 280, 26, Qt.AlignmentFlag.AlignCenter, msg)
            elif done:
                painter.setPen(QPen(QColor("#10B981"), 2))
                painter.setBrush(QColor(16, 185, 129, 80))
                painter.drawEllipse(px - 10, py - 10, 20, 20)
            else:
                painter.setPen(QPen(QColor("#475569"), 1.5))
                painter.setBrush(QColor(71, 85, 105, 60))
                painter.drawEllipse(px - 8, py - 8, 16, 16)

        painter.end()
