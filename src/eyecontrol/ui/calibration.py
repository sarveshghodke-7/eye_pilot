"""Nine-point calibration UI collecting confirmed gaze samples and reporting held-out error."""

from __future__ import annotations

import time
from typing import Callable, Optional

from PySide6.QtCore import Qt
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
from eyecontrol.core.events import CalibrationReport, TrackingSample
from eyecontrol.gaze.calibration import CalibrationCollector
from eyecontrol.gaze.estimator import GazeEstimator


class CalibrationWindow(QWidget):
    """Active-display 9-point calibration wizard with explicit user-confirmed capture."""

    def __init__(
        self,
        config: CalibrationConfig,
        min_confidence: float,
        on_completed: Callable[[GazeEstimator, CalibrationReport], None],
        on_cancelled: Callable[[], None],
    ) -> None:
        super().__init__(None)
        self._cfg = config
        self._collector = CalibrationCollector(config, min_confidence=min_confidence)
        self._on_completed = on_completed
        self._on_cancelled = on_cancelled
        self._latest_report: Optional[CalibrationReport] = None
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
        root.setContentsMargins(24, 20, 24, 20)

        self._header = QLabel("9-Point Gaze Calibration (Hold Space while looking at the dot)")
        self._header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._header.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        self._header.setStyleSheet("color: #F8FAFC; background: rgba(15, 23, 42, 180); padding: 8px; border-radius: 8px;")

        self._info = QLabel(self._status_text)
        self._info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._info.setFont(QFont("Segoe UI", 10))
        self._info.setWordWrap(True)
        self._info.setStyleSheet("color: #CBD5E1; background: rgba(15, 23, 42, 170); padding: 8px; border-radius: 8px;")

        root.addWidget(self._header)
        root.addWidget(self._info)
        root.addStretch(1)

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

        self._cancel_btn = QPushButton("Cancel (Esc)")
        self._cancel_btn.clicked.connect(self._cancel)

        for btn in (self._capture_btn, self._next_btn, self._retry_btn, self._reset_btn, self._cancel_btn):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setStyleSheet(
                "QPushButton { background-color: #1E293B; color: #F8FAFC; border: 1px solid #475569; "
                "padding: 8px 14px; border-radius: 6px; font-weight: 600; }"
                "QPushButton:hover { background-color: #334155; }"
            )
            btn_row.addWidget(btn)

        btn_row.addStretch(1)
        root.addLayout(btn_row)

        self._fit_to_primary_screen()
        self._refresh_labels()

    @property
    def collector(self) -> CalibrationCollector:
        return self._collector

    @property
    def latest_report(self) -> Optional[CalibrationReport]:
        return self._latest_report

    def _fit_to_primary_screen(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())
        else:
            self.resize(1280, 720)

    def start_session(self) -> None:
        """Reset calibration state, fit to active screen, and show window."""
        self._collector.reset()
        self._latest_report = None
        self._fit_to_primary_screen()
        self._refresh_labels()
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus()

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
                f"{count}/{self._cfg.samples_per_target} samples captured."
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
        if count >= self._cfg.samples_per_target:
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
        self._collector.reset()
        self._latest_report = None
        self._status_text = "Restarted 9-point calibration. Look at Top-Left and hold Space."
        self._refresh_labels()
        self.update()

    def _advance_or_fit(self) -> None:
        if self._collector.target_sample_count() < self._cfg.min_samples_per_target:
            self._status_text = (
                f"Need at least {self._cfg.min_samples_per_target} clean samples on "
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

        self.finish_and_fit()

    def finish_and_fit(self) -> None:
        """Fit GazeEstimator and validate on held-out calibration targets."""
        clean, warnings = self._collector.build_clean_dataset()
        screen = QApplication.primaryScreen()
        geo = screen.geometry() if screen is not None else self.geometry()
        est, report = GazeEstimator.fit_and_evaluate(
            samples=clean,
            targets=self._collector.targets,
            screen_width_px=max(1, geo.width()),
            screen_height_px=max(1, geo.height()),
            config=self._cfg,
        )
        self._latest_report = report

        if est is not None and report.quality_passed:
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

    def _cancel(self) -> None:
        self._collector.end_confirmation()
        self.hide()
        self._on_cancelled()

    def _refresh_labels(self) -> None:
        target = self._collector.current_target
        count = self._collector.target_sample_count()
        state = "CAPTURING" if self._collector.is_confirming else "READY"
        self._header.setText(
            f"9-Point Calibration • Target {target.index + 1}/9: {target.label} "
            f"({count}/{self._cfg.samples_per_target}) • [{state}]"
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
            done = self._collector.target_sample_count(target.index) >= self._cfg.min_samples_per_target

            if target.index == active_idx:
                ring_color = QColor("#34D399") if self._collector.is_confirming else QColor("#38BDF8")
                painter.setPen(QPen(ring_color, 3))
                painter.setBrush(QColor(ring_color.red(), ring_color.green(), ring_color.blue(), 55))
                painter.drawEllipse(px - 22, py - 22, 44, 44)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(ring_color)
                painter.drawEllipse(px - 7, py - 7, 14, 14)
            elif done:
                painter.setPen(QPen(QColor("#10B981"), 2))
                painter.setBrush(QColor(16, 185, 129, 80))
                painter.drawEllipse(px - 10, py - 10, 20, 20)
            else:
                painter.setPen(QPen(QColor("#475569"), 1.5))
                painter.setBrush(QColor(71, 85, 105, 60))
                painter.drawEllipse(px - 8, py - 8, 16, 16)

        painter.end()
