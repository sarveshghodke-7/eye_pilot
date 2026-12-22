"""Non-modal, non-focus-stealing, click-through PySide6 alert toast and status pill."""

from __future__ import annotations

import time
from typing import Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QVBoxLayout, QWidget

from eyecontrol.config.settings import UIConfig
from eyecontrol.core.events import AlertEvent, AppMode, TargetCandidate
from eyecontrol.targets.resolver import physical_to_logical_bounds


def _apply_non_activating_overlay_flags(widget: QWidget) -> None:
    """Configure window flags so the overlay stays on top without stealing focus or clicks."""
    flags = (
        Qt.WindowType.FramelessWindowHint
        | Qt.WindowType.WindowStaysOnTopHint
        | Qt.WindowType.Tool
        | Qt.WindowType.WindowDoesNotAcceptFocus
        | Qt.WindowType.WindowTransparentForInput
    )
    widget.setWindowFlags(flags)
    widget.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
    widget.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
    widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)


class StatusIndicatorPill(QWidget):
    """Persistent, click-through camera-active and operating mode pill."""

    def __init__(self) -> None:
        super().__init__(None)
        _apply_non_activating_overlay_flags(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._label = QLabel("PREVIEW • CAM INIT")
        self._label.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        self._label.setStyleSheet(
            "QLabel {"
            "  background-color: rgba(20, 24, 33, 215);"
            "  color: #E2E8F0;"
            "  border: 1px solid rgba(56, 189, 248, 170);"
            "  border-radius: 12px;"
            "  padding: 6px 12px;"
            "}"
        )
        layout.addWidget(self._label)
        self._position_top_right()

    def _position_top_right(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        self.adjustSize()
        x = geo.right() - self.width() - 20
        y = geo.top() + 18
        self.move(x, y)

    def update_status(self, mode: AppMode, camera_active: bool, face_detected: bool) -> None:
        cam_text = "CAM ON" if camera_active else "CAM OFF"
        face_text = "FACE OK" if face_detected else "NO FACE"
        self._label.setText(f"{mode.value} • {cam_text} • {face_text}")

        if mode == AppMode.ERROR:
            border = "rgba(248, 113, 113, 210)"
        elif mode == AppMode.PAUSED:
            border = "rgba(251, 191, 36, 200)"
        elif face_detected:
            border = "rgba(52, 211, 153, 200)"
        else:
            border = "rgba(56, 189, 248, 170)"

        self._label.setStyleSheet(
            "QLabel {"
            "  background-color: rgba(20, 24, 33, 215);"
            "  color: #F8FAFC;"
            f"  border: 1px solid {border};"
            "  border-radius: 12px;"
            "  padding: 6px 12px;"
            "}"
        )
        self._position_top_right()


class AlertOverlay(QWidget):
    """Translucent, non-activating toast overlay showing predicted Phase 1 actions."""

    def __init__(self, ui_config: UIConfig | None = None) -> None:
        super().__init__(None)
        self._cfg = ui_config or UIConfig()
        self._last_shown_at: float = 0.0
        _apply_non_activating_overlay_flags(self)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._card = QFrame()
        card_layout = QVBoxLayout(self._card)
        card_layout.setContentsMargins(16, 12, 16, 12)
        card_layout.setSpacing(4)

        self._badge = QLabel("PREVIEW ONLY • NO OS ACTION")
        self._badge.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))

        self._title = QLabel("Action")
        self._title.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))

        self._details = QLabel("")
        self._details.setFont(QFont("Segoe UI", 9))
        self._details.setWordWrap(True)

        card_layout.addWidget(self._badge)
        card_layout.addWidget(self._title)
        card_layout.addWidget(self._details)
        outer.addWidget(self._card)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)

        self.setFixedWidth(360)
        self._apply_style(high_risk=False)

    def _apply_style(self, high_risk: bool) -> None:
        accent = QColor("#F59E0B") if high_risk else QColor("#38BDF8")
        border_rgba = f"rgba({accent.red()}, {accent.green()}, {accent.blue()}, 220)"
        badge_color = "#FBBF24" if high_risk else "#7DD3FC"
        self._card.setStyleSheet(
            "QFrame {"
            "  background-color: rgba(15, 23, 42, 225);"
            f"  border: 2px solid {border_rgba};"
            "  border-radius: 12px;"
            "}"
        )
        self._badge.setStyleSheet(f"color: {badge_color}; background: transparent; border: none;")
        self._title.setStyleSheet("color: #F8FAFC; background: transparent; border: none;")
        self._details.setStyleSheet("color: #CBD5E1; background: transparent; border: none;")

    def _position_top_center(self) -> None:
        """Position the horizontal alert toast at top-center just below the webcam."""
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        self.adjustSize()
        x = geo.center().x() - self.width() // 2
        y = geo.top() + 14
        self.move(x, y)

    def show_alert(self, alert: AlertEvent, bypass_rate_limit: Optional[bool] = None) -> bool:
        """Display an AlertEvent without stealing focus; returns True if displayed."""
        now = time.monotonic()
        force = alert.high_risk if bypass_rate_limit is None else bypass_rate_limit
        if not force and (now - self._last_shown_at) < self._cfg.alert_rate_limit_s:
            return False

        self._last_shown_at = now
        self._apply_style(high_risk=alert.high_risk)

        target_part = f" • Target: {alert.target_label}" if alert.target_label else ""
        self._title.setText(f"{alert.action_label} ({alert.confidence * 100:.0f}%)")
        self._details.setText(f"{alert.reason}{target_part}")

        self._position_top_center()
        self.show()
        self.raise_()

        duration = (
            self._cfg.high_risk_alert_duration_ms if alert.high_risk else self._cfg.alert_duration_ms
        )
        self._hide_timer.start(duration)
        return True


class GazeCursorOverlay(QWidget):
    """Non-activating, click-through gaze marker rendered in PREVIEW mode (never moves OS cursor)."""

    def __init__(self, radius_px: int = 14) -> None:
        super().__init__(None)
        self._radius = max(6, int(radius_px))
        self._calibrated = False
        self._confidence = 0.0
        self._snapped = False
        _apply_non_activating_overlay_flags(self)
        size = self._radius * 2 + 12
        self.setFixedSize(size, size)

    def update_position(
        self,
        norm_x: float,
        norm_y: float,
        confidence: float,
        calibrated: bool,
        visible: bool = True,
        snapped: bool = False,
    ) -> None:
        """Move the preview gaze marker on the primary screen or hide when invalid."""
        if not visible:
            self.hide()
            return
        screen = QApplication.primaryScreen()
        if screen is None:
            self.hide()
            return

        geo = screen.geometry()
        half_w = self.width() // 2
        half_h = self.height() // 2
        cx = geo.left() + int(round(max(0.0, min(1.0, norm_x)) * max(1, geo.width() - 1)))
        cy = geo.top() + int(round(max(0.0, min(1.0, norm_y)) * max(1, geo.height() - 1)))
        min_x = geo.left() + half_w
        max_x = max(min_x, geo.right() - half_w)
        min_y = geo.top() + half_h
        max_y = max(min_y, geo.bottom() - half_h)
        cx = max(min_x, min(max_x, cx))
        cy = max(min_y, min(max_y, cy))
        self._calibrated = calibrated
        self._confidence = confidence
        self._snapped = snapped
        self.move(cx - half_w, cy - half_h)
        if not self.isVisible():
            self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        alpha = int(120 + 115 * max(0.0, min(1.0, self._confidence)))
        ring_color = QColor(52, 211, 153, alpha) if self._calibrated else QColor(56, 189, 248, alpha)
        fill_color = QColor(52, 211, 153, 55) if self._calibrated else QColor(56, 189, 248, 45)

        center = self.rect().center()
        if self._snapped:
            snap_color = QColor(16, 185, 129, min(240, alpha + 20))
            painter.setPen(QPen(snap_color, 1.5, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, self._radius + 4, self._radius + 4)

        painter.setPen(QPen(ring_color, 2.5))
        painter.setBrush(fill_color)
        painter.drawEllipse(center, self._radius, self._radius)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(ring_color)
        painter.drawEllipse(center, 3, 3)
        painter.end()


class TargetHighlightOverlay(QWidget):
    """Non-activating, click-through bounding highlight around a hovered UI candidate."""

    def __init__(self) -> None:
        super().__init__(None)
        self._label = ""
        self._confidence = 0.0
        self._progress = 0.0
        self._eligible = False
        self._pad = 4
        self._header_h = 22
        _apply_non_activating_overlay_flags(self)

    def update_target(
        self,
        candidate: Optional[TargetCandidate],
        dwell_progress: float = 0.0,
        eligible: bool = False,
        visible: bool = True,
    ) -> None:
        """Position and render highlight around an actionable candidate, or hide."""
        if (
            not visible
            or candidate is None
            or not candidate.is_actionable
            or candidate.bounds.width <= 0
            or candidate.bounds.height <= 0
        ):
            self.hide()
            return

        screen = QApplication.primaryScreen()
        dpr = screen.devicePixelRatio() if screen is not None else 1.0
        logical = physical_to_logical_bounds(candidate.bounds, device_pixel_ratio=dpr)

        snap_tag = " • SNAP" if candidate.source == "uia-snap" else ""
        self._label = f"{candidate.label} ({candidate.confidence * 100:.0f}%{snap_tag})"
        self._confidence = candidate.confidence
        self._progress = max(0.0, min(1.0, dwell_progress))
        self._eligible = eligible

        x = logical.left - self._pad
        y = max(0, logical.top - self._pad - self._header_h)
        w = max(80, logical.width + self._pad * 2)
        h = logical.height + self._pad * 2 + self._header_h
        self.setGeometry(x, y, w, h)
        if not self.isVisible():
            self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        accent = QColor("#34D399") if self._eligible else QColor("#38BDF8")
        fill = QColor(accent.red(), accent.green(), accent.blue(), 36 if self._eligible else 22)

        box_y = self._header_h
        box_h = max(8, self.height() - self._header_h - 1)
        box_w = max(8, self.width() - 1)

        # Target bounding outline
        painter.setPen(QPen(accent, 2.5 if self._eligible else 2.0))
        painter.setBrush(fill)
        painter.drawRoundedRect(1, box_y, box_w - 1, box_h - 1, 6, 6)

        # Dwell progress bar across top of highlight box
        if self._progress > 0.0:
            bar_w = int(round((box_w - 4) * self._progress))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(accent)
            painter.drawRoundedRect(2, box_y + 1, max(4, bar_w), 3, 1.5, 1.5)

        # Small non-intrusive caption pill above target box
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        pill_w = min(box_w, max(90, len(self._label) * 7 + 16))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(15, 23, 42, 215))
        painter.drawRoundedRect(1, 0, pill_w, self._header_h - 2, 6, 6)
        painter.setPen(accent)
        painter.drawText(8, 0, pill_w - 12, self._header_h - 2, Qt.AlignmentFlag.AlignVCenter, self._label)
        painter.end()



