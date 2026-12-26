"""Non-activating, click-through PySide6 overlay for Phase 2 3x2 regions and large tiles."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QApplication, QWidget

from eyecontrol.targets.resolver import physical_to_logical_bounds
from eyecontrol.targets.tile_selector import TileSelectorSnapshot, TileSelectorStage
from eyecontrol.ui.overlay import _apply_non_activating_overlay_flags


class TileSelectorOverlay(QWidget):
    """Transparent, non-focus-stealing full-screen overlay for 3x2 regions and <= 6 large tiles."""

    def __init__(self) -> None:
        super().__init__(None)
        self._snapshot: Optional[TileSelectorSnapshot] = None
        _apply_non_activating_overlay_flags(self)

    def update_snapshot(self, snapshot: Optional[TileSelectorSnapshot]) -> None:
        """Render the latest TileSelectorSnapshot or hide when inactive."""
        if snapshot is None or not snapshot.active or snapshot.stage == TileSelectorStage.INACTIVE:
            self._snapshot = None
            self.hide()
            return
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.geometry()
            if self.geometry() != geo:
                self.setGeometry(geo)
        else:
            if self.width() <= 0 or self.height() <= 0:
                self.resize(1536, 864)
        self._snapshot = snapshot
        if not self.isVisible():
            self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        snap = self._snapshot
        if snap is None or not snap.active:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = max(1, self.width())
        h = max(1, self.height())

        if snap.stage == TileSelectorStage.REGION_PICK:
            self._paint_region_stage(painter, snap, w, h)
        elif snap.stage == TileSelectorStage.TILE_PICK:
            self._paint_tile_stage(painter, snap, w, h)

        if snap.trial_active and snap.trial_prompt:
            self._paint_trial_banner(painter, snap, w)
        painter.end()

    def _paint_region_stage(
        self,
        painter: QPainter,
        snap: TileSelectorSnapshot,
        w: int,
        h: int,
    ) -> None:
        for reg in snap.regions:
            rx = int(round(reg.norm_left * w))
            ry = int(round(reg.norm_top * h))
            rw = max(1, int(round((reg.norm_right - reg.norm_left) * w)))
            rh = max(1, int(round((reg.norm_bottom - reg.norm_top) * h)))
            rect = QRect(rx + 4, ry + 4, max(8, rw - 8), max(8, rh - 8))
            highlighted = reg.index == snap.highlighted_region_index

            if highlighted:
                painter.setPen(QPen(QColor(56, 189, 248, 225), 3))
                painter.setBrush(QColor(56, 189, 248, 36))
            else:
                painter.setPen(QPen(QColor(148, 163, 184, 110), 1, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(15, 23, 42, 18))
            painter.drawRoundedRect(rect, 12, 12)

            badge_rect = QRect(rect.left() + 12, rect.top() + 12, 170, 28)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(15, 23, 42, 200 if highlighted else 145))
            painter.drawRoundedRect(badge_rect, 8, 8)
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold if highlighted else QFont.Weight.Normal))
            painter.setPen(QColor("#7DD3FC" if highlighted else "#CBD5E1"))
            confirm_tag = "LONG BLINK" if snap.confirm_gesture_mode == "long_blink" else "1 BLINK"
            painter.drawText(
                badge_rect.adjusted(10, 0, -8, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                f"{reg.index + 1}. {reg.label}" + (f" • {confirm_tag}" if highlighted else ""),
            )

    def _paint_tile_stage(
        self,
        painter: QPainter,
        snap: TileSelectorSnapshot,
        w: int,
        h: int,
    ) -> None:
        painter.fillRect(0, 0, w, h, QColor(15, 23, 42, 125))

        # Highlight the real target location gently on the desktop behind tiles if hovered.
        hovered = next((t for t in snap.tiles if t.slot_index == snap.highlighted_tile_slot), None)
        if hovered is not None and hovered.target is not None:
            screen = QApplication.primaryScreen()
            dpr = screen.devicePixelRatio() if screen is not None else 1.0
            logical = physical_to_logical_bounds(hovered.target.bounds, device_pixel_ratio=dpr)
            origin = self.geometry().topLeft()
            target_rect = QRect(
                logical.left - origin.x(),
                logical.top - origin.y(),
                max(6, logical.width),
                max(6, logical.height),
            )
            painter.setPen(QPen(QColor(52, 211, 153, 230), 2, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(52, 211, 153, 35))
            painter.drawRoundedRect(target_rect, 6, 6)

        # Header instruction bar above tiles
        reg_name = snap.locked_region.label if snap.locked_region is not None else "Region"
        header_rect = QRect(max(24, w // 2 - 310), h - 46, min(620, w - 48), 34)
        painter.setPen(QPen(QColor(71, 85, 105, 200), 1))
        painter.setBrush(QColor(15, 23, 42, 230))
        painter.drawRoundedRect(header_rect, 10, 10)
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        painter.setPen(QColor("#E2E8F0"))
        confirm_rule = "Long-Blink (0.4-0.8s)" if snap.confirm_gesture_mode == "long_blink" else "Single-Blink"
        painter.drawText(
            header_rect,
            Qt.AlignmentFlag.AlignCenter,
            f"{reg_name}: {snap.total_targets_in_region} target(s) • Page {snap.page_index + 1}/{snap.page_count} • "
            f"{confirm_rule} = Confirm • Double-Blink / Esc = Cancel",
        )

        pad_x = 18
        pad_top = 66 if snap.trial_active else 22
        pad_bottom = 60
        usable_w = max(200, w - pad_x * 2)
        usable_h = max(200, h - pad_top - pad_bottom)

        for tile in snap.tiles:
            tx = pad_x + int(round(tile.norm_left * usable_w)) + 10
            ty = pad_top + int(round(tile.norm_top * usable_h)) + 10
            tw = max(40, int(round((tile.norm_right - tile.norm_left) * usable_w)) - 20)
            th = max(40, int(round((tile.norm_bottom - tile.norm_top) * usable_h)) - 20)
            card = QRect(tx, ty, tw, th)
            highlighted = tile.slot_index == snap.highlighted_tile_slot

            if tile.kind in ("next_page", "prev_page"):
                accent = QColor("#F59E0B")
                bg = QColor(45, 32, 18, 228 if highlighted else 195)
            elif tile.kind == "cancel":
                accent = QColor("#F87171")
                bg = QColor(45, 22, 28, 228 if highlighted else 195)
            else:
                accent = QColor("#34D399" if highlighted else "#38BDF8")
                bg = QColor(15, 23, 42, 232 if highlighted else 200)

            painter.setPen(QPen(accent, 4 if highlighted else 2))
            painter.setBrush(bg)
            painter.drawRoundedRect(card, 16, 16)

            # Title inside tile
            painter.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
            painter.setPen(QColor("#F8FAFC"))
            text_rect = card.adjusted(20, 22, -20, -48)
            painter.drawText(
                text_rect,
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                tile.label,
            )

            # Subtitle inside tile
            painter.setFont(QFont("Segoe UI", 10))
            painter.setPen(accent)
            sub_rect = card.adjusted(20, card.height() - 48, -20, -14)
            confirm_hint = (
                " • LONG BLINK (0.4-0.8s)" if snap.confirm_gesture_mode == "long_blink" else " • 1 BLINK TO CONFIRM"
            )
            painter.drawText(
                sub_rect,
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                tile.subtitle + (confirm_hint if highlighted else ""),
            )

    def _paint_trial_banner(
        self,
        painter: QPainter,
        snap: TileSelectorSnapshot,
        w: int,
    ) -> None:
        banner = QRect(max(20, w // 2 - 340), 14, min(680, w - 40), 42)
        painter.setPen(QPen(QColor(251, 191, 36, 225), 2))
        painter.setBrush(QColor(15, 23, 42, 235))
        painter.drawRoundedRect(banner, 10, 10)
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        painter.setPen(QColor("#FDE68A"))
        painter.drawText(
            banner.adjusted(12, 0, -12, 0),
            Qt.AlignmentFlag.AlignCenter,
            snap.trial_prompt,
        )

