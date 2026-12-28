"""System tray integration with pause/resume, scroll-mode toggle, and exit controls."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon, QWidget

from eyecontrol.core.events import AppMode, ScrollMode


def _create_tray_icon(color_hex: str = "#38BDF8") -> QIcon:
    """Create a simple programmatic eye-badge icon so no external icon asset is required."""
    pm = QPixmap(64, 64)
    pm.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("#0F172A"))
    painter.setPen(QColor(color_hex))
    painter.drawEllipse(4, 4, 56, 56)
    painter.setBrush(QColor(color_hex))
    painter.drawEllipse(20, 20, 24, 24)
    painter.setBrush(QColor("#0F172A"))
    painter.drawEllipse(27, 27, 10, 10)
    painter.end()
    return QIcon(pm)


class EyeControlTray(QSystemTrayIcon):
    """Windows system tray icon providing Phase 1 status and safe controls."""

    def __init__(
        self,
        parent: QWidget | None,
        on_open_diagnostics: Callable[[], None],
        on_toggle_pause: Callable[[], None],
        on_scroll_mode_changed: Callable[[ScrollMode], None],
        on_exit: Callable[[], None],
        initial_scroll_mode: ScrollMode = ScrollMode.ZONE,
        on_start_calibration: Optional[Callable[[], None]] = None,
        on_recenter_calibration: Optional[Callable[[], None]] = None,
        on_reset_recenter_offset: Optional[Callable[[], None]] = None,
        on_delete_calibration: Optional[Callable[[], None]] = None,
        on_toggle_tile_selector: Optional[Callable[[], None]] = None,
        on_toggle_tile_trial: Optional[Callable[[], None]] = None,
        on_check_gates: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(_create_tray_icon(), parent)
        self.setToolTip("EyeControl (PREVIEW ONLY)")

        menu = QMenu(parent)
        self._mode_header = QAction("Mode: PREVIEW (Actions Disabled)", menu)
        self._mode_header.setEnabled(False)
        menu.addAction(self._mode_header)
        menu.addSeparator()

        open_action = QAction("Open Diagnostics", menu)
        open_action.triggered.connect(on_open_diagnostics)
        menu.addAction(open_action)

        if on_start_calibration is not None:
            cal_action = QAction("Run 9-Point Calibration", menu)
            cal_action.triggered.connect(on_start_calibration)
            menu.addAction(cal_action)

        self._recenter_action: Optional[QAction] = None
        if on_recenter_calibration is not None:
            recenter_action = QAction("Quick Re-Center (1-Point)", menu)
            recenter_action.triggered.connect(on_recenter_calibration)
            menu.addAction(recenter_action)
            self._recenter_action = recenter_action

        if on_reset_recenter_offset is not None:
            reset_off_action = QAction("Reset 1-Point Offset", menu)
            reset_off_action.triggered.connect(on_reset_recenter_offset)
            menu.addAction(reset_off_action)

        if on_delete_calibration is not None:
            del_cal_action = QAction("Delete Calibration", menu)
            del_cal_action.triggered.connect(on_delete_calibration)
            menu.addAction(del_cal_action)

        self._tile_action: Optional[QAction] = None
        if on_toggle_tile_selector is not None:
            tile_action = QAction("Tile Selector (3x2)", menu, checkable=True)
            tile_action.triggered.connect(on_toggle_tile_selector)
            menu.addAction(tile_action)
            self._tile_action = tile_action

        if on_toggle_tile_trial is not None:
            trial_action = QAction("Start / Stop Tile Trial", menu)
            trial_action.triggered.connect(on_toggle_tile_trial)
            menu.addAction(trial_action)

        if on_check_gates is not None:
            gate_action = QAction("Check Release Gates", menu)
            gate_action.triggered.connect(on_check_gates)
            menu.addAction(gate_action)

        self._pause_action = QAction("Pause Tracking", menu)
        self._pause_action.triggered.connect(on_toggle_pause)
        menu.addAction(self._pause_action)

        scroll_menu = menu.addMenu("Scroll Mode")
        scroll_group = QActionGroup(scroll_menu)
        scroll_group.setExclusive(True)

        self._zone_action = QAction("Zone (Top / Bottom)", scroll_menu, checkable=True)
        self._movement_action = QAction("Vertical Movement", scroll_menu, checkable=True)
        self._zone_action.setChecked(initial_scroll_mode == ScrollMode.ZONE)
        self._movement_action.setChecked(initial_scroll_mode == ScrollMode.MOVEMENT)
        self._zone_action.triggered.connect(lambda: on_scroll_mode_changed(ScrollMode.ZONE))
        self._movement_action.triggered.connect(lambda: on_scroll_mode_changed(ScrollMode.MOVEMENT))
        scroll_group.addAction(self._zone_action)
        scroll_group.addAction(self._movement_action)
        scroll_menu.addAction(self._zone_action)
        scroll_menu.addAction(self._movement_action)

        menu.addSeparator()
        exit_action = QAction("Exit EyeControl", menu)
        exit_action.triggered.connect(on_exit)
        menu.addAction(exit_action)

        self.setContextMenu(menu)
        self.activated.connect(self._handle_activated)

    def _handle_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            # Triggering the tray icon opens the diagnostics/settings window.
            for action in self.contextMenu().actions():
                if action.text() == "Open Diagnostics":
                    action.trigger()
                    break

    def set_recenter_enabled(self, enabled: bool) -> None:
        if self._recenter_action is not None:
            self._recenter_action.setEnabled(bool(enabled))

    def set_tile_selector_checked(self, checked: bool) -> None:
        if self._tile_action is not None:
            self._tile_action.setChecked(bool(checked))

    def update_state(self, mode: AppMode, scroll_mode: ScrollMode) -> None:
        """Update tray tooltip, icon color, pause label, and scroll mode checkmarks."""
        self._mode_header.setText(f"Mode: {mode.value} (No OS Actions)")
        self._pause_action.setText("Resume Preview" if mode == AppMode.PAUSED else "Pause Tracking")
        self._zone_action.setChecked(scroll_mode == ScrollMode.ZONE)
        self._movement_action.setChecked(scroll_mode == ScrollMode.MOVEMENT)

        if mode == AppMode.ERROR:
            self.setIcon(_create_tray_icon("#F87171"))
        elif mode == AppMode.PAUSED:
            self.setIcon(_create_tray_icon("#FBBF24"))
        else:
            self.setIcon(_create_tray_icon("#38BDF8"))
        self.setToolTip(f"EyeControl — {mode.value} ({scroll_mode.value})")

