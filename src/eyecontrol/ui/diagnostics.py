"""Diagnostics window displaying tracking state, blink scores, scroll mode, and alert log."""

from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QFont, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from eyecontrol.core.events import (
    AlertEvent,
    AppMode,
    CalibrationReport,
    GazeZone,
    HeldOutEvaluationResult,
    ScrollMode,
    TargetCandidate,
    TargetProbeReport,
    TrackingSample,
)
from eyecontrol.core.gates import GateEvaluationReport
from eyecontrol.targets.dwell import DwellState
from eyecontrol.targets.tile_selector import TileSelectorSnapshot


class DiagnosticsWindow(QMainWindow):
    """Local diagnostics panel for Phase 0–3 verification and live signal inspection."""

    def __init__(
        self,
        initial_scroll_mode: ScrollMode,
        emergency_shortcut: str,
        on_toggle_pause: Callable[[], None],
        on_scroll_mode_changed: Callable[[ScrollMode], None],
        on_simulate_target_changed: Callable[[bool], None],
        on_exit: Callable[[], None],
        show_video: bool = True,
        initial_pointer_preview: bool = True,
        initial_target_detection: bool = True,
        initial_target_highlight: bool = True,
        initial_mirror_horizontal: bool = True,
        initial_allow_recenter: bool = True,
        initial_tile_selector: bool = False,
        on_start_calibration: Optional[Callable[[], None]] = None,
        on_recenter_calibration: Optional[Callable[[], None]] = None,
        on_reset_recenter_offset: Optional[Callable[[], None]] = None,
        on_delete_calibration: Optional[Callable[[], None]] = None,
        on_pointer_preview_changed: Optional[Callable[[bool], None]] = None,
        on_target_detection_changed: Optional[Callable[[bool], None]] = None,
        on_target_highlight_changed: Optional[Callable[[bool], None]] = None,
        on_mirror_horizontal_changed: Optional[Callable[[bool], None]] = None,
        on_allow_recenter_changed: Optional[Callable[[bool], None]] = None,
        on_tile_selector_changed: Optional[Callable[[bool], None]] = None,
        on_toggle_tile_trial: Optional[Callable[[], None]] = None,
        on_cancel_tile_selector: Optional[Callable[[], None]] = None,
        on_toggle_reading_session: Optional[Callable[[float], None]] = None,
        on_check_gates: Optional[Callable[[], None]] = None,
        on_run_uia_probe: Optional[Callable[[], None]] = None,
        recenter_shortcut: str = "Ctrl+Alt+C",
        tile_selector_shortcut: str = "Ctrl+Alt+T",
        gesture_rule_text: str = "Confirm: Long blink 0.40-0.80s | Pause/Resume: Hold closed >= 1.50s",
    ) -> None:
        super().__init__()
        self._on_toggle_pause = on_toggle_pause
        self._on_scroll_mode_changed = on_scroll_mode_changed
        self._on_simulate_target_changed = on_simulate_target_changed
        self._on_exit = on_exit
        self._on_start_calibration = on_start_calibration
        self._on_recenter_calibration = on_recenter_calibration
        self._on_reset_recenter_offset = on_reset_recenter_offset
        self._on_delete_calibration = on_delete_calibration
        self._on_pointer_preview_changed = on_pointer_preview_changed
        self._on_target_detection_changed = on_target_detection_changed
        self._on_target_highlight_changed = on_target_highlight_changed
        self._on_mirror_horizontal_changed = on_mirror_horizontal_changed
        self._on_allow_recenter_changed = on_allow_recenter_changed
        self._on_tile_selector_changed = on_tile_selector_changed
        self._on_toggle_tile_trial = on_toggle_tile_trial
        self._on_cancel_tile_selector = on_cancel_tile_selector
        self._on_toggle_reading_session = on_toggle_reading_session
        self._on_check_gates = on_check_gates
        self._on_run_uia_probe = on_run_uia_probe

        self.setWindowTitle("EyeControl — Diagnostics (PREVIEW ONLY)")
        self.resize(900, 660)

        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(14, 14, 14, 14)
        main_layout.setSpacing(14)

        # Left column: camera/landmark debug preview + status controls
        left_col = QVBoxLayout()
        left_col.setSpacing(10)

        banner = QLabel("PREVIEW / OBSERVE-ONLY MODE — Real desktop actions are disabled.")
        banner.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        banner.setStyleSheet(
            "background-color: #1E293B; color: #7DD3FC; padding: 8px 10px; border-radius: 6px;"
        )
        left_col.addWidget(banner)

        self._video_label = QLabel("Waiting for webcam feed...")
        self._video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video_label.setMinimumSize(420, 315)
        self._video_label.setStyleSheet(
            "background-color: #0F172A; color: #94A3B8; border: 1px solid #334155; border-radius: 8px;"
        )
        left_col.addWidget(self._video_label, stretch=1)

        controls_row = QHBoxLayout()
        self._show_video_cb = QCheckBox("Show local landmark preview")
        self._show_video_cb.setChecked(show_video)
        controls_row.addWidget(self._show_video_cb)

        self._sim_target_cb = QCheckBox("Simulate hovered target (Open Candidate test)")
        self._sim_target_cb.toggled.connect(self._on_simulate_target_changed)
        controls_row.addWidget(self._sim_target_cb)

        self._pointer_preview_cb = QCheckBox("Show gaze cursor overlay")
        self._pointer_preview_cb.setChecked(initial_pointer_preview)
        if self._on_pointer_preview_changed is not None:
            self._pointer_preview_cb.toggled.connect(self._on_pointer_preview_changed)
        controls_row.addWidget(self._pointer_preview_cb)
        left_col.addLayout(controls_row)

        cal_row = QHBoxLayout()
        self._calibrate_btn = QPushButton("Run 9-Point Calibration")
        if self._on_start_calibration is not None:
            self._calibrate_btn.clicked.connect(self._on_start_calibration)
        else:
            self._calibrate_btn.setEnabled(False)
        cal_row.addWidget(self._calibrate_btn)

        self._recenter_btn = QPushButton(f"Re-Center 1-Pt ({recenter_shortcut})")
        if self._on_recenter_calibration is not None:
            self._recenter_btn.clicked.connect(self._on_recenter_calibration)
            self._recenter_btn.setEnabled(bool(initial_allow_recenter))
        else:
            self._recenter_btn.setEnabled(False)
        cal_row.addWidget(self._recenter_btn)

        self._reset_offset_btn = QPushButton("Reset Offset")
        if self._on_reset_recenter_offset is not None:
            self._reset_offset_btn.clicked.connect(self._on_reset_recenter_offset)
        else:
            self._reset_offset_btn.setEnabled(False)
        cal_row.addWidget(self._reset_offset_btn)

        self._delete_cal_btn = QPushButton("Delete Calibration")
        if self._on_delete_calibration is not None:
            self._delete_cal_btn.clicked.connect(self._on_delete_calibration)
        else:
            self._delete_cal_btn.setEnabled(False)
        cal_row.addWidget(self._delete_cal_btn)

        self._uia_probe_btn = QPushButton("Run UIA Probe")
        if self._on_run_uia_probe is not None:
            self._uia_probe_btn.clicked.connect(self._on_run_uia_probe)
        else:
            self._uia_probe_btn.setEnabled(False)
        cal_row.addWidget(self._uia_probe_btn)
        left_col.addLayout(cal_row)

        target_row = QHBoxLayout()
        self._target_detect_cb = QCheckBox("Live UIA target detection")
        self._target_detect_cb.setChecked(initial_target_detection)
        if self._on_target_detection_changed is not None:
            self._target_detect_cb.toggled.connect(self._on_target_detection_changed)
        target_row.addWidget(self._target_detect_cb)

        self._target_highlight_cb = QCheckBox("Highlight hovered target")
        self._target_highlight_cb.setChecked(initial_target_highlight)
        if self._on_target_highlight_changed is not None:
            self._target_highlight_cb.toggled.connect(self._on_target_highlight_changed)
        target_row.addWidget(self._target_highlight_cb)

        self._mirror_lr_cb = QCheckBox("Mirror L/R gaze")
        self._mirror_lr_cb.setChecked(initial_mirror_horizontal)
        if self._on_mirror_horizontal_changed is not None:
            self._mirror_lr_cb.toggled.connect(self._on_mirror_horizontal_changed)
        target_row.addWidget(self._mirror_lr_cb)

        self._allow_recenter_cb = QCheckBox("Allow 1-pt re-center")
        self._allow_recenter_cb.setChecked(initial_allow_recenter)
        self._allow_recenter_cb.toggled.connect(self._handle_allow_recenter_toggled)
        target_row.addWidget(self._allow_recenter_cb)
        left_col.addLayout(target_row)

        tile_row = QHBoxLayout()
        self._tile_selector_cb = QCheckBox(f"Tile Selector 3x2 ({tile_selector_shortcut})")
        self._tile_selector_cb.setChecked(initial_tile_selector)
        if self._on_tile_selector_changed is not None:
            self._tile_selector_cb.toggled.connect(self._on_tile_selector_changed)
        tile_row.addWidget(self._tile_selector_cb)

        self._tile_trial_btn = QPushButton("Start Tile Trial Test")
        if self._on_toggle_tile_trial is not None:
            self._tile_trial_btn.clicked.connect(self._on_toggle_tile_trial)
        else:
            self._tile_trial_btn.setEnabled(False)
        tile_row.addWidget(self._tile_trial_btn)

        self._tile_cancel_btn = QPushButton("Tile Back / Cancel (Esc)")
        if self._on_cancel_tile_selector is not None:
            self._tile_cancel_btn.clicked.connect(self._on_cancel_tile_selector)
        else:
            self._tile_cancel_btn.setEnabled(False)
        tile_row.addWidget(self._tile_cancel_btn)

        self._reading_duration_combo = QComboBox()
        self._reading_duration_combo.addItem("Reading 30m", 1800.0)
        self._reading_duration_combo.addItem("Reading 5m", 300.0)
        self._reading_duration_combo.addItem("Reading 1m", 60.0)
        tile_row.addWidget(self._reading_duration_combo)

        self._reading_btn = QPushButton("Start Reading Test")
        if self._on_toggle_reading_session is not None:
            self._reading_btn.clicked.connect(self._handle_reading_btn)
        else:
            self._reading_btn.setEnabled(False)
        tile_row.addWidget(self._reading_btn)

        self._check_gates_btn = QPushButton("Check Gates")
        if self._on_check_gates is not None:
            self._check_gates_btn.clicked.connect(self._on_check_gates)
        else:
            self._check_gates_btn.setEnabled(False)
        tile_row.addWidget(self._check_gates_btn)
        left_col.addLayout(tile_row)

        btn_row = QHBoxLayout()
        self._pause_btn = QPushButton(f"Pause ({emergency_shortcut})")
        self._pause_btn.clicked.connect(self._on_toggle_pause)
        btn_row.addWidget(self._pause_btn)

        exit_btn = QPushButton("Exit App")
        exit_btn.clicked.connect(self._on_exit)
        btn_row.addWidget(exit_btn)
        left_col.addLayout(btn_row)

        main_layout.addLayout(left_col, stretch=3)

        # Right column: telemetry, scroll mode, and alert log
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        status_group = QGroupBox("Tracking & Mode Telemetry")
        form = QFormLayout(status_group)

        self._mode_label = QLabel(AppMode.PREVIEW.value)
        self._mode_label.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        self._tracking_label = QLabel("Initializing...")
        self._gaze_label = QLabel("x=0.50, y=0.50 (uncalibrated)")
        self._calibration_label = QLabel("Uncalibrated (using raw iris proxy)")
        self._calibration_label.setWordWrap(True)
        self._target_label = QLabel("None")
        self._target_label.setWordWrap(True)
        self._tile_status_label = QLabel("Tile Selector OFF")
        self._tile_status_label.setWordWrap(True)
        self._reading_status_label = QLabel("Idle")
        self._reading_status_label.setWordWrap(True)
        self._gate_status_label = QLabel("PREVIEW LOCKED (0 trials)")
        self._gate_status_label.setWordWrap(True)
        self._gesture_rule_label = QLabel(gesture_rule_text)
        self._gesture_rule_label.setWordWrap(True)
        self._intent_stats_label = QLabel("No intents yet")
        self._intent_stats_label.setWordWrap(True)
        self._head_label = QLabel("yaw=0.0°, pitch=0.0°, roll=0.0°")

        self._left_blink_bar = QProgressBar()
        self._left_blink_bar.setRange(0, 100)
        self._right_blink_bar = QProgressBar()
        self._right_blink_bar.setRange(0, 100)

        self._scroll_combo = QComboBox()
        self._scroll_combo.addItem("Zone (Top / Bottom)", ScrollMode.ZONE)
        self._scroll_combo.addItem("Vertical Movement", ScrollMode.MOVEMENT)
        idx = 0 if initial_scroll_mode == ScrollMode.ZONE else 1
        self._scroll_combo.setCurrentIndex(idx)
        self._scroll_combo.currentIndexChanged.connect(self._handle_scroll_combo)

        form.addRow("App Mode:", self._mode_label)
        form.addRow("Face Tracking:", self._tracking_label)
        form.addRow("Blink Left:", self._left_blink_bar)
        form.addRow("Blink Right:", self._right_blink_bar)
        form.addRow("Gaze Estimate:", self._gaze_label)
        form.addRow("Calibration:", self._calibration_label)
        form.addRow("Hovered Target:", self._target_label)
        form.addRow("Tile Selector:", self._tile_status_label)
        form.addRow("Reading Test:", self._reading_status_label)
        form.addRow("Release Gates:", self._gate_status_label)
        form.addRow("Gesture Rule:", self._gesture_rule_label)
        form.addRow("Intent Summary:", self._intent_stats_label)
        form.addRow("Head Pose:", self._head_label)
        form.addRow("Scroll Mode:", self._scroll_combo)
        right_col.addWidget(status_group)

        log_group = QGroupBox("Recent Predicted Alerts (Not Executed)")
        log_layout = QVBoxLayout(log_group)
        self._alert_list = QListWidget()
        log_layout.addWidget(self._alert_list)
        right_col.addWidget(log_group, stretch=1)

        main_layout.addLayout(right_col, stretch=2)

        shortcut = QShortcut(QKeySequence(emergency_shortcut), self)
        shortcut.activated.connect(self._on_toggle_pause)
        if self._on_recenter_calibration is not None:
            recenter_sc = QShortcut(QKeySequence(recenter_shortcut), self)
            recenter_sc.activated.connect(self._on_recenter_calibration)
        if self._on_tile_selector_changed is not None:
            tile_sc = QShortcut(QKeySequence(tile_selector_shortcut), self)
            tile_sc.activated.connect(lambda: self._tile_selector_cb.toggle())
        if self._on_cancel_tile_selector is not None:
            esc_sc = QShortcut(QKeySequence("Escape"), self)
            esc_sc.activated.connect(self._on_cancel_tile_selector)

    @property
    def show_video_enabled(self) -> bool:
        return self._show_video_cb.isChecked()

    def _handle_scroll_combo(self, index: int) -> None:
        mode = self._scroll_combo.itemData(index)
        if isinstance(mode, ScrollMode):
            self._on_scroll_mode_changed(mode)

    def update_state(
        self,
        mode: AppMode,
        scroll_mode: ScrollMode,
        sample: Optional[TrackingSample],
        zone: GazeZone,
        error_msg: Optional[str] = None,
    ) -> None:
        """Refresh telemetry fields with latest state and sample."""
        self._mode_label.setText(mode.value if not error_msg else f"{mode.value}: {error_msg}")
        self._pause_btn.setText("Resume Preview" if mode == AppMode.PAUSED else "Pause Tracking")

        target_idx = 0 if scroll_mode == ScrollMode.ZONE else 1
        if self._scroll_combo.currentIndex() != target_idx:
            self._scroll_combo.blockSignals(True)
            self._scroll_combo.setCurrentIndex(target_idx)
            self._scroll_combo.blockSignals(False)

        if sample is None:
            return

        if sample.face_detected:
            self._tracking_label.setText(f"Detected (conf {sample.confidence:.2f})")
        else:
            self._tracking_label.setText("No face detected (actions frozen)")

        self._left_blink_bar.setValue(int(round(sample.eye_blink_left * 100)))
        self._left_blink_bar.setFormat(f"{sample.eye_blink_left:.2f}")
        self._right_blink_bar.setValue(int(round(sample.eye_blink_right * 100)))
        self._right_blink_bar.setFormat(f"{sample.eye_blink_right:.2f}")

        gaze_state = zone.value if sample.gaze_valid else "suppressed"
        kind = "calibrated" if sample.gaze_calibrated else "uncalibrated"
        src_tag = "ONNX" if sample.has_appearance_gaze else "iris"
        self._gaze_label.setText(
            f"x={sample.gaze_x:.2f}, y={sample.gaze_y:.2f} ({gaze_state}, {kind}, {src_tag})"
        )
        self._head_label.setText(
            f"yaw={sample.head_yaw_deg:+.1f}°, pitch={sample.head_pitch_deg:+.1f}°, roll={sample.head_roll_deg:+.1f}°"
        )

    def update_calibration_report(
        self,
        report: Optional[CalibrationReport],
        held_out: Optional[HeldOutEvaluationResult] = None,
        bias_offset: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """Display the current calibration CV, optional unseen evaluation, and recenter offset."""
        if report is None:
            self._calibration_label.setText("Uncalibrated (using raw iris/3D proxy)")
            return
        status = "PASS" if report.quality_passed else "REJECTED"
        text = (
            f"{status} ({report.model_name}) • CV mean {report.mean_error_px:.0f} px "
            f"(med {report.median_error_px:.0f} px)"
        )
        if held_out is not None and held_out.sample_count > 0:
            text += (
                f" | Unseen {held_out.mean_error_px:.0f} px "
                f"(R²={held_out.r2_x:.2f}/{held_out.r2_y:.2f})"
            )
        if bias_offset[0] != 0.0 or bias_offset[1] != 0.0:
            text += f" | 1-pt offset ({bias_offset[0]:+.2f}, {bias_offset[1]:+.2f})"
        if report.head_confound_warning:
            text += " [pose-robust]"
        self._calibration_label.setText(text)

    def update_target_status(
        self,
        candidate: Optional[TargetCandidate],
        dwell: Optional[DwellState],
    ) -> None:
        """Display the resolved desktop target, confidence, dwell status, or unsupported reason."""
        if candidate is None:
            self._target_label.setText("None")
            return
        if not candidate.is_actionable:
            self._target_label.setText(
                f"Ineligible ({candidate.source}, {candidate.confidence:.2f}): "
                f"{candidate.unsupported_reason or candidate.label}"
            )
            return
        pct = int(round((dwell.progress if dwell is not None else 0.0) * 100))
        ready = "READY" if (dwell is not None and dwell.eligible) else f"dwell {pct}%"
        self._target_label.setText(
            f"{candidate.label} [{candidate.control_type}, {candidate.source}, "
            f"{candidate.confidence * 100:.0f}%, {ready}]"
        )

    def update_intent_summary(
        self,
        counts: dict[str, int],
        pending_nav_label: Optional[str] = None,
    ) -> None:
        """Display session intent counters and any pending directional confirmation."""
        summary_parts: list[str] = []
        if pending_nav_label:
            summary_parts.append(f"Pending confirm: {pending_nav_label} (blink once)")
        if counts:
            ordered = (
                ("OPEN_CANDIDATE", "Open"),
                ("CLOSE_CANDIDATE", "Close"),
                ("CONFIRM_CANDIDATE", "NavConfirm"),
                ("SCROLL_UP_CANDIDATE", "ScrollUp"),
                ("SCROLL_DOWN_CANDIDATE", "ScrollDown"),
                ("SWITCH_PREVIOUS_CANDIDATE", "Prev"),
                ("SWITCH_NEXT_CANDIDATE", "Next"),
                ("BLINK", "Blink"),
            )
            counters = [f"{label}:{counts[key]}" for key, label in ordered if counts.get(key, 0) > 0]
            if counters:
                summary_parts.append(" | ".join(counters))
        self._intent_stats_label.setText(" — ".join(summary_parts) if summary_parts else "No intents yet")

    def show_probe_report(self, report: TargetProbeReport) -> None:
        """Show UIA capability probe results in a clear non-blocking summary dialog."""
        lines = [
            f"Backend: {report.backend_name} (UIA available: {report.uia_available}, DPI aware: {report.dpi_aware})",
            "",
            "Probed surfaces:",
        ]
        for item in report.items:
            status = "OK" if item.accessible else "UNSUPPORTED/BLOCKED"
            lines.append(f"- {item.surface}: [{status}] {item.detail}")
        lines.append("")
        lines.append("Known limitations:")
        for lim in report.limitations:
            lines.append(f"- {lim}")
        QMessageBox.information(self, "EyeControl — Windows UIA Capability Probe", "\n".join(lines))

    def update_video_frame(self, frame_bgr: Optional[np.ndarray]) -> None:
        """Render an in-memory BGR preview frame onto the diagnostics canvas."""
        if not self.show_video_enabled:
            self._video_label.setPixmap(QPixmap())
            self._video_label.setText("Local video preview hidden (tracking still active)")
            return
        if frame_bgr is None:
            return

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            self._video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._video_label.setPixmap(pixmap)

    def append_alert(self, alert: AlertEvent) -> None:
        """Prepend an AlertEvent summary to the diagnostics list."""
        target = f" [{alert.target_label}]" if alert.target_label else ""
        entry = f"{alert.action_label}{target} ({alert.confidence * 100:.0f}%) — {alert.reason}"
        self._alert_list.insertItem(0, entry)
        while self._alert_list.count() > 50:
            self._alert_list.takeItem(self._alert_list.count() - 1)

    def _handle_allow_recenter_toggled(self, checked: bool) -> None:
        self._recenter_btn.setEnabled(bool(checked and self._on_recenter_calibration is not None))
        if self._on_allow_recenter_changed is not None:
            self._on_allow_recenter_changed(bool(checked))

    def set_allow_recenter_state(self, enabled: bool) -> None:
        self._allow_recenter_cb.blockSignals(True)
        self._allow_recenter_cb.setChecked(bool(enabled))
        self._allow_recenter_cb.blockSignals(False)
        self._recenter_btn.setEnabled(bool(enabled and self._on_recenter_calibration is not None))

    def set_tile_selector_state(self, enabled: bool, trial_active: bool = False) -> None:
        self._tile_selector_cb.blockSignals(True)
        self._tile_selector_cb.setChecked(bool(enabled))
        self._tile_selector_cb.blockSignals(False)
        self._tile_trial_btn.setText("Stop Tile Trial Test" if trial_active else "Start Tile Trial Test")

    def update_tile_selector_status(self, snapshot: Optional[TileSelectorSnapshot]) -> None:
        if snapshot is None or not snapshot.active:
            self._tile_status_label.setText("Tile Selector OFF")
            self._tile_trial_btn.setText("Start Tile Trial Test")
            return
        self._tile_trial_btn.setText("Stop Tile Trial Test" if snapshot.trial_active else "Start Tile Trial Test")
        if snapshot.stage.value == "TILE_PICK" and snapshot.locked_region is not None:
            base = (
                f"{snapshot.locked_region.label} • Page {snapshot.page_index + 1}/{snapshot.page_count} "
                f"({snapshot.total_targets_in_region} targets)"
            )
        else:
            reg_lbl = (
                snapshot.regions[snapshot.highlighted_region_index].label
                if snapshot.highlighted_region_index is not None
                else "none"
            )
            base = f"Region pick ({reg_lbl})"
        if snapshot.trial_active or snapshot.trial_stats_text != "No trials run":
            base += f" | {snapshot.trial_stats_text}"
        if snapshot.last_confirmed_label:
            base += f" | Last: {snapshot.last_confirmed_label}"
        self._tile_status_label.setText(base)

    def _handle_reading_btn(self) -> None:
        if self._on_toggle_reading_session is None:
            return
        dur = float(self._reading_duration_combo.currentData() or 1800.0)
        self._on_toggle_reading_session(dur)

    def update_reading_status(self, text: str, active: bool) -> None:
        self._reading_status_label.setText(text)
        self._reading_btn.setText("Stop Reading Test" if active else "Start Reading Test")
        self._reading_duration_combo.setEnabled(not active)

    def update_gate_status(self, report: GateEvaluationReport) -> None:
        self._gate_status_label.setText(report.short_status_line())

    def show_gate_report(self, report: GateEvaluationReport) -> None:
        lines = [
            f"Summary: {report.short_status_line()}",
            f"Compatible v4 Calibration Traces: {report.calibration_trace_count}",
            "",
        ]
        for idx, g in enumerate(report.gates, start=1):
            tag = "PASS" if g.passed else "FAIL"
            lines.append(f"Gate {idx} [{tag}] {g.name}")
            lines.append(f"  Required: {g.required}")
            lines.append(f"  Measured: {g.measured}")
            if not g.passed:
                lines.append(f"  Blocker : {g.summary}")
        if report.region_accuracy:
            lines.append("")
            lines.append("Per-region confirmed accuracy:")
            for reg_lbl, stats in report.region_accuracy.items():
                lines.append(
                    f"  - {reg_lbl}: {stats['correct']}/{stats['confirmed']} ({stats['accuracy'] * 100:.1f}%)"
                )
        QMessageBox.information(self, "EyeControl — Pre-Action Release Gates (PREVIEW ONLY)", "\n".join(lines))

    def closeEvent(self, event: QCloseEvent) -> None:
        # Closing the diagnostics window hides it to the tray instead of killing background preview.
        event.ignore()
        self.hide()

