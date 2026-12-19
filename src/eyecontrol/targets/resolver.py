"""Layered desktop target resolver (Windows UIA -> window geometry -> optional OCR fallback)."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Optional, Protocol

from eyecontrol.config.settings import TargetConfig
from eyecontrol.core.events import TargetBounds, TargetCandidate

_ACTIONABLE_UIA_TYPES = {
    "Button",
    "MenuItem",
    "ListItem",
    "TabItem",
    "Hyperlink",
    "TreeItem",
    "CheckBox",
    "RadioButton",
    "ComboBox",
    "SplitButton",
    "Edit",
    "DataItem",
}

_CONTAINER_UIA_TYPES = {
    "Window",
    "Pane",
    "Document",
    "Group",
    "ToolBar",
    "MenuBar",
    "TitleBar",
    "ScrollBar",
    "Custom",
}


@dataclass(frozen=True)
class RawTargetMatch:
    """Raw hit returned by a target backend before confidence and size gating."""

    target_id: str
    label: str
    control_type: str
    bounds: TargetBounds
    source: str
    base_confidence: float
    process_id: int = 0
    class_name: str = ""
    enabled: bool = True
    unsupported_reason: str = ""


class TargetBackend(Protocol):
    """Protocol implemented by each layered target resolution backend."""

    def hit_test(self, phys_x: int, phys_y: int) -> Optional[RawTargetMatch]:
        """Return a RawTargetMatch at physical screen coordinates (phys_x, phys_y), or None."""


def normalized_to_physical(
    norm_x: float,
    norm_y: float,
    screen_left_px: int,
    screen_top_px: int,
    screen_width_px: int,
    screen_height_px: int,
    device_pixel_ratio: float = 1.0,
) -> tuple[int, int]:
    """Convert normalized [0..1] gaze coordinates to physical Win32 screen coordinates."""
    dpr = max(1.0, float(device_pixel_ratio))
    lx = screen_left_px + max(0.0, min(1.0, norm_x)) * max(1, screen_width_px)
    ly = screen_top_px + max(0.0, min(1.0, norm_y)) * max(1, screen_height_px)
    return (int(round(lx * dpr)), int(round(ly * dpr)))


def physical_to_logical_bounds(
    bounds: TargetBounds,
    device_pixel_ratio: float = 1.0,
) -> TargetBounds:
    """Convert physical Win32 RECT bounds to Qt logical pixels for overlay placement."""
    dpr = max(1.0, float(device_pixel_ratio))
    return TargetBounds(
        left=int(round(bounds.left / dpr)),
        top=int(round(bounds.top / dpr)),
        right=int(round(bounds.right / dpr)),
        bottom=int(round(bounds.bottom / dpr)),
    )


class WindowsUIABackend:
    """Windows UI Automation hit-test backend using pywinauto / IUIAutomation."""

    def __init__(self) -> None:
        self._com_initialized = False

    def _ensure_com(self) -> None:
        if not self._com_initialized:
            try:
                import comtypes

                # COINIT_APARTMENTTHREADED (2) matches pywinauto's STA requirement.
                comtypes.CoInitializeEx(2)
            except Exception:
                pass
            self._com_initialized = True

    def hit_test(self, phys_x: int, phys_y: int) -> Optional[RawTargetMatch]:
        self._ensure_com()
        try:
            from pywinauto.uia_element_info import UIAElementInfo

            info = UIAElementInfo.from_point(int(phys_x), int(phys_y))
            if info is None:
                return None

            rect = info.rectangle
            bounds = TargetBounds(
                left=int(rect.left),
                top=int(rect.top),
                right=int(rect.right),
                bottom=int(rect.bottom),
            )
            ctrl_type = str(getattr(info, "control_type", "") or "Unknown")
            name = str(getattr(info, "name", "") or "").strip()
            auto_id = str(getattr(info, "automation_id", "") or "").strip()
            cls_name = str(getattr(info, "class_name", "") or "").strip()
            pid = int(getattr(info, "process_id", 0) or 0)
            enabled = bool(getattr(info, "enabled", True))

            label = name or auto_id
            if ctrl_type in _ACTIONABLE_UIA_TYPES and label:
                base_conf = 0.88 if enabled else 0.35
            elif ctrl_type in _ACTIONABLE_UIA_TYPES:
                base_conf = 0.52
            elif ctrl_type in _CONTAINER_UIA_TYPES:
                base_conf = 0.38
            else:
                base_conf = 0.45

            target_id = f"uia:{pid}:{ctrl_type}:{auto_id or label or cls_name}:{bounds.left},{bounds.top}"
            return RawTargetMatch(
                target_id=target_id,
                label=label or f"<{ctrl_type}>",
                control_type=ctrl_type,
                bounds=bounds,
                source="uia",
                base_confidence=base_conf,
                process_id=pid,
                class_name=cls_name,
                enabled=enabled,
            )
        except Exception as exc:
            return RawTargetMatch(
                target_id=f"uia:error:{phys_x},{phys_y}",
                label="",
                control_type="Unknown",
                bounds=TargetBounds(phys_x, phys_y, phys_x, phys_y),
                source="unsupported",
                base_confidence=0.0,
                enabled=False,
                unsupported_reason=f"UIA hit-test unavailable ({type(exc).__name__})",
            )


class WindowGeometryBackend:
    """Win32 window/control geometry fallback via user32 (lower confidence than UIA)."""

    def hit_test(self, phys_x: int, phys_y: int) -> Optional[RawTargetMatch]:
        try:
            from ctypes.wintypes import DWORD, POINT, RECT

            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            hwnd = user32.WindowFromPoint(POINT(int(phys_x), int(phys_y)))
            if not hwnd:
                return None

            rect = RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return None

            length = user32.GetWindowTextLengthW(hwnd)
            title = ""
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value.strip()

            cls_buf = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(hwnd, cls_buf, 256)
            cls_name = cls_buf.value.strip()

            pid = DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))

            bounds = TargetBounds(
                left=int(rect.left),
                top=int(rect.top),
                right=int(rect.right),
                bottom=int(rect.bottom),
            )
            is_shell_bg = cls_name in {"Progman", "WorkerW", "SysListView32", "Shell_TrayWnd"}
            base_conf = 0.35 if is_shell_bg or not title else 0.54
            return RawTargetMatch(
                target_id=f"geom:{hwnd}",
                label=title or cls_name or "Window",
                control_type="Win32Window",
                bounds=bounds,
                source="window_geometry",
                base_confidence=base_conf,
                process_id=int(pid.value),
                class_name=cls_name,
                enabled=bool(user32.IsWindowEnabled(hwnd)),
                unsupported_reason=(
                    "Desktop shell surface lacks granular UIA bounds"
                    if is_shell_bg
                    else "Window-level geometry fallback only (no inner UIA control)"
                ),
            )
        except Exception as exc:
            return RawTargetMatch(
                target_id="geom:error",
                label="",
                control_type="Win32Window",
                bounds=TargetBounds(phys_x, phys_y, phys_x, phys_y),
                source="unsupported",
                base_confidence=0.0,
                enabled=False,
                unsupported_reason=f"Geometry fallback unavailable ({type(exc).__name__})",
            )


class OCRFallbackBackend:
    """Optional lower-confidence OCR fallback hook (never invents targets without a provider)."""

    def __init__(self, provider: Optional[TargetBackend] = None) -> None:
        self._provider = provider

    def hit_test(self, phys_x: int, phys_y: int) -> Optional[RawTargetMatch]:
        if self._provider is None:
            return None
        match = self._provider.hit_test(phys_x, phys_y)
        if match is None:
            return None
        return RawTargetMatch(
            target_id=match.target_id,
            label=match.label,
            control_type=match.control_type,
            bounds=match.bounds,
            source="ocr_fallback",
            base_confidence=min(0.55, match.base_confidence),
            process_id=match.process_id,
            class_name=match.class_name,
            enabled=match.enabled,
            unsupported_reason=match.unsupported_reason or "Low-confidence OCR fallback",
        )


class TargetResolver:
    """Evaluates layered backends and enforces size, label, and confidence eligibility rules."""

    def __init__(
        self,
        config: TargetConfig | None = None,
        uia_backend: Optional[TargetBackend] = None,
        geometry_backend: Optional[TargetBackend] = None,
        ocr_backend: Optional[TargetBackend] = None,
        own_pid: Optional[int] = None,
    ) -> None:
        self._cfg = config or TargetConfig()
        self._uia = uia_backend if uia_backend is not None else WindowsUIABackend()
        self._geometry = geometry_backend if geometry_backend is not None else WindowGeometryBackend()
        self._ocr = ocr_backend if ocr_backend is not None else OCRFallbackBackend()
        self._own_pid = os.getpid() if own_pid is None else own_pid

    def evaluate_match(
        self,
        match: RawTargetMatch,
        screen_width_px: int,
        screen_height_px: int,
    ) -> TargetCandidate:
        """Score a RawTargetMatch and determine whether it is eligible for selection."""
        if match.source == "unsupported":
            return TargetCandidate(
                target_id=match.target_id,
                label=match.label or "Unsupported surface",
                control_type=match.control_type,
                bounds=match.bounds,
                confidence=0.0,
                source="unsupported",
                is_actionable=False,
                process_id=match.process_id,
                class_name=match.class_name,
                unsupported_reason=match.unsupported_reason or "Target unsupported",
            )

        if self._own_pid and match.process_id == self._own_pid:
            return TargetCandidate(
                target_id=match.target_id,
                label=match.label or "EyeControl UI",
                control_type=match.control_type,
                bounds=match.bounds,
                confidence=0.0,
                source=match.source,
                is_actionable=False,
                process_id=match.process_id,
                class_name=match.class_name,
                unsupported_reason="Self-window ignored to avoid feedback loop",
            )

        w = match.bounds.width
        h = match.bounds.height
        screen_area = max(1, int(screen_width_px) * int(screen_height_px))
        area_ratio = match.bounds.area / float(screen_area)

        conf = float(match.base_confidence)
        reason = match.unsupported_reason
        actionable = True

        if not match.enabled:
            conf = min(conf, 0.30)
            actionable = False
            reason = reason or "Control is disabled"
        elif w < self._cfg.min_control_size_px or h < self._cfg.min_control_size_px:
            conf = min(conf, 0.25)
            actionable = False
            reason = reason or f"Bounds too small ({w}x{h}px)"
        elif area_ratio > self._cfg.max_area_ratio:
            conf = min(conf, 0.30)
            actionable = False
            reason = reason or f"Container too large ({area_ratio * 100:.0f}% of screen)"
        elif not match.label or match.label.startswith("<"):
            conf = min(conf, 0.45)
            actionable = False
            reason = reason or "Control has no accessible label"
        elif match.source == "uia" and match.control_type in _CONTAINER_UIA_TYPES:
            conf = min(conf, 0.45)
            actionable = False
            reason = reason or f"{match.control_type} container is not an actionable leaf control"

        if conf < self._cfg.min_target_confidence:
            actionable = False
            if not reason:
                reason = (
                    f"Confidence {conf:.2f} below threshold {self._cfg.min_target_confidence:.2f}"
                )

        return TargetCandidate(
            target_id=match.target_id,
            label=match.label or match.control_type,
            control_type=match.control_type,
            bounds=match.bounds,
            confidence=round(max(0.0, min(1.0, conf)), 3),
            source=match.source,
            is_actionable=actionable,
            process_id=match.process_id,
            class_name=match.class_name,
            unsupported_reason=reason,
        )

    def resolve_at_point(
        self,
        phys_x: int,
        phys_y: int,
        screen_width_px: int = 1920,
        screen_height_px: int = 1080,
    ) -> Optional[TargetCandidate]:
        """Resolve the highest-confidence desktop target under (phys_x, phys_y)."""
        if not self._cfg.enabled:
            return None

        best_candidate: Optional[TargetCandidate] = None

        uia_match = self._uia.hit_test(phys_x, phys_y)
        if uia_match is not None:
            cand = self.evaluate_match(uia_match, screen_width_px, screen_height_px)
            if cand.is_actionable:
                return cand
            best_candidate = cand

        geom_match = self._geometry.hit_test(phys_x, phys_y)
        if geom_match is not None:
            geom_cand = self.evaluate_match(geom_match, screen_width_px, screen_height_px)
            if geom_cand.is_actionable:
                return geom_cand
            if best_candidate is None or geom_cand.confidence > best_candidate.confidence:
                best_candidate = geom_cand

        if self._cfg.enable_ocr_fallback:
            ocr_match = self._ocr.hit_test(phys_x, phys_y)
            if ocr_match is not None:
                ocr_cand = self.evaluate_match(ocr_match, screen_width_px, screen_height_px)
                if ocr_cand.is_actionable:
                    return ocr_cand
                if best_candidate is None or ocr_cand.confidence > best_candidate.confidence:
                    best_candidate = ocr_cand

        return best_candidate

