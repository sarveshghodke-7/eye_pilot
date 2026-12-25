"""Layered desktop target resolver (Windows UIA -> window geometry -> optional OCR fallback)."""

from __future__ import annotations

import ctypes
import os
import time
from collections import deque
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

    @staticmethod
    def _element_to_raw_match(info: object) -> Optional[RawTargetMatch]:
        try:
            rect = info.rectangle  # type: ignore[attr-defined]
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
        except Exception:
            return None

    def hit_test(self, phys_x: int, phys_y: int) -> Optional[RawTargetMatch]:
        self._ensure_com()
        try:
            from pywinauto.uia_element_info import UIAElementInfo

            info = UIAElementInfo.from_point(int(phys_x), int(phys_y))
            if info is None:
                return None
            match = self._element_to_raw_match(info)
            if match is not None:
                return match
            raise RuntimeError("Failed reading UIAElementInfo attributes")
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

    @staticmethod
    def _is_window_cloaked(hwnd: int) -> bool:
        try:
            dwmapi = ctypes.windll.dwmapi  # type: ignore[attr-defined]
            cloaked = ctypes.c_int(0)
            res = dwmapi.DwmGetWindowAttribute(
                ctypes.c_void_p(hwnd),
                14,  # DWMWA_CLOAKED
                ctypes.byref(cloaked),
                ctypes.sizeof(cloaked),
            )
            return res == 0 and cloaked.value != 0
        except Exception:
            return False

    def enum_in_region(
        self,
        region_bounds: TargetBounds,
        max_scan: int = 260,
        own_pid: int = 0,
        time_budget_s: float = 0.65,
    ) -> list[RawTargetMatch]:
        """Enumerate UIA elements whose bounds intersect `region_bounds` via pruned BFS."""
        self._ensure_com()
        try:
            from ctypes.wintypes import BOOL, DWORD, LPARAM, RECT
            from pywinauto.uia_element_info import UIAElementInfo
        except Exception:
            return []

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        candidate_hwnds: list[tuple[int, TargetBounds]] = []
        enum_proc_type = ctypes.WINFUNCTYPE(BOOL, ctypes.c_void_p, LPARAM)

        def _on_window(hwnd_val: int, _lparam: int) -> bool:
            if not hwnd_val or not user32.IsWindowVisible(hwnd_val) or user32.IsIconic(hwnd_val):
                return True
            pid = DWORD(0)
            user32.GetWindowThreadProcessId(hwnd_val, ctypes.byref(pid))
            if own_pid and int(pid.value) == int(own_pid):
                return True
            rect = RECT()
            if not user32.GetWindowRect(hwnd_val, ctypes.byref(rect)):
                return True
            wb = TargetBounds(int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
            if wb.width < 12 or wb.height < 12 or not wb.intersects(region_bounds):
                return True
            if self._is_window_cloaked(int(hwnd_val)):
                return True
            candidate_hwnds.append((int(hwnd_val), wb))
            return True

        cb = enum_proc_type(_on_window)
        user32.EnumWindows(cb, 0)

        # Keep visible top-Z windows not completely hidden by a single higher-Z window over this region.
        visible_roots: list[int] = []
        occluding_rects: list[TargetBounds] = []
        for hwnd, wb in candidate_hwnds:
            ix = TargetBounds(
                max(wb.left, region_bounds.left),
                max(wb.top, region_bounds.top),
                min(wb.right, region_bounds.right),
                min(wb.bottom, region_bounds.bottom),
            )
            occluded = any(
                occ.left <= ix.left
                and occ.top <= ix.top
                and occ.right >= ix.right
                and occ.bottom >= ix.bottom
                for occ in occluding_rects
            )
            if occluded:
                continue
            visible_roots.append(hwnd)
            occluding_rects.append(wb)
            if len(visible_roots) >= 5:
                break

        matches: list[RawTargetMatch] = []
        seen_keys: set[tuple[str, str, int, int, int, int]] = set()
        deadline = time.monotonic() + max(0.15, float(time_budget_s))
        visited = 0

        for hwnd in visible_roots:
            if visited >= max_scan or time.monotonic() >= deadline:
                break
            try:
                root = UIAElementInfo(hwnd)
            except Exception:
                continue
            queue: deque[object] = deque([root])
            while queue and visited < max_scan and time.monotonic() < deadline:
                el = queue.popleft()
                visited += 1
                raw = self._element_to_raw_match(el)
                if raw is not None:
                    # Skip subtrees completely outside the region when bounds are non-empty.
                    if raw.bounds.area > 0 and not raw.bounds.intersects(region_bounds):
                        continue
                    if (
                        raw.control_type in _ACTIONABLE_UIA_TYPES
                        and raw.bounds.area > 0
                        and raw.bounds.intersects(region_bounds)
                    ):
                        key = (
                            raw.control_type,
                            raw.label,
                            raw.bounds.left,
                            raw.bounds.top,
                            raw.bounds.right,
                            raw.bounds.bottom,
                        )
                        if key not in seen_keys:
                            seen_keys.add(key)
                            matches.append(raw)
                try:
                    for child in el.children():  # type: ignore[attr-defined]
                        queue.append(child)
                except Exception:
                    continue
        return matches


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

    def _probe_uia_actionable(
        self,
        phys_x: int,
        phys_y: int,
        screen_width_px: int,
        screen_height_px: int,
    ) -> tuple[Optional[TargetCandidate], Optional[TargetCandidate]]:
        match = self._uia.hit_test(phys_x, phys_y)
        if match is None:
            return (None, None)
        cand = self.evaluate_match(match, screen_width_px, screen_height_px)
        return (cand, cand) if cand.is_actionable else (None, cand)

    def _find_magnetic_uia_snap(
        self,
        phys_x: int,
        phys_y: int,
        screen_width_px: int,
        screen_height_px: int,
    ) -> Optional[TargetCandidate]:
        radius = int(self._cfg.magnetic_snap_radius_px)
        if radius <= 0:
            return None

        half = max(8, radius // 2)
        diag = max(8, int(round(radius * 0.707)))
        offsets = (
            (0, -half),
            (0, half),
            (-half, 0),
            (half, 0),
            (0, -radius),
            (0, radius),
            (-radius, 0),
            (radius, 0),
            (-diag, -diag),
            (diag, -diag),
            (-diag, diag),
            (diag, diag),
        )
        max_x = max(0, int(screen_width_px) - 1)
        max_y = max(0, int(screen_height_px) - 1)

        seen_ids: set[str] = set()
        best_cand: Optional[TargetCandidate] = None
        best_dist = float(radius) + 1e-6

        for dx, dy in offsets:
            px = max(0, min(max_x, int(phys_x) + dx))
            py = max(0, min(max_y, int(phys_y) + dy))
            cand, _ = self._probe_uia_actionable(px, py, screen_width_px, screen_height_px)
            if cand is None or cand.target_id in seen_ids:
                continue
            seen_ids.add(cand.target_id)
            dist = cand.bounds.distance_to_point(phys_x, phys_y)
            if dist <= best_dist:
                scaled_conf = max(
                    self._cfg.min_target_confidence,
                    round(cand.confidence * (1.0 - 0.12 * (dist / max(1.0, float(radius)))), 3),
                )
                best_dist = dist
                best_cand = TargetCandidate(
                    target_id=cand.target_id,
                    label=cand.label,
                    control_type=cand.control_type,
                    bounds=cand.bounds,
                    confidence=scaled_conf,
                    source="uia-snap" if dist > 0.0 else cand.source,
                    is_actionable=True,
                    process_id=cand.process_id,
                    class_name=cand.class_name,
                    unsupported_reason="",
                    snapped_from_px=round(dist, 1),
                )
        return best_cand

    def resolve_at_point(
        self,
        phys_x: int,
        phys_y: int,
        screen_width_px: int = 1920,
        screen_height_px: int = 1080,
    ) -> Optional[TargetCandidate]:
        """Resolve the highest-confidence desktop target under or magnetically near (phys_x, phys_y)."""
        if not self._cfg.enabled:
            return None

        best_candidate: Optional[TargetCandidate] = None

        actionable_uia, raw_uia_cand = self._probe_uia_actionable(
            phys_x, phys_y, screen_width_px, screen_height_px
        )
        if actionable_uia is not None:
            return actionable_uia
        if raw_uia_cand is not None:
            best_candidate = raw_uia_cand

        snapped_uia = self._find_magnetic_uia_snap(
            phys_x, phys_y, screen_width_px, screen_height_px
        )
        if snapped_uia is not None:
            return snapped_uia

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

    def enumerate_region(
        self,
        region_bounds: TargetBounds,
        screen_width_px: int = 1920,
        screen_height_px: int = 1080,
        max_scan: int = 260,
    ) -> list[TargetCandidate]:
        """Enumerate all actionable UIA controls inside `region_bounds`, sorted top-to-bottom."""
        if not self._cfg.enabled:
            return []
        enum_fn = getattr(self._uia, "enum_in_region", None)
        if enum_fn is None:
            return []
        raw_matches = enum_fn(region_bounds, max_scan=max_scan, own_pid=self._own_pid)
        results: list[TargetCandidate] = []
        seen_ids: set[str] = set()
        for raw in raw_matches:
            cand = self.evaluate_match(raw, screen_width_px, screen_height_px)
            if not cand.is_actionable or cand.target_id in seen_ids:
                continue
            seen_ids.add(cand.target_id)
            results.append(cand)
        results.sort(key=lambda c: (c.bounds.top // 24, c.bounds.left, c.label.lower(), c.target_id))
        return results

