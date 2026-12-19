"""Windows UI Automation capability probe for taskbar, desktop, and foreground controls."""

from __future__ import annotations

import ctypes
from typing import Optional

from eyecontrol.core.events import TargetBounds, TargetProbeItem, TargetProbeReport

_KNOWN_LIMITATIONS: tuple[str, ...] = (
    "Elevated (Administrator / UAC) windows cannot be inspected from a standard user-session process (Windows UIPI).",
    "Windows 11 Taskbar XAML surfaces and Desktop SysListView32 icons may vary across builds and DPI scaling.",
    "Custom-rendered apps, games, and canvas-only WebViews may expose few or no accessible UIA bounding rectangles.",
    "OCR fallback is disabled by default; low-confidence matches never trigger Open Candidate.",
)


def _is_dpi_aware() -> bool:
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        return bool(user32.IsProcessDPIAware())
    except Exception:
        return False


def _rect_to_bounds(rect: object) -> Optional[TargetBounds]:
    try:
        return TargetBounds(
            left=int(rect.left),  # type: ignore[attr-defined]
            top=int(rect.top),  # type: ignore[attr-defined]
            right=int(rect.right),  # type: ignore[attr-defined]
            bottom=int(rect.bottom),  # type: ignore[attr-defined]
        )
    except Exception:
        return None


def run_target_capability_probe(max_children_scan: int = 30) -> TargetProbeReport:
    """Inspect Windows UIA availability across foreground window, taskbar, and desktop shell."""
    dpi_aware = _is_dpi_aware()
    items: list[TargetProbeItem] = []

    try:
        import comtypes

        comtypes.CoInitialize()
    except Exception:
        pass

    try:
        import pywinauto
        from pywinauto.uia_element_info import UIAElementInfo
    except Exception as exc:
        return TargetProbeReport(
            uia_available=False,
            backend_name="unavailable",
            dpi_aware=dpi_aware,
            items=(
                TargetProbeItem(
                    surface="UIA Core",
                    accessible=False,
                    detail=f"pywinauto UIA import failed: {exc}",
                ),
            ),
            limitations=_KNOWN_LIMITATIONS,
        )

    user32 = ctypes.windll.user32  # type: ignore[attr-defined]

    # 1. Foreground window probe
    try:
        hwnd = int(user32.GetForegroundWindow() or 0)
        if hwnd:
            fg_info = UIAElementInfo.from_hwnd(hwnd)
            fg_bounds = _rect_to_bounds(fg_info.rectangle)
            children = fg_info.children()[:max_children_scan]
            items.append(
                TargetProbeItem(
                    surface="Foreground Window",
                    accessible=True,
                    detail=f"'{fg_info.name or fg_info.class_name}' ({fg_info.control_type})",
                    control_count=len(children),
                    bounds=fg_bounds,
                )
            )
        else:
            items.append(
                TargetProbeItem(
                    surface="Foreground Window",
                    accessible=False,
                    detail="No active foreground window handle",
                )
            )
    except Exception as exc:
        items.append(
            TargetProbeItem(
                surface="Foreground Window",
                accessible=False,
                detail=f"Blocked or unavailable ({type(exc).__name__}: {exc})",
            )
        )

    # 2. Windows Taskbar (Shell_TrayWnd) probe
    try:
        desktop = pywinauto.Desktop(backend="uia")
        taskbar = desktop.window(class_name="Shell_TrayWnd")
        tb_info = taskbar.element_info
        tb_bounds = _rect_to_bounds(tb_info.rectangle)
        tb_children = tb_info.descendants()[:max_children_scan]
        named_controls = [c for c in tb_children if getattr(c, "name", "")]
        items.append(
            TargetProbeItem(
                surface="Taskbar (Shell_TrayWnd)",
                accessible=True,
                detail=f"Exposed {len(named_controls)} named descendants (sample capped at {max_children_scan})",
                control_count=len(named_controls),
                bounds=tb_bounds,
            )
        )
    except Exception as exc:
        items.append(
            TargetProbeItem(
                surface="Taskbar (Shell_TrayWnd)",
                accessible=False,
                detail=f"Taskbar UIA probe failed ({type(exc).__name__}: {exc})",
            )
        )

    # 3. Desktop Shell (Progman) probe
    try:
        progman_hwnd = int(user32.FindWindowW("Progman", None) or 0)
        if progman_hwnd:
            desk_info = UIAElementInfo.from_hwnd(progman_hwnd)
            desk_bounds = _rect_to_bounds(desk_info.rectangle)
            desk_children = desk_info.descendants()[:max_children_scan]
            items.append(
                TargetProbeItem(
                    surface="Desktop Shell (Progman)",
                    accessible=len(desk_children) > 0,
                    detail=(
                        f"Found {len(desk_children)} shell descendants"
                        if desk_children
                        else "Progman exposed 0 direct UIA descendants (icons may live under WorkerW/SysListView32)"
                    ),
                    control_count=len(desk_children),
                    bounds=desk_bounds,
                )
            )
        else:
            items.append(
                TargetProbeItem(
                    surface="Desktop Shell (Progman)",
                    accessible=False,
                    detail="Progman window handle not found",
                )
            )
    except Exception as exc:
        items.append(
            TargetProbeItem(
                surface="Desktop Shell (Progman)",
                accessible=False,
                detail=f"Desktop probe failed ({type(exc).__name__}: {exc})",
            )
        )

    return TargetProbeReport(
        uia_available=True,
        backend_name=f"pywinauto-{pywinauto.__version__}-uia",
        dpi_aware=dpi_aware,
        items=tuple(items),
        limitations=_KNOWN_LIMITATIONS,
    )
