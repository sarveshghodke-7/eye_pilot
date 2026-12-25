"""Pure unit tests for TargetResolver layered resolution, confidence gating, DPI mapping, and probe."""

from typing import Optional

from eyecontrol.config.settings import TargetConfig
from eyecontrol.core.events import TargetBounds
from eyecontrol.targets.probe import run_target_capability_probe
from eyecontrol.targets.resolver import (
    OCRFallbackBackend,
    RawTargetMatch,
    TargetResolver,
    normalized_to_physical,
    physical_to_logical_bounds,
)


class _StubBackend:
    def __init__(self, match: Optional[RawTargetMatch]) -> None:
        self._match = match

    def hit_test(self, phys_x: int, phys_y: int) -> Optional[RawTargetMatch]:
        del phys_x, phys_y
        return self._match


def test_dpi_coordinate_conversions_preserve_bounds() -> None:
    px, py = normalized_to_physical(
        norm_x=0.5,
        norm_y=0.5,
        screen_left_px=0,
        screen_top_px=0,
        screen_width_px=1536,
        screen_height_px=864,
        device_pixel_ratio=1.25,
    )
    assert (px, py) == (960, 540)

    logical = physical_to_logical_bounds(
        TargetBounds(left=125, top=250, right=375, bottom=500),
        device_pixel_ratio=1.25,
    )
    assert (logical.left, logical.top, logical.right, logical.bottom) == (100, 200, 300, 400)


def test_resolver_accepts_actionable_uia_button() -> None:
    btn = RawTargetMatch(
        target_id="uia:100:Button:Save",
        label="Save",
        control_type="Button",
        bounds=TargetBounds(100, 100, 220, 140),
        source="uia",
        base_confidence=0.88,
        process_id=99999,
    )
    resolver = TargetResolver(
        config=TargetConfig(min_target_confidence=0.60),
        uia_backend=_StubBackend(btn),
        geometry_backend=_StubBackend(None),
        own_pid=1,
    )
    cand = resolver.resolve_at_point(150, 120, 1920, 1080)
    assert cand is not None
    assert cand.is_actionable is True
    assert cand.label == "Save"
    assert cand.confidence >= 0.85


def test_resolver_rejects_oversized_container_and_empty_labels() -> None:
    huge_pane = RawTargetMatch(
        target_id="uia:100:Pane:Desktop",
        label="Desktop",
        control_type="Pane",
        bounds=TargetBounds(0, 0, 1920, 1080),
        source="uia",
        base_confidence=0.80,
        process_id=99999,
    )
    resolver = TargetResolver(
        config=TargetConfig(min_target_confidence=0.60, max_area_ratio=0.55),
        uia_backend=_StubBackend(huge_pane),
        geometry_backend=_StubBackend(None),
        own_pid=1,
    )
    cand = resolver.resolve_at_point(500, 500, 1920, 1080)
    assert cand is not None
    assert cand.is_actionable is False
    assert cand.confidence < 0.60
    assert "too large" in cand.unsupported_reason.lower()

    unlabeled = RawTargetMatch(
        target_id="uia:100:Button:noname",
        label="",
        control_type="Button",
        bounds=TargetBounds(10, 10, 90, 40),
        source="uia",
        base_confidence=0.85,
        process_id=99999,
    )
    cand2 = resolver.evaluate_match(unlabeled, 1920, 1080)
    assert cand2.is_actionable is False
    assert "no accessible label" in cand2.unsupported_reason.lower()


def test_resolver_ignores_own_pid_and_keeps_ocr_low_confidence() -> None:
    own_btn = RawTargetMatch(
        target_id="uia:42:Button:Pause",
        label="Pause",
        control_type="Button",
        bounds=TargetBounds(10, 10, 120, 45),
        source="uia",
        base_confidence=0.95,
        process_id=42,
    )
    ocr_hit = RawTargetMatch(
        target_id="ocr:1",
        label="Play",
        control_type="OCRText",
        bounds=TargetBounds(300, 300, 380, 340),
        source="ocr_fallback",
        base_confidence=0.90,
        process_id=0,
    )
    resolver = TargetResolver(
        config=TargetConfig(min_target_confidence=0.60, enable_ocr_fallback=True),
        uia_backend=_StubBackend(own_btn),
        geometry_backend=_StubBackend(None),
        ocr_backend=OCRFallbackBackend(_StubBackend(ocr_hit)),
        own_pid=42,
    )
    cand = resolver.resolve_at_point(50, 20, 1920, 1080)
    # OCR fallback is capped at <= 0.55 so it never auto-promotes above 0.60 threshold
    assert cand is not None
    assert cand.source == "ocr_fallback"
    assert cand.confidence <= 0.55
    assert cand.is_actionable is False


def test_capability_probe_runs_without_crashing() -> None:
    report = run_target_capability_probe(max_children_scan=10)
    assert report.uia_available is True
    assert len(report.items) >= 1
    assert len(report.limitations) >= 3


class _SpatialBackend:
    def __init__(self, buttons: list[RawTargetMatch]) -> None:
        self._buttons = buttons

    def hit_test(self, phys_x: int, phys_y: int) -> Optional[RawTargetMatch]:
        for btn in self._buttons:
            if btn.bounds.contains(phys_x, phys_y):
                return btn
        return None

    def enum_in_region(
        self,
        region_bounds: TargetBounds,
        max_scan: int = 260,
        own_pid: int = 0,
    ) -> list[RawTargetMatch]:
        del max_scan, own_pid
        return [b for b in self._buttons if b.bounds.intersects(region_bounds)]


def test_resolver_magnetic_snap_finds_nearby_actionable_button() -> None:
    btn_near = RawTargetMatch(
        target_id="uia:10:Button:Apply",
        label="Apply",
        control_type="Button",
        bounds=TargetBounds(400, 300, 490, 340),
        source="uia",
        base_confidence=0.90,
        process_id=99999,
    )
    btn_far = RawTargetMatch(
        target_id="uia:10:Button:Far",
        label="Far",
        control_type="Button",
        bounds=TargetBounds(800, 700, 900, 740),
        source="uia",
        base_confidence=0.95,
        process_id=99999,
    )
    resolver = TargetResolver(
        config=TargetConfig(min_target_confidence=0.60, magnetic_snap_radius_px=42),
        uia_backend=_SpatialBackend([btn_near, btn_far]),
        geometry_backend=_StubBackend(None),
        own_pid=1,
    )
    # 25 px above Apply button -> snaps cleanly within 42 px radius
    cand = resolver.resolve_at_point(445, 275, 1920, 1080)
    assert cand is not None
    assert cand.is_actionable is True
    assert cand.label == "Apply"
    assert cand.source == "uia-snap"
    assert 20.0 <= cand.snapped_from_px <= 30.0

    # Far away from both buttons -> does not snap across > radius
    miss = resolver.resolve_at_point(650, 500, 1920, 1080)
    assert miss is None


def test_resolver_enumerates_region_without_dropping_or_including_self() -> None:
    region = TargetBounds(0, 0, 640, 540)
    matches = [
        RawTargetMatch(
            target_id=f"uia:10:Button:B{i}:{20 + i * 30},{20 + (i % 3) * 60}",
            label=f"Btn {i}",
            control_type="Button",
            bounds=TargetBounds(20 + i * 40, 20 + (i % 3) * 60, 80 + i * 40, 55 + (i % 3) * 60),
            source="uia",
            base_confidence=0.90,
            process_id=99999,
        )
        for i in range(9)
    ]
    # Add self-window control, oversized container, and unlabeled control inside same region
    matches.extend(
        [
            RawTargetMatch(
                target_id="uia:1:Button:Self",
                label="Self",
                control_type="Button",
                bounds=TargetBounds(10, 10, 90, 40),
                source="uia",
                base_confidence=0.95,
                process_id=1,
            ),
            RawTargetMatch(
                target_id="uia:10:Pane:Big",
                label="Big",
                control_type="Pane",
                bounds=TargetBounds(0, 0, 1920, 1080),
                source="uia",
                base_confidence=0.90,
                process_id=99999,
            ),
            RawTargetMatch(
                target_id="uia:10:Button:Anon",
                label="",
                control_type="Button",
                bounds=TargetBounds(200, 200, 260, 240),
                source="uia",
                base_confidence=0.90,
                process_id=99999,
            ),
            RawTargetMatch(
                target_id="uia:10:Button:Outside",
                label="Outside",
                control_type="Button",
                bounds=TargetBounds(1200, 700, 1300, 740),
                source="uia",
                base_confidence=0.90,
                process_id=99999,
            ),
        ]
    )
    resolver = TargetResolver(
        config=TargetConfig(min_target_confidence=0.60),
        uia_backend=_SpatialBackend(matches),
        geometry_backend=_StubBackend(None),
        own_pid=1,
    )
    cands = resolver.enumerate_region(region, screen_width_px=1920, screen_height_px=1080)
    assert len(cands) == 9
    assert all(c.label.startswith("Btn ") for c in cands)
