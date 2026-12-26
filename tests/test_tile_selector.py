"""Unit tests for Phase 2 two-step 3x2 region -> lossless paged tile selector and trial mode."""

import random

from eyecontrol.actions.preview import PreviewPolicy
from eyecontrol.config.settings import TileSelectorConfig
from eyecontrol.core.events import AppMode, BlinkPattern, TargetBounds, TargetCandidate
from eyecontrol.targets.tile_selector import (
    TileSelectorController,
    TileSelectorStage,
    build_target_pages,
    classify_region,
    generate_screen_regions,
    layout_page_tiles,
)


def _cand(idx: int, left: int = 100, top: int = 100) -> TargetCandidate:
    return TargetCandidate(
        target_id=f"uia:10:Button:T{idx}:{left},{top}",
        label=f"Target {idx}",
        control_type="Button",
        bounds=TargetBounds(left, top, left + 80, top + 36),
        confidence=0.90,
        source="uia",
        is_actionable=True,
    )


def test_screen_regions_cover_3x2_and_hysteresis_prevents_flapping() -> None:
    regions = generate_screen_regions(cols=3, rows=2)
    assert len(regions) == 6
    assert [r.label for r in regions] == [
        "Top-Left",
        "Top-Center",
        "Top-Right",
        "Bottom-Left",
        "Bottom-Center",
        "Bottom-Right",
    ]
    r0 = classify_region(regions, 0.20, 0.20, current_index=None, hysteresis_norm=0.03)
    assert r0.index == 0
    # Slightly past x = 0.333 boundary remains in region 0 due to hysteresis
    still_r0 = classify_region(regions, 0.35, 0.20, current_index=0, hysteresis_norm=0.03)
    assert still_r0.index == 0
    # Clear move into center switches to Top-Center
    r1 = classify_region(regions, 0.45, 0.20, current_index=0, hysteresis_norm=0.03)
    assert r1.index == 1


def test_lossless_paging_never_drops_targets_for_any_count() -> None:
    for count in range(0, 26):
        targets = [_cand(i, left=10 + i * 10, top=20) for i in range(count)]
        pages = build_target_pages(targets, max_tiles=6)
        assert len(pages) >= 1
        seen_ids: list[str] = []
        for p_idx in range(len(pages)):
            tiles, cur_p, total_p = layout_page_tiles(targets, page_index=p_idx, max_tiles=6)
            assert cur_p == p_idx
            assert total_p == len(pages)
            assert 1 <= len(tiles) <= 6
            for t in tiles:
                if t.kind == "target" and t.target is not None:
                    seen_ids.append(t.target.target_id)
        assert seen_ids == [t.target_id for t in targets]


def test_tile_selector_two_step_flow_latch_and_double_blink_cancel() -> None:
    ctrl = TileSelectorController(
        TileSelectorConfig(hover_latch_s=1.2),
        confirm_gesture_mode="single_blink",
    )
    ctrl.activate()
    assert ctrl.stage == TileSelectorStage.REGION_PICK

    # Look at Top-Right (region 2) then drop gaze during blink closure -> latched!
    ctrl.update_gaze(1.0, norm_x=0.85, norm_y=0.20, gaze_valid=True, tracking_ok=True, blink_active=False)
    ctrl.update_gaze(1.1, norm_x=0.50, norm_y=0.50, gaze_valid=False, tracking_ok=True, blink_active=True)

    intent_lock, locked_reg, outcome = ctrl.handle_blink(BlinkPattern.SINGLE_BLINK, timestamp=1.2)
    assert outcome is None
    assert locked_reg is not None and locked_reg.index == 2
    assert intent_lock is not None and intent_lock.name == "TILE_REGION_SELECTED"

    region_targets = [_cand(i, left=1100 + (i % 3) * 100, top=50 + (i // 3) * 60) for i in range(8)]
    ctrl.set_region_targets(2, region_targets)
    assert ctrl.stage == TileSelectorStage.TILE_PICK
    snap1 = ctrl.snapshot()
    assert snap1.page_count == 2
    assert len(snap1.tiles) == 6
    assert snap1.tiles[5].kind == "next_page"

    # Look at bottom-right slot (Next Page tile) and single-blink to flip page
    ctrl.update_gaze(2.0, norm_x=0.85, norm_y=0.80, gaze_valid=True, tracking_ok=True)
    intent_page, _, _ = ctrl.handle_blink(BlinkPattern.SINGLE_BLINK, timestamp=2.2)
    assert intent_page is not None and intent_page.name == "TILE_PAGE_CHANGED"
    snap2 = ctrl.snapshot()
    assert snap2.page_index == 1
    assert any(t.kind == "prev_page" for t in snap2.tiles)

    # Double-blink cancels cleanly back to REGION_PICK
    intent_cancel, _, _ = ctrl.handle_blink(BlinkPattern.DOUBLE_BLINK, timestamp=2.8)
    assert intent_cancel is not None and intent_cancel.name == "TILE_CANCELLED"
    assert ctrl.stage == TileSelectorStage.REGION_PICK

    # Re-lock Top-Right, hover slot 0 (Target 0), confirm in PREVIEW only
    ctrl.update_gaze(3.0, norm_x=0.85, norm_y=0.20, gaze_valid=True, tracking_ok=True)
    _, reg_again, _ = ctrl.handle_blink(BlinkPattern.SINGLE_BLINK, timestamp=3.1)
    assert reg_again is not None
    ctrl.set_region_targets(2, region_targets)
    ctrl.update_gaze(3.5, norm_x=0.15, norm_y=0.20, gaze_valid=True, tracking_ok=True)
    intent_conf, _, _ = ctrl.handle_blink(BlinkPattern.SINGLE_BLINK, timestamp=3.7)
    assert intent_conf is not None and intent_conf.name == "TILE_CONFIRMED"
    assert intent_conf.target_label == "Target 0"

    alert = PreviewPolicy().evaluate(AppMode.PREVIEW, intent_conf)
    assert alert is not None and alert.executed is False


def test_tile_trial_manager_logs_intended_vs_selected_latency_and_cancels() -> None:
    pool = [
        _cand(0, left=100, top=100),   # Top-Left (region 0)
        _cand(1, left=1200, top=100),  # Top-Right (region 2)
        _cand(2, left=700, top=650),   # Bottom-Center (region 4)
    ]
    ctrl = TileSelectorController(
        TileSelectorConfig(),
        rng=random.Random(7),
        confirm_gesture_mode="single_blink",
    )
    ctrl.activate()
    intended = ctrl.trial_manager.start(
        candidate_pool=pool,
        timestamp=10.0,
        regions=ctrl.regions,
        screen_left_px=0,
        screen_top_px=0,
        screen_width_px=1536,
        screen_height_px=864,
        device_pixel_ratio=1.0,
    )
    assert intended is not None
    assert "TRIAL 1:" in ctrl.trial_manager.prompt_text()

    # Simulate opening a region then cancelling back once before confirming intended target
    ctrl.update_gaze(10.5, norm_x=0.15, norm_y=0.20, gaze_valid=True, tracking_ok=True)
    ctrl.handle_blink(BlinkPattern.SINGLE_BLINK, timestamp=10.6)
    ctrl.set_region_targets(0, [pool[0]])
    ctrl.handle_blink(BlinkPattern.DOUBLE_BLINK, timestamp=10.9)

    # Now pick the region containing intended target and confirm it
    cx, cy = intended.bounds.center
    ctrl.update_gaze(11.1, norm_x=cx / 1536.0, norm_y=cy / 864.0, gaze_valid=True, tracking_ok=True)
    _, locked, _ = ctrl.handle_blink(BlinkPattern.SINGLE_BLINK, timestamp=11.2)
    assert locked is not None
    ctrl.set_region_targets(locked.index, [intended])
    ctrl.update_gaze(11.4, norm_x=0.15, norm_y=0.20, gaze_valid=True, tracking_ok=True)
    _, _, outcome = ctrl.handle_blink(BlinkPattern.SINGLE_BLINK, timestamp=11.8)
    assert outcome is not None
    assert outcome.correct is True
    assert outcome.cancelled is False
    assert outcome.intended_target_id == outcome.selected_target_id
    assert outcome.region_cancels == 1
    assert abs(outcome.elapsed_s - 1.8) < 1e-6

    # Cancelling trial prompt directly via DOUBLE_BLINK in REGION_PICK logs cancelled outcome
    _, _, cancel_outcome = ctrl.handle_blink(BlinkPattern.DOUBLE_BLINK, timestamp=13.0)
    assert cancel_outcome is not None
    assert cancel_outcome.cancelled is True
    assert "Cancels: 1" in ctrl.trial_manager.stats_text()


def test_tile_selector_long_blink_mode_ignores_ordinary_blinks() -> None:
    ctrl = TileSelectorController(TileSelectorConfig(), confirm_gesture_mode="long_blink")
    ctrl.activate()
    ctrl.update_gaze(1.0, norm_x=0.15, norm_y=0.20, gaze_valid=True, tracking_ok=True)
    # Ordinary single blink does nothing
    assert ctrl.handle_blink(BlinkPattern.SINGLE_BLINK, timestamp=1.2) == (None, None, None)
    assert ctrl.locked_region is None

    # Deliberate long blink confirms region lock
    intent, locked, _ = ctrl.handle_blink(BlinkPattern.LONG_BLINK, timestamp=2.0)
    assert intent is not None and intent.name == "TILE_REGION_SELECTED"
    assert locked is not None and locked.index == 0

