"""Phase 2 two-stage 3x2 region -> lossless paged large-tile selector (PREVIEW only)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Literal, Optional

import numpy as np

from eyecontrol.config.settings import TileSelectorConfig
from eyecontrol.core.events import (
    BlinkPattern,
    IntentEvent,
    TargetBounds,
    TargetCandidate,
)

_ROW_NAMES_2 = ("Top", "Bottom")
_ROW_NAMES_3 = ("Top", "Middle", "Bottom")
_COL_NAMES_3 = ("Left", "Center", "Right")


class TileSelectorStage(str, Enum):
    """Operating state of the Phase 2 tile selector overlay."""

    INACTIVE = "INACTIVE"
    REGION_PICK = "REGION_PICK"
    TILE_PICK = "TILE_PICK"


@dataclass(frozen=True)
class ScreenRegion:
    """One rectangular gaze region on the screen."""

    index: int
    row: int
    col: int
    label: str
    norm_left: float
    norm_top: float
    norm_right: float
    norm_bottom: float

    def to_physical_bounds(
        self,
        screen_left_px: int,
        screen_top_px: int,
        screen_width_px: int,
        screen_height_px: int,
        device_pixel_ratio: float = 1.0,
    ) -> TargetBounds:
        dpr = max(1.0, float(device_pixel_ratio))
        w = max(1, int(screen_width_px))
        h = max(1, int(screen_height_px))
        return TargetBounds(
            left=int(round((screen_left_px + self.norm_left * w) * dpr)),
            top=int(round((screen_top_px + self.norm_top * h) * dpr)),
            right=int(round((screen_left_px + self.norm_right * w) * dpr)),
            bottom=int(round((screen_top_px + self.norm_bottom * h) * dpr)),
        )


@dataclass(frozen=True)
class SelectorTile:
    """One large selectable tile displayed inside the 3x2 tile-selector grid."""

    slot_index: int
    norm_left: float
    norm_top: float
    norm_right: float
    norm_bottom: float
    kind: Literal["target", "next_page", "prev_page", "cancel"]
    label: str
    subtitle: str
    target: Optional[TargetCandidate] = None
    target_page: Optional[int] = None


@dataclass(frozen=True)
class TileTrialOutcome:
    """Measured outcome of one prompted random-target trial in Phase 2 test mode."""

    trial_index: int
    intended_target_id: str
    intended_target_label: str
    intended_region_index: int
    intended_region_label: str
    selected_target_id: str
    selected_target_label: str
    selected_region_index: Optional[int]
    correct: bool
    cancelled: bool
    elapsed_s: float
    page_turns: int
    region_cancels: int

    def to_log_dict(self) -> dict[str, object]:
        return {
            "trial_index": self.trial_index,
            "intended_target_id": self.intended_target_id,
            "intended_target_label": self.intended_target_label,
            "intended_region_index": self.intended_region_index,
            "intended_region_label": self.intended_region_label,
            "selected_target_id": self.selected_target_id,
            "selected_target_label": self.selected_target_label,
            "selected_region_index": self.selected_region_index,
            "correct": self.correct,
            "cancelled": self.cancelled,
            "elapsed_s": round(self.elapsed_s, 3),
            "page_turns": self.page_turns,
            "region_cancels": self.region_cancels,
        }


@dataclass(frozen=True)
class TileSelectorSnapshot:
    """Immutable view snapshot rendered by the non-activating overlay and diagnostics UI."""

    active: bool
    stage: TileSelectorStage
    regions: tuple[ScreenRegion, ...]
    highlighted_region_index: Optional[int]
    locked_region: Optional[ScreenRegion]
    tiles: tuple[SelectorTile, ...]
    highlighted_tile_slot: Optional[int]
    page_index: int
    page_count: int
    total_targets_in_region: int
    last_confirmed_label: str
    trial_active: bool
    trial_prompt: str
    trial_stats_text: str
    confirm_gesture_mode: str = "long_blink"


def generate_screen_regions(cols: int = 3, rows: int = 2) -> tuple[ScreenRegion, ...]:
    """Divide normalized screen space [0..1]x[0..1] into cols x rows large regions."""
    cols = max(2, int(cols))
    rows = max(2, int(rows))
    regions: list[ScreenRegion] = []
    idx = 0
    for r in range(rows):
        row_label = (
            _ROW_NAMES_2[r]
            if rows == 2
            else (_ROW_NAMES_3[r] if rows == 3 and r < len(_ROW_NAMES_3) else f"Row{r + 1}")
        )
        for c in range(cols):
            col_label = _COL_NAMES_3[c] if cols == 3 and c < len(_COL_NAMES_3) else f"Col{c + 1}"
            regions.append(
                ScreenRegion(
                    index=idx,
                    row=r,
                    col=c,
                    label=f"{row_label}-{col_label}",
                    norm_left=c / float(cols),
                    norm_top=r / float(rows),
                    norm_right=(c + 1) / float(cols),
                    norm_bottom=(r + 1) / float(rows),
                )
            )
            idx += 1
    return tuple(regions)


def classify_region(
    regions: tuple[ScreenRegion, ...],
    norm_x: float,
    norm_y: float,
    current_index: Optional[int] = None,
    hysteresis_norm: float = 0.03,
) -> ScreenRegion:
    """Return the ScreenRegion containing (norm_x, norm_y) with boundary hysteresis."""
    nx = max(0.0, min(1.0, float(norm_x)))
    ny = max(0.0, min(1.0, float(norm_y)))

    if current_index is not None and 0 <= current_index < len(regions):
        cur = regions[current_index]
        if (
            (cur.norm_left - hysteresis_norm) <= nx <= (cur.norm_right + hysteresis_norm)
            and (cur.norm_top - hysteresis_norm) <= ny <= (cur.norm_bottom + hysteresis_norm)
        ):
            return cur

    for reg in regions:
        in_x = reg.norm_left <= nx < reg.norm_right or (reg.norm_right >= 1.0 and nx == 1.0)
        in_y = reg.norm_top <= ny < reg.norm_bottom or (reg.norm_bottom >= 1.0 and ny == 1.0)
        if in_x and in_y:
            return reg
    return regions[-1]


def build_target_pages(
    targets: list[TargetCandidate],
    max_tiles: int = 6,
) -> list[list[tuple[Literal["target", "next_page", "prev_page", "cancel"], Optional[TargetCandidate], Optional[int]]]]:
    """Partition arbitrarily many targets into <= max_tiles pages without dropping any target."""
    cap = max(4, min(6, int(max_tiles)))
    n = len(targets)
    if n == 0:
        return [[("cancel", None, None)]]

    if n <= cap:
        entries: list[
            tuple[Literal["target", "next_page", "prev_page", "cancel"], Optional[TargetCandidate], Optional[int]]
        ] = [("target", t, None) for t in targets]
        if len(entries) < cap:
            entries.append(("cancel", None, None))
        return [entries]

    pages: list[
        list[
            tuple[
                Literal["target", "next_page", "prev_page", "cancel"],
                Optional[TargetCandidate],
                Optional[int],
            ]
        ]
    ] = []
    offset = 0
    page_idx = 0
    while offset < n:
        remaining = n - offset
        entries = []
        if page_idx == 0:
            take = min(cap - 1, remaining)
            for item in targets[offset : offset + take]:
                entries.append(("target", item, None))
            offset += take
            if offset < n:
                entries.append(("next_page", None, page_idx + 1))
        else:
            entries.append(("prev_page", None, page_idx - 1))
            if remaining <= cap - 1:
                for item in targets[offset:]:
                    entries.append(("target", item, None))
                offset = n
                if len(entries) < cap:
                    entries.append(("cancel", None, None))
            else:
                take = cap - 2
                for item in targets[offset : offset + take]:
                    entries.append(("target", item, None))
                offset += take
                entries.append(("next_page", None, page_idx + 1))
        pages.append(entries)
        page_idx += 1
    return pages


def layout_page_tiles(
    targets: list[TargetCandidate],
    page_index: int = 0,
    max_tiles: int = 6,
    cols: int = 3,
    rows: int = 2,
) -> tuple[tuple[SelectorTile, ...], int, int]:
    """Build up to max_tiles spatial SelectorTiles on a 3x2 grid for `page_index`."""
    pages = build_target_pages(targets, max_tiles=max_tiles)
    page_count = len(pages)
    safe_page = max(0, min(page_count - 1, int(page_index)))
    page_items = pages[safe_page]

    grid_regions = generate_screen_regions(cols=cols, rows=rows)
    tiles: list[SelectorTile] = []
    for slot_idx, (kind, cand, nav_page) in enumerate(page_items):
        cell = grid_regions[slot_idx]
        if kind == "target" and cand is not None:
            label = cand.label
            subtitle = f"{cand.control_type} ({cand.confidence * 100:.0f}%)"
        elif kind == "next_page" and nav_page is not None:
            label = f"Next Page ({nav_page + 1}/{page_count})"
            subtitle = f"{len(targets)} total targets"
        elif kind == "prev_page" and nav_page is not None:
            label = f"Previous Page ({nav_page + 1}/{page_count})"
            subtitle = "Return to earlier targets"
        else:
            label = "Back to Regions" if targets else "No Actionable Targets"
            subtitle = "Double-Blink / Esc also cancels"

        tiles.append(
            SelectorTile(
                slot_index=slot_idx,
                norm_left=cell.norm_left,
                norm_top=cell.norm_top,
                norm_right=cell.norm_right,
                norm_bottom=cell.norm_bottom,
                kind=kind,
                label=label,
                subtitle=subtitle,
                target=cand,
                target_page=nav_page,
            )
        )
    return (tuple(tiles), safe_page, page_count)


class TileTrialManager:
    """Manages randomized prompted target trials for accuracy, latency, and cancel measurement."""

    def __init__(self, rng: Optional[random.Random] = None) -> None:
        self._rng = rng or random.Random()
        self._active = False
        self._pool: list[TargetCandidate] = []
        self._regions: tuple[ScreenRegion, ...] = generate_screen_regions()
        self._screen_rect: tuple[int, int, int, int, float] = (0, 0, 1536, 864, 1.0)
        self._trial_index = 0
        self._intended: Optional[TargetCandidate] = None
        self._intended_region: Optional[ScreenRegion] = None
        self._started_at: float = 0.0
        self._page_turns: int = 0
        self._region_cancels: int = 0
        self._outcomes: list[TileTrialOutcome] = []

    @property
    def active(self) -> bool:
        return self._active

    @property
    def outcomes(self) -> tuple[TileTrialOutcome, ...]:
        return tuple(self._outcomes)

    def start(
        self,
        candidate_pool: list[TargetCandidate],
        timestamp: float,
        regions: tuple[ScreenRegion, ...],
        screen_left_px: int,
        screen_top_px: int,
        screen_width_px: int,
        screen_height_px: int,
        device_pixel_ratio: float = 1.0,
    ) -> Optional[TargetCandidate]:
        self._pool = [c for c in candidate_pool if c.is_actionable]
        if not self._pool:
            self._active = False
            self._intended = None
            self._intended_region = None
            return None
        self._active = True
        self._regions = regions
        self._screen_rect = (
            screen_left_px,
            screen_top_px,
            max(1, screen_width_px),
            max(1, screen_height_px),
            max(1.0, float(device_pixel_ratio)),
        )
        self._trial_index = 0
        self._outcomes.clear()
        return self._advance_prompt(timestamp)

    def stop(self) -> None:
        self._active = False
        self._intended = None
        self._intended_region = None

    def _region_for_target(self, target: TargetCandidate) -> ScreenRegion:
        left_px, top_px, width_px, height_px, dpr = self._screen_rect
        cx, cy = target.bounds.center
        nx = ((cx / dpr) - left_px) / float(width_px)
        ny = ((cy / dpr) - top_px) / float(height_px)
        return classify_region(self._regions, nx, ny, hysteresis_norm=0.0)

    def _advance_prompt(self, timestamp: float) -> Optional[TargetCandidate]:
        if not self._pool:
            self._active = False
            self._intended = None
            self._intended_region = None
            return None
        choices = self._pool
        if len(self._pool) >= 2 and self._intended is not None:
            filtered = [c for c in self._pool if c.target_id != self._intended.target_id]
            if filtered:
                choices = filtered
        self._intended = self._rng.choice(choices)
        self._intended_region = self._region_for_target(self._intended)
        self._trial_index += 1
        self._started_at = float(timestamp)
        self._page_turns = 0
        self._region_cancels = 0
        return self._intended

    def note_page_turn(self) -> None:
        if self._active:
            self._page_turns += 1

    def note_region_cancel(self) -> None:
        if self._active:
            self._region_cancels += 1

    def record_selection(
        self,
        selected: TargetCandidate,
        selected_region_index: Optional[int],
        timestamp: float,
    ) -> Optional[TileTrialOutcome]:
        if not self._active or self._intended is None or self._intended_region is None:
            return None
        correct = selected.target_id == self._intended.target_id or (
            selected.label == self._intended.label and selected.bounds == self._intended.bounds
        )
        outcome = TileTrialOutcome(
            trial_index=self._trial_index,
            intended_target_id=self._intended.target_id,
            intended_target_label=self._intended.label,
            intended_region_index=self._intended_region.index,
            intended_region_label=self._intended_region.label,
            selected_target_id=selected.target_id,
            selected_target_label=selected.label,
            selected_region_index=selected_region_index,
            correct=correct,
            cancelled=False,
            elapsed_s=max(0.0, float(timestamp) - self._started_at),
            page_turns=self._page_turns,
            region_cancels=self._region_cancels,
        )
        self._outcomes.append(outcome)
        self._advance_prompt(timestamp)
        return outcome

    def record_cancel(self, timestamp: float) -> Optional[TileTrialOutcome]:
        if not self._active or self._intended is None or self._intended_region is None:
            return None
        outcome = TileTrialOutcome(
            trial_index=self._trial_index,
            intended_target_id=self._intended.target_id,
            intended_target_label=self._intended.label,
            intended_region_index=self._intended_region.index,
            intended_region_label=self._intended_region.label,
            selected_target_id="",
            selected_target_label="",
            selected_region_index=None,
            correct=False,
            cancelled=True,
            elapsed_s=max(0.0, float(timestamp) - self._started_at),
            page_turns=self._page_turns,
            region_cancels=self._region_cancels,
        )
        self._outcomes.append(outcome)
        self._advance_prompt(timestamp)
        return outcome

    def prompt_text(self) -> str:
        if not self._active or self._intended is None or self._intended_region is None:
            return ""
        return (
            f"TRIAL {self._trial_index}: Select '{self._intended.label}' "
            f"[{self._intended.control_type}] in {self._intended_region.label}"
        )

    def stats_text(self) -> str:
        if not self._outcomes:
            return "Trials: 0" if self._active else "No trials run"
        total = len(self._outcomes)
        cancels = sum(1 for o in self._outcomes if o.cancelled)
        completed = [o for o in self._outcomes if not o.cancelled]
        correct = sum(1 for o in completed if o.correct)
        acc = (correct / float(len(completed)) * 100.0) if completed else 0.0
        med_s = float(np.median([o.elapsed_s for o in completed])) if completed else 0.0
        return (
            f"Trials: {total} | Confirmed: {correct}/{len(completed)} ({acc:.1f}%) "
            f"| Cancels: {cancels} | Med: {med_s:.2f}s"
        )


class TileSelectorController:
    """Drives 2-stage 3x2 region -> lossless paged large-tile selection without OS actions."""

    def __init__(
        self,
        config: TileSelectorConfig | None = None,
        rng: Optional[random.Random] = None,
        confirm_gesture_mode: Literal["long_blink", "single_blink"] = "long_blink",
    ) -> None:
        self._cfg = config or TileSelectorConfig()
        self._confirm_gesture_mode = confirm_gesture_mode
        self._regions = generate_screen_regions(cols=self._cfg.region_cols, rows=self._cfg.region_rows)
        self._stage = TileSelectorStage.INACTIVE
        self._highlighted_region_idx: Optional[int] = None
        self._region_latch_until: float = 0.0
        self._locked_region: Optional[ScreenRegion] = None

        self._region_targets: list[TargetCandidate] = []
        self._page_index: int = 0
        self._page_count: int = 1
        self._tiles: tuple[SelectorTile, ...] = ()
        self._highlighted_tile_slot: Optional[int] = None
        self._tile_latch_until: float = 0.0
        self._last_confirmed_label: str = ""
        self._trials = TileTrialManager(rng=rng)

    @property
    def active(self) -> bool:
        return self._stage != TileSelectorStage.INACTIVE

    @property
    def stage(self) -> TileSelectorStage:
        return self._stage

    @property
    def regions(self) -> tuple[ScreenRegion, ...]:
        return self._regions

    @property
    def locked_region(self) -> Optional[ScreenRegion]:
        return self._locked_region

    @property
    def trial_manager(self) -> TileTrialManager:
        return self._trials

    def activate(self) -> None:
        self._stage = TileSelectorStage.REGION_PICK
        self._locked_region = None
        self._region_targets = []
        self._tiles = ()
        self._highlighted_tile_slot = None

    def deactivate(self) -> None:
        self._stage = TileSelectorStage.INACTIVE
        self._highlighted_region_idx = None
        self._locked_region = None
        self._region_targets = []
        self._tiles = ()
        self._highlighted_tile_slot = None
        self._trials.stop()

    def set_region_targets(self, region_index: int, targets: list[TargetCandidate]) -> None:
        """Populate tiles after background UIA enumeration returns targets for `region_index`."""
        if not self.active:
            return
        if self._locked_region is None or self._locked_region.index != region_index:
            return
        self._region_targets = list(targets)
        self._tiles, self._page_index, self._page_count = layout_page_tiles(
            self._region_targets,
            page_index=0,
            max_tiles=self._cfg.max_tiles_per_page,
            cols=self._cfg.region_cols,
            rows=self._cfg.region_rows,
        )
        self._highlighted_tile_slot = 0 if self._tiles else None
        self._stage = TileSelectorStage.TILE_PICK

    def _tile_at_gaze(self, norm_x: float, norm_y: float) -> Optional[int]:
        if not self._tiles:
            return None
        nx = max(0.0, min(1.0, float(norm_x)))
        ny = max(0.0, min(1.0, float(norm_y)))
        hyst = self._cfg.tile_hysteresis_norm

        if self._highlighted_tile_slot is not None:
            for tile in self._tiles:
                if tile.slot_index == self._highlighted_tile_slot:
                    if (
                        (tile.norm_left - hyst) <= nx <= (tile.norm_right + hyst)
                        and (tile.norm_top - hyst) <= ny <= (tile.norm_bottom + hyst)
                    ):
                        return tile.slot_index
                    break

        for tile in self._tiles:
            in_x = tile.norm_left <= nx < tile.norm_right or (tile.norm_right >= 1.0 and nx == 1.0)
            in_y = tile.norm_top <= ny < tile.norm_bottom or (tile.norm_bottom >= 1.0 and ny == 1.0)
            if in_x and in_y:
                return tile.slot_index
        return None

    def update_gaze(
        self,
        timestamp: float,
        norm_x: float,
        norm_y: float,
        gaze_valid: bool,
        tracking_ok: bool,
        blink_active: bool = False,
    ) -> None:
        if not self.active:
            return
        if not tracking_ok:
            if not blink_active:
                self._highlighted_region_idx = None
                self._highlighted_tile_slot = None
            return

        if blink_active or not gaze_valid:
            if self._stage == TileSelectorStage.REGION_PICK and timestamp > self._region_latch_until:
                self._highlighted_region_idx = None
            elif self._stage == TileSelectorStage.TILE_PICK and timestamp > self._tile_latch_until:
                self._highlighted_tile_slot = None
            return

        if self._stage == TileSelectorStage.REGION_PICK:
            reg = classify_region(
                self._regions,
                norm_x,
                norm_y,
                current_index=self._highlighted_region_idx,
                hysteresis_norm=self._cfg.region_hysteresis_norm,
            )
            self._highlighted_region_idx = reg.index
            self._region_latch_until = timestamp + self._cfg.hover_latch_s
        elif self._stage == TileSelectorStage.TILE_PICK:
            slot = self._tile_at_gaze(norm_x, norm_y)
            self._highlighted_tile_slot = slot
            if slot is not None:
                self._tile_latch_until = timestamp + self._cfg.hover_latch_s

    def handle_blink(
        self,
        pattern: BlinkPattern,
        timestamp: float,
    ) -> tuple[Optional[IntentEvent], Optional[ScreenRegion], Optional[TileTrialOutcome]]:
        """Process a resolved blink inside the tile selector (preview only)."""
        if not self.active:
            return (None, None, None)

        if pattern == BlinkPattern.DOUBLE_BLINK:
            intent = self.cancel(timestamp, reason="Double-blink easy cancel")
            outcome = (
                self._trials.record_cancel(timestamp)
                if self._stage == TileSelectorStage.REGION_PICK and self._trials.active and intent is not None and "trial" in intent.reason.lower()
                else None
            )
            return (intent, None, outcome)

        confirm_pattern = (
            BlinkPattern.LONG_BLINK
            if self._confirm_gesture_mode == "long_blink"
            else BlinkPattern.SINGLE_BLINK
        )
        if pattern != confirm_pattern:
            # In long_blink mode, ordinary short blinks do nothing cleanly.
            return (None, None, None)

        if self._stage == TileSelectorStage.REGION_PICK:
            if self._highlighted_region_idx is None:
                return (None, None, None)
            reg = self._regions[self._highlighted_region_idx]
            self._locked_region = reg
            intent = IntentEvent(
                name="TILE_REGION_SELECTED",
                confidence=0.90,
                timestamp=timestamp,
                source="tile_selector",
                reason=f"Locked screen region {reg.label}",
                target_id=f"region:{reg.index}",
                target_label=reg.label,
            )
            return (intent, reg, None)

        if self._stage == TileSelectorStage.TILE_PICK:
            chosen = next(
                (t for t in self._tiles if t.slot_index == self._highlighted_tile_slot),
                None,
            )
            if chosen is None:
                return (None, None, None)

            if chosen.kind in ("next_page", "prev_page") and chosen.target_page is not None:
                self._tiles, self._page_index, self._page_count = layout_page_tiles(
                    self._region_targets,
                    page_index=chosen.target_page,
                    max_tiles=self._cfg.max_tiles_per_page,
                    cols=self._cfg.region_cols,
                    rows=self._cfg.region_rows,
                )
                self._trials.note_page_turn()
                intent = IntentEvent(
                    name="TILE_PAGE_CHANGED",
                    confidence=0.90,
                    timestamp=timestamp,
                    source="tile_selector",
                    reason=f"Showing page {self._page_index + 1}/{self._page_count}",
                    target_label=chosen.label,
                )
                return (intent, None, None)

            if chosen.kind == "cancel":
                intent = self.cancel(timestamp, reason="Selected Back/Cancel tile")
                return (intent, None, None)

            if chosen.kind == "target" and chosen.target is not None:
                cand = chosen.target
                reg_idx = self._locked_region.index if self._locked_region is not None else None
                self._last_confirmed_label = cand.label
                outcome = self._trials.record_selection(cand, reg_idx, timestamp)
                self._stage = TileSelectorStage.REGION_PICK
                self._locked_region = None
                self._tiles = ()
                self._highlighted_tile_slot = None
                intent = IntentEvent(
                    name="TILE_CONFIRMED",
                    confidence=cand.confidence,
                    timestamp=timestamp,
                    source="tile_selector",
                    reason=f"Preview confirmed tile '{cand.label}' (no OS action)",
                    target_id=cand.target_id,
                    target_label=cand.label,
                )
                return (intent, None, outcome)

        return (None, None, None)

    def cancel(self, timestamp: float, reason: str = "User cancelled") -> Optional[IntentEvent]:
        """Cancel tile picking back to region pick (or cancel active trial from region pick)."""
        if not self.active:
            return None
        if self._stage == TileSelectorStage.TILE_PICK:
            reg_label = self._locked_region.label if self._locked_region is not None else ""
            self._trials.note_region_cancel()
            self._stage = TileSelectorStage.REGION_PICK
            self._locked_region = None
            self._region_targets = []
            self._tiles = ()
            self._highlighted_tile_slot = None
            return IntentEvent(
                name="TILE_CANCELLED",
                confidence=0.95,
                timestamp=timestamp,
                source="tile_selector",
                reason=f"{reason} (returned from {reg_label} to 3x2 regions)",
                target_label=reg_label,
            )
        if self._stage == TileSelectorStage.REGION_PICK and self._trials.active:
            return IntentEvent(
                name="TILE_CANCELLED",
                confidence=0.95,
                timestamp=timestamp,
                source="tile_selector",
                reason=f"{reason} (cancelled trial prompt)",
            )
        return None

    def snapshot(self) -> TileSelectorSnapshot:
        return TileSelectorSnapshot(
            active=self.active,
            stage=self._stage,
            regions=self._regions,
            highlighted_region_index=self._highlighted_region_idx,
            locked_region=self._locked_region,
            tiles=self._tiles,
            highlighted_tile_slot=self._highlighted_tile_slot,
            page_index=self._page_index,
            page_count=self._page_count,
            total_targets_in_region=len(self._region_targets),
            last_confirmed_label=self._last_confirmed_label,
            trial_active=self._trials.active,
            trial_prompt=self._trials.prompt_text(),
            trial_stats_text=self._trials.stats_text(),
            confirm_gesture_mode=self._confirm_gesture_mode,
        )

