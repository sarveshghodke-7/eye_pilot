"""Unit tests for Phase 4 PREVIEW-only release gate statistics and log aggregation."""

import json
from pathlib import Path

from eyecontrol.config.settings import GateConfig
from eyecontrol.core.gates import binomial_lower_bound, evaluate_gate_log, wilson_lower_bound


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def test_binomial_lower_bound_matches_300_error_free_threshold() -> None:
    # 298 error-free trials is just under 0.99 at 95% one-sided confidence; 300 passes >= 0.99.
    assert binomial_lower_bound(298, 298, confidence=0.95) < 0.99
    assert binomial_lower_bound(300, 300, confidence=0.95) >= 0.99
    # Even a single error out of 300 drops the 95% lower bound below 0.99.
    assert binomial_lower_bound(299, 300, confidence=0.95) < 0.99
    assert 0.0 < wilson_lower_bound(300, 300) < 1.0


def test_gate_evaluator_empty_or_missing_log_fails_closed(tmp_path: Path) -> None:
    rep = evaluate_gate_log(tmp_path / "missing.jsonl")
    assert rep.all_gates_passed is False
    assert rep.confirmed_trials == 0
    assert len(rep.blockers) == 3
    assert "PREVIEW LOCKED" in rep.short_status_line()


def test_gate_evaluator_passes_when_all_three_gates_satisfied(tmp_path: Path) -> None:
    log_file = tmp_path / "events.jsonl"
    recs: list[dict[str, object]] = [
        {
            "ts_utc": f"2026-12-28T10:00:{i % 60:02d}Z",
            "type": "tile_trial_result",
            "trial_index": i + 1,
            "intended_target_id": f"id:{i}",
            "intended_target_label": f"Btn {i}",
            "intended_region_index": i % 6,
            "intended_region_label": "Top-Left" if i % 2 == 0 else "Bottom-Right",
            "selected_target_id": f"id:{i}",
            "selected_target_label": f"Btn {i}",
            "selected_region_index": i % 6,
            "correct": True,
            "cancelled": False,
            "elapsed_s": 2.15 if i % 3 else 1.85,
            "page_turns": 0,
            "region_cancels": 0,
        }
        for i in range(300)
    ]
    # Add a user cancel and verify cancels don't penalize confirmed accuracy rate
    recs.append(
        {
            "ts_utc": "2026-12-28T10:10:00Z",
            "type": "tile_trial_result",
            "trial_index": 301,
            "intended_target_id": "id:x",
            "intended_target_label": "CancelTest",
            "intended_region_index": 0,
            "intended_region_label": "Top-Left",
            "selected_target_id": "",
            "selected_target_label": "",
            "selected_region_index": None,
            "correct": False,
            "cancelled": True,
            "elapsed_s": 1.2,
            "page_turns": 0,
            "region_cancels": 0,
        }
    )
    recs.append(
        {
            "ts_utc": "2026-12-28T10:45:00Z",
            "type": "reading_session_summary",
            "session_id": 1,
            "completed_full_duration": True,
            "target_duration_s": 1800.0,
            "elapsed_s": 1802.0,
            "ordinary_blinks_observed": 420,
            "false_activations": 0,
            "false_by_intent": {},
        }
    )
    _write_jsonl(log_file, recs)

    rep = evaluate_gate_log(log_file, calibration_trace_count=4)
    assert rep.all_gates_passed is True
    assert rep.confirmed_trials == 300
    assert rep.cancelled_trials == 1
    assert rep.accuracy == 1.0
    assert rep.binomial_95_lower >= 0.99
    assert rep.initial_median_selection_s is not None and rep.initial_median_selection_s < 3.0
    assert rep.reading_sessions_qualified == 1
    assert rep.blockers == ()
    assert "ALL PASSED (READY)" in rep.short_status_line()


def test_gate_evaluator_blocks_short_reading_false_activation_or_slow_median(tmp_path: Path) -> None:
    log_file = tmp_path / "events.jsonl"
    recs: list[dict[str, object]] = [
        {
            "ts_utc": "2026-12-28T10:00:00Z",
            "type": "tile_trial_result",
            "intended_region_label": "Top-Left",
            "correct": True,
            "cancelled": False,
            "elapsed_s": 3.4,
            "page_turns": 0,
        }
        for _ in range(300)
    ]
    # Short 5-minute clean session + a 30-minute session with 1 false activation must BOTH fail Gate 2
    recs.extend(
        [
            {
                "ts_utc": "2026-12-28T10:15:00Z",
                "type": "reading_session_summary",
                "elapsed_s": 300.0,
                "ordinary_blinks_observed": 70,
                "false_activations": 0,
                "false_by_intent": {},
            },
            {
                "ts_utc": "2026-12-28T10:50:00Z",
                "type": "reading_session_summary",
                "elapsed_s": 1805.0,
                "ordinary_blinks_observed": 410,
                "false_activations": 1,
                "false_by_intent": {"SCROLL_UP_CANDIDATE": 1},
            },
        ]
    )
    _write_jsonl(log_file, recs)

    rep = evaluate_gate_log(log_file, GateConfig())
    assert rep.all_gates_passed is False
    assert rep.gates[0].passed is True
    assert rep.gates[1].passed is False
    assert rep.gates[2].passed is False
    assert rep.reading_false_activations == 1
    assert rep.false_by_intent == {"SCROLL_UP_CANDIDATE": 1}
