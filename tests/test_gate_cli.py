"""Tests for the Phase 4 release gate CLI."""

import json
from pathlib import Path

from eyecontrol.gate_cli import gate_cli_main


def test_gate_cli_returns_2_when_gates_unmet_and_0_when_satisfied(tmp_path: Path, capsys) -> None:
    log_path = tmp_path / "events.jsonl"
    log_path.write_text("", encoding="utf-8")

    rc_empty = gate_cli_main(["--logs", str(log_path), "--traces-dir", str(tmp_path / "no_traces")])
    assert rc_empty == 2
    out_empty = capsys.readouterr().out
    assert "PREVIEW LOCKED" in out_empty
    assert "Gate 1 [FAIL]" in out_empty

    recs = [
        {
            "ts_utc": f"2026-12-28T11:00:{i % 60:02d}Z",
            "type": "tile_trial_result",
            "intended_region_label": "Top-Center",
            "correct": True,
            "cancelled": False,
            "elapsed_s": 1.9,
            "page_turns": 0,
        }
        for i in range(300)
    ]
    recs.append(
        {
            "ts_utc": "2026-12-28T11:40:00Z",
            "type": "reading_session_summary",
            "elapsed_s": 1801.0,
            "ordinary_blinks_observed": 390,
            "false_activations": 0,
            "false_by_intent": {},
        }
    )
    log_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    rc_pass = gate_cli_main(
        ["--logs", str(log_path), "--traces-dir", str(tmp_path / "no_traces"), "--json"]
    )
    assert rc_pass == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["all_gates_passed"] is True
    assert payload["confirmed_trials"] == 300
