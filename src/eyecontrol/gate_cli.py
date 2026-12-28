"""CLI entry point for Phase 4 PREVIEW-only release gate readiness reporting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from eyecontrol.config.settings import EyeControlSettings
from eyecontrol.core.gates import evaluate_gate_log
from eyecontrol.gaze.calibration import CalibrationTraceStore


def gate_cli_main(argv: Optional[list[str]] = None) -> int:
    """Evaluate trial & reading logs against the 3 pre-action release gates."""
    defaults = EyeControlSettings()
    parser = argparse.ArgumentParser(
        description="Evaluate EyeControl Phase 4 release gates from logs/events.jsonl."
    )
    parser.add_argument(
        "--logs",
        type=Path,
        default=Path(defaults.event_log_path),
        help="Path to JSONL event log (default: logs/events.jsonl).",
    )
    parser.add_argument(
        "--traces-dir",
        type=Path,
        default=Path(defaults.calibration_traces_dir),
        help="Directory of compatible calibration traces (for count summary).",
    )
    parser.add_argument(
        "--since-utc",
        type=str,
        default=None,
        help="Optional ISO-8601 UTC lower bound to filter log records.",
    )
    parser.add_argument("--json", action="store_true", help="Output full JSON report.")
    args = parser.parse_args(argv)

    traces = CalibrationTraceStore.list_traces(args.traces_dir) if args.traces_dir.exists() else []
    report = evaluate_gate_log(
        log_path=args.logs,
        config=defaults.gates,
        since_utc=args.since_utc,
        calibration_trace_count=len(traces),
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.all_gates_passed else 2

    print(f"EyeControl Release Gate Readiness ({report.log_path})")
    print(
        f"Policy: initial_mode={defaults.policy.initial_mode.value}, "
        f"allow_execution_phase={defaults.policy.allow_execution_phase} | "
        f"Compatible v4 calibration traces: {report.calibration_trace_count}"
    )
    print(f"Summary: {report.short_status_line()}\n")

    for idx, gate in enumerate(report.gates, start=1):
        status = "PASS" if gate.passed else "FAIL"
        print(f"  Gate {idx} [{status}] {gate.name}")
        print(f"    Required: {gate.required}")
        print(f"    Measured: {gate.measured}")
        if not gate.passed:
            print(f"    Blocker : {gate.summary}")

    if report.region_accuracy:
        print("\nPer-region confirmed accuracy:")
        for reg_lbl, stats in report.region_accuracy.items():
            print(
                f"  {reg_lbl:14s}  {stats['correct']}/{stats['confirmed']} "
                f"({stats['accuracy'] * 100:.1f}%)"
            )

    if report.false_by_intent:
        print("\nReading false activations by intent:")
        for intent_name, count in sorted(report.false_by_intent.items()):
            print(f"  {intent_name:28s}  {count}")

    if not report.all_gates_passed:
        print("\nPRE-ACTION GATES NOT MET: stay in PREVIEW mode.", file=sys.stderr)
        return 2
    return 0
