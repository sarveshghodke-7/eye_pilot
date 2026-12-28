"""Phase 4 PREVIEW-only release gate evaluator over trial and reading logs."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any, Optional

from eyecontrol.config.settings import GateConfig


def binomial_lower_bound(successes: int, trials: int, confidence: float = 0.95) -> float:
    """Exact one-sided Clopper-Pearson lower confidence bound on binomial success rate."""
    n = int(trials)
    k = int(successes)
    if n <= 0 or k <= 0:
        return 0.0
    alpha = max(1e-6, min(0.5, 1.0 - float(confidence)))
    if k >= n:
        return math.pow(alpha, 1.0 / n)

    log_fact_n = math.lgamma(n + 1)

    def _upper_tail(p: float) -> float:
        if p <= 0.0:
            return 0.0
        if p >= 1.0:
            return 1.0
        log_p = math.log(p)
        log_q = math.log1p(-p)
        total = 0.0
        for i in range(k, n + 1):
            log_pmf = log_fact_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
            total += math.exp(log_pmf)
        return min(1.0, total)

    lo = 0.0
    hi = k / float(n)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _upper_tail(mid) < alpha:
            lo = mid
        else:
            hi = mid
    return lo


def wilson_lower_bound(successes: int, trials: int, z: float = 1.959963984540054) -> float:
    """Two-sided Wilson score interval lower bound on proportion."""
    n = int(trials)
    if n <= 0 or successes <= 0:
        return 0.0
    p = min(1.0, successes / float(n))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (center - margin) / denom)


@dataclass(frozen=True)
class GateCheckResult:
    """Outcome of a single pre-execution release gate."""

    name: str
    passed: bool
    summary: str
    required: str
    measured: str


@dataclass(frozen=True)
class GateEvaluationReport:
    """Aggregated Phase 4 gate readiness report (strictly informational / PREVIEW only)."""

    log_path: str
    total_trials: int
    confirmed_trials: int
    correct_trials: int
    incorrect_trials: int
    cancelled_trials: int
    accuracy: float
    binomial_95_lower: float
    wilson_95_lower: float
    initial_confirmed_count: int
    initial_median_selection_s: Optional[float]
    overall_median_selection_s: Optional[float]
    reading_sessions_total: int
    reading_sessions_qualified: int
    longest_zero_false_reading_s: float
    reading_false_activations: int
    reading_ordinary_blinks: int
    false_by_intent: dict[str, int]
    region_accuracy: dict[str, dict[str, Any]]
    gates: tuple[GateCheckResult, ...]
    all_gates_passed: bool
    blockers: tuple[str, ...]
    calibration_trace_count: int = 0

    def short_status_line(self) -> str:
        acc_str = (
            f"{self.accuracy * 100:.1f}% ({self.correct_trials}/{self.confirmed_trials}, "
            f"LB95={self.binomial_95_lower * 100:.1f}%)"
            if self.confirmed_trials > 0
            else "0 trials"
        )
        med_str = (
            f"{self.initial_median_selection_s:.2f}s"
            if self.initial_median_selection_s is not None
            else (
                f"{self.overall_median_selection_s:.2f}s*"
                if self.overall_median_selection_s is not None
                else "--"
            )
        )
        read_str = (
            f"{self.longest_zero_false_reading_s / 60.0:.1f}m/0-false"
            if self.reading_sessions_total > 0
            else "0m"
        )
        tag = "ALL PASSED (READY)" if self.all_gates_passed else "PREVIEW LOCKED"
        return f"{tag} | Acc: {acc_str} | Read: {read_str} | Med: {med_str}"

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "gates": [asdict(g) for g in self.gates],
            "blockers": list(self.blockers),
        }


def evaluate_gate_log(
    log_path: str | Path,
    config: GateConfig | None = None,
    since_utc: Optional[str] = None,
    calibration_trace_count: int = 0,
) -> GateEvaluationReport:
    """Evaluate trial accuracy, reading false activations, and selection speed from JSONL logs."""
    cfg = config or GateConfig()
    path = Path(log_path)
    records: list[dict[str, Any]] = []
    if path.exists() and path.is_file():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            if since_utc and str(rec.get("ts_utc", "")) < since_utc:
                continue
            records.append(rec)

    trials = [r for r in records if r.get("type") == "tile_trial_result"]
    confirmed = [r for r in trials if not bool(r.get("cancelled", False))]
    cancelled = [r for r in trials if bool(r.get("cancelled", False))]
    correct = [r for r in confirmed if bool(r.get("correct", False))]

    confirmed_n = len(confirmed)
    correct_n = len(correct)
    incorrect_n = confirmed_n - correct_n
    acc = (correct_n / float(confirmed_n)) if confirmed_n > 0 else 0.0
    lb_binom = binomial_lower_bound(correct_n, confirmed_n, confidence=cfg.confidence_level)
    lb_wilson = wilson_lower_bound(correct_n, confirmed_n)

    initial_times = [
        float(r["elapsed_s"])
        for r in confirmed
        if int(r.get("page_turns", 0)) == 0 and isinstance(r.get("elapsed_s"), (int, float))
    ]
    all_times = [
        float(r["elapsed_s"])
        for r in confirmed
        if isinstance(r.get("elapsed_s"), (int, float))
    ]
    init_med = round(float(median(initial_times)), 3) if initial_times else None
    overall_med = round(float(median(all_times)), 3) if all_times else None
    measured_lat = init_med if init_med is not None else overall_med

    region_buckets: dict[str, list[bool]] = {}
    for r in confirmed:
        reg_lbl = str(r.get("intended_region_label") or f"Region-{r.get('intended_region_index', '?')}")
        region_buckets.setdefault(reg_lbl, []).append(bool(r.get("correct", False)))
    region_accuracy = {
        lbl: {
            "confirmed": len(vals),
            "correct": sum(1 for v in vals if v),
            "accuracy": round(sum(1 for v in vals if v) / float(len(vals)), 4),
        }
        for lbl, vals in sorted(region_buckets.items())
    }

    reading_summaries = [r for r in records if r.get("type") == "reading_session_summary"]
    reading_false_events = [r for r in records if r.get("type") == "reading_false_activation"]

    qualified_sessions = [
        r
        for r in reading_summaries
        if float(r.get("elapsed_s", 0.0)) >= cfg.min_reading_duration_s
    ]
    qualified_clean = [
        r
        for r in qualified_sessions
        if int(r.get("false_activations", 0)) <= cfg.max_reading_false_activations
    ]
    zero_false_durations = [
        float(r.get("elapsed_s", 0.0))
        for r in reading_summaries
        if int(r.get("false_activations", 0)) <= cfg.max_reading_false_activations
    ]
    longest_zero_false = max(zero_false_durations) if zero_false_durations else 0.0

    total_false = sum(int(r.get("false_activations", 0)) for r in reading_summaries)
    false_by_intent: dict[str, int] = {}
    if reading_summaries:
        for s in reading_summaries:
            by_i = s.get("false_by_intent", {})
            if isinstance(by_i, dict):
                for k, v in by_i.items():
                    false_by_intent[str(k)] = false_by_intent.get(str(k), 0) + int(v)
        # Include any in-flight reading_false_activation records not yet summarized
        if len(reading_false_events) > total_false:
            total_false = len(reading_false_events)
    elif reading_false_events:
        total_false = len(reading_false_events)
        for ev in reading_false_events:
            iname = str(ev.get("intent", "UNKNOWN"))
            false_by_intent[iname] = false_by_intent.get(iname, 0) + 1

    ordinary_blinks = sum(int(r.get("ordinary_blinks_observed", 0)) for r in reading_summaries)

    # Gate 1: >= 99% confirmed accuracy AND >= 99% at 95% confidence (~300 error-free trials)
    gate1_pass = confirmed_n > 0 and acc >= cfg.min_accuracy and lb_binom >= cfg.min_accuracy
    gate1 = GateCheckResult(
        name="Selection Accuracy (95% Confidence)",
        passed=gate1_pass,
        required=f">= {cfg.min_accuracy * 100:.0f}% empirical and >= {cfg.min_accuracy * 100:.0f}% one-sided {cfg.confidence_level * 100:.0f}% binomial LB (~300 error-free trials)",
        measured=(
            f"{acc * 100:.2f}% ({correct_n}/{confirmed_n}), 95% LB={lb_binom * 100:.2f}%"
            if confirmed_n > 0
            else "0 confirmed trials"
        ),
        summary=(
            "PASS"
            if gate1_pass
            else (
                "No confirmed trials yet"
                if confirmed_n == 0
                else f"Need >= {cfg.min_accuracy * 100:.0f}% LB95 (currently {lb_binom * 100:.2f}% over {confirmed_n} trials)"
            )
        ),
    )

    # Gate 2: Zero false activations in >= 30 minutes (1800s) of normal reading
    gate2_pass = len(qualified_clean) >= 1
    gate2 = GateCheckResult(
        name="30-Minute Reading False-Activation Free",
        passed=gate2_pass,
        required=f">= {cfg.min_reading_duration_s / 60.0:.0f} min completed with <= {cfg.max_reading_false_activations} false activations",
        measured=(
            f"{len(qualified_clean)}/{len(reading_summaries)} qualifying session(s); "
            f"longest 0-false={longest_zero_false / 60.0:.1f} min; logged false={total_false}"
        ),
        summary=(
            "PASS"
            if gate2_pass
            else f"Longest clean reading run is {longest_zero_false / 60.0:.1f} min (need {cfg.min_reading_duration_s / 60.0:.0f} min)"
        ),
    )

    # Gate 3: Median initial-target selection time under 3.0s
    gate3_pass = measured_lat is not None and measured_lat < cfg.max_median_selection_s
    gate3 = GateCheckResult(
        name="Median Initial Selection Time",
        passed=gate3_pass,
        required=f"< {cfg.max_median_selection_s:.1f}s median (initial target)",
        measured=(
            f"{measured_lat:.3f}s ({len(initial_times)} initial / {confirmed_n} total)"
            if measured_lat is not None
            else "No completed selections"
        ),
        summary=(
            "PASS"
            if gate3_pass
            else (
                "No selection timings yet"
                if measured_lat is None
                else f"Median {measured_lat:.2f}s >= {cfg.max_median_selection_s:.1f}s limit"
            )
        ),
    )

    gates = (gate1, gate2, gate3)
    blockers = tuple(f"{g.name}: {g.summary}" for g in gates if not g.passed)
    return GateEvaluationReport(
        log_path=str(path),
        total_trials=len(trials),
        confirmed_trials=confirmed_n,
        correct_trials=correct_n,
        incorrect_trials=incorrect_n,
        cancelled_trials=len(cancelled),
        accuracy=round(acc, 5),
        binomial_95_lower=round(lb_binom, 5),
        wilson_95_lower=round(lb_wilson, 5),
        initial_confirmed_count=len(initial_times),
        initial_median_selection_s=init_med,
        overall_median_selection_s=overall_med,
        reading_sessions_total=len(reading_summaries),
        reading_sessions_qualified=len(qualified_clean),
        longest_zero_false_reading_s=round(longest_zero_false, 2),
        reading_false_activations=total_false,
        reading_ordinary_blinks=ordinary_blinks,
        false_by_intent=false_by_intent,
        region_accuracy=region_accuracy,
        gates=gates,
        all_gates_passed=all(g.passed for g in gates),
        blockers=blockers,
        calibration_trace_count=calibration_trace_count,
    )
