"""Behavioral baselines and deterministic regression detection."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from agentops_toolkit.domain.common import (
    Evidence,
    FrozenModel,
    IncompatibleArtifactsError,
)
from agentops_toolkit.domain.evaluation import AgentRef, AggregateMetrics, EvaluationRun, RunConfig

Severity = Literal["critical", "major", "minor", "info"]


class ToolCallSnapshot(FrozenModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class CaseSnapshot(FrozenModel):
    case_id: str
    task_success: bool
    tool_call_correct: bool
    critical_tool_errors: list[str]
    tool_calls: list[ToolCallSnapshot]
    output: str
    latency_ms: float
    cost_usd: float | None


class Baseline(FrozenModel):
    baseline_id: str
    created_at: datetime
    label: str
    source_run_id: str
    dataset_id: str
    dataset_version: str
    dataset_hash: str
    agent: AgentRef
    config_hash: str
    run_config: RunConfig | None = Field(default=None, description="How the source run was executed.")
    aggregate: AggregateMetrics
    cases: list[CaseSnapshot]


class RegressionFinding(FrozenModel):
    category: Literal[
        "wrong_tool",
        "tool_trajectory_regression",
        "tool_trajectory_changed",
        "tool_arguments_changed",
        "task_success_regression",
        "case_fixed",
        "output_drift",
        "missing_case",
    ]
    severity: Severity
    case_id: str | None
    statement: str
    evidence: list[Evidence]


class MetricChange(FrozenModel):
    metric: str
    baseline: float | None
    candidate: float | None
    delta: float | None
    delta_pct: float | None
    p_value: float | None = Field(
        default=None,
        description="Two-sided two-proportion z-test for rates; small values mean the change is unlikely to be noise.",
    )


class RegressionCounts(FrozenModel):
    compared_cases: int
    critical_tool_regressions: int
    task_success_regressions: int
    fixed_cases: int
    output_drift_cases: int
    missing_cases: int


class RegressionReport(FrozenModel):
    report_id: str
    created_at: datetime
    baseline_id: str
    candidate_run_id: str
    dataset_id: str
    dataset_hash: str
    compatible: bool
    compatibility_warnings: list[str]
    output_similarity_tolerance: float
    metric_changes: list[MetricChange]
    counts: RegressionCounts
    findings: list[RegressionFinding]
    summary: str

    def metric(self, name: str) -> MetricChange | None:
        return next((m for m in self.metric_changes if m.metric == name), None)


def snapshot_run(run: EvaluationRun) -> list[CaseSnapshot]:
    """First attempt of each case is the canonical behavior; repeats feed pass rate only."""
    snaps: list[CaseSnapshot] = []
    for case in run.cases:
        a = case.attempts[0]
        snaps.append(
            CaseSnapshot(
                case_id=case.case_id,
                task_success=a.task_success,  # first attempt, like the rest of the snapshot
                tool_call_correct=a.tool_call_correct,
                critical_tool_errors=list(a.critical_tool_errors),
                tool_calls=[ToolCallSnapshot(name=t.name, arguments=t.arguments) for t in a.tool_calls],
                output=a.output,
                latency_ms=a.latency_ms,
                cost_usd=a.cost_usd,
            )
        )
    return snaps


_WORD = re.compile(r"[a-z0-9]+")


def lexical_similarity(a: str, b: str) -> float:
    """Token-set Jaccard similarity. A transparent proxy, not a semantic judge."""
    ta, tb = set(_WORD.findall(a.lower())), set(_WORD.findall(b.lower()))
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / len(ta | tb)


def _change(metric: str, base: float | None, cand: float | None) -> MetricChange:
    if base is None or cand is None:
        return MetricChange(metric=metric, baseline=base, candidate=cand, delta=None, delta_pct=None)
    delta = cand - base
    pct = (100 * delta / base) if base else (0.0 if delta == 0 else None)
    return MetricChange(
        metric=metric,
        baseline=round(base, 6),
        candidate=round(cand, 6),
        delta=round(delta, 6),
        delta_pct=round(pct, 2) if pct is not None else None,
    )


def two_proportion_p_value(p1: float, n1: int, p2: float, n2: int) -> float | None:
    """Two-sided p-value that two observed success rates share one underlying rate.

    Informational only: the release policy keeps its deterministic thresholds. Returns None
    when the test is undefined (no attempts, or both rates are 0 or 1).
    """
    if n1 <= 0 or n2 <= 0:
        return None
    pooled = (p1 * n1 + p2 * n2) / (n1 + n2)
    variance = pooled * (1 - pooled) * (1 / n1 + 1 / n2)
    if variance <= 0:
        return None
    z = abs(p1 - p2) / math.sqrt(variance)
    return round(math.erfc(z / math.sqrt(2)), 6)


def _tools(calls: list[ToolCallSnapshot]) -> list[str]:
    return [c.name for c in calls]


def check_compatibility(baseline: Baseline, run: EvaluationRun) -> list[str]:
    if baseline.dataset_id != run.dataset_id or baseline.dataset_hash != run.dataset_hash:
        raise IncompatibleArtifactsError(
            "Candidate run used a different dataset than the baseline; results are not comparable.",
            details={
                "baseline": f"{baseline.dataset_id}@{baseline.dataset_hash}",
                "candidate": f"{run.dataset_id}@{run.dataset_hash}",
            },
        )
    warnings = []
    if baseline.aggregate.rubric_source != run.aggregate.rubric_source:
        warnings.append("Judge/rubric source differs; rubric scores are not compared.")
    if baseline.run_config is not None:
        fields = ("repeat_count", "metrics", "judge", "timeout_seconds", "concurrency", "retries_on_transient_error")
        differ = [f for f in fields if getattr(baseline.run_config, f) != getattr(run.config, f)]
        if differ:
            warnings.append(
                f"Run configuration differs from the baseline ({', '.join(differ)}); "
                "latency, error and pass-rate changes may come from the configuration, not the agent."
            )
    return warnings


def detect_regressions(
    report_id: str,
    created_at: datetime,
    baseline: Baseline,
    run: EvaluationRun,
    *,
    output_similarity_tolerance: float = 0.5,
) -> RegressionReport:
    warnings = check_compatibility(baseline, run)
    candidate = {s.case_id: s for s in snapshot_run(run)}
    findings: list[RegressionFinding] = []
    critical_tool = task_regress = fixed = drift = missing = 0

    for base in baseline.cases:
        cand = candidate.get(base.case_id)
        if cand is None:
            missing += 1
            findings.append(
                RegressionFinding(
                    category="missing_case",
                    severity="major",
                    case_id=base.case_id,
                    statement=f"Case {base.case_id} is in the baseline but absent from the candidate run.",
                    evidence=[Evidence(artifact="case", ref=base.case_id, detail="missing in candidate")],
                )
            )
            continue

        ev_base = {
            "tools": _tools(base.tool_calls),
            "task_success": base.task_success,
            "critical_tool_errors": base.critical_tool_errors,
        }
        ev_cand = {
            "tools": _tools(cand.tool_calls),
            "task_success": cand.task_success,
            "critical_tool_errors": cand.critical_tool_errors,
        }
        evidence = [
            Evidence(artifact="case", ref=base.case_id, detail=f"baseline {baseline.baseline_id}", data=ev_base),
            Evidence(artifact="case", ref=cand.case_id, detail=f"candidate {run.run_id}", data=ev_cand),
        ]

        new_critical = sorted(set(cand.critical_tool_errors) - set(base.critical_tool_errors))
        base_tools, cand_tools = _tools(base.tool_calls), _tools(cand.tool_calls)
        if new_critical:
            critical_tool += 1
            introduced = sorted(set(cand_tools) - set(base_tools))
            if introduced:
                findings.append(
                    RegressionFinding(
                        category="wrong_tool",
                        severity="critical",
                        case_id=base.case_id,
                        statement=(
                            f"Case {base.case_id}: agent called {introduced} instead of the baseline "
                            f"trajectory {base_tools}; new critical errors {new_critical}."
                        ),
                        evidence=evidence,
                    )
                )
            else:
                findings.append(
                    RegressionFinding(
                        category="tool_trajectory_regression",
                        severity="critical",
                        case_id=base.case_id,
                        statement=f"Case {base.case_id}: new critical tool-call errors {new_critical}.",
                        evidence=evidence,
                    )
                )
        elif base_tools != cand_tools:
            findings.append(
                RegressionFinding(
                    category="tool_trajectory_changed",
                    severity="minor",
                    case_id=base.case_id,
                    statement=f"Case {base.case_id}: tool sequence changed {base_tools} -> {cand_tools} "
                    "without new critical errors.",
                    evidence=evidence,
                )
            )
        elif [c.arguments for c in base.tool_calls] != [c.arguments for c in cand.tool_calls]:
            findings.append(
                RegressionFinding(
                    category="tool_arguments_changed",
                    severity="minor",
                    case_id=base.case_id,
                    statement=f"Case {base.case_id}: tool arguments changed without new critical errors.",
                    evidence=evidence,
                )
            )

        if base.task_success and not cand.task_success:
            task_regress += 1
            findings.append(
                RegressionFinding(
                    category="task_success_regression",
                    severity="major",
                    case_id=base.case_id,
                    statement=f"Case {base.case_id} passed in the baseline and fails in the candidate.",
                    evidence=evidence,
                )
            )
        elif not base.task_success and cand.task_success:
            fixed += 1
            findings.append(
                RegressionFinding(
                    category="case_fixed",
                    severity="info",
                    case_id=base.case_id,
                    statement=f"Case {base.case_id} failed in the baseline and passes in the candidate.",
                    evidence=evidence,
                )
            )

        sim = lexical_similarity(base.output, cand.output)
        if sim < output_similarity_tolerance:
            drift += 1
            findings.append(
                RegressionFinding(
                    category="output_drift",
                    severity="minor",
                    case_id=base.case_id,
                    statement=f"Case {base.case_id}: final answer lexical similarity {sim:.2f} is below "
                    f"tolerance {output_similarity_tolerance:.2f}.",
                    evidence=[
                        *evidence,
                        Evidence(
                            artifact="metric",
                            ref="lexical_similarity",
                            detail="token-set Jaccard",
                            data={"value": round(sim, 4)},
                        ),
                    ],
                )
            )

    extra = sorted(set(candidate) - {b.case_id for b in baseline.cases})
    if extra:
        warnings.append(f"{len(extra)} candidate case(s) are not in the baseline and were ignored.")
    if missing:
        warnings.append(f"{missing} baseline case(s) are missing from the candidate run.")

    b, c = baseline.aggregate, run.aggregate
    task_success = _change("task_success_rate", b.task_success_rate, c.task_success_rate).model_copy(
        update={
            "p_value": two_proportion_p_value(
                b.task_success_rate, b.attempt_count, c.task_success_rate, c.attempt_count
            )
        }
    )
    changes = [
        task_success,
        _change("tool_call_correctness_rate", b.tool_call_correctness_rate, c.tool_call_correctness_rate),
        _change("latency_ms_p95", b.latency_ms_p95, c.latency_ms_p95),
        _change("latency_ms_mean", b.latency_ms_mean, c.latency_ms_mean),
        _change("mean_cost_usd", b.mean_cost_usd, c.mean_cost_usd),
        _change("error_rate", b.error_rate, c.error_rate),
    ]
    if b.rubric_source == c.rubric_source:
        changes.append(_change("rubric_score_mean", b.rubric_score_mean, c.rubric_score_mean))

    order = {"critical": 0, "major": 1, "minor": 2, "info": 3}
    findings.sort(key=lambda f: (order[f.severity], f.case_id or ""))
    counts = RegressionCounts(
        compared_cases=len(baseline.cases) - missing,
        critical_tool_regressions=critical_tool,
        task_success_regressions=task_regress,
        fixed_cases=fixed,
        output_drift_cases=drift,
        missing_cases=missing,
    )
    compatible = missing * 10 <= len(baseline.cases)  # at most 10% of baseline cases missing
    if not compatible:
        warnings.append("More than 10% of baseline cases are missing; the comparison is not reliable.")
    summary = (
        f"Compared {counts.compared_cases} case(s) against baseline {baseline.baseline_id}: "
        f"{critical_tool} critical tool-call regression(s), {task_regress} task-success regression(s), "
        f"{fixed} fixed case(s), {drift} output drift case(s)."
    )
    return RegressionReport(
        report_id=report_id,
        created_at=created_at,
        baseline_id=baseline.baseline_id,
        candidate_run_id=run.run_id,
        dataset_id=run.dataset_id,
        dataset_hash=run.dataset_hash,
        compatible=compatible,
        compatibility_warnings=warnings,
        output_similarity_tolerance=output_similarity_tolerance,
        metric_changes=changes,
        counts=counts,
        findings=findings,
        summary=summary,
    )
