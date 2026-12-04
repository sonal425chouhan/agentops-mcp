"""Deterministic release policies. No LLM participates in a release decision."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field

from agentops_toolkit.domain.common import Evidence, FrozenModel, stable_hash
from agentops_toolkit.domain.regression import MetricChange, RegressionReport

Decision = Literal["pass", "warn", "block"]
PolicySource = Literal["default", "server", "caller", "file"]
_RANK: dict[Decision, int] = {"pass": 0, "warn": 1, "block": 2}
_THRESHOLD_RULES = (
    "task_success_drop",
    "error_rate_increase",
    "critical_tool_regressions",
    "latency_p95_increase_pct",
    "cost_increase_pct",
    "output_drift_cases",
)


class Threshold(FrozenModel):
    """Outcome is ``block`` when observed >= block, else ``warn`` when observed >= warn."""

    warn: float | None = None
    block: float | None = None


class ReleasePolicy(FrozenModel):
    policy_id: str = "default"
    version: str = "1"
    task_success_drop: Threshold = Field(
        default=Threshold(warn=0.02, block=0.05),
        description="Absolute drop in task success rate (0.05 = 5 percentage points).",
    )
    error_rate_increase: Threshold = Field(
        default=Threshold(warn=0.02, block=0.05),
        description="Absolute increase in the share of attempts that errored or timed out.",
    )
    critical_tool_regressions: Threshold = Field(
        default=Threshold(block=1), description="Cases with new critical tool-call errors."
    )
    latency_p95_increase_pct: Threshold = Field(default=Threshold(warn=10, block=25))
    cost_increase_pct: Threshold = Field(default=Threshold(warn=10, block=25))
    output_drift_cases: Threshold = Field(default=Threshold(warn=5))
    on_missing_metric: Decision = "warn"
    on_incompatible: Decision = "block"

    @property
    def policy_hash(self) -> str:
        return stable_hash(self)

    def loosened_relative_to(self, base: ReleasePolicy) -> list[str]:
        """Every way this policy is more lenient than ``base`` (empty when at least as strict).

        A threshold is stricter when it is lower; a disabled threshold (None) is the most lenient.
        """
        out: list[str] = []
        for rule in _THRESHOLD_RULES:
            mine, theirs = getattr(self, rule), getattr(base, rule)
            for level in ("warn", "block"):
                b, c = getattr(theirs, level), getattr(mine, level)
                if b is not None and (c is None or c > b):
                    out.append(f"{rule}.{level}: {c} is more lenient than {b}")
        for field in ("on_missing_metric", "on_incompatible"):
            b_dec, c_dec = getattr(base, field), getattr(self, field)
            if _RANK[c_dec] < _RANK[b_dec]:
                out.append(f"{field}: {c_dec} is more lenient than {b_dec}")
        return out


class RuleResult(FrozenModel):
    rule: str
    observed: float | None
    warn_threshold: float | None
    block_threshold: float | None
    outcome: Decision
    explanation: str
    evidence: list[Evidence] = Field(default_factory=list)


class ReleaseAssessment(FrozenModel):
    assessment_id: str
    created_at: datetime
    report_id: str
    baseline_id: str
    candidate_run_id: str
    policy: ReleasePolicy
    policy_hash: str
    decision: Decision
    rules: list[RuleResult]
    simulated: bool = Field(description="True when no real deployment is gated by this result.")
    policy_source: PolicySource = Field(
        default="default",
        description="default = built-in thresholds; server = AGENTOPS_POLICY_FILE; caller = supplied by the MCP "
        "client (only accepted when at least as strict as the server policy); file = CLI --policy.",
    )
    summary: str


def _apply(
    rule: str, observed: float | None, t: Threshold, policy: ReleasePolicy, unit: str, evidence: list[Evidence]
) -> RuleResult:
    if t.warn is None and t.block is None:
        return RuleResult(
            rule=rule,
            observed=round(observed, 6) if observed is not None else None,
            warn_threshold=None,
            block_threshold=None,
            outcome="pass",
            explanation="Rule disabled by the policy (no thresholds).",
            evidence=evidence,
        )
    if observed is None:
        return RuleResult(
            rule=rule,
            observed=None,
            warn_threshold=t.warn,
            block_threshold=t.block,
            outcome=policy.on_missing_metric,
            explanation=f"Metric unavailable; policy on_missing_metric={policy.on_missing_metric}.",
            evidence=evidence,
        )
    outcome: Decision = "pass"
    if t.block is not None and observed >= t.block:
        outcome = "block"
    elif t.warn is not None and observed >= t.warn:
        outcome = "warn"
    limits = ", ".join(
        f"{name} at >= {val:g}{unit}" for name, val in (("warn", t.warn), ("block", t.block)) if val is not None
    )
    return RuleResult(
        rule=rule,
        observed=round(observed, 6),
        warn_threshold=t.warn,
        block_threshold=t.block,
        outcome=outcome,
        explanation=f"Observed {observed:g}{unit}; {limits or 'no thresholds'}.",
        evidence=evidence,
    )


def _apply_pct(
    rule: str, change: MetricChange | None, t: Threshold, policy: ReleasePolicy, unit: str, evidence: list[Evidence]
) -> RuleResult:
    """Percent-increase rule. An increase from a zero baseline is infinite, not "unavailable"."""
    if (t.warn is not None or t.block is not None) and (
        change is not None
        and change.delta_pct is None
        and change.baseline == 0
        and change.candidate is not None
        and change.candidate > 0
    ):
        outcome: Decision = "block" if t.block is not None else "warn" if t.warn is not None else "pass"
        return RuleResult(
            rule=rule,
            observed=None,
            warn_threshold=t.warn,
            block_threshold=t.block,
            outcome=outcome,
            explanation=(
                f"Increased from a zero baseline to {change.candidate:g} (unbounded percentage increase); "
                "treated as exceeding every threshold."
            ),
            evidence=evidence,
        )
    return _apply(rule, change.delta_pct if change else None, t, policy, unit, evidence)


def assess_release(
    assessment_id: str,
    created_at: datetime,
    report: RegressionReport,
    policy: ReleasePolicy,
    *,
    simulated: bool = True,
    policy_source: PolicySource = "default",
) -> ReleaseAssessment:
    rules: list[RuleResult] = []

    rules.append(
        RuleResult(
            rule="artifacts_compatible",
            observed=1.0 if report.compatible else 0.0,
            warn_threshold=None,
            block_threshold=None,
            outcome="pass" if report.compatible else policy.on_incompatible,
            explanation="Baseline and candidate are comparable."
            if report.compatible
            else "Baseline and candidate are not reliably comparable: " + "; ".join(report.compatibility_warnings),
        )
    )

    ts = report.metric("task_success_rate")
    drop = (-ts.delta) if ts and ts.delta is not None else None
    rules.append(
        _apply(
            "task_success_drop",
            drop,
            policy.task_success_drop,
            policy,
            "",
            [
                Evidence(
                    artifact="metric",
                    ref="task_success_rate",
                    detail="baseline vs candidate",
                    data=ts.model_dump() if ts else {},
                )
            ],
        )
    )

    err = report.metric("error_rate")
    rules.append(
        _apply(
            "error_rate_increase",
            err.delta if err and err.delta is not None else None,
            policy.error_rate_increase,
            policy,
            "",
            [
                Evidence(
                    artifact="metric",
                    ref="error_rate",
                    detail="baseline vs candidate",
                    data=err.model_dump() if err else {},
                )
            ],
        )
    )

    crit = [f for f in report.findings if f.severity == "critical"]
    rules.append(
        _apply(
            "critical_tool_regressions",
            float(report.counts.critical_tool_regressions),
            policy.critical_tool_regressions,
            policy,
            " case(s)",
            [Evidence(artifact="case", ref=f.case_id or "", detail=f.statement) for f in crit[:10]],
        )
    )

    lat = report.metric("latency_ms_p95")
    rules.append(
        _apply_pct(
            "latency_p95_increase_pct",
            lat,
            policy.latency_p95_increase_pct,
            policy,
            "%",
            [
                Evidence(
                    artifact="metric",
                    ref="latency_ms_p95",
                    detail="baseline vs candidate",
                    data=lat.model_dump() if lat else {},
                )
            ],
        )
    )

    cost = report.metric("mean_cost_usd")
    rules.append(
        _apply_pct(
            "cost_increase_pct",
            cost,
            policy.cost_increase_pct,
            policy,
            "%",
            [
                Evidence(
                    artifact="metric",
                    ref="mean_cost_usd",
                    detail="baseline vs candidate",
                    data=cost.model_dump() if cost else {},
                )
            ],
        )
    )

    rules.append(
        _apply(
            "output_drift_cases",
            float(report.counts.output_drift_cases),
            policy.output_drift_cases,
            policy,
            " case(s)",
            [],
        )
    )

    decision: Decision = max((r.outcome for r in rules), key=lambda d: _RANK[d], default="pass")
    triggered = [r for r in rules if r.outcome != "pass"]
    summary = f"Release decision: {decision.upper()}" + (
        " — " + "; ".join(f"{r.rule} -> {r.outcome} ({r.explanation})" for r in triggered)
        if triggered
        else " — all rules passed."
    )
    if policy_source != "default":
        summary += f" Policy {policy.policy_id} v{policy.version} ({policy_source})."
    if simulated:
        summary += " [Simulated release gate.]"
    return ReleaseAssessment(
        assessment_id=assessment_id,
        created_at=created_at,
        report_id=report.report_id,
        baseline_id=report.baseline_id,
        candidate_run_id=report.candidate_run_id,
        policy=policy,
        policy_hash=policy.policy_hash,
        decision=decision,
        rules=rules,
        simulated=simulated,
        policy_source=policy_source,
        summary=summary,
    )
