from __future__ import annotations

import pytest

from agentops_toolkit.domain.common import IncompatibleArtifactsError, utcnow
from agentops_toolkit.domain.evaluation import (
    AgentRef,
    CaseAttempt,
    EvalCase,
    EvaluationRun,
    ExpectedToolCall,
    RunConfig,
    ToolCall,
)
from agentops_toolkit.domain.metrics import aggregate, build_case_result, score_attempt
from agentops_toolkit.domain.policies import ReleasePolicy, Threshold, assess_release
from agentops_toolkit.domain.regression import (
    Baseline,
    MetricChange,
    RegressionCounts,
    RegressionReport,
    detect_regressions,
    lexical_similarity,
    snapshot_run,
)

CASE = EvalCase(
    case_id="refund-1",
    input="refund ORD-1",
    expected_tool_calls=[ExpectedToolCall(name="lookup_order"), ExpectedToolCall(name="issue_refund")],
    must_include=["refund"],
)
METRICS = ["task_success", "tool_call_correctness", "latency", "cost"]


def make_run(
    run_id: str, tools: list[str], output: str, *, dataset_hash: str = "h1", latency: float = 100, cost: float = 0.01
) -> EvaluationRun:
    attempt = score_attempt(
        CASE,
        CaseAttempt(
            attempt=0, output=output, latency_ms=latency, cost_usd=cost, tool_calls=[ToolCall(name=t) for t in tools]
        ),
        metrics=METRICS,
    )
    cases = [build_case_result(CASE, [attempt])]
    return EvaluationRun(
        run_id=run_id,
        created_at=utcnow(),
        status="completed",
        dataset_id="ds",
        dataset_version="1",
        dataset_hash=dataset_hash,
        synthetic_dataset=True,
        rubric_version="1",
        agent=AgentRef(),
        config=RunConfig(),
        config_hash="c",
        judge={},
        toolkit_version="test",
        aggregate=aggregate(cases),
        cases=cases,
    )


def make_baseline(run: EvaluationRun) -> Baseline:
    return Baseline(
        baseline_id="b1",
        created_at=utcnow(),
        label="",
        source_run_id=run.run_id,
        dataset_id=run.dataset_id,
        dataset_version="1",
        dataset_hash=run.dataset_hash,
        agent=run.agent,
        config_hash=run.config_hash,
        aggregate=run.aggregate,
        cases=snapshot_run(run),
    )


GOOD = (["lookup_order", "issue_refund"], "Your refund is issued.")


def test_identical_candidate_has_no_regressions_and_passes() -> None:
    base = make_baseline(make_run("r1", *GOOD))
    report = detect_regressions("rep", utcnow(), base, make_run("r2", *GOOD))
    assert report.findings == []
    assert assess_release("a", utcnow(), report, ReleasePolicy()).decision == "pass"


def test_wrong_tool_is_critical_and_blocks() -> None:
    base = make_baseline(make_run("r1", *GOOD))
    report = detect_regressions(
        "rep", utcnow(), base, make_run("r2", ["lookup_order", "create_ticket"], "Ticket opened.")
    )
    assert report.counts.critical_tool_regressions == 1
    assert report.findings[0].category == "wrong_tool"
    assessment = assess_release("a", utcnow(), report, ReleasePolicy())
    assert assessment.decision == "block"
    blocked = {r.rule for r in assessment.rules if r.outcome == "block"}
    assert {"critical_tool_regressions", "task_success_drop"} <= blocked
    assert assessment.simulated


def test_incompatible_dataset_raises() -> None:
    base = make_baseline(make_run("r1", *GOOD))
    with pytest.raises(IncompatibleArtifactsError):
        detect_regressions("rep", utcnow(), base, make_run("r2", *GOOD, dataset_hash="other"))


def test_latency_regression_warns_then_blocks() -> None:
    base = make_baseline(make_run("r1", *GOOD, latency=100))
    warn = detect_regressions("rep", utcnow(), base, make_run("r2", *GOOD, latency=115))
    block = detect_regressions("rep", utcnow(), base, make_run("r3", *GOOD, latency=125))
    assert assess_release("a", utcnow(), warn, ReleasePolicy()).decision == "warn"
    assert assess_release("a", utcnow(), block, ReleasePolicy()).decision == "block"


def _report(*, cost_pct: float | None, compatible: bool = True) -> RegressionReport:
    return RegressionReport(
        report_id="r",
        created_at=utcnow(),
        baseline_id="b",
        candidate_run_id="c",
        dataset_id="d",
        dataset_hash="h",
        compatible=compatible,
        compatibility_warnings=[] if compatible else ["missing cases"],
        output_similarity_tolerance=0.5,
        metric_changes=[
            MetricChange(metric="task_success_rate", baseline=1, candidate=1, delta=0, delta_pct=0),
            MetricChange(metric="error_rate", baseline=0, candidate=0, delta=0, delta_pct=0),
            MetricChange(metric="latency_ms_p95", baseline=1, candidate=1, delta=0, delta_pct=0),
            MetricChange(
                metric="mean_cost_usd",
                baseline=None if cost_pct is None else 1.0,
                candidate=None,
                delta=None,
                delta_pct=cost_pct,
            ),
        ],
        counts=RegressionCounts(
            compared_cases=1,
            critical_tool_regressions=0,
            task_success_regressions=0,
            fixed_cases=0,
            output_drift_cases=0,
            missing_cases=0,
        ),
        findings=[],
        summary="",
    )


@pytest.mark.parametrize(("pct", "decision"), [(9.99, "pass"), (10.0, "warn"), (24.99, "warn"), (25.0, "block")])
def test_threshold_boundaries_are_inclusive(pct: float, decision: str) -> None:
    assert assess_release("a", utcnow(), _report(cost_pct=pct), ReleasePolicy()).decision == decision


def test_missing_metric_uses_policy() -> None:
    assert assess_release("a", utcnow(), _report(cost_pct=None), ReleasePolicy()).decision == "warn"
    lenient = ReleasePolicy(on_missing_metric="pass")
    assert assess_release("a", utcnow(), _report(cost_pct=None), lenient).decision == "pass"


def test_incompatible_report_blocks_by_default() -> None:
    a = assess_release("a", utcnow(), _report(cost_pct=0, compatible=False), ReleasePolicy())
    assert a.decision == "block"
    assert a.rules[0].rule == "artifacts_compatible"


def test_policy_hash_changes_with_thresholds() -> None:
    assert ReleasePolicy().policy_hash != ReleasePolicy(cost_increase_pct=Threshold(warn=5)).policy_hash


def test_lexical_similarity() -> None:
    assert lexical_similarity("a b c", "a b c") == 1.0
    assert lexical_similarity("a b", "c d") == 0.0
    assert lexical_similarity("", "") == 1.0


@pytest.mark.parametrize("on_missing", ["pass", "warn"])
def test_increase_from_zero_baseline_blocks(on_missing: str) -> None:
    report = _report(cost_pct=None).model_copy(
        update={
            "metric_changes": [
                MetricChange(metric="task_success_rate", baseline=1, candidate=1, delta=0, delta_pct=0),
                MetricChange(metric="error_rate", baseline=0, candidate=0, delta=0, delta_pct=0),
                MetricChange(metric="latency_ms_p95", baseline=0.0, candidate=5000.0, delta=5000.0, delta_pct=None),
                MetricChange(metric="mean_cost_usd", baseline=0.0, candidate=2.5, delta=2.5, delta_pct=None),
            ]
        }
    )
    a = assess_release("a", utcnow(), report, ReleasePolicy(on_missing_metric=on_missing))  # type: ignore[arg-type]
    rules = {r.rule: r for r in a.rules}
    assert a.decision == "block"
    assert rules["cost_increase_pct"].outcome == "block"
    assert "zero baseline" in rules["latency_p95_increase_pct"].explanation


def test_zero_to_zero_is_not_an_increase() -> None:
    report = _report(cost_pct=None).model_copy(
        update={
            "metric_changes": [
                MetricChange(metric="task_success_rate", baseline=1, candidate=1, delta=0, delta_pct=0),
                MetricChange(metric="error_rate", baseline=0, candidate=0, delta=0, delta_pct=0),
                MetricChange(metric="latency_ms_p95", baseline=1, candidate=1, delta=0, delta_pct=0),
                MetricChange(metric="mean_cost_usd", baseline=0.0, candidate=0.0, delta=0.0, delta_pct=0.0),
            ]
        }
    )
    assert assess_release("a", utcnow(), report, ReleasePolicy()).decision == "pass"


def test_compatibility_requires_at_most_ten_percent_missing() -> None:
    run = make_run("r1", *GOOD)
    two_cases = make_baseline(run).model_copy(
        update={"cases": [*snapshot_run(run), snapshot_run(run)[0].model_copy(update={"case_id": "other"})]}
    )
    report = detect_regressions("rep", utcnow(), two_cases, make_run("r2", *GOOD))
    assert report.counts.missing_cases == 1 and not report.compatible


def test_baseline_snapshot_uses_first_attempt_task_success() -> None:
    first = score_attempt(
        CASE,
        CaseAttempt(
            attempt=0,
            output="Your refund is issued.",
            tool_calls=[ToolCall(name="lookup_order"), ToolCall(name="issue_refund")],
        ),
        metrics=METRICS,
    )
    second = score_attempt(CASE, CaseAttempt(attempt=1, output="no"), metrics=METRICS)
    run = make_run("r1", *GOOD).model_copy(update={"cases": [build_case_result(CASE, [first, second])]})
    [snap] = snapshot_run(run)
    assert snap.task_success is True and snap.tool_call_correct is True


def test_error_rate_increase_is_gated() -> None:
    report = _report(cost_pct=0)
    changes = [m for m in report.metric_changes if m.metric != "error_rate"]
    changes.append(MetricChange(metric="error_rate", baseline=0.0, candidate=0.5, delta=0.5, delta_pct=None))
    a = assess_release("a", utcnow(), report.model_copy(update={"metric_changes": changes}), ReleasePolicy())
    rule = next(r for r in a.rules if r.rule == "error_rate_increase")
    assert rule.outcome == "block" and rule.observed == 0.5


def test_task_success_change_reports_a_p_value() -> None:
    from agentops_toolkit.domain.regression import two_proportion_p_value

    assert two_proportion_p_value(0.9, 50, 0.9, 50) == 1.0
    assert two_proportion_p_value(1.0, 50, 1.0, 50) is None  # undefined, not "significant"
    noisy = two_proportion_p_value(0.96, 50, 0.94, 50)  # one flaky case out of 50
    clear = two_proportion_p_value(1.0, 50, 0.8, 50)
    assert noisy is not None and noisy > 0.5
    assert clear is not None and clear < 0.01


def test_run_config_mismatch_is_a_compatibility_warning() -> None:
    run = make_run("r1", *GOOD)
    baseline = make_baseline(run).model_copy(update={"run_config": run.config.model_copy(update={"repeat_count": 5})})
    report = detect_regressions("rep", utcnow(), baseline, run)
    assert any("repeat_count" in w for w in report.compatibility_warnings)


def test_a_disabled_rule_passes_even_when_its_metric_is_missing() -> None:
    off = Threshold(warn=None, block=None)
    policy = ReleasePolicy(cost_increase_pct=off, latency_p95_increase_pct=off)
    zero_base = _report(cost_pct=None).model_copy(
        update={
            "metric_changes": [
                MetricChange(metric="task_success_rate", baseline=1, candidate=1, delta=0, delta_pct=0),
                MetricChange(metric="error_rate", baseline=0, candidate=0, delta=0, delta_pct=0),
                MetricChange(metric="latency_ms_p95", baseline=0.0, candidate=50.0, delta=50.0, delta_pct=None),
            ]
        }
    )
    a = assess_release("a", utcnow(), zero_base, policy)
    rules = {r.rule: r for r in a.rules}
    assert rules["cost_increase_pct"].outcome == "pass" and "disabled" in rules["cost_increase_pct"].explanation
    assert rules["latency_p95_increase_pct"].outcome == "pass"
    assert a.decision == "pass"
