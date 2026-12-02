"""End-to-end scripted demo using only synthetic fixtures and no credentials.

Runs the full lifecycle through the application services (the same code the MCP
tools call) and returns a deterministic summary that is checked against
``demo/expected-results/summary.json`` in tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentops_toolkit.application import reports
from agentops_toolkit.application.container import Services
from agentops_toolkit.application.evaluation_service import RunEvaluationRequest
from agentops_toolkit.config import PROJECT_ROOT, SAMPLES_DIR
from agentops_toolkit.domain.evaluation import AgentRef, EvaluationRun

TRACE_DIR = SAMPLES_DIR / "traces"
DATASET = "support-v1"


def _say(verbose: bool, msg: str = "") -> None:
    if verbose:
        print(msg)


async def _evaluate(services: Services, prompt_version: str) -> EvaluationRun:
    return await services.evaluation.run(
        RunEvaluationRequest(
            dataset_id=DATASET, agent=AgentRef(adapter="sample_support", prompt_version=prompt_version)
        )
    )


def _metrics(run: EvaluationRun) -> dict[str, Any]:
    a = run.aggregate
    return {
        "task_success_rate": a.task_success_rate,
        "tool_call_correctness_rate": a.tool_call_correctness_rate,
        "critical_tool_error_count": a.critical_tool_error_count,
        "rubric_score_mean": a.rubric_score_mean,
        "latency_ms_p95": a.latency_ms_p95,
        "mean_cost_usd": a.mean_cost_usd,
    }


async def run_demo(services: Services, *, verbose: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {}
    _say(verbose, "== AgentOps Toolkit demo (synthetic data, simulated release gate) ==\n")

    # 1-4. Evaluate prompt A and prompt B, compare.
    run_a = await _evaluate(services, "v1")
    run_b = await _evaluate(services, "v2")
    cmp = services.evaluation.compare(run_a.run_id, run_b.run_id)
    out["prompt_a"], out["prompt_b"] = _metrics(run_a), _metrics(run_b)
    out["comparison"] = {"fixed_cases": cmp.fixed_cases, "broken_cases": cmp.broken_cases}
    _say(verbose, f"[1] Evaluated {DATASET} with prompt A ({run_a.run_id}) and prompt B ({run_b.run_id}).")
    _say(verbose, f"    {cmp.summary}\n")

    # 5. Inspect failed cases of prompt B.
    failed = services.evaluation.failed_cases(run_b.run_id, limit=3)
    out["prompt_b_failure_reasons"] = failed.failure_reason_counts
    _say(verbose, f"[2] Prompt B failed {failed.total_failed} case(s); reasons: {failed.failure_reason_counts}")
    if failed.cases:
        c = failed.cases[0]
        _say(
            verbose,
            f"    e.g. {c.case_id}: expected {[e['name'] for e in c.expected_tool_calls]}, "
            f"called {[t['name'] for t in c.attempts[0]['tool_calls']]} -> {c.trace_resources[0]}\n",
        )

    # 6. Trace intelligence on planted traces.
    ingested = {}
    for name in ("slow-refund", "fast-refund", "failing-order-lookup"):
        payload = json.loads((TRACE_DIR / f"{name}.otlp.json").read_text())
        ingested[name] = services.traces.ingest_otlp(payload, synthetic=True)
    slow_id = (ingested["slow-refund"].trace_ids + ingested["slow-refund"].already_present)[0]
    fast_id = (ingested["fast-refund"].trace_ids + ingested["fast-refund"].already_present)[0]
    fail_id = (ingested["failing-order-lookup"].trace_ids + ingested["failing-order-lookup"].already_present)[0]
    analysis = services.traces.analyze(slow_id)
    bottleneck = next(f for f in analysis.findings if f.category == "bottleneck")
    unnecessary = [f for f in analysis.findings if f.category == "unnecessary_retry"]
    tcmp = services.traces.compare(fast_id, slow_id)
    chain = services.traces.failure_chain(fail_id)
    out["trace"] = {
        "total_duration_ms": analysis.total_duration_ms,
        "bottleneck_span": bottleneck.evidence[0].data["name"],
        "unnecessary_retries": sum(len(f.evidence) - 1 for f in unnecessary),
        "duration_delta_vs_healthy_ms": tcmp.duration_delta_ms,
        "failure_root_cause_span": chain.findings[0].evidence[0].data["name"] if chain.findings else None,
    }
    _say(verbose, f"[3] {analysis.summary}")
    _say(verbose, f"    vs healthy trace: {tcmp.summary}")
    _say(verbose, f"    failure chain: {chain.summary}\n")

    # 7-9. Baseline from prompt A, faulty candidate, regression detection + assessment.
    baseline = services.regression.capture_baseline(run_a.run_id, label="prompt A (known good)")
    rerun = await _evaluate(services, "v1")
    ok_report = services.regression.detect(baseline.baseline_id, rerun.run_id)
    ok_assess = services.regression.assess(ok_report.report_id)
    faulty = await _evaluate(services, "v3-faulty")
    report = services.regression.detect(baseline.baseline_id, faulty.run_id)
    assessment = services.regression.assess(report.report_id)
    out["regression"] = {
        "unchanged_candidate_decision": ok_assess.decision,
        "faulty_candidate_decision": assessment.decision,
        "critical_tool_regressions": report.counts.critical_tool_regressions,
        "task_success_regressions": report.counts.task_success_regressions,
        "triggered_rules": sorted(r.rule for r in assessment.rules if r.outcome == "block"),
    }
    _say(verbose, f"[4] Baseline {baseline.baseline_id} captured from prompt A.")
    _say(verbose, f"    Re-run of prompt A -> {ok_assess.decision.upper()} (no false positive).")
    _say(verbose, f"    Faulty prompt -> {report.summary}")
    _say(verbose, f"    {assessment.summary}\n")

    # 10. Export reports.
    export_dir = services.settings.data_dir / "exports"
    files = [
        reports.write_export(export_dir, f"evaluation-{run_b.run_id}", run_b, reports.evaluation_markdown(run_b)),
        reports.write_export(
            export_dir, f"comparison-{run_a.run_id}-{run_b.run_id}", cmp, reports.comparison_markdown(cmp)
        ),
        reports.write_export(export_dir, f"trace-{slow_id}", analysis, reports.trace_markdown(analysis)),
        reports.write_export(
            export_dir,
            f"assessment-{assessment.assessment_id}",
            assessment,
            reports.regression_markdown(report, assessment),
        ),
    ]
    _say(verbose, "[5] Reports exported:")
    for f in files:
        _say(verbose, f"    {f['markdown']}")
    out["ids"] = {
        "run_a": run_a.run_id,
        "run_b": run_b.run_id,
        "faulty_run": faulty.run_id,
        "baseline": baseline.baseline_id,
        "assessment": assessment.assessment_id,
        "slow_trace": slow_id,
    }
    return out


def deterministic_view(summary: dict[str, Any]) -> dict[str, Any]:
    """The parts of the demo summary that must be identical on every run."""
    return {k: v for k, v in summary.items() if k != "ids"}


def load_expected(path: Path | None = None) -> dict[str, Any]:
    path = path or PROJECT_ROOT / "demo" / "expected-results" / "summary.json"
    return dict(json.loads(path.read_text()))
