from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentops_toolkit.application.container import Services
from agentops_toolkit.application.evaluation_service import RunEvaluationRequest
from agentops_toolkit.application.regression_service import RegressionService
from agentops_toolkit.config import SAMPLES_DIR
from agentops_toolkit.domain.common import ConflictError, ValidationFailedError
from agentops_toolkit.domain.evaluation import AgentRef
from agentops_toolkit.domain.policies import ReleasePolicy, Threshold

TRACES = SAMPLES_DIR / "traces"


def load(name: str) -> dict:  # type: ignore[type-arg]
    return json.loads((TRACES / f"{name}.otlp.json").read_text())


def test_slow_trace_identifies_retrieval_and_two_unnecessary_retries(services: Services) -> None:
    [tid] = services.traces.ingest_otlp(load("slow-refund"), synthetic=True).trace_ids
    a = services.traces.analyze(tid)
    assert a.total_duration_ms == 12_000
    top = next(f for f in a.findings if f.category == "bottleneck")
    assert top.evidence[0].data["name"] == "retrieval.policy_search"
    assert top.evidence[0].data["duration_ms"] == 7_500
    [retry] = [f for f in a.findings if f.category == "unnecessary_retry"]
    assert len(retry.evidence) == 3 and retry.kind == "inferred"
    assert "2 unnecessary retries of 'lookup_order'" in retry.statement
    assert a.data_quality == []
    # every claim cites spans with timestamps
    assert all(e.data.get("start_ns") for f in a.findings for e in f.evidence)


def test_ingest_is_idempotent_for_identical_payload(services: Services) -> None:
    first = services.traces.ingest_otlp(load("fast-refund"))
    again = services.traces.ingest_otlp(load("fast-refund"))
    assert again.trace_ids == [] and again.already_present == first.trace_ids
    changed = load("fast-refund")
    changed["resourceSpans"][0]["scopeSpans"][0]["spans"][1]["name"] = "different"
    with pytest.raises(ConflictError):
        services.traces.ingest_otlp(changed)


def test_payload_size_limit(services: Services) -> None:
    small = services.settings.model_copy(update={"max_payload_bytes": 100})
    from agentops_toolkit.application.trace_service import TraceService

    with pytest.raises(ValidationFailedError, match="limit"):
        TraceService(small, services.store).ingest_otlp(load("fast-refund"))


def test_failure_chain_on_failing_trace(services: Services) -> None:
    [tid] = services.traces.ingest_otlp(load("failing-order-lookup")).trace_ids
    chain = services.traces.failure_chain(tid)
    assert chain.findings[0].evidence[0].data["name"] == "GET /orders/{id}"
    assert len(chain.chains[0]) == 3
    deps = services.traces.dependencies(tid)
    assert any(d.target == "GET /orders/{id}" and d.errors == 1 for d in deps)


async def test_regression_flow_blocks_faulty_and_passes_unchanged(services: Services) -> None:
    async def run(version: str) -> str:
        r = await services.evaluation.run(
            RunEvaluationRequest(dataset_id="support-v1", agent=AgentRef(prompt_version=version))
        )
        return r.run_id

    good = await run("v1")
    baseline = services.regression.capture_baseline(good)
    assert services.regression.get_baseline(baseline.baseline_id) == baseline

    same = services.regression.detect(baseline.baseline_id, await run("v1"))
    assert services.regression.assess(same.report_id).decision == "pass"

    faulty = services.regression.detect(baseline.baseline_id, await run("v3-faulty"))
    assert faulty.counts.critical_tool_regressions == 10
    assessment = services.regression.assess(faulty.report_id)
    assert assessment.decision == "block"
    assert services.regression.get_assessment(assessment.assessment_id) == assessment
    rule = next(r for r in assessment.rules if r.rule == "critical_tool_regressions")
    assert rule.observed == 10 and rule.block_threshold == 1 and rule.evidence


async def test_caller_policy_may_only_tighten_the_server_policy(services: Services, tmp_path: Path) -> None:
    async def run(version: str) -> str:
        r = await services.evaluation.run(
            RunEvaluationRequest(dataset_id="support-v1", agent=AgentRef(prompt_version=version))
        )
        return r.run_id

    baseline = services.regression.capture_baseline(await run("v1"))
    faulty = services.regression.detect(baseline.baseline_id, await run("v3-faulty"))

    # The model driving the MCP tools tries to talk the gate out of blocking.
    lenient = ReleasePolicy(critical_tool_regressions=Threshold(block=1000), task_success_drop=Threshold(warn=0.9))
    with pytest.raises(ValidationFailedError, match="only tighten") as exc:
        services.regression.assess(faulty.report_id, lenient, policy_source="caller")
    assert "critical_tool_regressions.block: 1000" in str(exc.value.details)

    strict = ReleasePolicy(output_drift_cases=Threshold(warn=1, block=2))
    tightened = services.regression.assess(faulty.report_id, strict, policy_source="caller")
    assert tightened.policy_source == "caller" and tightened.decision == "block"

    # The operator's policy file is what applies when no policy is given.
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(
        ReleasePolicy(policy_id="ops", critical_tool_regressions=Threshold(warn=1)).model_dump_json()
    )
    assessment = RegressionService(services.store, policy_file=policy_file).assess(faulty.report_id)
    assert assessment.policy_source == "server" and assessment.policy.policy_id == "ops"
    assert "(server)" in assessment.summary


def test_policy_strictness_comparison() -> None:
    base = ReleasePolicy()
    assert ReleasePolicy().loosened_relative_to(base) == []
    assert ReleasePolicy(task_success_drop=Threshold(warn=0.01, block=0.02)).loosened_relative_to(base) == []
    loosened = ReleasePolicy(latency_p95_increase_pct=Threshold(warn=10), on_incompatible="warn").loosened_relative_to(
        base
    )
    assert loosened == [
        "latency_p95_increase_pct.block: None is more lenient than 25.0",
        "on_incompatible: warn is more lenient than block",
    ]


async def test_baselines_are_never_overwritten(services: Services) -> None:
    run = await services.evaluation.run(RunEvaluationRequest(dataset_id="support-v1"))
    a = services.regression.capture_baseline(run.run_id)
    b = services.regression.capture_baseline(run.run_id)
    assert a.baseline_id != b.baseline_id
    assert len(services.store.list_ids("baselines")) == 2


def test_concurrent_identical_ingests_are_idempotent(services: Services) -> None:
    import threading

    payload = load("slow-refund")
    results: list[object] = []
    barrier = threading.Barrier(4)

    def worker() -> None:
        barrier.wait()
        try:
            results.append(services.traces.ingest_otlp(payload))
        except Exception as exc:  # pragma: no cover - the assertion below reports it
            results.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not [r for r in results if isinstance(r, Exception)], results
    assert sum(len(r.trace_ids) for r in results) == 1  # type: ignore[attr-defined]


def test_invalid_trace_in_payload_stores_nothing(services: Services) -> None:
    payload = load("fast-refund")
    bad_span = dict(payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0], traceId="q83vEjRWeJA=")
    payload["resourceSpans"][0]["scopeSpans"][0]["spans"].append(bad_span)
    with pytest.raises(ValidationFailedError):
        services.traces.ingest_otlp(payload)
    assert services.traces.list_ids() == []
