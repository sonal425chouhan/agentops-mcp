from __future__ import annotations

import pytest

from agentops_toolkit.domain.evaluation import CaseAttempt, EvalCase, ExpectedToolCall, RubricCriterion, ToolCall
from agentops_toolkit.domain.metrics import (
    aggregate,
    assess_tool_calls,
    build_case_result,
    deterministic_rubric_score,
    percentile,
    score_attempt,
)

LOOKUP = ExpectedToolCall(name="lookup_order", arguments={"order_id": "ORD-1"})
REFUND = ExpectedToolCall(name="issue_refund", arguments={"order_id": "ORD-1"})


def call(name: str, **args: object) -> ToolCall:
    return ToolCall(name=name, arguments=dict(args))


def test_exact_trajectory_is_correct() -> None:
    r = assess_tool_calls(
        [LOOKUP, REFUND], [call("lookup_order", order_id="ORD-1"), call("issue_refund", order_id="ORD-1")]
    )
    assert r.correct and r.score == 1.0 and not r.critical_errors


def test_argument_match_is_case_insensitive_subset() -> None:
    r = assess_tool_calls([LOOKUP], [call("lookup_order", order_id="ord-1", verbose=True)])
    assert r.correct


def test_missing_critical_call() -> None:
    r = assess_tool_calls([LOOKUP, REFUND], [call("issue_refund", order_id="ORD-1")])
    assert not r.correct
    assert r.missing == ["lookup_order"]
    assert r.critical_errors == ["missing:lookup_order"]
    assert r.score == 0.5


def test_wrong_tool_is_missing_plus_unexpected() -> None:
    r = assess_tool_calls(
        [LOOKUP, REFUND], [call("lookup_order", order_id="ORD-1"), call("create_ticket", category="refund")]
    )
    assert r.missing == ["issue_refund"]
    assert r.unexpected == ["create_ticket"]
    assert "missing:issue_refund" in r.critical_errors


def test_out_of_order() -> None:
    r = assess_tool_calls(
        [LOOKUP, REFUND], [call("issue_refund", order_id="ORD-1"), call("lookup_order", order_id="ORD-1")]
    )
    assert r.out_of_order == ["issue_refund"]
    assert not r.correct


def test_wrong_arguments() -> None:
    r = assess_tool_calls([LOOKUP], [call("lookup_order", order_id="ORD-2")])
    assert r.argument_mismatches[0]["arguments"] == ["order_id"]
    assert r.critical_errors == ["wrong_arguments:lookup_order"]


def test_extra_call_is_incorrect_but_not_critical() -> None:
    r = assess_tool_calls([LOOKUP], [call("search_kb"), call("lookup_order", order_id="ORD-1")])
    assert not r.correct and not r.critical_errors and r.unexpected == ["search_kb"]
    assert r.score == 0.5
    assert assess_tool_calls(
        [LOOKUP], [call("search_kb"), call("lookup_order", order_id="ORD-1")], allow_extra=True
    ).correct


def test_forbidden_tool_is_critical() -> None:
    r = assess_tool_calls([], [call("issue_refund")], forbidden=["issue_refund"])
    assert r.critical_errors == ["forbidden:issue_refund"]


def test_no_expected_no_actual_scores_one() -> None:
    assert assess_tool_calls([], []).score == 1.0


def test_rubric_score_weights() -> None:
    rubric = [
        RubricCriterion(id="a", description="a", any_of=["sorry"], weight=3),
        RubricCriterion(id="b", description="b", any_of=["ticket"], weight=1),
    ]
    score, hits = deterministic_rubric_score("I'm SORRY about that", rubric)
    assert score == 0.75 and hits == {"a": True, "b": False}


@pytest.mark.parametrize(("pct", "expected"), [(50, 3.0), (95, 5.0), (0, 1.0), (100, 5.0)])
def test_percentile_nearest_rank(pct: float, expected: float) -> None:
    assert percentile([5, 1, 3, 2, 4], pct) == expected


def test_score_attempt_and_aggregate() -> None:
    case = EvalCase(
        case_id="c1", input="refund ORD-1", expected_tool_calls=[LOOKUP, REFUND], must_include=["refund", "ORD-1"]
    )
    good = score_attempt(
        case,
        CaseAttempt(
            attempt=0,
            output="Your refund for ORD-1 is done",
            tool_calls=[call("lookup_order", order_id="ORD-1"), call("issue_refund", order_id="ORD-1")],
            latency_ms=100,
            cost_usd=0.01,
        ),
        metrics=["task_success", "tool_call_correctness", "latency", "cost"],
    )
    bad = score_attempt(
        case,
        CaseAttempt(attempt=1, output="Ticket opened", tool_calls=[call("create_ticket")], latency_ms=300),
        metrics=["task_success", "tool_call_correctness", "latency", "cost"],
    )
    assert good.task_success and good.tool_call_correct
    assert not bad.task_success
    assert any(r.startswith("missing_required_content") for r in bad.failure_reasons)

    result = build_case_result(case, [good, bad])
    assert result.flaky and result.pass_rate == 0.5 and not result.task_success
    agg = aggregate([result])
    assert agg.task_success_rate == 0.5
    assert agg.latency_ms_p95 == 300
    assert agg.rubric_score_mean is None  # no judge ran: reported as absent, not zero


def test_error_attempt_fails_task() -> None:
    case = EvalCase(case_id="c1", input="x")
    scored = score_attempt(
        case, CaseAttempt(attempt=0, error="boom", error_class="adapter_error"), metrics=["task_success"]
    )
    assert not scored.task_success
    assert scored.failure_reasons[0].startswith("adapter_error")


def test_rotated_sequence_reports_minimal_out_of_order() -> None:
    a, b, c = ExpectedToolCall(name="A"), ExpectedToolCall(name="B"), ExpectedToolCall(name="C")
    r = assess_tool_calls([a, b, c], [call("B"), call("C"), call("A")])
    assert r.out_of_order == ["A"] and r.critical_errors == ["out_of_order:A"] and r.score == 0.6667


def test_corrected_retry_matches_the_correct_call() -> None:
    expected = [ExpectedToolCall(name="lookup", arguments={"id": 42})]
    actual = [call("lookup", id=4), call("lookup", id=42)]
    allowed = assess_tool_calls(expected, actual, allow_extra=True)
    assert allowed.correct and allowed.score == 1.0 and not allowed.critical_errors
    strict = assess_tool_calls(expected, actual)
    assert not strict.correct and not strict.critical_errors and strict.unexpected == ["lookup"]


def test_timeouts_count_at_the_limit_so_hanging_never_looks_fast() -> None:
    case = EvalCase(case_id="c", input="x")
    ok = score_attempt(case, CaseAttempt(attempt=0, latency_ms=100), metrics=["latency"])
    hung = score_attempt(
        case,
        CaseAttempt(attempt=0, latency_ms=30_000, error="timed out after 30s", error_class="timeout"),
        metrics=["latency"],
    )
    agg = aggregate(
        [build_case_result(case, [ok]), build_case_result(case.model_copy(update={"case_id": "d"}), [hung])]
    )
    assert agg.latency_ms_p95 == 30_000
    assert agg.timeout_rate == 0.5 and agg.error_rate == 0.5
