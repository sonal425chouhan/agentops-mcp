"""Deterministic evaluation metrics. Pure functions; no I/O."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from agentops_toolkit.domain.common import FrozenModel
from agentops_toolkit.domain.evaluation import (
    AggregateMetrics,
    CaseAttempt,
    CaseResult,
    EvalCase,
    ExpectedToolCall,
    MetricResult,
    RubricCriterion,
    ToolCall,
)

DETERMINISTIC = "deterministic"


class ToolCallAssessment(FrozenModel):
    score: float
    correct: bool
    matched: int
    missing: list[str]
    unexpected: list[str]
    out_of_order: list[str]
    argument_mismatches: list[dict[str, Any]]
    forbidden_called: list[str]
    critical_errors: list[str]


def _norm(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def arguments_match(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """Return the expected argument keys whose values differ (subset match)."""
    return [k for k, v in expected.items() if _norm(actual.get(k)) != _norm(v)]


def assess_tool_calls(
    expected: Sequence[ExpectedToolCall],
    actual: Sequence[ToolCall],
    *,
    forbidden: Sequence[str] = (),
    allow_extra: bool = False,
) -> ToolCallAssessment:
    """Compare an actual tool trajectory with the expected one.

    Expected and actual calls are aligned in order with an optimal (LCS-style) alignment that
    maximizes, first, calls whose name *and* arguments match and, second, name matches. So a
    corrected retry (``lookup(id=4)`` then ``lookup(id=42)``) matches the correct call, and a
    rotated sequence reports the fewest out-of-order calls. Expected calls left unaligned
    are out of order when an unused same-named call exists, and missing otherwise.
    """
    n, m = len(expected), len(actual)

    def gain(i: int, j: int) -> tuple[int, int] | None:
        if expected[i].name != actual[j].name:
            return None
        mismatched = arguments_match(expected[i].arguments, actual[j].arguments)
        return (-1 if mismatched else 0, 1)

    # best[i][j] = (correct matches, name matches) achievable for expected[i:], actual[j:]
    best = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            options = [best[i + 1][j], best[i][j + 1]]
            g = gain(i, j)
            if g is not None:
                nxt = best[i + 1][j + 1]
                options.append((nxt[0] + 1 + g[0], nxt[1] + g[1]))
            best[i][j] = max(options)

    aligned: dict[int, int] = {}
    i = j = 0
    while i < n and j < m:
        g = gain(i, j)
        if g is not None:
            nxt = best[i + 1][j + 1]
            if (nxt[0] + 1 + g[0], nxt[1] + g[1]) == best[i][j]:
                aligned[i] = j
                i, j = i + 1, j + 1
                continue
        # Prefer skipping an actual call, so earlier expected calls keep their match.
        if best[i][j + 1] == best[i][j]:
            j += 1
        else:
            i += 1

    used: set[int] = set(aligned.values())
    missing: list[str] = []
    out_of_order: list[str] = []
    arg_mismatches: list[dict[str, Any]] = []
    critical: list[str] = []
    correct_matches = 0

    for idx_exp, exp in enumerate(expected):
        if idx_exp not in aligned:
            candidates = [k for k in range(m) if k not in used and actual[k].name == exp.name]
            if candidates:
                pick = next(
                    (k for k in candidates if not arguments_match(exp.arguments, actual[k].arguments)), candidates[0]
                )
                used.add(pick)
                out_of_order.append(exp.name)
                if exp.critical:
                    critical.append(f"out_of_order:{exp.name}")
            else:
                missing.append(exp.name)
                if exp.critical:
                    critical.append(f"missing:{exp.name}")
            continue
        idx = aligned[idx_exp]
        bad = arguments_match(exp.arguments, actual[idx].arguments)
        if bad:
            arg_mismatches.append(
                {
                    "tool": exp.name,
                    "position": idx,
                    "arguments": bad,
                    "expected": {k: exp.arguments[k] for k in bad},
                    "actual": {k: actual[idx].arguments.get(k) for k in bad},
                }
            )
            if exp.critical:
                critical.append(f"wrong_arguments:{exp.name}")
        else:
            correct_matches += 1

    unexpected = [actual[i].name for i in range(len(actual)) if i not in used]
    forbidden_set = set(forbidden)
    forbidden_called = [c.name for c in actual if c.name in forbidden_set]
    critical.extend(f"forbidden:{n}" for n in forbidden_called)

    denominator = max(len(expected), len(actual) if not allow_extra else len(expected), 1)
    score = 1.0 if not expected and not actual else correct_matches / denominator
    correct = (
        not missing
        and not out_of_order
        and not arg_mismatches
        and not forbidden_called
        and (allow_extra or not unexpected)
    )
    return ToolCallAssessment(
        score=round(score, 4),
        correct=correct,
        matched=correct_matches,
        missing=missing,
        unexpected=unexpected,
        out_of_order=out_of_order,
        argument_mismatches=arg_mismatches,
        forbidden_called=forbidden_called,
        critical_errors=critical,
    )


def missing_phrases(output: str, phrases: Sequence[str]) -> list[str]:
    lowered = output.lower()
    return [p for p in phrases if p.lower() not in lowered]


def deterministic_rubric_score(output: str, rubric: Sequence[RubricCriterion]) -> tuple[float, dict[str, bool]]:
    """Keyword-based rubric judge. Transparent and reproducible, but shallow."""
    if not rubric:
        return 1.0, {}
    lowered = output.lower()
    hits = {c.id: any(p.lower() in lowered for p in c.any_of) for c in rubric}
    total = sum(c.weight for c in rubric)
    score = sum(c.weight for c in rubric if hits[c.id]) / total
    return round(score, 4), hits


def score_attempt(case: EvalCase, attempt: CaseAttempt, *, metrics: Sequence[str]) -> CaseAttempt:
    """Attach deterministic metric results and the task-success decision to an attempt."""
    results: list[MetricResult] = list(attempt.metrics)
    reasons: list[str] = []

    if attempt.error:
        reasons.append(f"{attempt.error_class or 'error'}: {attempt.error}")

    tool = assess_tool_calls(
        case.expected_tool_calls,
        attempt.tool_calls,
        forbidden=case.forbidden_tools,
        allow_extra=case.allow_extra_tool_calls,
    )
    if "tool_call_correctness" in metrics:
        results.append(
            MetricResult(
                name="tool_call_correctness",
                value=tool.score,
                kind=DETERMINISTIC,
                source="ordered-subset-match/v1",
                passed=tool.correct,
                details=tool.model_dump(),
            )
        )
    reasons.extend(tool.critical_errors)
    if tool.unexpected and not case.allow_extra_tool_calls:
        reasons.append("unexpected_tool_calls:" + ",".join(tool.unexpected))

    absent = missing_phrases(attempt.output, case.must_include)
    if absent:
        reasons.append("missing_required_content:" + ",".join(absent))

    success = attempt.error is None and not absent and not tool.critical_errors
    if "task_success" in metrics:
        results.append(
            MetricResult(
                name="task_success",
                value=1.0 if success else 0.0,
                kind=DETERMINISTIC,
                source="required-content+critical-tools/v1",
                passed=success,
                details={"missing_required_content": absent},
            )
        )
    if "latency" in metrics:
        results.append(MetricResult(name="latency_ms", value=attempt.latency_ms, kind=DETERMINISTIC, source="adapter"))
    if "cost" in metrics and attempt.cost_usd is not None:
        results.append(MetricResult(name="cost_usd", value=attempt.cost_usd, kind=DETERMINISTIC, source="adapter"))

    return attempt.model_copy(
        update={
            "metrics": results,
            "task_success": success,
            "tool_call_correct": tool.correct,
            "critical_tool_errors": tool.critical_errors,
            "failure_reasons": reasons,
        }
    )


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile; 0.0 for empty input."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return float(ordered[rank - 1])


def build_case_result(case: EvalCase, attempts: list[CaseAttempt]) -> CaseResult:
    successes = sum(a.task_success for a in attempts)
    rate = successes / len(attempts) if attempts else 0.0
    return CaseResult(
        case_id=case.case_id,
        tags=list(case.tags),
        attempts=attempts,
        pass_rate=round(rate, 4),
        task_success=bool(attempts) and successes == len(attempts),
        flaky=0 < successes < len(attempts),
    )


def aggregate(cases: Sequence[CaseResult]) -> AggregateMetrics:
    attempts = [a for c in cases for a in c.attempts]
    n = len(attempts) or 1
    # Timed-out attempts count at the timeout (a censored observation): excluding them would
    # make an agent that hangs more often look just as fast.
    latencies = [a.latency_ms for a in attempts]
    tool_scores = [m.value for a in attempts if (m := a.metric("tool_call_correctness"))]
    rubric = [m for a in attempts if (m := a.metric("rubric_score"))]
    tokens = [
        (a.input_tokens or 0) + (a.output_tokens or 0)
        for a in attempts
        if a.input_tokens is not None or a.output_tokens is not None
    ]
    costs = [a.cost_usd for a in attempts if a.cost_usd is not None]
    return AggregateMetrics(
        case_count=len(cases),
        attempt_count=len(attempts),
        task_success_rate=round(sum(a.task_success for a in attempts) / n, 4),
        tool_call_correctness_rate=round(sum(a.tool_call_correct for a in attempts) / n, 4),
        tool_call_score_mean=round(sum(tool_scores) / len(tool_scores), 4) if tool_scores else 0.0,
        critical_tool_error_count=sum(len(a.critical_tool_errors) for a in attempts),
        error_rate=round(sum(a.error is not None for a in attempts) / n, 4),
        timeout_rate=round(sum(a.error_class == "timeout" for a in attempts) / n, 4),
        flaky_case_count=sum(c.flaky for c in cases),
        latency_ms_mean=round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        latency_ms_p50=round(percentile(latencies, 50), 2),
        latency_ms_p95=round(percentile(latencies, 95), 2),
        total_tokens=sum(tokens) if tokens else None,
        total_cost_usd=round(sum(costs), 6) if costs else None,
        mean_cost_usd=round(sum(costs) / len(costs), 6) if costs else None,
        rubric_score_mean=round(sum(m.value for m in rubric) / len(rubric), 4) if rubric else None,
        rubric_source=rubric[0].source if rubric else None,
        rubric_judged_count=len(rubric),
        rubric_failed_count=sum(a.judge_error is not None for a in attempts),
    )
