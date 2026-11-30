from __future__ import annotations

from typing import Any

from agentops_toolkit.domain.common import utcnow
from agentops_toolkit.domain.traces import (
    NS_PER_MS,
    Span,
    SpanTree,
    Trace,
    analyze_trace,
    compare_traces,
    critical_path,
    identify_failure_chain,
    timeline,
)


def span(
    sid: str,
    parent: str | None,
    start: float,
    end: float,
    *,
    name: str | None = None,
    kind: str = "tool",
    status: str = "ok",
    attrs: dict[str, Any] | None = None,
    tid: str = "t1",
) -> Span:
    return Span(
        trace_id=tid,
        span_id=sid,
        parent_span_id=parent,
        name=name or sid,
        kind=kind,  # type: ignore[arg-type]
        start_ns=int(start * NS_PER_MS),
        end_ns=int(end * NS_PER_MS),
        status=status,  # type: ignore[arg-type]
        attributes=attrs or {},
    )


def trace(*spans: Span, tid: str = "t1") -> Trace:
    return Trace(trace_id=tid, source="test", ingested_at=utcnow(), spans=list(spans))


def test_self_time_handles_overlapping_children_without_double_counting() -> None:
    root = span("r", None, 0, 1000, kind="agent")
    tree = SpanTree([root, span("a", "r", 100, 400), span("b", "r", 300, 600), span("c", "r", 900, 1200)])
    # union of children clipped to root: [100,600] + [900,1000] = 600ms -> self 400ms
    assert tree.self_time_ns(root) == 400 * NS_PER_MS


def test_bottleneck_and_unnecessary_retries() -> None:
    args = {"gen_ai.tool.name": "lookup", "gen_ai.tool.call.arguments": {"id": 1}}
    t = trace(
        span("r", None, 0, 10_000, kind="agent"),
        span("ret", "r", 0, 7_000, name="retrieval.search", kind="retrieval"),
        span("l1", "r", 7_100, 7_500, name="tool.lookup", attrs=args),
        span("l2", "r", 7_600, 8_000, name="tool.lookup", attrs=args),
        span("l3", "r", 8_100, 8_500, name="tool.lookup", attrs=args),
    )
    a = analyze_trace(t)
    bottleneck = [f for f in a.findings if f.category == "bottleneck"]
    assert bottleneck[0].evidence[0].ref == "ret" and bottleneck[0].kind == "observed"
    unnecessary = [f for f in a.findings if f.category == "unnecessary_retry"]
    assert len(unnecessary) == 1 and unnecessary[0].kind == "inferred"
    assert [e.ref for e in unnecessary[0].evidence] == ["l1", "l2", "l3"]
    assert a.tool_sequence == ["retrieval.search", "lookup", "lookup", "lookup"]


def test_retry_after_error_is_observed_not_unnecessary() -> None:
    t = trace(
        span("r", None, 0, 1000, kind="agent"),
        span("x1", "r", 0, 100, name="tool.x", status="error", attrs={"gen_ai.tool.call.arguments": {"q": 1}}),
        span("x2", "r", 200, 300, name="tool.x", attrs={"gen_ai.tool.call.arguments": {"q": 1}}),
    )
    cats = [f.category for f in analyze_trace(t).findings]
    assert "retry" in cats and "unnecessary_retry" not in cats


def test_data_quality_orphans_and_skew() -> None:
    t = trace(
        span("r", None, 0, 1000, kind="agent"),
        span("late", "r", 500, 1500),
        span("orphan", "missing", 10, 20),
    )
    rules = {f.rule for f in analyze_trace(t).data_quality}
    assert {"missing-parent", "child-outside-parent"} <= rules


def test_critical_path_follows_last_finishing_child() -> None:
    tree = SpanTree(
        [
            span("r", None, 0, 1000, kind="agent"),
            span("a", "r", 0, 300),
            span("b", "r", 300, 990),
            span("b1", "b", 300, 900),
        ]
    )
    assert [s.span_id for s in critical_path(tree)] == ["r", "b", "b1"]


def test_failure_chain_picks_deepest_error() -> None:
    t = trace(
        span("r", None, 0, 1000, kind="agent", status="error"),
        span("tool", "r", 100, 900, status="error"),
        span("http", "tool", 110, 890, kind="http", status="error"),
        span("ok", "r", 900, 950),
    )
    chain = identify_failure_chain(t)
    assert chain.has_failure
    assert chain.chains == [["r", "tool", "http"]]
    assert chain.findings[0].kind == "inferred"
    assert chain.findings[0].evidence[0].ref == "http"


def test_no_failure() -> None:
    assert not identify_failure_chain(trace(span("r", None, 0, 10))).has_failure


def test_compare_traces_detects_slower_and_added_spans() -> None:
    a = trace(span("r", None, 0, 1000, kind="agent", tid="a"), span("s", "r", 0, 200, name="search", tid="a"), tid="a")
    b = trace(
        span("r", None, 0, 3000, kind="agent", tid="b"),
        span("s", "r", 0, 2000, name="search", tid="b"),
        span("x", "r", 2000, 2100, name="extra", tid="b"),
        tid="b",
    )
    c = compare_traces(a, b)
    rules = [f.rule for f in c.findings]
    assert "span-added" in rules and "duration-changed" in rules
    assert c.duration_delta_ms == 2000
    assert c.tool_sequence_changed


def test_timeline_offsets_and_depth() -> None:
    tl = timeline(trace(span("r", None, 100, 1000, kind="agent"), span("c", "r", 200, 300)))
    assert [(e.span_id, e.depth, e.offset_ms) for e in tl] == [("r", 0, 0.0), ("c", 1, 100.0)]


def test_agent_loop_without_captured_arguments_is_not_a_retry() -> None:
    """A ReAct loop repeats ``chat`` and a tool by design; without arguments nothing proves identity."""
    t = trace(
        span("r", None, 0, 4000, kind="agent"),
        span("1", "r", 0, 900, name="chat gpt-4o", kind="llm"),
        span("2", "r", 1000, 1200, name="get_weather"),
        span("3", "r", 1300, 2300, name="chat gpt-4o", kind="llm"),
        span("4", "r", 2400, 2600, name="get_weather"),
    )
    cats = {f.category for f in analyze_trace(t).findings}
    assert not cats & {"retry", "unnecessary_retry"}


def test_different_arguments_are_not_a_retry() -> None:
    t = trace(
        span("r", None, 0, 1000, kind="agent"),
        span("a", "r", 0, 100, name="tool.x", attrs={"gen_ai.tool.call.arguments": {"q": 1}}),
        span("b", "r", 200, 300, name="tool.x", attrs={"gen_ai.tool.call.arguments": {"q": 2}}),
    )
    assert not [f for f in analyze_trace(t).findings if "retry" in f.category]


def test_parent_cycles_are_visible_and_reported() -> None:
    t = trace(
        span("r", None, 0, 1000, kind="agent"),
        span("a", "b", 10, 50, status="error"),
        span("b", "a", 20, 40),
        span("self", "self", 60, 70, status="error"),
    )
    analysis = analyze_trace(t)
    assert analysis.span_count == 4 and analysis.error_count == 2
    assert [f.rule for f in analysis.data_quality].count("parent-cycle") == 2
    chain = identify_failure_chain(t)
    assert chain.has_failure and set(chain.error_span_ids) == {"a", "self"}
    assert {e.span_id for e in timeline(t)} == {"r", "a", "b", "self"}
    compare_traces(t, t)  # must terminate


def test_deep_span_chain_does_not_hit_recursion_limit() -> None:
    depth = 3000
    spans = [span("s0", None, 0, depth + 1, kind="agent")]
    spans += [span(f"s{i}", f"s{i - 1}", i, depth + 1 - i) for i in range(1, depth)]
    t = trace(*spans)
    assert len(timeline(t)) == depth
    assert compare_traces(t, t).findings == []


def test_child_with_negative_duration_does_not_inflate_parent_self_time() -> None:
    root = span("r", None, 0, 1000, kind="agent")
    tree = SpanTree([root, span("bad", "r", 600, 400)])
    assert tree.self_time_ns(root) == 1000 * NS_PER_MS
