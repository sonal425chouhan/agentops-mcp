"""Provider-neutral trace model and deterministic trace analysis.

Every finding is labelled ``observed`` (directly visible in span data) or
``inferred`` (a root-cause *candidate* derived by a stated rule), and carries
span-level evidence.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Any, Literal

from pydantic import Field, model_validator

from agentops_toolkit.domain.common import ClaimKind, Evidence, FrozenModel, canonical_json

SpanKind = Literal["agent", "llm", "tool", "retrieval", "http", "db", "internal"]
SpanStatus = Literal["ok", "error", "unset"]
NS_PER_MS = 1_000_000


class Span(FrozenModel):
    trace_id: str = Field(min_length=1, max_length=64)
    span_id: str = Field(min_length=1, max_length=64)
    parent_span_id: str | None = None
    name: str = Field(min_length=1, max_length=256)
    kind: SpanKind = "internal"
    start_ns: int = Field(ge=0)
    end_ns: int = Field(ge=0)
    status: SpanStatus = "unset"
    status_message: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    service: str | None = None
    source_kind: str | None = Field(default=None, description="Original provider span kind.")

    @property
    def duration_ms(self) -> float:
        return max(0, self.end_ns - self.start_ns) / NS_PER_MS

    def evidence(self, detail: str, **data: Any) -> Evidence:
        return Evidence(
            artifact="span",
            ref=self.span_id,
            detail=detail,
            data={
                "name": self.name,
                "start_ns": self.start_ns,
                "end_ns": self.end_ns,
                "duration_ms": round(self.duration_ms, 3),
                "status": self.status,
                **data,
            },
        )


class Trace(FrozenModel):
    trace_id: str
    source: str = Field(description="otlp-json | sample_support | fixture | http")
    synthetic: bool = False
    ingested_at: datetime
    run_id: str | None = None
    case_id: str | None = None
    spans: list[Span] = Field(min_length=1)

    @model_validator(mode="after")
    def _same_trace(self) -> Trace:
        if any(s.trace_id != self.trace_id for s in self.spans):
            raise ValueError("all spans must share the trace_id")
        return self


# --------------------------------------------------------------------------- results


class Finding(FrozenModel):
    kind: ClaimKind
    category: Literal[
        "bottleneck",
        "retry",
        "unnecessary_retry",
        "error",
        "root_cause_candidate",
        "data_quality",
        "difference",
    ]
    statement: str
    rule: str = Field(description="Deterministic rule that produced the finding.")
    evidence: list[Evidence]


class TimelineEntry(FrozenModel):
    span_id: str
    parent_span_id: str | None
    depth: int
    name: str
    kind: SpanKind
    status: SpanStatus
    offset_ms: float
    duration_ms: float
    self_time_ms: float


class DependencyEdge(FrozenModel):
    source: str
    target: str
    target_kind: SpanKind
    calls: int
    errors: int
    total_duration_ms: float


class AttributionRow(FrozenModel):
    key: str
    span_count: int
    inclusive_ms: float
    self_time_ms: float
    self_time_pct: float
    input_tokens: int
    output_tokens: int
    cost_usd: float


class TraceAnalysis(FrozenModel):
    trace_id: str
    source: str
    synthetic: bool
    root_span_id: str | None
    total_duration_ms: float
    span_count: int
    error_count: int
    tool_sequence: list[str]
    critical_path: list[str] = Field(description="Span IDs; a candidate path, not a proof.")
    attribution_by_kind: list[AttributionRow]
    attribution_by_name: list[AttributionRow]
    findings: list[Finding]
    data_quality: list[Finding]
    summary: str


class FailureChain(FrozenModel):
    trace_id: str
    has_failure: bool
    error_span_ids: list[str]
    chains: list[list[str]] = Field(description="Root-to-leaf span ID paths ending in a root-cause candidate.")
    findings: list[Finding]
    summary: str


class TraceComparison(FrozenModel):
    trace_a: str
    trace_b: str
    duration_a_ms: float
    duration_b_ms: float
    duration_delta_ms: float
    tool_sequence_a: list[str]
    tool_sequence_b: list[str]
    tool_sequence_changed: bool
    findings: list[Finding]
    summary: str


# --------------------------------------------------------------------------- tree helpers


class SpanTree:
    """Indexes spans by parent and computes inclusive/self time without double counting."""

    def __init__(self, spans: Sequence[Span]) -> None:
        self.spans = list(spans)
        self.by_id: dict[str, Span] = {}
        self.duplicates: list[str] = []
        for s in self.spans:
            if s.span_id in self.by_id:
                self.duplicates.append(s.span_id)
            else:
                self.by_id[s.span_id] = s
        self.children: dict[str | None, list[Span]] = defaultdict(list)
        self.orphans: list[Span] = []
        self._parent: dict[str, str | None] = {}
        for s in self.by_id.values():
            parent = s.parent_span_id
            if parent and parent not in self.by_id:
                self.orphans.append(s)
                parent = None
            self._parent[s.span_id] = parent
            self.children[parent].append(s)
        # Spans in a parent cycle (A->B->A, or self-parented) are unreachable from any root.
        # Break each cycle at its earliest span and treat that span as a root, so every span is
        # visited exactly once and the problem is reported as a data-quality issue.
        self.cycle_breaks: list[Span] = []
        reached = self._reachable(self.children[None])
        while len(reached) < len(self.by_id):
            first = min(
                (s for s in self.by_id.values() if s.span_id not in reached),
                key=lambda x: (x.start_ns, x.span_id),
            )
            old_parent = self._parent[first.span_id]
            self.children[old_parent].remove(first)
            self._parent[first.span_id] = None
            self.children[None].append(first)
            self.cycle_breaks.append(first)
            reached |= self._reachable([first])
        for kids in self.children.values():
            kids.sort(key=lambda x: (x.start_ns, x.end_ns, x.span_id))
        self.roots = self.children[None]
        self._depth: dict[str, int] = {}

    def _reachable(self, starts: Iterable[Span]) -> set[str]:
        seen: set[str] = set()
        stack = list(starts)
        while stack:
            s = stack.pop()
            if s.span_id not in seen:
                seen.add(s.span_id)
                stack.extend(self.children.get(s.span_id, []))
        return seen

    def parent(self, span: Span) -> Span | None:
        """Effective parent: None for roots, orphans and spans where a cycle was broken."""
        pid = self._parent.get(span.span_id)
        return self.by_id[pid] if pid else None

    @property
    def root(self) -> Span | None:
        if not self.roots:
            return None
        return max(self.roots, key=lambda s: (s.end_ns - s.start_ns, -s.start_ns))

    @property
    def start_ns(self) -> int:
        return min(s.start_ns for s in self.by_id.values())

    @property
    def end_ns(self) -> int:
        return max(s.end_ns for s in self.by_id.values())

    def kids(self, span: Span) -> list[Span]:
        return self.children.get(span.span_id, [])

    def depth(self, span: Span) -> int:
        if span.span_id in self._depth:
            return self._depth[span.span_id]
        d, cur = 0, span
        while (parent := self.parent(cur)) is not None:
            cur = parent
            d += 1
        self._depth[span.span_id] = d
        return d

    def path_to_root(self, span: Span) -> list[Span]:
        path, cur = [span], span
        while (parent := self.parent(cur)) is not None:
            cur = parent
            path.append(cur)
        return list(reversed(path))

    def self_time_ns(self, span: Span) -> int:
        """Span duration minus the union of child intervals clipped to the span."""
        intervals = sorted(
            (max(c.start_ns, span.start_ns), min(c.end_ns, span.end_ns))
            for c in self.kids(span)
            if c.end_ns > c.start_ns and c.end_ns > span.start_ns and c.start_ns < span.end_ns
        )
        covered, cur_start, cur_end = 0, None, None
        for start, end in intervals:
            if cur_end is None or start > cur_end:
                if cur_start is not None and cur_end is not None:
                    covered += cur_end - cur_start
                cur_start, cur_end = start, end
            else:
                cur_end = max(cur_end, end)
        if cur_start is not None and cur_end is not None:
            covered += cur_end - cur_start
        return max(0, (span.end_ns - span.start_ns) - covered)

    def descendants(self, span: Span) -> Iterable[Span]:
        stack = list(self.kids(span))
        seen: set[str] = set()
        while stack:
            s = stack.pop()
            if s.span_id in seen:
                continue
            seen.add(s.span_id)
            yield s
            stack.extend(self.kids(s))

    def ordered(self) -> list[Span]:
        """Depth-first, start-time ordered traversal (orphans included as roots)."""
        out: list[Span] = []
        seen: set[str] = set()
        stack = list(reversed(self.roots))  # iterative: deep chains must not hit the recursion limit
        while stack:
            s = stack.pop()
            if s.span_id in seen:
                continue
            seen.add(s.span_id)
            out.append(s)
            stack.extend(reversed(self.kids(s)))
        return out


# --------------------------------------------------------------------------- analysis


def tool_name(span: Span) -> str:
    return str(span.attributes.get("gen_ai.tool.name") or span.attributes.get("tool.name") or span.name)


def tool_sequence(tree: SpanTree) -> list[str]:
    return [tool_name(s) for s in tree.ordered() if s.kind in ("tool", "retrieval")]


_ARGUMENT_ATTRIBUTES = ("gen_ai.tool.call.arguments", "tool.arguments", "agentops.call_args")


def _call_signature(span: Span) -> str | None:
    """Tool name + captured arguments, or None when the span has no captured arguments.

    Without arguments two same-named calls cannot be shown to be identical (an agent loop
    calls ``chat`` and the same tool repeatedly by design), so they are never grouped.
    """
    for attr in _ARGUMENT_ATTRIBUTES:
        if attr in span.attributes and span.attributes[attr] is not None:
            return f"{tool_name(span)}|{canonical_json(span.attributes[attr])}"
    return None


def check_data_quality(tree: SpanTree, *, skew_tolerance_ms: float = 1.0) -> list[Finding]:
    out: list[Finding] = []
    tol = int(skew_tolerance_ms * NS_PER_MS)
    for sid in tree.duplicates:
        s = tree.by_id[sid]
        out.append(
            Finding(
                kind="observed",
                category="data_quality",
                rule="duplicate-span-id",
                statement=f"Duplicate span_id {sid}; later copies ignored.",
                evidence=[s.evidence("duplicate span id")],
            )
        )
    for s in tree.cycle_breaks:
        out.append(
            Finding(
                kind="observed",
                category="data_quality",
                rule="parent-cycle",
                statement=f"Span '{s.name}' is part of a parent cycle (parent {s.parent_span_id}); "
                "the cycle was broken here and the span treated as a root.",
                evidence=[s.evidence("cycle member", declared_parent=s.parent_span_id)],
            )
        )
    for s in tree.orphans:
        out.append(
            Finding(
                kind="observed",
                category="data_quality",
                rule="missing-parent",
                statement=f"Span '{s.name}' references parent {s.parent_span_id} which is "
                "missing; the trace is incomplete.",
                evidence=[s.evidence("orphan span", missing_parent=s.parent_span_id)],
            )
        )
    if len([r for r in tree.roots if r not in tree.orphans and r not in tree.cycle_breaks]) > 1:
        out.append(
            Finding(
                kind="observed",
                category="data_quality",
                rule="multiple-roots",
                statement=f"{len(tree.roots)} root spans found; expected one.",
                evidence=[r.evidence("root span") for r in tree.roots[:10]],
            )
        )
    for s in tree.by_id.values():
        if s.end_ns < s.start_ns:
            out.append(
                Finding(
                    kind="observed",
                    category="data_quality",
                    rule="negative-duration",
                    statement=f"Span '{s.name}' ends before it starts.",
                    evidence=[s.evidence("end before start")],
                )
            )
        parent = tree.parent(s)
        if parent and (s.start_ns < parent.start_ns - tol or s.end_ns > parent.end_ns + tol):
            out.append(
                Finding(
                    kind="observed",
                    category="data_quality",
                    rule="child-outside-parent",
                    statement=f"Span '{s.name}' extends outside parent '{parent.name}'; "
                    "possible clock skew or async work.",
                    evidence=[s.evidence("child"), parent.evidence("parent")],
                )
            )
    return out


def critical_path(tree: SpanTree) -> list[Span]:
    """Follow, from the root, the child that finishes last (standard critical-path heuristic)."""
    root = tree.root
    if root is None:
        return []
    path, cur, seen = [root], root, {root.span_id}
    while kids := [k for k in tree.kids(cur) if k.span_id not in seen]:
        cur = max(kids, key=lambda k: (k.end_ns, k.end_ns - k.start_ns))
        seen.add(cur.span_id)
        path.append(cur)
    return path


def _num(value: Any) -> float:
    """Numeric attribute or 0 for missing/non-numeric (e.g. redacted) values."""
    if isinstance(value, bool):
        return 0.0
    try:
        return float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def attribution(tree: SpanTree, key: str) -> list[AttributionRow]:
    total = max(1, tree.end_ns - tree.start_ns)
    rows: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for s in tree.by_id.values():
        k = s.kind if key == "kind" else s.name
        r = rows[k]
        r["count"] += 1
        r["inclusive"] += s.end_ns - s.start_ns
        r["self"] += tree.self_time_ns(s)
        r["in_tok"] += _num(s.attributes.get("gen_ai.usage.input_tokens"))
        r["out_tok"] += _num(s.attributes.get("gen_ai.usage.output_tokens"))
        r["cost"] += _num(s.attributes.get("agentops.cost_usd"))
    result = [
        AttributionRow(
            key=k,
            span_count=int(v["count"]),
            inclusive_ms=round(v["inclusive"] / NS_PER_MS, 3),
            self_time_ms=round(v["self"] / NS_PER_MS, 3),
            self_time_pct=round(100 * v["self"] / total, 2),
            input_tokens=int(v["in_tok"]),
            output_tokens=int(v["out_tok"]),
            cost_usd=round(v["cost"], 6),
        )
        for k, v in rows.items()
    ]
    return sorted(result, key=lambda r: r.self_time_ms, reverse=True)


def detect_retries(tree: SpanTree) -> list[Finding]:
    """Group sibling tool/retrieval calls with identical name + *captured* arguments.

    * A repeat after a failed attempt is an ``observed`` retry.
    * A repeat after a *successful* identical attempt is an ``inferred`` unnecessary retry.
    """
    out: list[Finding] = []
    for parent_id, kids in tree.children.items():
        groups: dict[str, list[Span]] = defaultdict(list)
        for k in kids:
            if k.kind in ("tool", "retrieval") and (sig := _call_signature(k)) is not None:
                groups[sig].append(k)
        for sig, attempts in groups.items():
            if len(attempts) < 2:
                continue
            attempts.sort(key=lambda s: s.start_ns)
            name = sig.split("|", 1)[0]
            first_ok = next((i for i, s in enumerate(attempts) if s.status != "error"), None)
            wasted = attempts[first_ok + 1 :] if first_ok is not None else []
            before_success = attempts[:first_ok] if first_ok is not None else attempts
            if any(a.status == "error" for a in before_success):
                out.append(
                    Finding(
                        kind="observed",
                        category="retry",
                        rule="identical-sibling-after-error",
                        statement=f"'{name}' was attempted {len(attempts)} times under parent {parent_id}.",
                        evidence=[a.evidence(f"attempt {i + 1}") for i, a in enumerate(attempts)],
                    )
                )
            if wasted:
                wasted_ms = sum(s.duration_ms for s in wasted)
                ok = attempts[first_ok] if first_ok is not None else attempts[0]
                out.append(
                    Finding(
                        kind="inferred",
                        category="unnecessary_retry",
                        rule="identical-sibling-after-success",
                        statement=(
                            f"{len(wasted)} unnecessary retr{'y' if len(wasted) == 1 else 'ies'} of "
                            f"'{name}' after an identical call already succeeded "
                            f"({wasted_ms:.0f} ms spent)."
                        ),
                        evidence=[ok.evidence("first successful attempt")]
                        + [w.evidence("repeat after success") for w in wasted],
                    )
                )
    return out


def detect_bottlenecks(tree: SpanTree, *, min_share: float = 0.2, min_ms: float = 100.0) -> list[Finding]:
    total = tree.end_ns - tree.start_ns
    if total <= 0:
        return []
    out: list[Finding] = []
    for s in tree.by_id.values():
        self_ns = tree.self_time_ns(s)
        share = self_ns / total
        if share >= min_share and self_ns / NS_PER_MS >= min_ms and s.kind != "agent":
            out.append(
                Finding(
                    kind="observed",
                    category="bottleneck",
                    rule=f"self-time>={int(min_share * 100)}%",
                    statement=(
                        f"'{s.name}' ({s.kind}) accounts for {self_ns / NS_PER_MS:.0f} ms of exclusive "
                        f"time, {share:.0%} of the {total / NS_PER_MS:.0f} ms trace."
                    ),
                    evidence=[
                        s.evidence("exclusive time", self_time_ms=round(self_ns / NS_PER_MS, 3), share=round(share, 4))
                    ],
                )
            )
    return sorted(out, key=lambda f: -float(f.evidence[0].data["self_time_ms"]))


def detect_errors(tree: SpanTree) -> list[Finding]:
    return [
        Finding(
            kind="observed",
            category="error",
            rule="span-status-error",
            statement=f"'{s.name}' ended with error: {s.status_message or 'no message'}.",
            evidence=[s.evidence("error status", message=s.status_message)],
        )
        for s in tree.ordered()
        if s.status == "error"
    ]


def analyze_trace(trace: Trace) -> TraceAnalysis:
    tree = SpanTree(trace.spans)
    dq = check_data_quality(tree)
    bottlenecks = detect_bottlenecks(tree)
    retries = detect_retries(tree)
    errors = detect_errors(tree)
    path = critical_path(tree)
    total_ms = (tree.end_ns - tree.start_ns) / NS_PER_MS

    parts = [f"Trace {trace.trace_id}: {len(tree.by_id)} spans over {total_ms:.0f} ms."]
    if bottlenecks:
        parts.append("Largest bottleneck: " + bottlenecks[0].statement)
    unnecessary = [f for f in retries if f.category == "unnecessary_retry"]
    if unnecessary:
        parts.append(" ".join(f.statement for f in unnecessary))
    if errors:
        parts.append(f"{len(errors)} span(s) reported errors.")
    if dq:
        parts.append(f"{len(dq)} data-quality issue(s); conclusions may be incomplete.")
    if trace.synthetic:
        parts.append("(Synthetic trace.)")

    return TraceAnalysis(
        trace_id=trace.trace_id,
        source=trace.source,
        synthetic=trace.synthetic,
        root_span_id=tree.root.span_id if tree.root else None,
        total_duration_ms=round(total_ms, 3),
        span_count=len(tree.by_id),
        error_count=len(errors),
        tool_sequence=tool_sequence(tree),
        critical_path=[s.span_id for s in path],
        attribution_by_kind=attribution(tree, "kind"),
        attribution_by_name=attribution(tree, "name")[:20],
        findings=bottlenecks + retries + errors,
        data_quality=dq,
        summary=" ".join(parts),
    )


def timeline(trace: Trace) -> list[TimelineEntry]:
    tree = SpanTree(trace.spans)
    origin = tree.start_ns
    return [
        TimelineEntry(
            span_id=s.span_id,
            parent_span_id=s.parent_span_id,
            depth=tree.depth(s),
            name=s.name,
            kind=s.kind,
            status=s.status,
            offset_ms=round((s.start_ns - origin) / NS_PER_MS, 3),
            duration_ms=round(s.duration_ms, 3),
            self_time_ms=round(tree.self_time_ns(s) / NS_PER_MS, 3),
        )
        for s in tree.ordered()
    ]


def dependencies(trace: Trace) -> list[DependencyEdge]:
    tree = SpanTree(trace.spans)
    edges: dict[tuple[str, str, str], list[Span]] = defaultdict(list)
    for s in tree.by_id.values():
        if s.kind in ("agent", "internal"):
            continue
        parent = tree.parent(s)
        source = (parent.service or parent.name) if parent else "(root)"
        edges[(source, tool_name(s) if s.kind in ("tool", "retrieval") else s.name, s.kind)].append(s)
    return sorted(
        (
            DependencyEdge(
                source=src,
                target=tgt,
                target_kind=kind,
                calls=len(spans),
                errors=sum(x.status == "error" for x in spans),
                total_duration_ms=round(sum(x.duration_ms for x in spans), 3),
            )
            for (src, tgt, kind), spans in edges.items()
        ),
        key=lambda e: (-e.total_duration_ms, e.target),
    )


def identify_failure_chain(trace: Trace) -> FailureChain:
    """Root-cause candidates are the deepest error spans with no erroring descendants."""
    tree = SpanTree(trace.spans)
    errors = [s for s in tree.ordered() if s.status == "error"]
    if not errors:
        return FailureChain(
            trace_id=trace.trace_id,
            has_failure=False,
            error_span_ids=[],
            chains=[],
            findings=[],
            summary="No spans reported an error status.",
        )
    leaves = [s for s in errors if not any(d.status == "error" for d in tree.descendants(s))]
    chains: list[list[str]] = []
    findings: list[Finding] = []
    for leaf in leaves:
        path = tree.path_to_root(leaf)
        chains.append([s.span_id for s in path])
        propagated = [s for s in path[:-1] if s.status == "error"]
        findings.append(
            Finding(
                kind="inferred",
                category="root_cause_candidate",
                rule="deepest-error-span",
                statement=(
                    f"Root-cause candidate: '{leaf.name}' ({leaf.kind}) failed with "
                    f"'{leaf.status_message or 'error'}'"
                    + (f"; the error propagated through {len(propagated)} ancestor span(s)." if propagated else ".")
                ),
                evidence=[leaf.evidence("deepest error span", message=leaf.status_message)]
                + [p.evidence("ancestor also in error") for p in reversed(propagated)],
            )
        )
    summary = f"{len(errors)} error span(s); {len(leaves)} root-cause candidate(s): " + ", ".join(
        f"'{s.name}'" for s in leaves
    )
    return FailureChain(
        trace_id=trace.trace_id,
        has_failure=True,
        error_span_ids=[s.span_id for s in errors],
        chains=chains,
        findings=findings,
        summary=summary,
    )


def _span_keys(tree: SpanTree) -> dict[str, Span]:
    """Stable structural keys: name path from root plus occurrence index among same-named siblings."""
    keys: dict[str, Span] = {}
    stack: list[tuple[str, list[Span]]] = [("", tree.roots)]  # iterative; tree is acyclic (see SpanTree)
    while stack:
        prefix, siblings = stack.pop()
        counts: Counter[str] = Counter()
        for c in siblings:
            counts[c.name] += 1
            key = f"{prefix}/{c.name}#{counts[c.name]}" if prefix else f"{c.name}#{counts[c.name]}"
            keys[key] = c
            stack.append((key, tree.kids(c)))
    return keys


def compare_traces(a: Trace, b: Trace, *, min_delta_ms: float = 100.0, min_delta_pct: float = 25.0) -> TraceComparison:
    ta, tb = SpanTree(a.spans), SpanTree(b.spans)
    ka, kb = _span_keys(ta), _span_keys(tb)
    findings: list[Finding] = []

    for key in sorted(ka.keys() - kb.keys()):
        s = ka[key]
        findings.append(
            Finding(
                kind="observed",
                category="difference",
                rule="span-removed",
                statement=f"'{s.name}' present in {a.trace_id} but not in {b.trace_id}.",
                evidence=[s.evidence(f"only in {a.trace_id}", path=key)],
            )
        )
    for key in sorted(kb.keys() - ka.keys()):
        s = kb[key]
        findings.append(
            Finding(
                kind="observed",
                category="difference",
                rule="span-added",
                statement=f"'{s.name}' present in {b.trace_id} but not in {a.trace_id}.",
                evidence=[s.evidence(f"only in {b.trace_id}", path=key)],
            )
        )
    for key in sorted(ka.keys() & kb.keys()):
        sa, sb = ka[key], kb[key]
        delta = sb.duration_ms - sa.duration_ms
        pct = 100 * delta / sa.duration_ms if sa.duration_ms else float("inf")
        if abs(delta) >= min_delta_ms and abs(pct) >= min_delta_pct:
            findings.append(
                Finding(
                    kind="observed",
                    category="difference",
                    rule="duration-changed",
                    statement=f"'{sa.name}' took {sa.duration_ms:.0f} ms vs {sb.duration_ms:.0f} ms ({delta:+.0f} ms).",
                    evidence=[sa.evidence(f"in {a.trace_id}", path=key), sb.evidence(f"in {b.trace_id}", path=key)],
                )
            )
        if sa.status != sb.status:
            findings.append(
                Finding(
                    kind="observed",
                    category="difference",
                    rule="status-changed",
                    statement=f"'{sa.name}' status changed {sa.status} -> {sb.status}.",
                    evidence=[sa.evidence(f"in {a.trace_id}", path=key), sb.evidence(f"in {b.trace_id}", path=key)],
                )
            )

    seq_a, seq_b = tool_sequence(ta), tool_sequence(tb)
    dur_a, dur_b = (ta.end_ns - ta.start_ns) / NS_PER_MS, (tb.end_ns - tb.start_ns) / NS_PER_MS
    summary = (
        f"{b.trace_id} took {dur_b:.0f} ms vs {dur_a:.0f} ms for {a.trace_id} ({dur_b - dur_a:+.0f} ms); "
        f"{len(findings)} material difference(s)."
        + (" Tool sequence changed." if seq_a != seq_b else " Tool sequence unchanged.")
    )
    return TraceComparison(
        trace_a=a.trace_id,
        trace_b=b.trace_id,
        duration_a_ms=round(dur_a, 3),
        duration_b_ms=round(dur_b, 3),
        duration_delta_ms=round(dur_b - dur_a, 3),
        tool_sequence_a=seq_a,
        tool_sequence_b=seq_b,
        tool_sequence_changed=seq_a != seq_b,
        findings=findings,
        summary=summary,
    )
