"""Trace intelligence use cases."""

from __future__ import annotations

import json
from typing import Any

from agentops_toolkit.adapters.telemetry.otlp import parse_otlp_json
from agentops_toolkit.config import Settings
from agentops_toolkit.domain.common import ConflictError, FrozenModel, ValidationFailedError, stable_hash, utcnow
from agentops_toolkit.domain.traces import (
    DependencyEdge,
    FailureChain,
    TimelineEntry,
    Trace,
    TraceAnalysis,
    TraceComparison,
    analyze_trace,
    compare_traces,
    dependencies,
    identify_failure_chain,
    timeline,
)
from agentops_toolkit.storage.artifacts import ArtifactRepository


class IngestResult(FrozenModel):
    trace_ids: list[str]
    already_present: list[str]
    span_count: int
    resources: list[str]


class TraceService:
    def __init__(self, settings: Settings, store: ArtifactRepository) -> None:
        self.settings = settings
        self.store = store

    def ingest_otlp(self, payload: dict[str, Any], *, synthetic: bool = False) -> IngestResult:
        size = len(json.dumps(payload))
        if size > self.settings.max_payload_bytes:
            raise ValidationFailedError(f"Payload is {size} bytes; limit is {self.settings.max_payload_bytes}.")
        traces = parse_otlp_json(
            payload,
            keep_prompts=self.settings.store_prompt_content,
            max_spans=self.settings.max_trace_spans,
            synthetic=synthetic,
            ingested_at=utcnow(),
        )
        stored, present = [], []
        for t in traces:
            try:
                self.store.put("traces", t.trace_id, t)
            except ConflictError:
                # Already stored (possibly by a concurrent identical ingest): idempotent only if identical.
                if _span_fingerprint(self.get(t.trace_id)) != _span_fingerprint(t):
                    raise ConflictError(
                        f"Trace {t.trace_id} already exists with different spans; traces are immutable."
                    ) from None
                present.append(t.trace_id)
                continue
            stored.append(t.trace_id)
        ids = stored + present
        return IngestResult(
            trace_ids=stored,
            already_present=present,
            span_count=sum(len(t.spans) for t in traces),
            resources=[f"trace://summaries/{i}" for i in ids],
        )

    def get(self, trace_id: str) -> Trace:
        return self.store.get("traces", trace_id, Trace)

    def list_ids(self) -> list[str]:
        return self.store.list_ids("traces")

    def analyze(self, trace_id: str) -> TraceAnalysis:
        return analyze_trace(self.get(trace_id))

    def timeline(self, trace_id: str) -> list[TimelineEntry]:
        return timeline(self.get(trace_id))

    def dependencies(self, trace_id: str) -> list[DependencyEdge]:
        return dependencies(self.get(trace_id))

    def compare(
        self, trace_a: str, trace_b: str, *, min_delta_ms: float = 100.0, min_delta_pct: float = 25.0
    ) -> TraceComparison:
        return compare_traces(
            self.get(trace_a), self.get(trace_b), min_delta_ms=min_delta_ms, min_delta_pct=min_delta_pct
        )

    def failure_chain(self, trace_id: str) -> FailureChain:
        return identify_failure_chain(self.get(trace_id))


def _span_fingerprint(trace: Trace) -> str:
    return stable_hash(sorted((s.model_dump(mode="json") for s in trace.spans), key=lambda s: s["span_id"]))
