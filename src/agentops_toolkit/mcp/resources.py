"""MCP resources: read-only views over immutable artifacts (JSON)."""

from __future__ import annotations

import json
from collections.abc import Sequence

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel

from agentops_toolkit import __version__
from agentops_toolkit.application.container import Services
from agentops_toolkit.config import DEFAULT_OLLAMA_JUDGE_MODEL
from agentops_toolkit.mcp.errors import resource_errors

JSON = "application/json"


def _dump(value: BaseModel | Sequence[BaseModel] | dict[str, object]) -> str:
    if isinstance(value, BaseModel):
        return value.model_dump_json(indent=2)
    if isinstance(value, list):
        return json.dumps([v.model_dump(mode="json") for v in value], indent=2)
    return json.dumps(value, indent=2, default=str)


def register(server: MCPServer, services: Services) -> None:
    @server.resource("agentops://info", mime_type=JSON, title="Toolkit info")
    def info() -> str:
        """Toolkit version, configured limits, and available datasets and artifacts."""
        s = services.settings
        return _dump(
            {
                "version": __version__,
                "datasets": services.datasets.list_ids(),
                "artifact_counts": {
                    k: len(services.store.list_ids(k))
                    for k in ("runs", "traces", "baselines", "regression_reports", "assessments")
                },
                "limits": {
                    "max_inline_cases": s.max_inline_cases,
                    "max_repeat_count": s.max_repeat_count,
                    "case_timeout_seconds": s.case_timeout_seconds,
                    "max_trace_spans": s.max_trace_spans,
                    "max_payload_bytes": s.max_payload_bytes,
                },
                "llm_judge": {
                    "provider": s.judge_provider,
                    "model": s.judge_model or (DEFAULT_OLLAMA_JUDGE_MODEL if s.judge_provider == "ollama" else None),
                    "base_url": s.judge_base_url if s.judge_provider == "ollama" else None,
                    "max_concurrency": s.judge_max_concurrency,
                    "note": "Configuration only; reachability is not checked.",
                },
                "store_prompt_content": s.store_prompt_content,
            }
        )

    @server.resource("evaluation://datasets/{dataset_id}", mime_type=JSON, title="Evaluation dataset")
    @resource_errors
    def dataset(dataset_id: str) -> str:
        """Dataset metadata, rubric and cases."""
        ds = services.datasets.load(dataset_id)
        return _dump({"content_hash": ds.content_hash, **ds.model_dump(mode="json")})

    @server.resource("evaluation://reports/{run_id}", mime_type=JSON, title="Evaluation report")
    @resource_errors
    def evaluation_report(run_id: str) -> str:
        """Immutable evaluation run with per-case attempts, metrics and trajectories."""
        return _dump(services.evaluation.get_run(run_id))

    @server.resource("trace://summaries/{trace_id}", mime_type=JSON, title="Trace summary")
    @resource_errors
    def trace_summary(trace_id: str) -> str:
        """Normalized trace analysis summary."""
        return _dump(services.traces.analyze(trace_id))

    @server.resource("trace://timelines/{trace_id}", mime_type=JSON, title="Trace timeline")
    @resource_errors
    def trace_timeline(trace_id: str) -> str:
        """Ordered execution timeline with offsets, durations and exclusive time."""
        return _dump(services.traces.timeline(trace_id))

    @server.resource("trace://dependencies/{trace_id}", mime_type=JSON, title="Trace dependencies")
    @resource_errors
    def trace_dependencies(trace_id: str) -> str:
        """Observed service/tool dependency edges with call counts, errors and time."""
        return _dump(services.traces.dependencies(trace_id))

    @server.resource("regression://baselines/{baseline_id}", mime_type=JSON, title="Behavior baseline")
    @resource_errors
    def baseline(baseline_id: str) -> str:
        """Immutable baseline: source run, dataset/config hashes, per-case behavior snapshots."""
        return _dump(services.regression.get_baseline(baseline_id))

    @server.resource("regression://reports/{assessment_id}", mime_type=JSON, title="Release assessment report")
    @resource_errors
    def regression_report(assessment_id: str) -> str:
        """Immutable release assessment together with the regression report it was based on."""
        a = services.regression.get_assessment(assessment_id)
        r = services.regression.get_report(a.report_id)
        return _dump({"assessment": a.model_dump(mode="json"), "regression_report": r.model_dump(mode="json")})
