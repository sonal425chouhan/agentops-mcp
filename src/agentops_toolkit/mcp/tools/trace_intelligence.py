"""MCP tools for agent-trace-intelligence."""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations
from pydantic import Field

from agentops_toolkit.application.container import Services
from agentops_toolkit.application.trace_service import IngestResult
from agentops_toolkit.domain.traces import FailureChain, TraceAnalysis, TraceComparison
from agentops_toolkit.mcp.errors import tool_errors


def register(server: MCPServer, services: Services) -> None:
    @server.tool(
        title="Ingest OTLP traces",
        annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True),
    )
    @tool_errors
    def ingest_otlp_traces(
        otlp_payload: Annotated[dict[str, Any], Field(description="OTLP/JSON ExportTraceServiceRequest body.")],
        synthetic: Annotated[bool, Field(description="Mark the trace as synthetic/demo data.")] = False,
    ) -> IngestResult:
        """Normalize and store OTLP/JSON spans (redacting secrets and prompt content). Traces are immutable."""
        return services.traces.ingest_otlp(otlp_payload, synthetic=synthetic)

    @server.tool(title="Analyze agent trace", annotations=ToolAnnotations(read_only_hint=True))
    @tool_errors
    def analyze_agent_trace(trace_id: str) -> TraceAnalysis:
        """Timeline-level analysis: bottlenecks by exclusive time, retries, errors, critical path and
        token/cost attribution. Each finding is labelled observed vs inferred and cites span evidence."""
        return services.traces.analyze(trace_id)

    @server.tool(title="Compare agent traces", annotations=ToolAnnotations(read_only_hint=True))
    @tool_errors
    def compare_agent_traces(
        trace_a_id: str,
        trace_b_id: str,
        min_delta_ms: Annotated[float, Field(ge=0)] = 100.0,
        min_delta_pct: Annotated[float, Field(ge=0)] = 25.0,
    ) -> TraceComparison:
        """Explain material differences between two executions (added/removed spans, slower spans,
        status changes, tool sequence)."""
        return services.traces.compare(trace_a_id, trace_b_id, min_delta_ms=min_delta_ms, min_delta_pct=min_delta_pct)

    @server.tool(title="Identify failure chain", annotations=ToolAnnotations(read_only_hint=True))
    @tool_errors
    def identify_failure_chain(trace_id: str) -> FailureChain:
        """Follow error spans through parent/child links to root-cause candidates (deepest failing spans)."""
        return services.traces.failure_chain(trace_id)
