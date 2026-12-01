"""Builds the MCP server. Transport selection lives in the CLI."""

from __future__ import annotations

from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

from agentops_toolkit import __version__
from agentops_toolkit.application import reports
from agentops_toolkit.application.container import Services
from agentops_toolkit.domain.common import FrozenModel
from agentops_toolkit.mcp import prompts, resources
from agentops_toolkit.mcp.errors import tool_errors
from agentops_toolkit.mcp.tools import evaluation, regression_guard, trace_intelligence

INSTRUCTIONS = """AgentOps Toolkit: reliability engineering for AI agents.
Workflow: run_agent_evaluation -> compare_evaluation_runs / inspect_failed_cases -> analyze_agent_trace
(trace IDs are on each case attempt) -> capture_agent_baseline -> detect_agent_regressions ->
generate_release_assessment. Deterministic metrics decide task success and release outcomes;
judge scores are reported separately. Findings are labelled observed vs inferred with evidence."""


class ArtifactList(FrozenModel):
    kind: str
    ids: list[str]
    total: int
    truncated: bool


class ExportResult(FrozenModel):
    kind: str
    artifact_id: str
    files: dict[str, str]
    markdown: str


def build_server(services: Services) -> MCPServer:
    server: MCPServer = MCPServer(
        name="agentops-toolkit",
        title="AgentOps Toolkit",
        version=__version__,
        instructions=INSTRUCTIONS,
        log_level=services.settings.log_level,
    )
    evaluation.register(server, services)
    trace_intelligence.register(server, services)
    regression_guard.register(server, services)
    resources.register(server, services)
    prompts.register(server)

    @server.tool(title="List artifacts", annotations=ToolAnnotations(read_only_hint=True))
    @tool_errors
    def list_artifacts(
        kind: Literal["datasets", "runs", "traces", "baselines", "regression_reports", "assessments"],
        limit: Annotated[int, Field(ge=1, le=200)] = 50,
    ) -> ArtifactList:
        """List artifact IDs of one kind, sorted by ID (run/baseline IDs start with a UTC timestamp; trace IDs are
        hashes, so their order is not chronological). Returns the last ``limit`` IDs."""
        ids = services.datasets.list_ids() if kind == "datasets" else services.store.list_ids(kind)
        return ArtifactList(kind=kind, ids=ids[-limit:], total=len(ids), truncated=len(ids) > limit)

    @server.tool(
        title="Export report",
        annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True),
    )
    @tool_errors
    def export_report(
        kind: Literal["evaluation", "trace", "regression"],
        artifact_id: Annotated[
            str, Field(description=("Run ID (evaluation), trace ID (trace), or assessment ID (regression)."))
        ],
    ) -> ExportResult:
        """Write JSON + Markdown reports to the server's export directory and return the Markdown."""
        out = services.settings.data_dir / "exports"
        if kind == "evaluation":
            run = services.evaluation.get_run(artifact_id)
            md = reports.evaluation_markdown(run)
            files = reports.write_export(out, f"evaluation-{artifact_id}", run, md)
        elif kind == "trace":
            analysis = services.traces.analyze(artifact_id)
            md = reports.trace_markdown(analysis)
            files = reports.write_export(out, f"trace-{artifact_id}", analysis, md)
        elif kind == "regression":
            a = services.regression.get_assessment(artifact_id)
            r = services.regression.get_report(a.report_id)
            md = reports.regression_markdown(r, a)
            files = reports.write_export(out, f"assessment-{artifact_id}", a, md)
        else:  # pragma: no cover - guarded by Literal
            raise ToolError(f"Unknown kind {kind}")
        return ExportResult(kind=kind, artifact_id=artifact_id, files=files, markdown=md)

    return server
