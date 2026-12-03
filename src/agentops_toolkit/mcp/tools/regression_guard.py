"""MCP tools for agent-regression-guard."""

from __future__ import annotations

from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations
from pydantic import Field

from agentops_toolkit.application.container import Services
from agentops_toolkit.domain.common import FrozenModel
from agentops_toolkit.domain.evaluation import AggregateMetrics
from agentops_toolkit.domain.policies import ReleaseAssessment, ReleasePolicy
from agentops_toolkit.domain.regression import MetricChange, RegressionCounts, RegressionFinding
from agentops_toolkit.mcp.errors import tool_errors


class BaselineSummary(FrozenModel):
    baseline_id: str
    label: str
    source_run_id: str
    dataset_id: str
    dataset_hash: str
    config_hash: str
    case_count: int
    aggregate: AggregateMetrics
    resource_uri: str


class RegressionSummary(FrozenModel):
    report_id: str
    baseline_id: str
    candidate_run_id: str
    compatible: bool
    compatibility_warnings: list[str]
    counts: RegressionCounts
    metric_changes: list[MetricChange]
    findings: list[RegressionFinding]
    findings_truncated: bool
    summary: str
    next_step: str


def register(server: MCPServer, services: Services) -> None:
    @server.tool(
        title="Capture agent baseline",
        annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False),
    )
    @tool_errors
    def capture_agent_baseline(
        run_id: Annotated[str, Field(description="A completed evaluation run with known-good behavior.")],
        label: Annotated[str, Field(max_length=200)] = "",
    ) -> BaselineSummary:
        """Store an immutable behavioral baseline (tool trajectories, outputs, metrics) from a run.
        Existing baselines are never overwritten; each capture gets a new ID."""
        b = services.regression.capture_baseline(run_id, label=label)
        return BaselineSummary(
            baseline_id=b.baseline_id,
            label=b.label,
            source_run_id=b.source_run_id,
            dataset_id=b.dataset_id,
            dataset_hash=b.dataset_hash,
            config_hash=b.config_hash,
            case_count=len(b.cases),
            aggregate=b.aggregate,
            resource_uri=f"regression://baselines/{b.baseline_id}",
        )

    @server.tool(
        title="Detect agent regressions",
        annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False),
    )
    @tool_errors
    def detect_agent_regressions(
        baseline_id: str,
        candidate_run_id: str,
        output_similarity_tolerance: Annotated[
            float,
            Field(
                ge=0, le=1, description=("Minimum lexical (token Jaccard) similarity before output drift is flagged.")
            ),
        ] = 0.5,
    ) -> RegressionSummary:
        """Compare a candidate run with a baseline: tool trajectories and arguments, task success,
        output drift, latency and cost. Stores an immutable regression report."""
        r = services.regression.detect(
            baseline_id, candidate_run_id, output_similarity_tolerance=output_similarity_tolerance
        )
        n = services.settings.max_result_items
        return RegressionSummary(
            report_id=r.report_id,
            baseline_id=r.baseline_id,
            candidate_run_id=r.candidate_run_id,
            compatible=r.compatible,
            compatibility_warnings=r.compatibility_warnings,
            counts=r.counts,
            metric_changes=r.metric_changes,
            findings=r.findings[:n],
            findings_truncated=len(r.findings) > n,
            summary=r.summary,
            next_step=f"Call generate_release_assessment with report_id='{r.report_id}'.",
        )

    @server.tool(
        title="Generate release assessment",
        annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False),
    )
    @tool_errors
    def generate_release_assessment(
        report_id: Annotated[str, Field(description="Regression report ID from detect_agent_regressions.")],
        policy: Annotated[
            ReleasePolicy | None,
            Field(
                description=(
                    "Optional stricter thresholds. Omit to use the server's policy; a policy more lenient "
                    "than the server's is refused."
                )
            ),
        ] = None,
    ) -> ReleaseAssessment:
        """Apply deterministic policy thresholds and return pass / warn / block with the exact threshold
        and evidence behind each rule. The result is a simulated gate unless wired into CI."""
        return services.regression.assess(report_id, policy, policy_source="caller")
