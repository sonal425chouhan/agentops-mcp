"""MCP tools for agent-eval-engine. Thin: validate, delegate to EvaluationService."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp_types import ToolAnnotations
from pydantic import Field

from agentops_toolkit.application.container import Services
from agentops_toolkit.application.evaluation_service import FailedCasesPage, RunEvaluationRequest
from agentops_toolkit.domain.common import FrozenModel
from agentops_toolkit.domain.evaluation import (
    AgentRef,
    AggregateMetrics,
    EvalCase,
    MetricName,
    RunComparison,
    RunConfig,
)
from agentops_toolkit.mcp.errors import tool_errors


class EvaluationRunSummary(FrozenModel):
    run_id: str
    status: str
    dataset_id: str
    dataset_hash: str
    synthetic_dataset: bool
    agent: str
    judge: dict[str, Any]
    aggregate: AggregateMetrics
    failed_case_count: int
    report_uri: str
    note: str


def register(server: MCPServer, services: Services) -> None:
    @server.tool(
        title="Run agent evaluation",
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=True
        ),
    )
    @tool_errors
    async def run_agent_evaluation(
        dataset_id: Annotated[str | None, Field(description="Registered dataset ID, e.g. 'support-v1'.")] = None,
        inline_cases: Annotated[list[EvalCase] | None, Field(description="Ad-hoc cases instead of a dataset.")] = None,
        agent_adapter: Annotated[
            Literal["sample_support", "http", "generic_http"],
            Field(
                description=(
                    "'sample_support' = deterministic synthetic agent; 'http' = canonical JSON contract; "
                    "'generic_http' = allow-listed endpoint with configurable request/response mapping."
                )
            ),
        ] = "sample_support",
        prompt_version: Annotated[str | None, Field(description="Prompt/config version, e.g. 'v1', 'v2'.")] = None,
        endpoint: Annotated[str | None, Field(description="HTTP agent URL (http/generic_http adapters only).")] = None,
        model: Annotated[str | None, Field(description="Model identifier passed to the agent.")] = None,
        repeat_count: Annotated[
            int, Field(ge=1, description="Runs per case for variance; capped by AGENTOPS_MAX_REPEAT_COUNT.")
        ] = 1,
        metrics: Annotated[list[MetricName] | None, Field(description="Subset of metrics; default all.")] = None,
        judge: Annotated[
            Literal["deterministic", "llm", "none"],
            Field(
                description=(
                    "Rubric judge. 'llm' uses the server's configured LLM judge (default: local Ollama "
                    "qwen3:1.7b); failed judgments are counted in aggregate.rubric_failed_count."
                )
            ),
        ] = "deterministic",
        idempotency_key: Annotated[
            str | None,
            Field(
                max_length=200,
                description=(
                    "Repeat-safe key: repeating the same request with the same key returns the original "
                    "run; reusing the key for a different request is refused."
                ),
            ),
        ] = None,
        agent_parameters: Annotated[
            dict[str, Any] | None,
            Field(
                description=(
                    "Adapter-specific settings. For agent_adapter='generic_http': a preset plus "
                    "'request' template and 'response' field paths, e.g. "
                    "{'preset': 'fastapi_chat', 'request': {'message': '{{input}}'}, "
                    "'response': {'output': 'response'}}."
                )
            ),
        ] = None,
        ctx: Context | None = None,
    ) -> EvaluationRunSummary:
        """Execute an evaluation dataset against an agent and persist an immutable run.

        Returns aggregate deterministic metrics (task success, tool-call correctness, latency,
        cost, errors) separately from judge-derived rubric scores, plus a report URI. Sends a
        progress notification after each case when the client asks for progress.
        """
        req = RunEvaluationRequest(
            dataset_id=dataset_id,
            inline_cases=inline_cases,
            agent=AgentRef(
                adapter=agent_adapter,
                prompt_version=prompt_version,
                endpoint=endpoint,
                model=model,
                parameters=agent_parameters or {},
            ),
            config=RunConfig(repeat_count=repeat_count, judge=judge, **({"metrics": metrics} if metrics else {})),
            idempotency_key=idempotency_key,
        )
        run = await services.evaluation.run(req, on_progress=ctx.report_progress if ctx is not None else None)
        return EvaluationRunSummary(
            run_id=run.run_id,
            status=run.status,
            dataset_id=run.dataset_id,
            dataset_hash=run.dataset_hash,
            synthetic_dataset=run.synthetic_dataset,
            agent=run.agent.label,
            judge=run.judge,
            aggregate=run.aggregate,
            failed_case_count=sum(not c.task_success for c in run.cases),
            report_uri=f"evaluation://reports/{run.run_id}",
            note="Deterministic metrics drive task success; rubric_score_mean is judge-derived.",
        )

    @server.tool(title="Compare evaluation runs", annotations=ToolAnnotations(read_only_hint=True))
    @tool_errors
    def compare_evaluation_runs(
        run_a_id: Annotated[str, Field(description="Reference run (e.g. prompt A).")],
        run_b_id: Annotated[str, Field(description="Candidate run (e.g. prompt B).")],
    ) -> RunComparison:
        """Compare two runs: metric deltas (deterministic vs judge), fixed/broken cases, tool-call changes."""
        return services.evaluation.compare(run_a_id, run_b_id, max_case_changes=services.settings.max_result_items)

    @server.tool(title="Inspect failed cases", annotations=ToolAnnotations(read_only_hint=True))
    @tool_errors
    def inspect_failed_cases(
        run_id: str,
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=50)] = 10,
        tag: Annotated[str | None, Field(description="Only cases with this tag, e.g. 'refund'.")] = None,
        case_ids: Annotated[list[str] | None, Field(max_length=50)] = None,
    ) -> FailedCasesPage:
        """Return failed cases with expected vs actual tool calls, failure reasons, metrics and trace links."""
        return services.evaluation.failed_cases(run_id, offset=offset, limit=limit, tag=tag, case_ids=case_ids)
