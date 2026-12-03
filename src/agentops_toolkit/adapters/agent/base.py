"""Agent adapter interface. Mock and real agents implement the same contract."""

from __future__ import annotations

from typing import Protocol

from pydantic import Field

from agentops_toolkit.domain.common import FrozenModel
from agentops_toolkit.domain.evaluation import EvalCase, ToolCall
from agentops_toolkit.domain.traces import Span


class InvocationContext(FrozenModel):
    """Identifiers shared between evaluation results and traces."""

    run_id: str
    case_id: str
    attempt: int
    trace_id: str


class AgentResponse(FrozenModel):
    output: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    spans: list[Span] = Field(default_factory=list, description="Normalized spans, if the agent emits them.")
    latency_ms: float | None = Field(
        default=None, description="Latency to score. HTTP adapters measure it; simulated agents report it."
    )
    reported_latency_ms: float | None = Field(default=None, description="Agent's own claim, kept for reference.")
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class AgentInvocationError(Exception):
    """Raised by adapters. ``transient`` errors may be retried if the run config allows it."""

    def __init__(
        self, message: str, *, transient: bool = False, invalid_response: bool = False, timed_out: bool = False
    ) -> None:
        super().__init__(message)
        self.transient = transient
        self.invalid_response = invalid_response
        self.timed_out = timed_out


class AgentAdapter(Protocol):
    name: str
    synthetic: bool

    async def invoke(self, case: EvalCase, ctx: InvocationContext) -> AgentResponse: ...

    async def aclose(self) -> None: ...
