"""Evaluation domain model: datasets, cases, runs, trajectories, metrics, reports."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from agentops_toolkit.domain.common import FrozenModel, stable_hash, validate_id

MetricKind = Literal["deterministic", "judge"]
MetricName = Literal["task_success", "tool_call_correctness", "rubric", "latency", "cost", "error_rate"]
ALL_METRICS: tuple[MetricName, ...] = (
    "task_success",
    "tool_call_correctness",
    "rubric",
    "latency",
    "cost",
    "error_rate",
)


# --------------------------------------------------------------------------- dataset


class ExpectedToolCall(FrozenModel):
    name: str = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Subset match: every listed argument must equal the actual argument.",
    )
    critical: bool = Field(default=True, description="A miss or wrong argument fails the case.")


class RubricCriterion(FrozenModel):
    id: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=500)
    any_of: list[str] = Field(
        default_factory=list,
        description="Deterministic judge: criterion satisfied when any phrase appears in the output.",
    )
    weight: float = Field(default=1.0, gt=0)


class EvalCase(FrozenModel):
    case_id: str
    input: str = Field(min_length=1, max_length=20_000)
    context: dict[str, Any] = Field(default_factory=dict)
    expected_tool_calls: list[ExpectedToolCall] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    allow_extra_tool_calls: bool = False
    must_include: list[str] = Field(
        default_factory=list,
        description="Phrases the final answer must contain (case-insensitive) for task success.",
    )
    tags: list[str] = Field(default_factory=list)

    @field_validator("case_id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return validate_id(v, what="case_id")


class Dataset(FrozenModel):
    dataset_id: str
    version: str = Field(min_length=1, max_length=64)
    description: str = ""
    synthetic: bool = Field(default=True, description="True for generated/sanitized fixtures.")
    rubric_version: str = "1"
    rubric: list[RubricCriterion] = Field(default_factory=list)
    cases: list[EvalCase] = Field(min_length=1)

    @field_validator("dataset_id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return validate_id(v, what="dataset_id")

    @model_validator(mode="after")
    def _unique_cases(self) -> Dataset:
        ids = [c.case_id for c in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("case_id values must be unique within a dataset")
        return self

    @property
    def content_hash(self) -> str:
        return stable_hash(self)


# --------------------------------------------------------------------------- run inputs


class AgentRef(FrozenModel):
    """Reference to an agent adapter. Never a shell command."""

    adapter: Literal["sample_support", "http", "generic_http"] = "sample_support"
    prompt_version: str | None = Field(default=None, max_length=64)
    endpoint: str | None = Field(default=None, max_length=2048, description="HTTP adapter URL.")
    model: str | None = Field(default=None, max_length=128)
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> AgentRef:
        if self.adapter in ("http", "generic_http") and not self.endpoint:
            raise ValueError(f"endpoint is required for the {self.adapter} adapter")
        return self

    @property
    def label(self) -> str:
        parts: list[str] = [self.adapter]
        if self.prompt_version:
            parts.append(f"prompt={self.prompt_version}")
        if self.model:
            parts.append(f"model={self.model}")
        return " ".join(parts)


class RunConfig(FrozenModel):
    repeat_count: int = Field(default=1, ge=1)
    metrics: list[MetricName] = Field(default_factory=lambda: list(ALL_METRICS))
    judge: Literal["deterministic", "llm", "none"] = "deterministic"
    timeout_seconds: float | None = Field(default=None, gt=0)
    concurrency: int | None = Field(default=None, ge=1, le=64)
    retries_on_transient_error: int = Field(
        default=0,
        ge=0,
        le=3,
        description="Retries only for errors the adapter marks transient; never for timeouts.",
    )


# --------------------------------------------------------------------------- trajectories


class ToolCall(FrozenModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Literal["ok", "error"] = "ok"
    result_summary: str | None = None
    span_id: str | None = None


class MetricResult(FrozenModel):
    name: str
    value: float
    kind: MetricKind
    source: str = Field(description="Which metric implementation or judge produced the value.")
    passed: bool | None = None
    details: dict[str, Any] = Field(default_factory=dict)


ErrorClass = Literal["timeout", "adapter_error", "invalid_response", "transient_error"]


class CaseAttempt(FrozenModel):
    attempt: int
    output: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    latency_ms: float = Field(
        default=0.0,
        description="Latency used for metrics: measured round trip for HTTP agents; a timeout counts as the limit.",
    )
    reported_latency_ms: float | None = Field(default=None, description="What the agent said it took (not trusted).")
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    cost_estimated: bool = Field(default=False, description="Cost derived from configured per-token prices.")
    trace_id: str | None = None
    error: str | None = None
    error_class: ErrorClass | None = None
    metrics: list[MetricResult] = Field(default_factory=list)
    task_success: bool = False
    tool_call_correct: bool = False
    critical_tool_errors: list[str] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    judge_error: str | None = Field(
        default=None, description="Why the judge produced no rubric score. Never affects task success."
    )

    def metric(self, name: str) -> MetricResult | None:
        return next((m for m in self.metrics if m.name == name), None)


class CaseResult(FrozenModel):
    case_id: str
    tags: list[str] = Field(default_factory=list)
    attempts: list[CaseAttempt]
    pass_rate: float
    task_success: bool = Field(description="True only when every attempt succeeded.")
    flaky: bool = Field(description="Some, but not all, attempts succeeded.")


class AggregateMetrics(FrozenModel):
    case_count: int
    attempt_count: int
    task_success_rate: float
    tool_call_correctness_rate: float
    tool_call_score_mean: float
    critical_tool_error_count: int
    error_rate: float
    timeout_rate: float = Field(default=0.0, description="Share of attempts that hit the per-case timeout.")
    flaky_case_count: int
    latency_ms_mean: float
    latency_ms_p50: float
    latency_ms_p95: float
    total_tokens: int | None
    total_cost_usd: float | None
    mean_cost_usd: float | None
    rubric_score_mean: float | None = Field(
        default=None, description="Judge-derived. Reported separately from deterministic metrics."
    )
    rubric_source: str | None = None
    rubric_judged_count: int = Field(default=0, description="Attempts with a rubric score.")
    rubric_failed_count: int = Field(
        default=0, description="Attempts where the judge ran but failed; excluded from rubric_score_mean."
    )


class EvaluationRun(FrozenModel):
    run_id: str
    created_at: datetime
    status: Literal["completed", "partial", "failed"]
    dataset_id: str
    dataset_version: str
    dataset_hash: str
    synthetic_dataset: bool
    rubric_version: str
    agent: AgentRef
    config: RunConfig
    config_hash: str
    judge: dict[str, Any]
    idempotency_key: str | None = None
    toolkit_version: str
    aggregate: AggregateMetrics
    cases: list[CaseResult]

    def case(self, case_id: str) -> CaseResult | None:
        return next((c for c in self.cases if c.case_id == case_id), None)


# --------------------------------------------------------------------------- comparison


class MetricDelta(FrozenModel):
    metric: str
    kind: MetricKind
    run_a: float | None
    run_b: float | None
    delta: float | None
    better: Literal["a", "b", "same", "n/a"]


class CaseChange(FrozenModel):
    case_id: str
    change: Literal["fixed", "broken", "tool_calls_changed"]
    run_a_tools: list[str]
    run_b_tools: list[str]
    detail: str


class RunComparison(FrozenModel):
    run_a: str
    run_b: str
    comparable: bool
    warnings: list[str]
    deltas: list[MetricDelta]
    fixed_cases: int
    broken_cases: int
    case_changes: list[CaseChange]
    summary: str
