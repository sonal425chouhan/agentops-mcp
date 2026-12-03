"""Evaluation use cases: run a dataset against an agent, compare runs, inspect failures."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import Field, model_validator

from agentops_toolkit import __version__
from agentops_toolkit.adapters.agent.base import AgentAdapter, AgentInvocationError, InvocationContext
from agentops_toolkit.adapters.agent.generic_http import GenericHttpAdapter, resolve_mapping
from agentops_toolkit.adapters.agent.http import HttpAgentAdapter
from agentops_toolkit.adapters.agent.sample_support import SampleSupportAgent
from agentops_toolkit.adapters.llm_judge.base import (
    DeterministicKeywordJudge,
    Judge,
    LiteLLMJudge,
    OllamaJudge,
)
from agentops_toolkit.application.datasets import DatasetCatalog
from agentops_toolkit.config import DEFAULT_OLLAMA_JUDGE_MODEL, Settings
from agentops_toolkit.domain.common import (
    ConflictError,
    FrozenModel,
    NotFoundError,
    ValidationFailedError,
    new_id,
    redact_mapping,
    redact_text,
    redact_url,
    stable_hash,
    utcnow,
)
from agentops_toolkit.domain.evaluation import (
    AgentRef,
    CaseAttempt,
    CaseChange,
    CaseResult,
    Dataset,
    ErrorClass,
    EvalCase,
    EvaluationRun,
    MetricDelta,
    RubricCriterion,
    RunComparison,
    RunConfig,
    ToolCall,
)
from agentops_toolkit.domain.metrics import aggregate, build_case_result, score_attempt
from agentops_toolkit.domain.traces import Span, Trace
from agentops_toolkit.storage.artifacts import ArtifactRepository

log = logging.getLogger(__name__)

_KEY_NAMESPACE = "evaluation_runs"


class RunEvaluationRequest(FrozenModel):
    dataset_id: str | None = Field(default=None, description="ID of a registered dataset.")
    inline_cases: list[EvalCase] | None = Field(default=None, description="Ad-hoc cases instead of a dataset.")
    inline_rubric: list[RubricCriterion] = Field(default_factory=list)
    agent: AgentRef = Field(default_factory=AgentRef)
    config: RunConfig = Field(default_factory=RunConfig)
    idempotency_key: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _one_source(self) -> RunEvaluationRequest:
        if (self.dataset_id is None) == (self.inline_cases is None):
            raise ValueError("Provide exactly one of dataset_id or inline_cases")
        return self


class FailedCaseView(FrozenModel):
    case_id: str
    tags: list[str]
    input: str | None
    expected_tool_calls: list[dict[str, Any]]
    must_include: list[str]
    pass_rate: float
    attempts: list[dict[str, Any]]
    trace_resources: list[str]


class FailedCasesPage(FrozenModel):
    run_id: str
    total_failed: int
    offset: int
    limit: int
    cases: list[FailedCaseView]
    failure_reason_counts: dict[str, int]


AgentFactory = Callable[[AgentRef], AgentAdapter]
ProgressCallback = Callable[[int, int, str], Awaitable[None]]
"""Called as ``(completed_cases, total_cases, message)`` after each case finishes."""


class EvaluationService:
    def __init__(
        self,
        settings: Settings,
        store: ArtifactRepository,
        datasets: DatasetCatalog,
        *,
        agent_factory: AgentFactory | None = None,
        judge_factory: Callable[[str], Judge | None] | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.datasets = datasets
        self._agent_factory = agent_factory or self._default_agent
        self._judge_factory = judge_factory or self._default_judge

    # ------------------------------------------------------------------ factories

    def _default_agent(self, ref: AgentRef) -> AgentAdapter:
        if ref.adapter == "sample_support":
            return SampleSupportAgent(ref.prompt_version or "v1")
        assert ref.endpoint is not None
        if ref.adapter == "generic_http":
            mapping = resolve_mapping(ref.parameters)
            return GenericHttpAdapter(
                ref.endpoint,
                allowed_hosts=self.settings.allowed_agent_hosts,
                timeout_seconds=self.settings.case_timeout_seconds,
                mapping=mapping,
                parameters={**mapping.parameters, "prompt_version": ref.prompt_version, "model": ref.model},
                headers=agent_headers_for(self.settings, ref.endpoint),
            )
        return HttpAgentAdapter(
            ref.endpoint,
            allowed_hosts=self.settings.allowed_agent_hosts,
            timeout_seconds=self.settings.case_timeout_seconds,
            parameters={**ref.parameters, "prompt_version": ref.prompt_version, "model": ref.model},
            headers=agent_headers_for(self.settings, ref.endpoint),
        )

    def _default_judge(self, mode: str) -> Judge | None:
        if mode == "none":
            return None
        if mode == "llm":
            key = self.settings.judge_api_key.get_secret_value() if self.settings.judge_api_key else None
            if self.settings.judge_provider == "ollama":
                model = self.settings.judge_model or DEFAULT_OLLAMA_JUDGE_MODEL
                return OllamaJudge(
                    model,
                    base_url=self.settings.judge_base_url,
                    api_key=key,
                    timeout_seconds=self.settings.judge_timeout_seconds,
                )
            if not self.settings.judge_model:
                raise ValidationFailedError(
                    "judge='llm' with AGENTOPS_JUDGE_PROVIDER=litellm requires AGENTOPS_JUDGE_MODEL."
                )
            return LiteLLMJudge(self.settings.judge_model, api_key=key)
        return DeterministicKeywordJudge()

    # ------------------------------------------------------------------ run

    def _resolve_dataset(self, req: RunEvaluationRequest) -> Dataset:
        if req.dataset_id is not None:
            return self.datasets.load(req.dataset_id)
        cases = req.inline_cases or []
        if len(cases) > self.settings.max_inline_cases:
            raise ValidationFailedError(f"{len(cases)} inline cases exceeds limit {self.settings.max_inline_cases}.")
        digest = stable_hash([c.model_dump(mode="json") for c in cases], length=12)
        return Dataset(
            dataset_id=f"inline-{digest}", version="inline", synthetic=False, rubric=req.inline_rubric, cases=cases
        )

    async def run(self, req: RunEvaluationRequest, *, on_progress: ProgressCallback | None = None) -> EvaluationRun:
        cfg = req.config
        if cfg.repeat_count > self.settings.max_repeat_count:
            raise ValidationFailedError(f"repeat_count exceeds limit {self.settings.max_repeat_count}.")
        dataset = self._resolve_dataset(req)
        run_id = new_id("run")
        fingerprint = request_fingerprint(req)

        if req.idempotency_key:
            replay = self._replay(req.idempotency_key, fingerprint)
            if replay is not None:
                return replay

        # Build adapters before claiming the key, so configuration errors never lock it.
        judge = self._judge_factory(cfg.judge) if "rubric" in cfg.metrics else None
        try:
            agent = self._agent_factory(req.agent)
        except BaseException:
            if judge is not None:
                await judge.aclose()
            raise

        try:
            if req.idempotency_key:
                replay = self._claim(req.idempotency_key, run_id, fingerprint)
                if replay is not None:
                    return replay
            try:
                return await self._execute(run_id, req, dataset, agent, judge, on_progress)
            except BaseException:
                # The run was not stored: free the key so a corrected request can reuse it.
                if req.idempotency_key:
                    self.store.release_key(_KEY_NAMESPACE, req.idempotency_key, run_id)
                raise
        finally:
            await agent.aclose()
            if judge is not None:
                await judge.aclose()

    # ------------------------------------------------------------------ idempotency

    def _replay(self, key: str, fingerprint: str) -> EvaluationRun | None:
        """The stored run for ``key`` if it exists. A key reused for a different request is refused."""
        binding = self.store.key_binding(_KEY_NAMESPACE, key)
        if binding is None:
            return None
        if binding.fingerprint is not None and binding.fingerprint != fingerprint:
            raise ConflictError(
                "This idempotency key was already used for a different request; use a new key.",
                details={"run_id": binding.value},
            )
        if self.store.exists("runs", binding.value):
            log.info("idempotent replay", extra={"run_id": binding.value})
            return self.store.get("runs", binding.value, EvaluationRun)
        return None

    def _claim(self, key: str, run_id: str, fingerprint: str) -> EvaluationRun | None:
        """Claim ``key`` for ``run_id``. Returns a stored run to replay instead, if there is one.

        A claim whose run was never stored (the process died mid-run) is released once it is
        older than ``idempotency_claim_ttl_seconds``, so a crash cannot lock a key forever.
        """
        for _ in range(2):
            claimed = self.store.claim_key(_KEY_NAMESPACE, key, run_id, fingerprint=fingerprint)
            if claimed == run_id:
                return None
            replay = self._replay(key, fingerprint)
            if replay is not None:
                return replay
            binding = self.store.key_binding(_KEY_NAMESPACE, key)
            if binding is None:  # released in the meantime: try again
                continue
            age = time.time() - binding.claimed_at if binding.claimed_at is not None else 0.0
            if age < self.settings.idempotency_claim_ttl_seconds:
                raise ConflictError(f"A run with this idempotency key is in progress: {binding.value}.")
            log.warning("releasing stale idempotency claim", extra={"run_id": binding.value, "age_s": round(age)})
            self.store.release_key(_KEY_NAMESPACE, key, binding.value)
        raise ConflictError("Could not claim the idempotency key; retry the request.")

    async def _execute(
        self,
        run_id: str,
        req: RunEvaluationRequest,
        dataset: Dataset,
        agent: AgentAdapter,
        judge: Judge | None,
        on_progress: ProgressCallback | None = None,
    ) -> EvaluationRun:
        cfg = req.config
        keep = self.settings.store_prompt_content
        timeout = cfg.timeout_seconds or self.settings.case_timeout_seconds
        judge_timeout = self.settings.judge_timeout_seconds
        sem = asyncio.Semaphore(cfg.concurrency or self.settings.max_concurrency)
        judge_sem = asyncio.Semaphore(self.settings.judge_max_concurrency)
        log.info(
            "evaluation started",
            extra={
                "run_id": run_id,
                "dataset_id": dataset.dataset_id,
                "cases": len(dataset.cases),
                "agent": req.agent.label,
            },
        )

        async def run_attempt(case: EvalCase, attempt: int) -> CaseAttempt:
            trace_id = stable_hash([run_id, case.case_id, attempt], length=32)
            ctx = InvocationContext(run_id=run_id, case_id=case.case_id, attempt=attempt, trace_id=trace_id)
            async with sem:
                result = await self._invoke(agent, case, ctx, timeout, cfg.retries_on_transient_error)
            if judge is not None and result.error is None:
                # Judging runs outside the agent slot, under its own (lower) concurrency limit, and the
                # timeout starts only once a judge slot is held, so local queueing is not counted.
                async with judge_sem:
                    try:
                        metric = await asyncio.wait_for(judge.score(case, result.output, dataset.rubric), judge_timeout)
                        result = result.model_copy(update={"metrics": [*result.metrics, metric]})
                    except Exception as exc:  # judge failures never fail the case
                        reason = (
                            f"timed out after {judge_timeout}s"
                            if isinstance(exc, TimeoutError)
                            else redact_text(str(exc)) or type(exc).__name__
                        )
                        result = result.model_copy(update={"judge_error": f"{type(exc).__name__}: {reason}"})
                        log.warning(
                            "judge failed",
                            extra={
                                "run_id": run_id,
                                "case_id": case.case_id,
                                "error_type": type(exc).__name__,
                                "error": reason,
                            },
                        )
            # Score on what the agent actually said; redact only what is persisted.
            return _redact_attempt(score_attempt(case, result, metrics=cfg.metrics), keep_prompts=keep)

        completed = 0

        async def run_case(case: EvalCase) -> CaseResult:
            nonlocal completed
            attempts = [await run_attempt(case, i) for i in range(cfg.repeat_count)]
            result = build_case_result(case, attempts)
            completed += 1
            if on_progress is not None:
                status = "passed" if result.task_success else "failed"
                try:
                    await on_progress(completed, len(dataset.cases), f"case {case.case_id} {status}")
                except Exception:  # a client that cannot take progress must not fail the run
                    log.warning("progress report failed", extra={"run_id": run_id}, exc_info=True)
            return result

        # A TaskGroup cancels the remaining cases if one raises unexpectedly, so nothing keeps
        # using the agent after it is closed. Expected agent failures never raise (see _invoke).
        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(run_case(c)) for c in dataset.cases]
        cases = [t.result() for t in tasks]

        attempts = [a for c in cases for a in c.attempts]
        errors = sum(a.error is not None for a in attempts)
        status: Literal["completed", "partial", "failed"] = (
            "completed" if errors == 0 else "failed" if errors == len(attempts) else "partial"
        )
        stored_agent = redact_agent_ref(req.agent)
        run = EvaluationRun(
            run_id=run_id,
            created_at=utcnow(),
            status=status,
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            dataset_hash=dataset.content_hash,
            synthetic_dataset=dataset.synthetic,
            rubric_version=dataset.rubric_version,
            agent=stored_agent,
            config=cfg,
            config_hash=stable_hash({"agent": stored_agent, "config": cfg}),
            judge=judge.describe() if judge else {"type": "none"},
            idempotency_key=req.idempotency_key,
            toolkit_version=__version__,
            aggregate=aggregate(cases),
            cases=cases,
        )
        self.store.put("runs", run_id, run)
        log.info(
            "evaluation finished",
            extra={"run_id": run_id, "status": status, "task_success_rate": run.aggregate.task_success_rate},
        )
        return run

    async def _invoke(
        self, agent: AgentAdapter, case: EvalCase, ctx: InvocationContext, timeout_s: float, retries: int
    ) -> CaseAttempt:
        """Call the agent once (plus allowed retries). Never raises for agent failures.

        The returned attempt carries the agent's raw output and tool calls; the caller scores
        it and then redacts it before persistence.
        """
        keep = self.settings.store_prompt_content
        for _try in range(retries + 1):
            started = time.perf_counter()

            def failed(
                error: str, error_class: ErrorClass, latency_ms: float | None = None, started: float = started
            ) -> CaseAttempt:
                return CaseAttempt(
                    attempt=ctx.attempt,
                    error=redact_text(error),
                    error_class=error_class,
                    latency_ms=latency_ms if latency_ms is not None else (time.perf_counter() - started) * 1000,
                )

            try:
                resp = await asyncio.wait_for(agent.invoke(case, ctx), timeout_s)
            except TimeoutError:
                return failed(f"timed out after {timeout_s}s", "timeout", timeout_s * 1000)
            except AgentInvocationError as exc:
                if exc.transient and not exc.timed_out and _try < retries:
                    continue
                cls: ErrorClass = (
                    "timeout"
                    if exc.timed_out
                    else "invalid_response"
                    if exc.invalid_response
                    else "transient_error"
                    if exc.transient
                    else "adapter_error"
                )
                return failed(str(exc), cls)
            except Exception as exc:  # an adapter bug must not take down the other cases
                log.exception("agent adapter raised unexpectedly", extra={"case_id": case.case_id})
                return failed(f"{type(exc).__name__}: {exc}", "adapter_error")
            measured = (time.perf_counter() - started) * 1000
            trace_id = None
            if resp.spans:
                spans = [_redact_span(s, ctx.trace_id, keep) for s in resp.spans[: self.settings.max_trace_spans]]
                self.store.put(
                    "traces",
                    ctx.trace_id,
                    Trace(
                        trace_id=ctx.trace_id,
                        source=agent.name,
                        synthetic=agent.synthetic,
                        ingested_at=utcnow(),
                        run_id=ctx.run_id,
                        case_id=case.case_id,
                        spans=spans,
                    ),
                )
                trace_id = ctx.trace_id
            cost, estimated = resp.cost_usd, False
            in_price, out_price = self.settings.default_input_cost_per_1k, self.settings.default_output_cost_per_1k
            if (
                cost is None
                and in_price is not None
                and out_price is not None
                and resp.input_tokens is not None
                and resp.output_tokens is not None
            ):
                cost = round(resp.input_tokens / 1000 * in_price + resp.output_tokens / 1000 * out_price, 6)
                estimated = True
            return CaseAttempt(
                attempt=ctx.attempt,
                output=resp.output,
                tool_calls=resp.tool_calls,
                latency_ms=round(resp.latency_ms if resp.latency_ms is not None else measured, 3),
                reported_latency_ms=resp.reported_latency_ms,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=cost,
                cost_estimated=estimated,
                trace_id=trace_id,
            )
        raise AssertionError("unreachable")  # pragma: no cover

    # ------------------------------------------------------------------ queries

    def get_run(self, run_id: str) -> EvaluationRun:
        return self.store.get("runs", run_id, EvaluationRun)

    def list_runs(self) -> list[str]:
        return self.store.list_ids("runs")

    def compare(self, run_a_id: str, run_b_id: str, *, max_case_changes: int = 50) -> RunComparison:
        a, b = self.get_run(run_a_id), self.get_run(run_b_id)
        warnings: list[str] = []
        comparable = a.dataset_hash == b.dataset_hash
        if not comparable:
            warnings.append("Runs used different datasets; case-level comparison is limited to shared case IDs.")
        if a.judge.get("source") != b.judge.get("source"):
            warnings.append("Runs used different judges; rubric scores are not directly comparable.")

        higher_better = {"task_success_rate", "tool_call_correctness_rate", "tool_call_score_mean", "rubric_score_mean"}
        specs: list[tuple[str, Literal["deterministic", "judge"]]] = [
            ("task_success_rate", "deterministic"),
            ("tool_call_correctness_rate", "deterministic"),
            ("tool_call_score_mean", "deterministic"),
            ("critical_tool_error_count", "deterministic"),
            ("error_rate", "deterministic"),
            ("latency_ms_p50", "deterministic"),
            ("latency_ms_p95", "deterministic"),
            ("mean_cost_usd", "deterministic"),
            ("total_tokens", "deterministic"),
            ("rubric_score_mean", "judge"),
        ]
        deltas = []
        for name, kind in specs:
            va, vb = getattr(a.aggregate, name), getattr(b.aggregate, name)
            if va is None or vb is None:
                deltas.append(MetricDelta(metric=name, kind=kind, run_a=va, run_b=vb, delta=None, better="n/a"))
                continue
            d = vb - va
            better: Literal["a", "b", "same", "n/a"] = (
                "same"
                if abs(d) < 1e-9
                else (("b" if d > 0 else "a") if name in higher_better else ("a" if d > 0 else "b"))
            )
            deltas.append(
                MetricDelta(
                    metric=name, kind=kind, run_a=float(va), run_b=float(vb), delta=round(float(d), 6), better=better
                )
            )

        changes: list[CaseChange] = []
        b_cases = {c.case_id: c for c in b.cases}
        fixed = broken = 0
        for ca in a.cases:
            cb = b_cases.get(ca.case_id)
            if cb is None:
                continue
            ta = [t.name for t in ca.attempts[0].tool_calls]
            tb = [t.name for t in cb.attempts[0].tool_calls]
            if ca.task_success and not cb.task_success:
                broken += 1
                changes.append(
                    CaseChange(
                        case_id=ca.case_id,
                        change="broken",
                        run_a_tools=ta,
                        run_b_tools=tb,
                        detail="; ".join(cb.attempts[0].failure_reasons),
                    )
                )
            elif not ca.task_success and cb.task_success:
                fixed += 1
                changes.append(
                    CaseChange(
                        case_id=ca.case_id,
                        change="fixed",
                        run_a_tools=ta,
                        run_b_tools=tb,
                        detail="; ".join(ca.attempts[0].failure_reasons),
                    )
                )
            elif ta != tb:
                changes.append(
                    CaseChange(
                        case_id=ca.case_id,
                        change="tool_calls_changed",
                        run_a_tools=ta,
                        run_b_tools=tb,
                        detail="Tool sequence differs; outcome unchanged.",
                    )
                )

        def fmt(name: str) -> str:
            d = next(x for x in deltas if x.metric == name)
            return f"{name} {d.run_a} -> {d.run_b}" if d.delta is not None else f"{name} n/a"

        summary = (
            f"{b.agent.label} vs {a.agent.label}: {fmt('task_success_rate')}, "
            f"{fmt('tool_call_correctness_rate')}, {fmt('rubric_score_mean')} (judge), "
            f"{fmt('latency_ms_p95')}, {fmt('mean_cost_usd')}. {fixed} case(s) fixed, {broken} broken."
        )
        return RunComparison(
            run_a=a.run_id,
            run_b=b.run_id,
            comparable=comparable,
            warnings=warnings,
            deltas=deltas,
            fixed_cases=fixed,
            broken_cases=broken,
            case_changes=changes[:max_case_changes],
            summary=summary,
        )

    def failed_cases(
        self,
        run_id: str,
        *,
        offset: int = 0,
        limit: int = 10,
        tag: str | None = None,
        case_ids: list[str] | None = None,
    ) -> FailedCasesPage:
        run = self.get_run(run_id)
        limit = min(limit, self.settings.max_result_items)
        dataset: Dataset | None = None
        try:
            dataset = self.datasets.load(run.dataset_id)
            if dataset.content_hash != run.dataset_hash:
                dataset = None
        except (NotFoundError, ValidationFailedError):
            dataset = None
        by_id = {c.case_id: c for c in dataset.cases} if dataset else {}

        failed = [c for c in run.cases if not c.task_success]
        if tag:
            failed = [c for c in failed if tag in c.tags]
        if case_ids:
            wanted = set(case_ids)
            failed = [c for c in failed if c.case_id in wanted]

        counts: dict[str, int] = {}
        for c in failed:
            for reason in {r.split(":", 1)[0] for a in c.attempts for r in a.failure_reasons}:
                counts[reason] = counts.get(reason, 0) + 1

        views = []
        for c in failed[offset : offset + limit]:
            spec = by_id.get(c.case_id)
            views.append(
                FailedCaseView(
                    case_id=c.case_id,
                    tags=c.tags,
                    input=spec.input if spec else None,
                    expected_tool_calls=[e.model_dump() for e in spec.expected_tool_calls] if spec else [],
                    must_include=list(spec.must_include) if spec else [],
                    pass_rate=c.pass_rate,
                    attempts=[
                        {
                            "attempt": a.attempt,
                            "output": a.output,
                            "tool_calls": [t.model_dump(exclude_none=True) for t in a.tool_calls],
                            "failure_reasons": a.failure_reasons,
                            "error": a.error,
                            "metrics": {
                                m.name: {"value": m.value, "kind": m.kind, "passed": m.passed} for m in a.metrics
                            },
                            "trace_id": a.trace_id,
                        }
                        for a in c.attempts
                    ],
                    trace_resources=[f"trace://summaries/{a.trace_id}" for a in c.attempts if a.trace_id],
                )
            )
        return FailedCasesPage(
            run_id=run_id,
            total_failed=len(failed),
            offset=offset,
            limit=limit,
            cases=views,
            failure_reason_counts=dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        )


def agent_headers_for(settings: Settings, endpoint: str) -> dict[str, str]:
    """Credentials for ``endpoint``'s host only.

    The MCP client chooses the endpoint, so headers must never follow it to another host:
    per-host headers apply to their host, and the global AGENTOPS_AGENT_HEADERS only when a
    single host is allow-listed.
    """
    host = urlparse(endpoint).hostname or ""
    if host in settings.agent_host_headers:
        return {k: v.get_secret_value() for k, v in settings.agent_host_headers[host].items()}
    if not settings.agent_headers:
        return {}
    if len(settings.allowed_agent_hosts) != 1:
        raise ValidationFailedError(
            "AGENTOPS_AGENT_HEADERS would be sent to every allow-listed host; with several hosts, set "
            "per-host headers in AGENTOPS_AGENT_HOST_HEADERS instead."
        )
    return {k: v.get_secret_value() for k, v in settings.agent_headers.items()}


def request_fingerprint(req: RunEvaluationRequest) -> str:
    """Identifies what a request asks for, ignoring its idempotency key."""
    return stable_hash(req.model_dump(mode="json", exclude={"idempotency_key"}), length=32)


# --------------------------------------------------------------------------- persistence redaction


def redact_agent_ref(ref: AgentRef) -> AgentRef:
    return ref.model_copy(
        update={
            "endpoint": redact_url(ref.endpoint) if ref.endpoint else None,
            "parameters": redact_mapping(ref.parameters, keep_prompts=True),
        }
    )


def _redact_tool_call(call: ToolCall, keep_prompts: bool) -> ToolCall:
    return call.model_copy(
        update={
            "arguments": redact_mapping(call.arguments, keep_prompts=keep_prompts),
            "result_summary": redact_text(call.result_summary) if call.result_summary else None,
        }
    )


def _redact_attempt(attempt: CaseAttempt, *, keep_prompts: bool) -> CaseAttempt:
    """Applied after scoring: secrets and emails never reach storage, even with keep_prompts."""
    return attempt.model_copy(
        update={
            "output": redact_text(attempt.output),
            "tool_calls": [_redact_tool_call(t, keep_prompts) for t in attempt.tool_calls],
            "failure_reasons": [redact_text(r) for r in attempt.failure_reasons],
        }
    )


def _redact_span(span: Span, trace_id: str, keep_prompts: bool) -> Span:
    return span.model_copy(
        update={
            "trace_id": trace_id,
            "name": redact_text(span.name),
            "status_message": redact_text(span.status_message) if span.status_message else None,
            "attributes": redact_mapping(span.attributes, keep_prompts=keep_prompts),
        }
    )
