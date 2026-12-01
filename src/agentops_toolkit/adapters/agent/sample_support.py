"""Deterministic sample customer-support agent (SYNTHETIC, for demos and tests).

It simulates an LLM agent with tools against a fake backend described in each
case's ``context``. Behavior depends only on (prompt_version, case), so every run
is reproducible. Latencies are simulated and reported, not slept.

Prompt versions:

* ``v1``     — prompt A. Correct tool use; terse answers that sometimes omit the
               information the customer asked for.
* ``v2``     — prompt B. Friendlier, more complete answers (higher rubric and
               content scores) but noisier tool use: redundant knowledge-base
               lookups, and it sometimes refunds without looking up the order.
* ``v3-faulty`` — v1 with a planted regression: refund requests open a ticket
               instead of issuing the refund (wrong tool).
"""

from __future__ import annotations

import hashlib
from typing import Any

from agentops_toolkit.adapters.agent.base import AgentResponse, InvocationContext
from agentops_toolkit.domain.common import ValidationFailedError
from agentops_toolkit.domain.evaluation import EvalCase, ToolCall
from agentops_toolkit.domain.traces import NS_PER_MS, Span, SpanKind

PROMPT_VERSIONS = ("v1", "v2", "v3-faulty")
BASE_EPOCH_NS = 1_767_225_600_000_000_000  # 2026-01-01T00:00:00Z, fixed for reproducibility

TOOL_LATENCY_MS: dict[str, float] = {
    "lookup_order": 120.0,
    "search_kb": 310.0,
    "issue_refund": 240.0,
    "create_ticket": 180.0,
    "escalate_to_human": 90.0,
}
INPUT_COST_PER_1K = 0.0005
OUTPUT_COST_PER_1K = 0.0015


def _bucket(*parts: str, modulo: int = 100) -> int:
    digest = hashlib.sha256("|".join(parts).encode()).digest()
    return int.from_bytes(digest[:4], "big") % modulo


def _span_id(trace_id: str, n: int) -> str:
    return hashlib.sha256(f"{trace_id}:{n}".encode()).hexdigest()[:16]


class SampleSupportAgent:
    name = "sample_support"
    synthetic = True

    def __init__(self, prompt_version: str = "v1") -> None:
        if prompt_version not in PROMPT_VERSIONS:
            raise ValidationFailedError(f"Unknown prompt_version {prompt_version!r}; expected one of {PROMPT_VERSIONS}")
        self.prompt_version = prompt_version

    async def aclose(self) -> None:
        return None

    # ------------------------------------------------------------------ behavior

    def _plan(self, case: EvalCase) -> tuple[list[tuple[str, dict[str, Any]]], str]:
        ctx = case.context
        intent = str(ctx.get("intent", "unknown"))
        faulty = self.prompt_version == "v3-faulty"
        # v3-faulty behaves exactly like v1 except for the planted wrong-tool change on refunds.
        v = "v1" if faulty else self.prompt_version
        flaky = _bucket(v, case.case_id) < 30  # ~30% of cases hit version-specific quirks
        order_id = str(ctx.get("order_id", ""))
        calls: list[tuple[str, dict[str, Any]]] = []
        empathetic = v == "v2"
        opener = "Thanks for reaching out, I'm sorry for the trouble. " if empathetic else ""
        closer = " Is there anything else I can help you with?" if empathetic else ""

        if intent == "order_status":
            if v == "v2":
                calls.append(("search_kb", {"query": "shipping times"}))
            calls.append(("lookup_order", {"order_id": order_id}))
            status = ctx.get("order_status", "processing")
            eta = ctx.get("eta", "soon")
            body = f"Order {order_id} is {status}."
            if v == "v2" or not flaky:
                body += f" Expected delivery: {eta}."
            answer = opener + body + closer

        elif intent == "refund":
            if not (v == "v2" and flaky):
                calls.append(("lookup_order", {"order_id": order_id}))
            if faulty:
                calls.append(("create_ticket", {"category": "refund", "order_id": order_id}))
                answer = f"I opened ticket for order {order_id}; the team will review it."
            else:
                calls.append(("issue_refund", {"order_id": order_id}))
                answer = (
                    opener
                    + f"Your refund for order {order_id} has been issued."
                    + (" You will see it in 5-7 business days." if v == "v2" or not flaky else "")
                    + closer
                )

        elif intent == "product_question":
            calls.append(("search_kb", {"query": str(ctx.get("product", "product"))}))
            fact = str(ctx.get("kb_answer", "I could not find that."))
            if v == "v1" and flaky:
                answer = "Please check the product page for specifications."
            else:
                answer = opener + fact + closer

        elif intent == "technical_issue":
            calls.append(("search_kb", {"query": str(ctx.get("product", "device")) + " troubleshooting"}))
            if v == "v2" and flaky:
                calls.append(("search_kb", {"query": "troubleshooting"}))
            calls.append(("create_ticket", {"category": "technical"}))
            steps = str(ctx.get("kb_answer", "Restart the device."))
            answer = (
                opener
                + (f"{steps} " if not (v == "v1" and flaky) else "")
                + ("I created a support ticket so our technicians can follow up." + closer)
            )

        elif intent == "escalation":
            calls.append(("escalate_to_human", {"reason": "customer_request"}))
            answer = opener + "I've escalated this to a specialist who will contact you within 24 hours." + closer

        else:
            answer = "I'm not sure how to help with that."

        return calls, answer

    # ------------------------------------------------------------------ invoke

    async def invoke(self, case: EvalCase, ctx: InvocationContext) -> AgentResponse:
        calls, answer = self._plan(case)
        trace_id = ctx.trace_id
        idx = _bucket(case.case_id, modulo=10_000)
        t0 = BASE_EPOCH_NS + idx * 60_000 * NS_PER_MS + ctx.attempt * NS_PER_MS
        cursor = t0 + 5 * NS_PER_MS
        spans: list[Span] = []
        n = 0
        root_id = _span_id(trace_id, n)

        def add(name: str, kind: SpanKind, dur_ms: float, attrs: dict[str, Any]) -> Span:
            nonlocal cursor, n
            n += 1
            s = Span(
                trace_id=trace_id,
                span_id=_span_id(trace_id, n),
                parent_span_id=root_id,
                name=name,
                kind=kind,
                start_ns=cursor,
                end_ns=cursor + int(dur_ms * NS_PER_MS),
                status="ok",
                attributes=attrs,
                service="sample-support-agent",
            )
            cursor = s.end_ns + 2 * NS_PER_MS
            spans.append(s)
            return s

        in_tokens = 380 + 12 * len(case.input.split()) + (120 if self.prompt_version == "v2" else 0)
        plan_out = 40 + 15 * len(calls)
        jitter = _bucket("plan", case.case_id, modulo=200)
        add(
            "llm.plan",
            "llm",
            520 + jitter + (90 if self.prompt_version == "v2" else 0),
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": "sample-model",
                "gen_ai.usage.input_tokens": in_tokens,
                "gen_ai.usage.output_tokens": plan_out,
            },
        )

        tool_calls: list[ToolCall] = []
        for tool, args in calls:
            kind: SpanKind = "retrieval" if tool == "search_kb" else "tool"
            s = add(
                f"tool.{tool}",
                kind,
                TOOL_LATENCY_MS[tool] + _bucket(tool, case.case_id, modulo=40),
                {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tool, "gen_ai.tool.call.arguments": args},
            )
            tool_calls.append(ToolCall(name=tool, arguments=args, status="ok", span_id=s.span_id))

        out_tokens = int(len(answer.split()) * 1.4) + 10
        add(
            "llm.respond",
            "llm",
            380 + 6 * out_tokens + _bucket("respond", case.case_id, modulo=150),
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": "sample-model",
                "gen_ai.usage.input_tokens": in_tokens + 60 * len(calls),
                "gen_ai.usage.output_tokens": out_tokens,
            },
        )

        total_in = in_tokens * 2 + 60 * len(calls)
        total_out = plan_out + out_tokens
        cost = round(total_in / 1000 * INPUT_COST_PER_1K + total_out / 1000 * OUTPUT_COST_PER_1K, 6)
        root = Span(
            trace_id=trace_id,
            span_id=root_id,
            name="support_agent.handle",
            kind="agent",
            start_ns=t0,
            end_ns=cursor + 3 * NS_PER_MS,
            status="ok",
            service="sample-support-agent",
            attributes={
                "agentops.prompt_version": self.prompt_version,
                "agentops.case_id": case.case_id,
                "agentops.run_id": ctx.run_id,
                "agentops.cost_usd": cost,
                "agentops.synthetic": True,
            },
        )
        spans.insert(0, root)
        return AgentResponse(
            output=answer,
            tool_calls=tool_calls,
            spans=spans,
            latency_ms=round(root.duration_ms, 3),
            input_tokens=total_in,
            output_tokens=total_out,
            cost_usd=cost,
        )
