"""Redaction applied to evaluation results before they are persisted.

Scoring always sees the agent's raw output; these run afterwards, so secrets and emails
never reach storage (even with AGENTOPS_STORE_PROMPT_CONTENT=true).
"""

from __future__ import annotations

from agentops_toolkit.domain.common import redact_mapping, redact_text, redact_url
from agentops_toolkit.domain.evaluation import AgentRef, CaseAttempt, ToolCall
from agentops_toolkit.domain.traces import Span


def redact_agent_ref(ref: AgentRef) -> AgentRef:
    return ref.model_copy(
        update={
            "endpoint": redact_url(ref.endpoint) if ref.endpoint else None,
            "parameters": redact_mapping(ref.parameters, keep_prompts=True),
        }
    )


def redact_tool_call(call: ToolCall, keep_prompts: bool) -> ToolCall:
    return call.model_copy(
        update={
            "arguments": redact_mapping(call.arguments, keep_prompts=keep_prompts),
            "result_summary": redact_text(call.result_summary) if call.result_summary else None,
        }
    )


def redact_attempt(attempt: CaseAttempt, *, keep_prompts: bool) -> CaseAttempt:
    return attempt.model_copy(
        update={
            "output": redact_text(attempt.output),
            "tool_calls": [redact_tool_call(t, keep_prompts) for t in attempt.tool_calls],
            "failure_reasons": [redact_text(r) for r in attempt.failure_reasons],
        }
    )


def redact_span(span: Span, trace_id: str, keep_prompts: bool) -> Span:
    return span.model_copy(
        update={
            "trace_id": trace_id,
            "name": redact_text(span.name),
            "status_message": redact_text(span.status_message) if span.status_message else None,
            "attributes": redact_mapping(span.attributes, keep_prompts=keep_prompts),
        }
    )
