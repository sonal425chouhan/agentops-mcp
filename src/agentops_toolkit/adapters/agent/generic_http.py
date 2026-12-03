"""Declarative HTTP adapter for agents with non-canonical request/response shapes.

Configuration is data only: preset selection, a request template and response field paths.
No shell commands, imports or expressions are evaluated. Host allow-listing, timeouts,
header handling and error classification are inherited from ``HttpAgentAdapter``.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Literal

from pydantic import Field, ValidationError

from agentops_toolkit.adapters.agent.base import AgentInvocationError, AgentResponse, InvocationContext
from agentops_toolkit.adapters.agent.http import HttpAgentAdapter
from agentops_toolkit.domain.common import FrozenModel, ValidationFailedError
from agentops_toolkit.domain.evaluation import EvalCase, ToolCall
from agentops_toolkit.domain.traces import Span

PresetName = Literal["fastapi_chat", "openai_chat", "ollama_chat", "text_only"]

_DEFAULT_REQUEST: dict[str, Any] = {"input": "{{input}}"}
_DEFAULT_RESPONSE: dict[str, Any] = {
    "type": "json",
    "output": "output",
    "tool_calls": "tool_calls",
    "input_tokens": "usage.input_tokens",
    "output_tokens": "usage.output_tokens",
    "cost_usd": "cost_usd",
    "latency_ms": "latency_ms",
    "spans": "spans",
}

_PRESETS: dict[str, dict[str, Any]] = {
    "fastapi_chat": {
        "request": {"message": "{{input}}"},
        "response": {"type": "json", "output": "response"},
    },
    "openai_chat": {
        "request": {
            "model": "{{model}}",
            "messages": [{"role": "user", "content": "{{input}}"}],
        },
        "response": {
            "type": "json",
            "output": "choices.0.message.content",
            "tool_calls": "choices.0.message.tool_calls",
            "tool_name": "function.name",
            "tool_arguments": "function.arguments",
        },
    },
    "ollama_chat": {
        "request": {
            "model": "{{model}}",
            "messages": [{"role": "user", "content": "{{input}}"}],
            "stream": False,
        },
        "response": {
            "type": "json",
            "output": "message.content",
            "tool_calls": "message.tool_calls",
            "tool_name": "function.name",
            "tool_arguments": "function.arguments",
            "input_tokens": "prompt_eval_count",
            "output_tokens": "eval_count",
        },
    },
    "text_only": {
        "request": {"input": "{{input}}"},
        "response": {"type": "text"},
    },
}

_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\}\}")
_MISSING = object()
_SCALAR_PLACEHOLDERS = frozenset({"input", "case_id", "run_id", "trace_id", "attempt", "prompt_version", "model"})
_NESTED_PLACEHOLDERS = frozenset({"context", "parameters"})


class GenericHttpResponseMapping(FrozenModel):
    type: Literal["json", "text"] = "json"
    output: str | None = None
    tool_calls: str | None = None
    tool_name: str = "name"
    tool_arguments: str = "arguments"
    tool_status: str | None = None
    spans: str | None = None
    input_tokens: str | None = None
    output_tokens: str | None = None
    cost_usd: str | None = None
    latency_ms: str | None = None


class GenericHttpMapping(FrozenModel):
    request: dict[str, Any]
    response: GenericHttpResponseMapping
    parameters: dict[str, Any] = Field(default_factory=dict)


def _placeholders(node: Any) -> list[str]:
    if isinstance(node, dict):
        return [name for value in node.values() for name in _placeholders(value)]
    if isinstance(node, list):
        return [name for value in node for name in _placeholders(value)]
    if isinstance(node, str):
        return _PLACEHOLDER.findall(node)
    return []


def _check_template(request: dict[str, Any]) -> None:
    """Reject unknown placeholders before any case runs, so a typo is an input error."""
    for name in _placeholders(request):
        root, _, rest = name.partition(".")
        if root in _NESTED_PLACEHOLDERS:
            continue
        if root not in _SCALAR_PLACEHOLDERS:
            allowed = ", ".join(sorted(_SCALAR_PLACEHOLDERS | {"context.*", "parameters.*"}))
            raise ValidationFailedError(
                f"Unknown placeholder {{{{{name}}}}} in agent request template; use one of: {allowed}"
            )
        if rest:
            raise ValidationFailedError(f"Placeholder {{{{{name}}}}} cannot index a scalar value")


def resolve_mapping(parameters: dict[str, Any]) -> GenericHttpMapping:
    """Resolve a preset plus overrides into a validated mapping."""
    raw = dict(parameters)
    preset = raw.pop("preset", None)
    if preset is not None and preset not in _PRESETS:
        allowed = ", ".join(sorted(_PRESETS))
        raise ValidationFailedError(f"Unknown generic_http preset {preset!r}; expected one of: {allowed}")
    unknown = sorted(set(raw) - {"request", "response", "parameters"})
    if unknown:
        raise ValidationFailedError(f"Unknown generic_http parameter(s): {', '.join(unknown)}")

    base = copy.deepcopy(_PRESETS[preset]) if preset else {}
    resolved_request = raw.get("request", base.get("request", _DEFAULT_REQUEST))
    resolved_response = {**_DEFAULT_RESPONSE, **base.get("response", {}), **(raw.get("response") or {})}
    if raw.get("request") is not None:
        resolved_request = raw["request"]
    if not isinstance(resolved_request, dict):
        raise ValidationFailedError("generic_http 'request' must be a JSON object template")
    extra = raw.get("parameters") or {}
    if not isinstance(extra, dict):
        raise ValidationFailedError("generic_http 'parameters' must be a JSON object")
    _check_template(resolved_request)
    return GenericHttpMapping.model_validate(
        {"request": resolved_request, "response": resolved_response, "parameters": extra}
    )


def _path(value: Any, path: str) -> Any:
    current = value
    for segment in path.split("."):
        if isinstance(current, dict):
            if segment not in current:
                return _MISSING
            current = current[segment]
        elif isinstance(current, list):
            if not segment.isdigit() or int(segment) >= len(current):
                return _MISSING
            current = current[int(segment)]
        else:
            return _MISSING
    return current


def _required_path(value: Any, path: str, *, label: str) -> Any:
    found = _path(value, path)
    if found is _MISSING:
        raise AgentInvocationError(
            f"Agent response is missing required field {path!r} for {label}", invalid_response=True
        )
    return found


def _lookup(name: str, values: dict[str, Any]) -> Any:
    root, _, rest = name.partition(".")
    if root in _NESTED_PLACEHOLDERS:
        source = values[root]
        found = _path(source, rest) if rest else source
        if found is _MISSING:
            # Depends on the case's data, so it fails this case only (not the configuration).
            raise AgentInvocationError(
                f"Request template placeholder {{{{{name}}}}} has no value for case {values['case_id']!r}"
            )
        return found
    if root not in values:
        raise ValidationFailedError(f"Unknown placeholder {{{{{name}}}}} in agent request template")
    if rest:
        raise ValidationFailedError(f"Placeholder {{{{{name}}}}} cannot index a scalar value")
    return values[root]


def _render(node: Any, values: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        return {key: _render(value, values) for key, value in node.items()}
    if isinstance(node, list):
        return [_render(value, values) for value in node]
    if not isinstance(node, str):
        return node
    whole = _PLACEHOLDER.fullmatch(node)
    if whole:
        return _lookup(whole.group(1), values)

    def replace(match: re.Match[str]) -> str:
        value = _lookup(match.group(1), values)
        if isinstance(value, dict | list):
            raise AgentInvocationError(
                f"Cannot interpolate the object {{{{{match.group(1)}}}}} into a request string; use a whole placeholder"
            )
        return "" if value is None else str(value)

    return _PLACEHOLDER.sub(replace, node)


def _as_int(value: Any) -> int | None:
    if value is _MISSING or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    if value is _MISSING or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class GenericHttpAdapter(HttpAgentAdapter):
    """HTTP adapter configured by a preset plus declarative field mappings."""

    name = "generic_http"
    synthetic = False

    def __init__(self, *args: Any, mapping: GenericHttpMapping, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.mapping = mapping
        # parameters.* values are fixed for the whole run: check them now, not once per case.
        for name in _placeholders(mapping.request):
            root, _, rest = name.partition(".")
            if root == "parameters" and rest and _path(self.parameters, rest) is _MISSING:
                raise ValidationFailedError(
                    f"Placeholder {{{{{name}}}}} has no value; add it under agent_parameters.parameters"
                )

    async def invoke(self, case: EvalCase, ctx: InvocationContext) -> AgentResponse:
        values: dict[str, Any] = {
            "input": case.input,
            "context": case.context,
            "case_id": case.case_id,
            "run_id": ctx.run_id,
            "attempt": ctx.attempt,
            "trace_id": ctx.trace_id,
            "prompt_version": self.parameters.get("prompt_version"),
            "model": self.parameters.get("model"),
            "parameters": self.parameters,
        }
        payload = _render(self.mapping.request, values)
        if not isinstance(payload, dict):
            raise ValidationFailedError("generic_http request template must render to a JSON object")
        resp, elapsed_ms = await self._post(payload)
        return self._parse(resp, ctx, elapsed_ms)

    def _parse(self, resp: Any, ctx: InvocationContext, elapsed_ms: float) -> AgentResponse:
        mapping = self.mapping.response
        if mapping.type == "text":
            output = resp.text
            body: Any = {}
        else:
            try:
                body = resp.json()
            except ValueError as exc:
                raise AgentInvocationError("Agent endpoint returned invalid JSON", invalid_response=True) from exc
            found = _required_path(body, mapping.output or "output", label="output")
            # A tool-calling chat reply has "content": null; that is an empty answer, not "None".
            output = "" if found is None else str(found)

        try:
            tool_calls = self._tool_calls(body, mapping)
            spans = self._spans(body, mapping, ctx)
        except (TypeError, ValueError, AttributeError, ValidationError) as exc:
            raise AgentInvocationError(
                f"Agent endpoint returned an invalid response: {type(exc).__name__}", invalid_response=True
            ) from exc

        return AgentResponse(
            output=output,
            tool_calls=tool_calls,
            spans=spans,
            latency_ms=elapsed_ms,
            reported_latency_ms=_as_float(_path(body, mapping.latency_ms)) if mapping.latency_ms else None,
            input_tokens=_as_int(_path(body, mapping.input_tokens)) if mapping.input_tokens else None,
            output_tokens=_as_int(_path(body, mapping.output_tokens)) if mapping.output_tokens else None,
            cost_usd=_as_float(_path(body, mapping.cost_usd)) if mapping.cost_usd else None,
        )

    def _tool_calls(self, body: Any, mapping: GenericHttpResponseMapping) -> list[ToolCall]:
        if not mapping.tool_calls:
            return []
        items = _path(body, mapping.tool_calls)
        if items is _MISSING or items is None:
            return []
        if not isinstance(items, list):
            raise TypeError("tool_calls path did not resolve to a list")
        calls: list[ToolCall] = []
        for item in items:
            name = _required_path(item, mapping.tool_name, label="tool name")
            arguments = _path(item, mapping.tool_arguments)
            if isinstance(arguments, str):
                try:
                    decoded = json.loads(arguments)
                except json.JSONDecodeError:
                    decoded = {}
                arguments = decoded
            if not isinstance(arguments, dict):
                arguments = {}
            status = _path(item, mapping.tool_status) if mapping.tool_status else "ok"
            calls.append(
                ToolCall(
                    name=str(name),
                    arguments=arguments,
                    status=str(status) if status in ("ok", "error") else "ok",
                )
            )
        return calls

    def _spans(self, body: Any, mapping: GenericHttpResponseMapping, ctx: InvocationContext) -> list[Span]:
        if not mapping.spans:
            return []
        raw = _path(body, mapping.spans)
        if raw is _MISSING or raw is None:
            return []
        if not isinstance(raw, list):
            raise TypeError("spans path did not resolve to a list")
        return [
            Span.model_validate({**span, "trace_id": span.get("trace_id") or ctx.trace_id})
            for span in raw
            if isinstance(span, dict)
        ]
