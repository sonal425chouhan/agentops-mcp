"""HTTP agent endpoint adapter.

For agents with a different JSON shape, use ``adapters.agent.generic_http`` instead.

Contract (JSON over POST):

Request:  {"input": str, "context": {...}, "case_id": str, "run_id": str,
           "attempt": int, "trace_id": str, "parameters": {...}}
Response: {"output": str,
           "tool_calls": [{"name": str, "arguments": {...}, "status": "ok"|"error"}],
           "usage": {"input_tokens": int, "output_tokens": int},   # optional
           "cost_usd": float,                                       # optional
           "latency_ms": float,                  # optional, informational only
           "spans": [<normalized Span>]}                            # optional

Only hosts listed in ``AGENTOPS_ALLOWED_AGENT_HOSTS`` may be called. Headers from
``AGENTOPS_AGENT_HEADERS`` (e.g. ``Authorization``) are sent with every request; they are
never stored or logged, and are refused over plain HTTP to a non-loopback host.
"""

from __future__ import annotations

import time
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from agentops_toolkit.adapters.agent.base import AgentInvocationError, AgentResponse, InvocationContext
from agentops_toolkit.domain.common import ValidationFailedError, is_loopback_host
from agentops_toolkit.domain.evaluation import EvalCase, ToolCall
from agentops_toolkit.domain.traces import Span

MAX_CONCURRENCY = 64  # also the upper bound of RunConfig.concurrency


def check_endpoint_allowed(endpoint: str, allowed_hosts: list[str]) -> None:
    parsed = urlparse(endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValidationFailedError("Agent endpoint must be an http(s) URL.")
    if parsed.hostname not in allowed_hosts:
        raise ValidationFailedError(
            f"Agent host {parsed.hostname!r} is not allowed. Add it to AGENTOPS_ALLOWED_AGENT_HOSTS "
            "to permit outbound calls."
        )


class HttpAgentAdapter:
    name = "http"
    synthetic = False

    def __init__(
        self,
        endpoint: str,
        *,
        allowed_hosts: list[str],
        timeout_seconds: float,
        parameters: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        check_endpoint_allowed(endpoint, allowed_hosts)
        parsed = urlparse(endpoint)
        if headers and parsed.scheme == "http" and not is_loopback_host(parsed.hostname or ""):
            raise ValidationFailedError(
                f"Refusing to send AGENTOPS_AGENT_HEADERS over plain HTTP to {parsed.hostname!r}; use https."
            )
        self.endpoint = endpoint
        self.parameters = parameters or {}
        self._headers = dict(headers or {})
        self._client = client or httpx.AsyncClient(
            # Only the connect phase is bounded here; the evaluation runner bounds the whole call
            # with the run's per-case timeout (RunConfig.timeout_seconds).
            timeout=httpx.Timeout(None, connect=timeout_seconds),
            limits=httpx.Limits(max_connections=MAX_CONCURRENCY, max_keepalive_connections=8),
            follow_redirects=False,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post(self, payload: dict[str, Any]) -> tuple[httpx.Response, float]:
        started = time.perf_counter()
        try:
            resp = await self._client.post(self.endpoint, json=payload, headers=self._headers)
        except httpx.TimeoutException as exc:
            raise AgentInvocationError(f"Agent endpoint timed out ({type(exc).__name__})", timed_out=True) from exc
        except (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError) as exc:
            raise AgentInvocationError(f"Agent endpoint unreachable: {type(exc).__name__}", transient=True) from exc
        except httpx.HTTPError as exc:  # UnsupportedProtocol, LocalProtocolError, decoding errors, ...
            raise AgentInvocationError(f"Agent request failed: {type(exc).__name__}") from exc
        elapsed_ms = (time.perf_counter() - started) * 1000

        if resp.status_code >= 500 or resp.status_code == 429:
            raise AgentInvocationError(f"Agent endpoint returned HTTP {resp.status_code}", transient=True)
        if resp.status_code in (401, 403):
            raise AgentInvocationError(
                f"Agent endpoint returned HTTP {resp.status_code}: check AGENTOPS_AGENT_HEADERS credentials"
            )
        if resp.status_code >= 400:
            raise AgentInvocationError(f"Agent endpoint returned HTTP {resp.status_code}")
        return resp, elapsed_ms

    async def invoke(self, case: EvalCase, ctx: InvocationContext) -> AgentResponse:
        payload = {
            "input": case.input,
            "context": case.context,
            "case_id": case.case_id,
            "run_id": ctx.run_id,
            "attempt": ctx.attempt,
            "trace_id": ctx.trace_id,
            "parameters": self.parameters,
        }
        resp, elapsed_ms = await self._post(payload)

        try:
            body = resp.json()
            usage = body.get("usage") or {}
            # Optional fields may be omitted or explicitly null.
            spans = [
                Span.model_validate({**s, "trace_id": s.get("trace_id") or ctx.trace_id})
                for s in body.get("spans") or []
            ]
            reported = body.get("latency_ms")
            return AgentResponse(
                output=str(body["output"]),
                tool_calls=[ToolCall.model_validate(t) for t in body.get("tool_calls") or []],
                spans=spans,
                # The gate measures latency itself rather than trusting the system under test.
                latency_ms=elapsed_ms,
                reported_latency_ms=float(reported) if reported is not None else None,
                input_tokens=usage.get("input_tokens"),
                output_tokens=usage.get("output_tokens"),
                cost_usd=body.get("cost_usd"),
            )
        except (ValueError, KeyError, TypeError, AttributeError, ValidationError) as exc:
            raise AgentInvocationError(
                f"Agent endpoint returned an invalid response: {type(exc).__name__}", invalid_response=True
            ) from exc
