"""Builds agent adapters and judges from settings and an ``AgentRef``.

Kept apart from ``EvaluationService`` so the service only orchestrates; tests inject their
own factories instead.
"""

from __future__ import annotations

from urllib.parse import urlparse

from agentops_toolkit.adapters.agent.base import AgentAdapter
from agentops_toolkit.adapters.agent.generic_http import GenericHttpAdapter, resolve_mapping
from agentops_toolkit.adapters.agent.http import HttpAgentAdapter
from agentops_toolkit.adapters.agent.sample_support import SampleSupportAgent
from agentops_toolkit.adapters.llm_judge.base import DeterministicKeywordJudge, Judge, LiteLLMJudge, OllamaJudge
from agentops_toolkit.config import DEFAULT_OLLAMA_JUDGE_MODEL, Settings
from agentops_toolkit.domain.common import ValidationFailedError
from agentops_toolkit.domain.evaluation import AgentRef


def build_agent(settings: Settings, ref: AgentRef) -> AgentAdapter:
    if ref.adapter == "sample_support":
        return SampleSupportAgent(ref.prompt_version or "v1")
    if ref.endpoint is None:  # AgentRef validation already requires it; keep the type checker honest
        raise ValidationFailedError(f"endpoint is required for the {ref.adapter} adapter")
    if ref.adapter == "generic_http":
        mapping = resolve_mapping(ref.parameters)
        return GenericHttpAdapter(
            ref.endpoint,
            allowed_hosts=settings.allowed_agent_hosts,
            timeout_seconds=settings.case_timeout_seconds,
            mapping=mapping,
            parameters={**mapping.parameters, "prompt_version": ref.prompt_version, "model": ref.model},
            headers=agent_headers_for(settings, ref.endpoint),
        )
    return HttpAgentAdapter(
        ref.endpoint,
        allowed_hosts=settings.allowed_agent_hosts,
        timeout_seconds=settings.case_timeout_seconds,
        parameters={**ref.parameters, "prompt_version": ref.prompt_version, "model": ref.model},
        headers=agent_headers_for(settings, ref.endpoint),
    )


def build_judge(settings: Settings, mode: str) -> Judge | None:
    if mode == "none":
        return None
    if mode != "llm":
        return DeterministicKeywordJudge()
    key = settings.judge_api_key.get_secret_value() if settings.judge_api_key else None
    if settings.judge_provider == "ollama":
        return OllamaJudge(
            settings.judge_model or DEFAULT_OLLAMA_JUDGE_MODEL,
            base_url=settings.judge_base_url,
            api_key=key,
            timeout_seconds=settings.judge_timeout_seconds,
        )
    if not settings.judge_model:
        raise ValidationFailedError("judge='llm' with AGENTOPS_JUDGE_PROVIDER=litellm requires AGENTOPS_JUDGE_MODEL.")
    return LiteLLMJudge(settings.judge_model, api_key=key)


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
