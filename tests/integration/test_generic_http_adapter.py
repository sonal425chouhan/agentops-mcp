from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from agentops_toolkit.adapters.agent.base import AgentInvocationError, InvocationContext
from agentops_toolkit.adapters.agent.generic_http import GenericHttpAdapter, GenericHttpMapping, resolve_mapping
from agentops_toolkit.application.container import Services
from agentops_toolkit.application.evaluation_service import EvaluationService, RunEvaluationRequest
from agentops_toolkit.config import Settings
from agentops_toolkit.domain.common import ValidationFailedError
from agentops_toolkit.domain.evaluation import AgentRef, EvalCase

CASE = EvalCase(case_id="c1", input="hello", context={"topic": "solar"})
CTX = InvocationContext(run_id="r1", case_id="c1", attempt=0, trace_id="t1")


def make_adapter(
    handler: Callable[[httpx.Request], httpx.Response],
    mapping: dict[str, Any],
    *,
    parameters: dict[str, Any] | None = None,
) -> GenericHttpAdapter:
    return GenericHttpAdapter(
        "http://agent.local/run",
        allowed_hosts=["agent.local"],
        timeout_seconds=1,
        mapping=resolve_mapping(mapping),
        parameters=parameters or {},
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def test_resolve_mapping_presets_and_validation() -> None:
    fastapi = resolve_mapping({"preset": "fastapi_chat"})
    assert fastapi.request == {"message": "{{input}}"}
    assert fastapi.response.output == "response"

    openai = resolve_mapping({"preset": "openai_chat"})
    assert openai.response.tool_name == "function.name"
    assert openai.response.output == "choices.0.message.content"

    override = resolve_mapping({"preset": "fastapi_chat", "response": {"output": "answer"}})
    assert override.response.output == "answer"
    assert isinstance(override, GenericHttpMapping)

    with pytest.raises(ValidationFailedError, match="Unknown generic_http preset"):
        resolve_mapping({"preset": "nope"})
    with pytest.raises(ValidationFailedError, match="Unknown generic_http parameter"):
        resolve_mapping({"typo": 1})


async def test_generic_adapter_fastapi_preset_sends_message_and_reads_response() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"response": "report"})

    response = await make_adapter(handler, {"preset": "fastapi_chat"}).invoke(CASE, CTX)
    assert seen == {"message": "hello"}
    assert response.output == "report"
    assert response.tool_calls == []


async def test_generic_adapter_openai_preset_maps_nested_tool_calls() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "done",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "search_web",
                                        "arguments": '{"query": "solar"}',
                                    }
                                }
                            ],
                        }
                    }
                ]
            },
        )

    adapter = make_adapter(
        handler,
        {"preset": "openai_chat"},
        parameters={"model": "gpt-test", "prompt_version": "v2"},
    )
    response = await adapter.invoke(CASE, CTX)
    assert seen["model"] == "gpt-test"
    assert seen["messages"][0]["content"] == "hello"
    assert response.output == "done"
    assert response.tool_calls[0].name == "search_web"
    assert response.tool_calls[0].arguments == {"query": "solar"}


async def test_generic_adapter_ollama_preset_reads_token_usage() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {"content": "facts"},
                "prompt_eval_count": 12,
                "eval_count": 7,
            },
        )

    response = await make_adapter(handler, {"preset": "ollama_chat"}).invoke(CASE, CTX)
    assert response.output == "facts"
    assert response.input_tokens == 12
    assert response.output_tokens == 7


async def test_generic_adapter_custom_mapping_renders_placeholders() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"result": {"text": "ok", "tools": [{"tool": "lookup", "args": {"id": 1}}]}})

    mapping = {
        "request": {
            "query": "{{input}}",
            "topic": "{{context.topic}}",
            "label": "case-{{case_id}}",
            "trace": "{{trace_id}}",
            "model": "{{parameters.model}}",
        },
        "response": {
            "output": "result.text",
            "tool_calls": "result.tools",
            "tool_name": "tool",
            "tool_arguments": "args",
        },
    }
    adapter = make_adapter(handler, mapping, parameters={"model": "m1"})
    response = await adapter.invoke(CASE, CTX)
    assert seen == {
        "query": "hello",
        "topic": "solar",
        "label": "case-c1",
        "trace": "t1",
        "model": "m1",
    }
    assert response.output == "ok"
    assert response.tool_calls[0].name == "lookup"
    assert response.tool_calls[0].arguments == {"id": 1}


async def test_generic_adapter_text_only_preset_uses_raw_body() -> None:
    adapter = make_adapter(lambda _r: httpx.Response(200, text="plain report"), {"preset": "text_only"})
    response = await adapter.invoke(CASE, CTX)
    assert response.output == "plain report"


async def test_generic_adapter_reports_missing_output_as_invalid_response() -> None:
    adapter = make_adapter(lambda _r: httpx.Response(200, json={"answer": "hi"}), {"preset": "fastapi_chat"})
    with pytest.raises(AgentInvocationError) as exc:
        await adapter.invoke(CASE, CTX)
    assert exc.value.invalid_response


def test_unknown_placeholder_is_rejected_before_any_case_runs() -> None:
    with pytest.raises(ValidationFailedError, match="Unknown placeholder"):
        resolve_mapping({"request": {"prompt": "{{inptu}}"}})
    with pytest.raises(ValidationFailedError, match="cannot index"):
        resolve_mapping({"request": {"prompt": "{{input.text}}"}})


async def test_typo_in_template_is_an_input_error_and_stores_no_run(settings: Settings, services: Services) -> None:
    settings = settings.model_copy(update={"allowed_agent_hosts": ["agent.local"]})
    svc = EvaluationService(settings, services.store, services.datasets)
    request = RunEvaluationRequest(
        inline_cases=[CASE],
        agent=AgentRef(
            adapter="generic_http", endpoint="http://agent.local/run", parameters={"request": {"q": "{{inptu}}"}}
        ),
    )
    with pytest.raises(ValidationFailedError, match="Unknown placeholder"):
        await svc.run(request)
    assert services.store.list_ids("runs") == []


async def test_missing_context_value_fails_only_that_case_with_a_clear_error() -> None:
    sent: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        return httpx.Response(200, json={"output": "ok"})

    adapter = make_adapter(handler, {"request": {"q": "user {{context.user_id}} asks {{input}}"}})
    with pytest.raises(AgentInvocationError, match=r"context.user_id.*case 'c1'"):
        await adapter.invoke(CASE, CTX)
    assert sent == []  # nothing like "<object object at ...>" reaches the agent


async def test_openai_tool_call_reply_with_null_content_is_an_empty_answer() -> None:
    body = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [{"function": {"name": "lookup", "arguments": '{"id": 1}'}}],
                }
            }
        ]
    }
    adapter = make_adapter(lambda _r: httpx.Response(200, json=body), {"preset": "openai_chat"})
    response = await adapter.invoke(CASE, CTX)
    assert response.output == ""
    assert [t.name for t in response.tool_calls] == ["lookup"]


async def test_custom_parameters_render_and_missing_ones_are_rejected_up_front() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"output": "ok"})

    mapping = resolve_mapping(
        {"request": {"q": "{{input}}", "tenant": "{{parameters.tenant}}"}, "parameters": {"tenant": "acme"}}
    )
    adapter = make_adapter(handler, {"request": mapping.request}, parameters=mapping.parameters)
    await adapter.invoke(CASE, CTX)
    assert seen == {"q": "hello", "tenant": "acme"}
    with pytest.raises(ValidationFailedError, match=r"parameters\.tenant"):
        make_adapter(handler, {"request": mapping.request})


async def test_generic_adapter_refuses_unlisted_hosts() -> None:
    with pytest.raises(ValidationFailedError, match="not allowed"):
        GenericHttpAdapter(
            "http://evil.example/run",
            allowed_hosts=["agent.local"],
            timeout_seconds=1,
            mapping=resolve_mapping({"preset": "fastapi_chat"}),
        )


def test_factory_builds_generic_adapter(settings: Settings, services: Services) -> None:
    settings = settings.model_copy(update={"allowed_agent_hosts": ["agent.local"]})
    svc = EvaluationService(settings, services.store, services.datasets)
    adapter = svc._default_agent(
        AgentRef(
            adapter="generic_http",
            endpoint="http://agent.local/run",
            parameters={"preset": "fastapi_chat"},
            model="m1",
        )
    )
    assert isinstance(adapter, GenericHttpAdapter)
    assert adapter.mapping.response.output == "response"
    assert adapter.parameters["model"] == "m1"


def test_factory_passes_custom_parameters(settings: Settings, services: Services) -> None:
    settings = settings.model_copy(update={"allowed_agent_hosts": ["agent.local"]})
    svc = EvaluationService(settings, services.store, services.datasets)
    adapter = svc._default_agent(
        AgentRef(
            adapter="generic_http",
            endpoint="http://agent.local/run",
            parameters={"request": {"t": "{{parameters.tenant}}"}, "parameters": {"tenant": "acme"}},
        )
    )
    assert isinstance(adapter, GenericHttpAdapter)
    assert adapter.parameters["tenant"] == "acme"
