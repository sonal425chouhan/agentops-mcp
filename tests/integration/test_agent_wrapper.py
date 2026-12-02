"""The reference agent wrapper (examples/agent_wrapper) end to end through the http adapter."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from agentops_toolkit.adapters.agent.base import AgentInvocationError, InvocationContext
from agentops_toolkit.adapters.agent.http import HttpAgentAdapter
from agentops_toolkit.application.container import build_services
from agentops_toolkit.application.evaluation_service import RunEvaluationRequest
from agentops_toolkit.config import PROJECT_ROOT, Settings
from agentops_toolkit.domain.common import ValidationFailedError
from agentops_toolkit.domain.evaluation import AgentRef, EvalCase

WRAPPER_DIR = PROJECT_ROOT / "examples" / "agent_wrapper"
TOKEN = "test-token-123"


def _load_wrapper() -> ModuleType:
    spec = importlib.util.spec_from_file_location("agent_wrapper_server", WRAPPER_DIR / "server.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def wrapper() -> Iterator[tuple[ModuleType, str]]:
    module = _load_wrapper()
    server = module.make_server("127.0.0.1", 0, module.run_rule_based, token=TOKEN)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield module, f"http://127.0.0.1:{server.server_address[1]}/run"
    finally:
        server.shutdown()
        server.server_close()


def _settings(tmp_path: Path, token: str | None) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        dataset_dirs=[WRAPPER_DIR / "datasets"],
        allowed_agent_hosts=["127.0.0.1"],
        agent_headers={"Authorization": SecretStr(f"Bearer {token}")} if token else {},
        log_level="WARNING",
        _env_file=None,  # type: ignore[call-arg]
    )


async def test_rule_based_agent_passes_its_dataset_over_http(wrapper: tuple[ModuleType, str], tmp_path: Path) -> None:
    _, endpoint = wrapper
    services = build_services(_settings(tmp_path, TOKEN))
    run = await services.evaluation.run(
        RunEvaluationRequest(dataset_id="assistant-v1", agent=AgentRef(adapter="http", endpoint=endpoint))
    )
    assert run.status == "completed"
    assert run.aggregate.task_success_rate == 1.0 and run.aggregate.tool_call_correctness_rate == 1.0
    # The wrapper's spans become analyzable traces linked to the run.
    trace_id = run.cases[0].attempts[0].trace_id
    assert trace_id is not None
    analysis = services.traces.analyze(trace_id)
    assert analysis.tool_sequence == ["calculate"] and analysis.data_quality == []
    # The auth header is never persisted.
    for path in (tmp_path / "data").rglob("*.json"):
        assert TOKEN not in path.read_text()


async def test_missing_or_wrong_token_fails_cases_with_a_clear_error(
    wrapper: tuple[ModuleType, str], tmp_path: Path
) -> None:
    _, endpoint = wrapper
    services = build_services(_settings(tmp_path, "wrong"))
    run = await services.evaluation.run(
        RunEvaluationRequest(dataset_id="assistant-v1", agent=AgentRef(adapter="http", endpoint=endpoint))
    )
    assert run.status == "failed"
    error = run.cases[0].attempts[0].error or ""
    assert "401" in error and "AGENTOPS_AGENT_HEADERS" in error


def test_wrapper_tools_record_errors_instead_of_raising(wrapper: tuple[ModuleType, str]) -> None:
    module, _ = wrapper
    rec = module.ToolRecorder(trace_id="ab" * 16)
    assert rec.call("calculate", {"expression": "__import__('os')"})["error"]
    assert rec.call("get_weather", {"city": "Atlantis"})["error"]
    assert rec.call("no_such_tool", {})["error"]
    assert [c["status"] for c in rec.tool_calls] == ["error", "error", "error"]
    assert all(s["status"] == "error" for s in rec.spans)


def test_ollama_backend_tool_loop(wrapper: tuple[ModuleType, str], monkeypatch: pytest.MonkeyPatch) -> None:
    """The LLM loop executes requested tools, feeds results back and returns the final answer."""
    module, _ = wrapper
    replies = iter(
        [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
                },
                "prompt_eval_count": 10,
                "eval_count": 5,
            },
            {
                "message": {"role": "assistant", "content": "It is 18 °C in Paris."},
                "prompt_eval_count": 20,
                "eval_count": 7,
            },
        ]
    )
    sent: list[dict[str, Any]] = []

    class FakeResponse:
        def __init__(self, data: dict[str, Any]) -> None:
            self.data = data

        def read(self) -> bytes:
            return json.dumps(self.data).encode()

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    def fake_urlopen(req: Any, timeout: float) -> FakeResponse:
        sent.append(json.loads(req.data))
        return FakeResponse(next(replies))

    monkeypatch.setattr(module.urllib.request, "urlopen", fake_urlopen)
    rec = module.ToolRecorder(trace_id="ab" * 16)
    result = module.run_ollama("Weather in Paris?", rec, model="qwen3:1.7b", base_url="http://localhost:11434")
    assert result.output == "It is 18 °C in Paris." and (result.input_tokens, result.output_tokens) == (30, 12)
    assert [c["name"] for c in rec.tool_calls] == ["get_weather"]
    assert sent[1]["messages"][-1]["role"] == "tool" and "18" in sent[1]["messages"][-1]["content"]


# --------------------------------------------------------------------------- auth headers in the adapter


async def test_adapter_sends_configured_headers() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return httpx.Response(200, json={"output": "ok"})

    adapter = HttpAgentAdapter(
        "https://agent.example/run",
        allowed_hosts=["agent.example"],
        timeout_seconds=1,
        headers={"Authorization": "Bearer s3cret", "X-Tenant": "demo"},
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    case = EvalCase(case_id="c1", input="hi")
    await adapter.invoke(case, InvocationContext(run_id="r", case_id="c1", attempt=0, trace_id="t"))
    assert seen["authorization"] == "Bearer s3cret" and seen["x-tenant"] == "demo"


def test_headers_refused_over_plain_http_to_remote_host() -> None:
    with pytest.raises(ValidationFailedError, match="plain HTTP"):
        HttpAgentAdapter(
            "http://agent.example/run",
            allowed_hosts=["agent.example"],
            timeout_seconds=1,
            headers={"Authorization": "Bearer x"},
        )
    HttpAgentAdapter(
        "http://127.0.0.1:8085/run",
        allowed_hosts=["127.0.0.1"],
        timeout_seconds=1,
        headers={"Authorization": "Bearer x"},
    )


async def test_auth_failure_message_points_to_settings() -> None:
    adapter = HttpAgentAdapter(
        "https://agent.example/run",
        allowed_hosts=["agent.example"],
        timeout_seconds=1,
        client=httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(403))),
    )
    with pytest.raises(AgentInvocationError, match="AGENTOPS_AGENT_HEADERS"):
        await adapter.invoke(
            EvalCase(case_id="c", input="x"), InvocationContext(run_id="r", case_id="c", attempt=0, trace_id="t")
        )
