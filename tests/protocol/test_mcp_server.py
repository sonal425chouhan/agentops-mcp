from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import Client, StdioServerParameters

from agentops_toolkit.application.container import Services
from agentops_toolkit.config import SAMPLES_DIR
from agentops_toolkit.mcp.server import build_server

pytestmark = pytest.mark.protocol

EXPECTED_TOOLS = {
    "run_agent_evaluation",
    "compare_evaluation_runs",
    "inspect_failed_cases",
    "ingest_otlp_traces",
    "analyze_agent_trace",
    "compare_agent_traces",
    "identify_failure_chain",
    "capture_agent_baseline",
    "detect_agent_regressions",
    "generate_release_assessment",
    "list_artifacts",
    "export_report",
}
EXPECTED_TEMPLATES = {
    "evaluation://datasets/{dataset_id}",
    "evaluation://reports/{run_id}",
    "trace://summaries/{trace_id}",
    "trace://timelines/{trace_id}",
    "trace://dependencies/{trace_id}",
    "regression://baselines/{baseline_id}",
    "regression://reports/{assessment_id}",
}


def structured(result: Any) -> dict[str, Any]:
    assert not result.is_error, result.content
    data = result.structured_content
    if isinstance(data, dict) and set(data) == {"result"}:
        data = data["result"]
    assert isinstance(data, dict)
    return data


async def test_discovery(services: Services) -> None:
    async with Client(build_server(services)) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) >= EXPECTED_TOOLS
        assert tools["analyze_agent_trace"].annotations.read_only_hint is True
        assert tools["run_agent_evaluation"].output_schema is not None
        assert "agent_parameters" in tools["run_agent_evaluation"].input_schema["properties"]
        assert "generic_http" in str(tools["run_agent_evaluation"].input_schema["properties"]["agent_adapter"])
        templates = {t.uri_template for t in (await client.list_resource_templates()).resource_templates}
        assert templates >= EXPECTED_TEMPLATES
        resources = {str(r.uri) for r in (await client.list_resources()).resources}
        assert "agentops://info" in resources
        info = json.loads((await client.read_resource("agentops://info")).contents[0].text)
        assert info["llm_judge"]["provider"] == "ollama" and info["llm_judge"]["model"] == "qwen3:1.7b"
        prompts = {p.name for p in (await client.list_prompts()).prompts}
        assert {"generate_evaluation_rubric", "investigate_evaluation_run"} <= prompts


async def test_full_workflow_over_mcp(services: Services) -> None:
    async with Client(build_server(services)) as client:
        a = structured(
            await client.call_tool("run_agent_evaluation", {"dataset_id": "support-v1", "prompt_version": "v1"})
        )
        assert a["aggregate"]["case_count"] == 50 and a["report_uri"].startswith("evaluation://reports/")
        b = structured(
            await client.call_tool("run_agent_evaluation", {"dataset_id": "support-v1", "prompt_version": "v3-faulty"})
        )
        cmp = structured(
            await client.call_tool("compare_evaluation_runs", {"run_a_id": a["run_id"], "run_b_id": b["run_id"]})
        )
        assert cmp["broken_cases"] == 10

        failed = structured(
            await client.call_tool("inspect_failed_cases", {"run_id": b["run_id"], "limit": 1, "tag": "refund"})
        )
        trace_uri = failed["cases"][0]["trace_resources"][0]
        trace_id = trace_uri.rsplit("/", 1)[1]
        analysis = structured(await client.call_tool("analyze_agent_trace", {"trace_id": trace_id}))
        assert "create_ticket" in analysis["tool_sequence"]

        summary = await client.read_resource(trace_uri)
        assert json.loads(summary.contents[0].text)["trace_id"] == trace_id

        base = structured(await client.call_tool("capture_agent_baseline", {"run_id": a["run_id"]}))
        reg = structured(
            await client.call_tool(
                "detect_agent_regressions", {"baseline_id": base["baseline_id"], "candidate_run_id": b["run_id"]}
            )
        )
        assessment = structured(await client.call_tool("generate_release_assessment", {"report_id": reg["report_id"]}))
        assert assessment["decision"] == "block"

        report = await client.read_resource(f"regression://reports/{assessment['assessment_id']}")
        body = json.loads(report.contents[0].text)
        assert body["assessment"]["decision"] == "block"
        assert body["regression_report"]["report_id"] == reg["report_id"]

        export = structured(
            await client.call_tool("export_report", {"kind": "regression", "artifact_id": assessment["assessment_id"]})
        )
        assert "Release decision: **BLOCK**" in export["markdown"]
        assert Path(export["files"]["json"]).exists()  # noqa: ASYNC240


async def test_ingest_and_trace_resources(services: Services) -> None:
    payload = json.loads((SAMPLES_DIR / "traces/slow-refund.otlp.json").read_text())
    async with Client(build_server(services)) as client:
        ing = structured(await client.call_tool("ingest_otlp_traces", {"otlp_payload": payload, "synthetic": True}))
        tid = ing["trace_ids"][0]
        timeline = json.loads((await client.read_resource(f"trace://timelines/{tid}")).contents[0].text)
        assert timeline[0]["name"] == "support_agent.handle"
        deps = json.loads((await client.read_resource(f"trace://dependencies/{tid}")).contents[0].text)
        assert any(d["target"] == "lookup_order" and d["calls"] == 3 for d in deps)


async def test_invalid_calls_return_tool_errors(services: Services) -> None:
    async with Client(build_server(services)) as client:
        missing = await client.call_tool("analyze_agent_trace", {"trace_id": "does-not-exist"})
        assert missing.is_error and "[not_found]" in missing.content[0].text

        traversal = await client.call_tool("analyze_agent_trace", {"trace_id": "../../etc/passwd"})
        assert traversal.is_error and "[validation_failed]" in traversal.content[0].text

        both = await client.call_tool("run_agent_evaluation", {})
        assert both.is_error and "exactly one" in both.content[0].text

        bad_type = await client.call_tool("inspect_failed_cases", {"run_id": "x", "limit": 1000})
        assert bad_type.is_error

        http = await client.call_tool(
            "run_agent_evaluation",
            {"dataset_id": "support-v1", "agent_adapter": "http", "endpoint": "http://evil.example/x"},
        )
        assert http.is_error and "not allowed" in http.content[0].text


async def test_unknown_resource_is_not_found(services: Services) -> None:
    from mcp import MCPError

    async with Client(build_server(services)) as client:
        with pytest.raises(MCPError):
            await client.read_resource("evaluation://reports/nope")


async def test_prompt_rendering(services: Services) -> None:
    async with Client(build_server(services)) as client:
        p = await client.get_prompt("generate_evaluation_rubric", {"task_goal": "resolve refunds"})
        assert "resolve refunds" in p.messages[0].content.text


async def test_stdio_transport_starts(tmp_path: Path) -> None:
    env = {**os.environ, "AGENTOPS_DATA_DIR": str(tmp_path), "AGENTOPS_LOG_LEVEL": "INFO"}
    params = StdioServerParameters(command=sys.executable, args=["-m", "agentops_toolkit.cli", "serve"], env=env)
    async with Client(params) as client:
        tools = (await client.list_tools()).tools
        assert {t.name for t in tools} >= EXPECTED_TOOLS
        r = await client.call_tool("list_artifacts", {"kind": "datasets"})
        assert "support-v1" in structured(r)["ids"]


async def _raw_stdio_session(command: list[str], env: dict[str, str], requests: list[dict[str, Any]]) -> list[str]:
    """Speak raw JSON-RPC over STDIO and return every stdout line.

    The SDK client silently skips unparseable stdout lines, so it cannot detect stdout pollution;
    this helper sees exactly what a strict client would.
    """
    proc = await asyncio.create_subprocess_exec(
        *command,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None
    lines: list[str] = []
    pending = {r["id"] for r in requests if "id" in r}
    try:
        for message in requests:
            proc.stdin.write((json.dumps(message) + "\n").encode())
            await proc.stdin.drain()
            if "id" not in message:
                continue
            while message["id"] in pending:
                raw = await asyncio.wait_for(proc.stdout.readline(), timeout=60)
                if not raw:
                    return lines
                line = raw.decode().rstrip("\n")
                lines.append(line)
                try:
                    pending.discard(json.loads(line).get("id"))
                except (json.JSONDecodeError, AttributeError):
                    continue
    finally:
        proc.stdin.close()
        try:
            # Drain to EOF: buffered stray output is only flushed when the server exits.
            rest = await asyncio.wait_for(proc.stdout.read(), timeout=15)
            lines.extend(line for line in rest.decode().splitlines() if line)
            await asyncio.wait_for(proc.wait(), timeout=10)
        except TimeoutError:
            proc.kill()
    return lines


def _session_requests() -> list[dict[str, Any]]:
    from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS

    payload = json.loads((SAMPLES_DIR / "traces/failing-order-lookup.otlp.json").read_text())

    def call(i: int, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": name, "arguments": args}}

    return [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": HANDSHAKE_PROTOCOL_VERSIONS[-1],
                "capabilities": {},
                "clientInfo": {"name": "stdout-check", "version": "0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        # Exercise code paths that log: evaluation, ingest, analysis, and an error path.
        call(2, "run_agent_evaluation", {"dataset_id": "support-v1", "prompt_version": "v2"}),
        call(3, "ingest_otlp_traces", {"otlp_payload": payload, "synthetic": True}),
        call(4, "identify_failure_chain", {"trace_id": "5107a11c0ffee0000000000000000003"}),
        call(5, "analyze_agent_trace", {"trace_id": "does-not-exist"}),
    ]


def _non_protocol_lines(lines: list[str]) -> list[str]:
    bad = []
    for line in lines:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            bad.append(line)
            continue
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            bad.append(line)
    return bad


async def test_stdio_stdout_carries_only_json_rpc(tmp_path: Path) -> None:
    env = {**os.environ, "AGENTOPS_DATA_DIR": str(tmp_path), "AGENTOPS_LOG_LEVEL": "DEBUG"}
    lines = await _raw_stdio_session([sys.executable, "-m", "agentops_toolkit.cli", "serve"], env, _session_requests())
    responses = {json.loads(line).get("id") for line in lines if not _non_protocol_lines([line])}
    assert {1, 2, 3, 4, 5} <= responses, lines
    assert _non_protocol_lines(lines) == []


async def test_stdout_check_detects_pollution(tmp_path: Path) -> None:
    """Guard the guard: a server that prints one stray line must fail the check above."""
    env = {**os.environ, "AGENTOPS_DATA_DIR": str(tmp_path), "AGENTOPS_LOG_LEVEL": "WARNING"}
    script = "print('stray line'); from agentops_toolkit.cli import main; main(['serve'])"
    lines = await _raw_stdio_session([sys.executable, "-c", script], env, _session_requests()[:2])
    assert _non_protocol_lines(lines) == ["stray line"]


async def test_evaluation_reports_progress_per_case(services: Services) -> None:
    updates: list[tuple[float, float | None, str | None]] = []

    async def on_progress(progress: float, total: float | None, message: str | None) -> None:
        updates.append((progress, total, message))

    async with Client(build_server(services)) as client:
        result = await client.call_tool(
            "run_agent_evaluation", {"dataset_id": "support-v1"}, progress_callback=on_progress
        )
        assert not result.is_error
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert "ctx" not in tools["run_agent_evaluation"].input_schema.get("properties", {})
    assert len(updates) == 50
    assert updates[-1][:2] == (50, 50)
    assert all(msg and msg.startswith("case ") for _, _, msg in updates)
