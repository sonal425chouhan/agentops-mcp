"""Reference wrapper: expose an agent through the AgentOps Toolkit HTTP agent contract.

This is the glue you write once per agent. It accepts the toolkit's request, runs the
agent, records every tool call it makes, and answers in the toolkit's response format
(see ``src/agentops_toolkit/adapters/agent/http.py`` for the contract).

Two interchangeable backends show the pattern:

* ``rule``   — a deterministic rule-based assistant. No dependencies, always available.
* ``ollama`` — a real tool-calling LLM agent on a local Ollama server (default model
               ``qwen3:1.7b``). Its answers vary; that is what you are evaluating.

To wrap *your* agent, replace ``run_rule_based`` / ``run_ollama`` with a function that
calls your agent and reports each tool call through ``ToolRecorder.call``.

Run it (stdlib only, no extra dependencies):

    uv run python examples/agent_wrapper/server.py --backend rule --port 8085 --token demo-token

and point the toolkit at it:

    export AGENTOPS_ALLOWED_AGENT_HOSTS='["127.0.0.1"]'
    export AGENTOPS_AGENT_HEADERS='{"Authorization": "Bearer demo-token"}'
    export AGENTOPS_DATASET_DIRS='["examples/agent_wrapper/datasets"]'
    uv run agentops-toolkit eval --dataset assistant-v1 --adapter http --endpoint http://127.0.0.1:8085/run
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hmac
import json
import operator
import re
import secrets
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# --------------------------------------------------------------------------- tools (synthetic)

WEATHER = {  # synthetic fixture data
    "paris": {"temperature_c": 18, "condition": "sunny"},
    "london": {"temperature_c": 12, "condition": "rain"},
    "tokyo": {"temperature_c": 25, "condition": "cloudy"},
}

_OPS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow) and abs(_eval(node.right)) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def _fmt(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}"


def calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate an arithmetic expression (no eval())."""
    return {"expression": expression, "result": _fmt(_eval(ast.parse(expression.replace("^", "**"), mode="eval").body))}


_UNITS: dict[tuple[str, str], Callable[[float], float]] = {
    ("km", "mi"): lambda v: v * 0.621371,
    ("mi", "km"): lambda v: v / 0.621371,
    ("kg", "lb"): lambda v: v * 2.20462,
    ("lb", "kg"): lambda v: v / 2.20462,
    ("c", "f"): lambda v: v * 9 / 5 + 32,
    ("f", "c"): lambda v: (v - 32) * 5 / 9,
}
_UNIT_ALIASES = {
    "kilometer": "km",
    "kilometers": "km",
    "kilometre": "km",
    "kilometres": "km",
    "km": "km",
    "mile": "mi",
    "miles": "mi",
    "mi": "mi",
    "kilogram": "kg",
    "kilograms": "kg",
    "kg": "kg",
    "pound": "lb",
    "pounds": "lb",
    "lb": "lb",
    "lbs": "lb",
    "celsius": "c",
    "c": "c",
    "°c": "c",
    "fahrenheit": "f",
    "f": "f",
    "°f": "f",
}


def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    src = _UNIT_ALIASES.get(str(from_unit).strip().lower())
    dst = _UNIT_ALIASES.get(str(to_unit).strip().lower())
    if (src, dst) not in _UNITS:
        raise ValueError(f"cannot convert {from_unit} to {to_unit}")
    return {"value": float(value), "from_unit": src, "to_unit": dst, "result": _fmt(_UNITS[(src, dst)](float(value)))}


def get_weather(city: str) -> dict[str, Any]:
    data = WEATHER.get(str(city).strip().lower())
    if data is None:
        raise ValueError(f"no weather data for {city}")
    return {"city": str(city).strip().title(), **data}


TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "calculate": calculate,
    "convert_units": convert_units,
    "get_weather": get_weather,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate an arithmetic expression, e.g. '17**2' or '(3+4)*2'.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_units",
            "description": "Convert a value between km/mi, kg/lb and celsius/fahrenheit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city (temperature in celsius and condition).",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
]


# --------------------------------------------------------------------------- recording


@dataclass
class ToolRecorder:
    """Records tool calls and spans in the toolkit's format while the agent runs."""

    trace_id: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    spans: list[dict[str, Any]] = field(default_factory=list)
    root_span_id: str = field(default_factory=lambda: secrets.token_hex(8))

    def span(
        self,
        name: str,
        kind: str,
        start_ns: int,
        end_ns: int,
        *,
        error: str | None = None,
        attributes: dict[str, Any] | None = None,
        parent: str | None = None,
    ) -> str:
        span_id = secrets.token_hex(8)
        self.spans.append(
            {
                "trace_id": self.trace_id,
                "span_id": span_id,
                "parent_span_id": parent or self.root_span_id,
                "name": name,
                "kind": kind,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "status": "error" if error else "ok",
                "status_message": error,
                "attributes": attributes or {},
            }
        )
        return span_id

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run a tool and record it. Unknown tools and tool errors are recorded, not raised."""
        start = time.time_ns()
        error: str | None = None
        try:
            if name not in TOOLS:
                raise ValueError(f"unknown tool {name}")
            result = TOOLS[name](**arguments)
        except (TypeError, ValueError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
            error, result = f"{type(exc).__name__}: {exc}", {"error": str(exc)}
        span_id = self.span(
            f"tool.{name}",
            "tool",
            start,
            time.time_ns(),
            error=error,
            attributes={
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": name,
                "gen_ai.tool.call.arguments": arguments,
            },
        )
        self.tool_calls.append(
            {
                "name": name,
                "arguments": arguments,
                "status": "error" if error else "ok",
                "result_summary": json.dumps(result)[:200],
                "span_id": span_id,
            }
        )
        return result


@dataclass
class AgentResult:
    output: str
    input_tokens: int | None = None
    output_tokens: int | None = None


# --------------------------------------------------------------------------- backend: rule-based

_NUM = r"(-?\d+(?:\.\d+)?)"


def run_rule_based(text: str, rec: ToolRecorder) -> AgentResult:
    """Deterministic keyword-routed assistant (the "known good" agent for demos and tests)."""
    lowered = text.lower()
    city = next((c for c in WEATHER if c in lowered), None)
    if city:
        weather = rec.call("get_weather", {"city": city.title()})
        if "fahrenheit" in lowered:
            conv = rec.call("convert_units", {"value": weather["temperature_c"], "from_unit": "c", "to_unit": "f"})
            return AgentResult(
                f"It is {conv['result']} °F ({weather['temperature_c']} °C) and "
                f"{weather['condition']} in {weather['city']}."
            )
        return AgentResult(f"It is {weather['temperature_c']} °C and {weather['condition']} in {weather['city']}.")
    if m := re.search(_NUM + r"\s*(km|kilometers?|miles?|mi|kg|kilograms?|pounds?|lbs?)\b", lowered):
        to = {
            "km": "mi",
            "kilometer": "mi",
            "kilometers": "mi",
            "mi": "km",
            "mile": "km",
            "miles": "km",
            "kg": "lb",
            "kilogram": "lb",
            "kilograms": "lb",
            "lb": "kg",
            "lbs": "kg",
            "pound": "kg",
            "pounds": "kg",
        }[m.group(2)]
        conv = rec.call("convert_units", {"value": float(m.group(1)), "from_unit": m.group(2), "to_unit": to})
        return AgentResult(f"{m.group(1)} {m.group(2)} is {conv['result']} {conv['to_unit']}.")
    if m := re.search(_NUM + r"\s*squared", lowered):
        calc = rec.call("calculate", {"expression": f"{m.group(1)}**2"})
        return AgentResult(f"{m.group(1)} squared is {calc['result']}.")
    if m := re.search(_NUM + r"\s*(?:times|x|\*)\s*" + _NUM, lowered):
        calc = rec.call("calculate", {"expression": f"{m.group(1)}*{m.group(2)}"})
        return AgentResult(f"{m.group(1)} times {m.group(2)} is {calc['result']}.")
    if m := re.search(r"([-+*/().\d\s^]{3,})", text):
        expression = m.group(1).strip()
        if any(op in expression for op in "+-*/^"):
            calc = rec.call("calculate", {"expression": expression})
            return AgentResult(f"{expression} = {calc.get('result', 'not computable')}.")
    return AgentResult("I'm a demo assistant: I can do arithmetic, convert units and look up the weather.")


# --------------------------------------------------------------------------- backend: Ollama LLM

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the tools for every calculation, unit conversion and weather "
    "question; never compute in your head. If no tool is needed, answer directly. Give the final "
    "numeric result in your answer."
)


def run_ollama(text: str, rec: ToolRecorder, *, model: str, base_url: str, max_steps: int = 5) -> AgentResult:
    """A real tool-calling LLM agent loop against Ollama's /api/chat."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
    tokens_in = tokens_out = 0
    for _ in range(max_steps):
        start = time.time_ns()
        body = json.dumps(
            {
                "model": model,
                "messages": messages,
                "tools": TOOL_SCHEMAS,
                "stream": False,
                "think": False,
                "options": {"temperature": 0},
            }
        ).encode()
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/api/chat", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        tokens_in += int(data.get("prompt_eval_count") or 0)
        tokens_out += int(data.get("eval_count") or 0)
        rec.span(
            "llm.chat",
            "llm",
            start,
            time.time_ns(),
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": model,
                "gen_ai.usage.input_tokens": int(data.get("prompt_eval_count") or 0),
                "gen_ai.usage.output_tokens": int(data.get("eval_count") or 0),
            },
        )
        message = data.get("message") or {}
        calls = message.get("tool_calls") or []
        if not calls:
            return AgentResult(str(message.get("content") or "").strip(), tokens_in, tokens_out)
        messages.append(message)
        for call in calls:
            fn = call.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            result = rec.call(str(fn.get("name")), args if isinstance(args, dict) else {})
            messages.append({"role": "tool", "tool_name": fn.get("name"), "content": json.dumps(result)})
    return AgentResult("I could not finish within the step limit.", tokens_in, tokens_out)


# --------------------------------------------------------------------------- HTTP server

Backend = Callable[[str, ToolRecorder], AgentResult]


def make_server(host: str, port: int, backend: Backend, *, token: str | None = None) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # keep stdout quiet
            sys.stderr.write("wrapper: " + fmt % args + "\n")

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/run":
                self._send(404, {"error": "not found"})
                return
            if token and not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {token}"):
                self._send(401, {"error": "unauthorized"})
                return
            try:
                request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                text = str(request["input"])
            except (ValueError, KeyError, TypeError):
                self._send(400, {"error": "invalid request"})
                return
            rec = ToolRecorder(trace_id=str(request.get("trace_id") or secrets.token_hex(16)))
            started = time.time_ns()
            try:
                result = backend(text, rec)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self._send(502, {"error": f"agent backend unavailable: {type(exc).__name__}"})
                return
            ended = time.time_ns()
            rec.spans.insert(
                0,
                {
                    "trace_id": rec.trace_id,
                    "span_id": rec.root_span_id,
                    "parent_span_id": None,
                    "name": "assistant.handle",
                    "kind": "agent",
                    "start_ns": started,
                    "end_ns": ended,
                    "status": "ok",
                    "status_message": None,
                    "attributes": {"agentops.case_id": request.get("case_id")},
                },
            )
            usage = (
                {"input_tokens": result.input_tokens, "output_tokens": result.output_tokens}
                if result.input_tokens is not None
                else None
            )
            self._send(
                200,
                {
                    "output": result.output,
                    "tool_calls": rec.tool_calls,
                    "spans": rec.spans,
                    "latency_ms": (ended - started) / 1e6,
                    "usage": usage,
                },
            )

    return _Server((host, port), Handler)


class _Server(ThreadingHTTPServer):
    # socketserver's default listen backlog is 5. The toolkit runs up to 8 cases concurrently,
    # so extra connections were dropped and retried by TCP after 1 s, inflating latency.
    request_queue_size = 128
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8085)
    parser.add_argument("--backend", choices=["rule", "ollama"], default="rule")
    parser.add_argument("--model", default="qwen3:1.7b")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--token", help="Require 'Authorization: Bearer <token>' on every request.")
    args = parser.parse_args()

    backend: Backend = run_rule_based
    if args.backend == "ollama":

        def backend(text: str, rec: ToolRecorder) -> AgentResult:
            return run_ollama(text, rec, model=args.model, base_url=args.ollama_url)

    server = make_server(args.host, args.port, backend, token=args.token)
    sys.stderr.write(
        f"wrapper: {args.backend} agent on http://{args.host}:{args.port}/run"
        f"{' (token required)' if args.token else ''}\n"
    )
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()
