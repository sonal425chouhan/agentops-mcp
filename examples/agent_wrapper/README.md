# Evaluating a real agent: reference wrapper

The toolkit calls agents through a small JSON-over-HTTP contract (see the docstring of [`src/agentops_toolkit/adapters/agent/http.py`](../../src/agentops_toolkit/adapters/agent/http.py)). Your agent almost certainly doesn't speak it, so you put a thin wrapper in front of it. [`server.py`](server.py) is a working example, using only the standard library, and it does four things:

1. It accepts the toolkit's request (`input`, `context`, `case_id`, `trace_id`, …).
2. It runs the agent.
3. It records **every tool call with its arguments** (`ToolRecorder.call`). Tool-call correctness and the regression gate depend on this.
4. It returns `output`, `tool_calls`, optional token `usage`, and `spans`, so each case also gets an analyzable trace.

It comes with two interchangeable backends and an 8-case dataset ([`datasets/assistant-v1.json`](datasets/assistant-v1.json)):

| Backend | What it is | Typical result on `assistant-v1` |
|---|---|---|
| `rule` | A deterministic keyword-routed assistant with calculator, unit conversion and weather tools | 8/8 every time |
| `ollama` | A **real tool-calling LLM agent** on local Ollama (`qwen3:1.7b` by default) | Varies. In the [recorded run](results/ollama-qwen3-1.7b-assistant-v1.md) it passed 6/8: it answered London's weather without calling the weather tool, and converted °C to °F in its head instead of using the conversion tool |

## Run it

Terminal 1, the agent:

```bash
uv run python examples/agent_wrapper/server.py --backend ollama --port 8085 --token demo-token
# or --backend rule for the deterministic agent (no Ollama needed)
```

Terminal 2, the toolkit:

```bash
export AGENTOPS_ALLOWED_AGENT_HOSTS='["127.0.0.1"]'
export AGENTOPS_AGENT_HEADERS='{"Authorization": "Bearer demo-token"}'
export AGENTOPS_DATASET_DIRS='["examples/agent_wrapper/datasets"]'
export AGENTOPS_CASE_TIMEOUT_SECONDS=180   # a small local LLM can be slow

uv run agentops-toolkit eval --dataset assistant-v1 --adapter http \
  --endpoint http://127.0.0.1:8085/run --prompt-version qwen3-1.7b
```

The output includes a `run_id`. From there, the usual workflow applies:
- `inspect_failed_cases` shows what the agent got wrong.
- `analyze_agent_trace` works on any case's `trace_id`.
- For a regression gate, capture a baseline from a `rule` run, evaluate the `ollama` run against it, and run `gate`.

With the `ollama` backend, the 8 cases take about a minute on a laptop; MCP clients that send a progress token get a notification after each case.

## Recorded run

[`results/`](results/) holds a real evaluation of the `ollama` backend (`qwen3:1.7b`, run on 2026-12-04): the Markdown report and the full run JSON with every attempt's output, tool calls and failure reasons, exported with `agentops-toolkit export evaluation <run_id>`. Cost is `n/a` because the agent reports tokens but no price, and no per-token price is configured. Your own run may differ: the model is not deterministic.

## Wrapping your own agent

Replace `run_rule_based` / `run_ollama` with a function that calls your agent, and route every tool call through `rec.call(name, arguments)`. If your framework executes the tools itself, record them from its callback or hook instead. Then write cases for your agent's tasks in a dataset file.

Before pointing this at a production agent:
- **Tools really execute.** Run against staging or with mocked tools, never against production side effects.
- **Credentials:** `AGENTOPS_AGENT_HEADERS` is sent with every request and never stored or logged. It is refused over plain HTTP unless the agent is on the same machine (loopback), and it is only used when exactly one host is allow-listed; with several hosts, use `AGENTOPS_AGENT_HOST_HEADERS` to give each host its own headers.
- **Single-turn only:** each case is one message and one answer. Multi-turn conversations aren't supported yet.
