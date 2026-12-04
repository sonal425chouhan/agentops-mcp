# AgentOps Toolkit

**Test, observe and improve AI agents before they fail in production.**

AI agents fail in ways ordinary tests don't catch. They call the wrong tool, skip a step, retry needlessly, or get slower and more expensive after a "harmless" prompt change. AgentOps Toolkit is a framework-independent [MCP](https://modelcontextprotocol.io) server that brings reliability engineering to agents. It answers three questions:

| Question | Capability | How |
|---|---|---|
| Did the agent do the right thing? | **Evaluation engine** | Runs a dataset against the agent. Scores task success and tool-call trajectories (name, arguments, order), plus latency and cost |
| Why did this execution behave that way? | **Trace intelligence** | Analyzes OpenTelemetry traces: bottlenecks, retries, failure chains and trace-to-trace differences, each backed by span-level evidence |
| Did a change make the agent worse? | **Regression guard** | Compares a candidate against an immutable baseline and returns a deterministic **pass / warn / block** release decision for CI |

Everything runs locally. The demo needs no API keys, database or internet access after install.

## See it in 60 seconds

Prerequisite: [uv](https://docs.astral.sh/uv/). It installs Python 3.12 if needed.

```bash
uv sync
uv run agentops-toolkit demo
```

Actual output, abridged:

```text
[1] Evaluated support-v1 with prompt A and prompt B.
    task_success_rate 0.76 -> 0.92, tool_call_correctness_rate 1.0 -> 0.7,
    rubric_score_mean 0.2 -> 0.9333 (judge), latency_ms_p95 1911.0 -> 2243.0. 12 case(s) fixed, 4 broken.

[2] Prompt B failed 4 case(s); e.g. refund-02: expected ['lookup_order', 'issue_refund'],
    called ['issue_refund'] -> trace://summaries/b7882917…

[3] Trace 5107a11c…: 8 spans over 12000 ms. Largest bottleneck: 'retrieval.policy_search' accounts for
    7500 ms of exclusive time, 62% of the trace. 2 unnecessary retries of 'lookup_order' after an
    identical call already succeeded (980 ms spent).
    failure chain: 1 root-cause candidate: 'GET /orders/{id}'

[4] Re-run of prompt A -> PASS (no false positive).
    Faulty prompt -> 10 critical tool-call regression(s), 10 task-success regression(s).
    Release decision: BLOCK — task_success_drop -> block (Observed 0.2; warn at >= 0.02, block at >= 0.05.);
    critical_tool_regressions -> block (Observed 10 case(s); block at >= 1 case(s).); …
```

The story this tells:
- **Prompt B looks better**, with higher task success and much higher answer-quality scores.
- **But it silently broke tool use:** on some refunds it skips `lookup_order`, and tool-call correctness drops from 1.0 to 0.7.
- **A planted wrong-tool change** (opening a ticket instead of issuing the refund) is **blocked** with the exact threshold and evidence.
- **An unchanged agent passes**, so the gate doesn't cry wolf.

All demo data is synthetic. The walkthrough is in [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md).

## Evaluate a real agent

The toolkit evaluates any agent reachable over HTTP. You put a thin wrapper in front of the agent that speaks the toolkit's JSON contract and reports the tools it called. [examples/agent_wrapper/](examples/agent_wrapper/) is a working one, with two backends:
- **`rule`:** a deterministic assistant that always passes its 8 cases.
- **`ollama`:** a **real tool-calling LLM agent** (`qwen3:1.7b` on local Ollama).

```bash
# terminal 1: the agent
uv run python examples/agent_wrapper/server.py --backend ollama --token demo-token

# terminal 2: evaluate it
AGENTOPS_ALLOWED_AGENT_HOSTS='["127.0.0.1"]' \
AGENTOPS_AGENT_HEADERS='{"Authorization": "Bearer demo-token"}' \
AGENTOPS_DATASET_DIRS='["examples/agent_wrapper/datasets"]' AGENTOPS_CASE_TIMEOUT_SECONDS=180 \
uv run agentops-toolkit eval --dataset assistant-v1 --adapter http --endpoint http://127.0.0.1:8085/run
```

Against the real LLM the toolkit catches genuine mistakes. In the [recorded run](examples/agent_wrapper/results/ollama-qwen3-1.7b-assistant-v1.md) (6 of 8 cases passed) the model answered "Is it raining in London?" without calling the weather tool, and converted °C to °F in its head instead of using the conversion tool. Both fail deterministically, with the trajectory as evidence.

For HTTP agents, latency is measured by the toolkit around each call; an agent-reported value is kept separately as `reported_latency_ms`. Timeouts count toward p95 latency at the timeout value and are reported as `timeout_rate`. Cost comes from the agent, or is estimated from tokens only when `AGENTOPS_DEFAULT_INPUT_COST_PER_1K` and `AGENTOPS_DEFAULT_OUTPUT_COST_PER_1K` are both set (then marked `cost_estimated`). MCP clients that send a progress token receive a progress notification after each case.

```mermaid
flowchart LR
    T[AgentOps Toolkit] -- "POST case (input, context, trace_id)<br/>+ Authorization header" --> W[Wrapper]
    W --> A[Your agent]
    A -- "tool calls" --> W
    W -- "output + tool_calls + spans" --> T
    T --> R[(Runs, traces,<br/>baselines)]
```

## Use it from an MCP client

Add the server to Claude Desktop, Claude Code, Cursor or VS Code ([setup guide](docs/MCP_CLIENT_SETUP.md)):

```json
{
  "mcpServers": {
    "agentops-toolkit": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/agentops-toolkit", "agentops-toolkit", "serve"]
    }
  }
}
```

Then ask in plain language, for example: *"Evaluate support-v1 with prompts v1 and v2, compare them, and show me why the worst case failed."*

| Group | Tools | Resources |
|---|---|---|
| Evaluation | `run_agent_evaluation`, `compare_evaluation_runs`, `inspect_failed_cases` | `evaluation://datasets/{id}`, `evaluation://reports/{run_id}` |
| Trace intelligence | `ingest_otlp_traces`, `analyze_agent_trace`, `compare_agent_traces`, `identify_failure_chain` | `trace://summaries/{id}`, `trace://timelines/{id}`, `trace://dependencies/{id}` |
| Regression guard | `capture_agent_baseline`, `detect_agent_regressions`, `generate_release_assessment` | `regression://baselines/{id}`, `regression://reports/{assessment_id}` |
| Utility | `list_artifacts`, `export_report` | `agentops://info` |

### Evaluate an agent with a different HTTP shape

Use `agent_adapter="generic_http"` with `agent_parameters` instead of writing a per-agent wrapper for common protocols:

```json
{
  "dataset_id": "my-agent-v1",
  "agent_adapter": "generic_http",
  "endpoint": "http://127.0.0.1:8000/chat",
  "agent_parameters": {
    "preset": "fastapi_chat",
    "request": {"message": "{{input}}"},
    "response": {"output": "response"}
  }
}
```

Presets: `fastapi_chat` (`message`/`response`), `openai_chat` (`choices.0.message.content`), `ollama_chat` (`message.content` plus token counts) and `text_only` (plain response body). The presets read the *final* reply of an agent endpoint that runs its own tools; a bare chat-completions endpoint only returns tool-call requests, so evaluate it through a wrapper instead.

Templates support `{{input}}`, `{{case_id}}`, `{{run_id}}`, `{{trace_id}}`, `{{attempt}}`, `{{model}}`, `{{prompt_version}}`, `{{context.*}}` and `{{parameters.*}}`, where custom parameters go under `agent_parameters.parameters` (for example `{"parameters": {"tenant": "acme"}}`). Unknown placeholders and missing `parameters.*` values are rejected before any case runs; a `context.*` value missing from one case fails only that case. Response paths use dot notation with numeric indices. No expressions or shell commands are evaluated. The endpoint still requires `AGENTOPS_ALLOWED_AGENT_HOSTS`.

CLI equivalent: `uv run agentops-toolkit eval --dataset my-agent-v1 --adapter generic_http --endpoint http://127.0.0.1:8000/chat --agent-parameters '{"preset":"fastapi_chat"}'` (or `@path/to/params.json`).

## Use it in CI

A CI runner starts with an empty data directory, so the baseline is committed next to the agent and passed as a file:

```bash
agentops-toolkit baseline capture --run <known_good_run_id> --output baselines/my-agent.json   # once
agentops-toolkit eval --dataset my-agent-v1 --adapter http --endpoint "$AGENT_URL"   # candidate; prints run_id
agentops-toolkit gate --baseline-file baselines/my-agent.json --run <candidate_run_id> --policy policy.json
```

Exit code `0` means pass, `1` means block, and `2` means an input or configuration error, so a typo can never look like a regression. A Markdown and JSON report is written for every decision (`agentops-toolkit export assessment <id>` re-exports one). [examples/ci/](examples/ci/) has a runnable script, a committed baseline and a GitHub Actions workflow; this repository's own CI runs that gate end to end.

The release policy belongs to the server operator: `AGENTOPS_POLICY_FILE` sets it, and a policy passed by an MCP caller may only tighten it, never loosen it. The regression report includes a two-proportion p-value for the task-success change, so a drop on a small dataset can be read with its uncertainty.

## Architecture

```mermaid
flowchart TD
    C[MCP client / CLI / CI] --> M["mcp/ — thin tool & resource layer<br/>validation, error mapping"]
    M --> S["application/ — EvaluationService · TraceService · RegressionService"]
    S --> D["domain/ — pure logic: metrics, tool-call alignment,<br/>span-tree analysis, regression rules, release policy"]
    S --> AD["adapters/ — agents (sample, HTTP) · judges (keyword, Ollama, LiteLLM) · OTLP"]
    S --> ST["storage/ — write-once artifact store"]
```

How the three capabilities connect: every evaluation attempt gets a trace ID derived from `(run_id, case_id, attempt)`. A failed case therefore links straight to its trace, and a baseline is an immutable snapshot of a run. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Engineering decisions

- **Deterministic metrics decide; LLMs only advise.** Task success, tool-call correctness and release gates are rule-based and reproducible. LLM-judge scores are labelled `judge`, reported separately, and never read by the release policy.
- **Evidence over opinions.** Every trace finding is marked `observed` or `inferred`, names the rule that produced it, and cites span IDs and timestamps. Every release rule reports the observed value and both thresholds.
- **Trajectory-aware scoring.** Tool calls are matched with an optimal in-order alignment, so a corrected retry or a reordered call is scored fairly rather than by naive position.
- **Immutable artifacts.** Runs, traces, baselines and assessments are write-once (atomic `os.link`) and carry dataset and config hashes. A baseline from a different dataset is refused.
- **Privacy by default.** Credentials, emails, JWTs and prompt content are redacted before storage and logging, but only after scoring, so redaction never changes a result. Agent auth headers are never persisted.
- **Failure isolation.** One misbehaving case, a timeout or a broken judge never takes down a run.
- **Safe retries.** An idempotency key is bound to a fingerprint of the request: repeating it returns the stored run, reusing it for a different request is refused, and a claim left by a crashed run expires after `AGENTOPS_IDEMPOTENCY_CLAIM_TTL_SECONDS`.
- **Protocol hygiene.** Stdout carries only JSON-RPC. A test speaks raw JSON-RPC to the server to prove it, because the SDK's own client silently skips bad lines.

The trade-offs, such as a file store before PostgreSQL and a lexical rather than semantic output comparison, are recorded in [docs/DECISIONS.md](docs/DECISIONS.md).

## Quality

- Tests across unit, integration, MCP protocol (in-memory and a real STDIO subprocess) and end-to-end. CI requires at least 85% coverage.
- **Strict mypy** and Ruff, both enforced in CI. CI also runs a dependency audit, secret scanning, a Docker build with a demo smoke test, and the [example release gate](examples/ci/) against a real HTTP agent.
- **Pinned demo outcomes:** `demo/expected-results/summary.json` is checked by a test, so any behavior change is caught.

```bash
uv run pytest --cov && uv run mypy && uv run ruff check .
```

## Status and roadmap

| Done (demo milestone) | Next |
|---|---|
| Evaluation engine, trace intelligence and regression guard, over MCP and the CLI | PostgreSQL storage behind the existing repository interface |
| Planted scenarios: prompt comparison, slow trace, wrong-tool regression | OTLP receiver endpoint; Langfuse adapter |
| Real-agent wrapper with auth headers; Ollama/LiteLLM judges | Multi-turn evaluation cases |
| Docker image (non-root); CI with security scanning | Streamable HTTP with authn/authz, tenancy, retention (Phase 6) |

Full plan: [ROADMAP.md](ROADMAP.md) · current status: [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)

**Known limitations:**
- Evaluation cases are single-turn.
- An evaluated agent's tools really execute, so use staging or mocked tools.
- Only the STDIO transport is supported.
- The output-drift check is lexical.
- Datasets are small, so a task-success change is reported with a p-value but the thresholds are absolute; treat a small-sample warn as a prompt to add cases.
- Assessments are labelled simulated unless you run `gate --real`.

## Configuration and development

Settings are `AGENTOPS_*` environment variables, all listed with defaults in [.env.example](.env.example). The most relevant:

| Variable | Purpose |
|---|---|
| `AGENTOPS_DATA_DIR` | Where artifacts and reports are stored (default `.agentops-data`) |
| `AGENTOPS_ALLOWED_AGENT_HOSTS` | Which agent hosts may be called |
| `AGENTOPS_AGENT_HOST_HEADERS`, `AGENTOPS_AGENT_HEADERS` | Auth headers per agent host; the global form is allowed only when exactly one host is allowed |
| `AGENTOPS_POLICY_FILE` | Server-owned release policy (callers may only tighten it) |
| `AGENTOPS_DEFAULT_INPUT_COST_PER_1K`, `AGENTOPS_DEFAULT_OUTPUT_COST_PER_1K` | Token prices for estimating cost when the agent reports none (unset: no estimate) |
| `AGENTOPS_JUDGE_PROVIDER`, `AGENTOPS_JUDGE_MODEL` | Optional LLM judge (default: local Ollama `qwen3:1.7b`) |

```bash
uv run pytest tests/unit/test_traces.py -k retry   # a single test
uv run python examples/generate_fixtures.py        # regenerate synthetic fixtures
docker compose run --rm demo                       # demo in a container
```

More: [Evaluation methodology](docs/EVALUATION_METHODOLOGY.md) · [Security and privacy](docs/SECURITY.md) · [Contributing](CONTRIBUTING.md)
