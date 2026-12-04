# Decisions

## D1 — MCP Python SDK 2.x (`MCPServer`)

The official SDK's current release is 2.3.0. `FastMCP` was renamed `mcp.server.mcpserver.MCPServer`, and the decorator API (`@tool`, `@resource`, `@prompt`) is otherwise similar. The dependency is pinned to `mcp>=2.3,<3`.

**Validation:** protocol tests run in-memory with `mcp.Client(server)` and over a real STDIO subprocess.

## D2 — Local write-once artifact store before PostgreSQL

The roadmap names PostgreSQL for run metadata. For the demo milestone we use `FileArtifactStore` behind an `ArtifactRepository` protocol:

- A clean clone runs the demo with no Docker and no database.
- Immutability is enforced atomically (`os.link`) and tested.
- Application services depend only on the protocol, so a SQLAlchemy 2 + Alembic implementation can be added without touching them.

**Validation task:** implement `PostgresArtifactRepository` and run the integration tests against it in Docker Compose.

## D3 — mypy as the type checker

We chose mypy (strict, with the pydantic plugin) because it runs inside the uv-managed environment without Node.js.

## D4 — Deterministic sample agent and judge

The demo and tests must be reproducible and must not need credentials. The sample agent's behavior depends only on `(prompt_version, case_id)`. Latencies are simulated and reported by the agent, not measured from wall-clock time. LiteLLM is not a locked dependency (install with `uv pip install litellm`) and is imported lazily, which keeps the lockfile small.

## D5 — Redaction before persistence

Prompt and completion attributes (`gen_ai.prompt`, `gen_ai.input.messages`, …), credential-like keys, bearer/API-key-shaped values and emails are redacted at ingestion and in logs. `AGENTOPS_STORE_PROMPT_CONTENT=true` keeps prompt content; secrets and emails are still redacted.

## D6 — Lexical output similarity

Regression output drift uses token-set Jaccard similarity, labelled "lexical", and it counts only as a minor finding by default. Semantic comparison would need an embedding or LLM provider. When it is added, it will go behind an adapter and stay out of the deterministic gate.

## D7 — No FastAPI or Redis

MCP is the only interface. There is no async job queue yet, because evaluation runs complete within a single tool call.

## D8 — Ollama as the default optional LLM judge

`judge="llm"` uses a local Ollama server by default (`qwen3:1.7b` at `http://localhost:11434`). This keeps the LLM judge credential-free for local development while leaving the deterministic keyword judge as the default for the demo, tests and CI. The Ollama adapter uses the existing `httpx` dependency and the `/api/chat` endpoint with JSON output; LiteLLM remains an optional provider for hosted models. As with every judge, the result is labelled `kind="judge"` and never participates in deterministic metrics or release gates.

## D9 — Idempotency keys are bound to the request

A key stores a fingerprint of the request (every field except the key itself). Repeating the same request returns the stored run; reusing the key for a different request is a conflict, so a client bug can't silently return an unrelated run. A claim whose run never completed (for example, the process was killed) is released after `AGENTOPS_IDEMPOTENCY_CLAIM_TTL_SECONDS` (default 6 h). Key files are the only non-artifact state in the store; artifacts themselves stay write-once.

## D10 — The server owns the release policy

`AGENTOPS_POLICY_FILE` (or the built-in default) is the policy of record. A policy passed through `generate_release_assessment` may only tighten it: a lower threshold, or a rule enabled that the server disables. A looser policy is refused. The CLI `gate --policy` is trusted, because whoever runs the CLI already controls the server configuration. The assessment records `policy_source`: `default` (built-in thresholds), `server` (`AGENTOPS_POLICY_FILE`), `caller` (MCP input) or `file` (CLI `--policy`).

## D11 — Agent credentials are scoped per host

`AGENTOPS_AGENT_HOST_HEADERS` maps each allowed host to its own headers. The global `AGENTOPS_AGENT_HEADERS` is accepted only when exactly one agent host is allowed, so a token meant for one agent can never be sent to another.

## D12 — Measured latency, censored timeouts, opt-in cost estimates

For HTTP agents, latency is the toolkit's own wall-clock measurement around each call; the agent's self-reported number is kept as `reported_latency_ms` but no longer feeds the gate, because an agent could under-report. A timed-out attempt counts at the timeout value in p50/p95 (a censored observation) instead of being dropped, which would make a slower agent look faster. Cost is estimated from tokens only when both prices are configured, and such attempts are marked `cost_estimated`; otherwise cost is reported as missing instead of inventing a price. The in-process sample agent is the exception: it keeps its simulated latency (D4), so the demo stays reproducible.
