# Security and privacy

## Trust boundaries

- **MCP client → server (STDIO).** The server process runs with the user's local permissions. STDIO has no authentication layer, so do not expose the server over a network transport. Streamable HTTP will be added only together with authentication and authorization (ROADMAP Phase 6).
- **Tool annotations** (`read_only_hint`, …) are hints for clients. They are not access controls.
- **Server → agent endpoints.** The `http` adapter refuses every host that is not in `AGENTOPS_ALLOWED_AGENT_HOSTS`. Redirects are not followed. No tool accepts shell commands or arbitrary file paths. Headers configured per host in `AGENTOPS_AGENT_HOST_HEADERS` (for example an API key) are sent only to that host. The global `AGENTOPS_AGENT_HEADERS` is accepted only when exactly one agent host is allowed. Headers are never stored or logged, can't be set through MCP tool input, and are refused over plain HTTP unless the agent host is loopback.
- **Server → LLM judge.** `judge="llm"` sends the case input, rubric and agent output to the configured judge endpoint. The default is local Ollama at `http://localhost:11434`; a remote `AGENTOPS_JUDGE_BASE_URL` sends that data off-host. Only point it at a service you trust. An optional `AGENTOPS_JUDGE_API_KEY` is sent as a Bearer token to that endpoint. `AGENTOPS_JUDGE_BASE_URL` must be an http(s) URL, and the key is refused over plain HTTP unless the host is loopback (`localhost`, `127.0.0.1`, `::1`). Redirects are not followed.

## Input validation and limits

- Every tool input is validated by Pydantic. Limits: inline cases, dataset size, repeat count, per-case timeout, concurrency, OTLP payload bytes and span count, and result page size.
- Artifact IDs must match `^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$`. This blocks path traversal in the file store.

## Data handling

- **Redaction before persistence and logging.** The following are replaced with `[REDACTED]` / `[EMAIL]`:
  - Keys that look like credentials, matched by key segment (`password`, `user_password_hash`, `secret`, `access_token`, `refresh_tokens`, `api_key`, `authorization`, `cookie`, `jwt`, `session_id`, …). Usage counters such as `gen_ai.usage.input_tokens` are kept
  - Prompt and completion attributes (`gen_ai.prompt`, `gen_ai.input.messages`, …)
  - Bearer tokens, API-key-shaped values, JWTs and email addresses
  - In stored runs: tool-call arguments and result summaries, and the agent reference (`parameters`; `endpoint` loses its userinfo and sensitive query parameters)
  - In stored traces (OTLP ingest and agent-emitted spans): span names and status messages, as well as attributes
- Agent outputs are stored with secrets and emails redacted. `AGENTOPS_STORE_PROMPT_CONTENT=true` keeps prompt content only.
- Logs go to stderr and go through the same redaction, including tracebacks and the `AGENTOPS_LOG_FORMAT=text` format.
- **Retention.** Artifacts stay under `AGENTOPS_DATA_DIR` until you delete them. Deleting the directory removes all of them. There is no automatic expiry yet (Phase 6).
- Fixtures are synthetic. Do not commit real traces, customer data or `.env` files; `.gitignore` excludes `.env` and `.agentops-data/`.

## Release decisions

Release gates use deterministic policy evaluation only. LLM judge output is never used as an input to a gate. The server's policy (`AGENTOPS_POLICY_FILE` or the default) cannot be loosened through MCP tool input: a caller-supplied policy may only tighten it.

The LLM judge receives the agent's answer inside `<answer>` tags; closing tags in the answer are neutralized so an answer cannot break out of its section. This reduces, but does not remove, prompt-injection risk, which is one more reason judge output never gates.

## Reporting a vulnerability

See [../SECURITY.md](../SECURITY.md).
