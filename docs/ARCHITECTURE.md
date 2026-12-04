# Architecture

```text
MCP client (Claude Desktop / Claude Code / Cursor / VS Code)
        │  STDIO (JSON-RPC on stdout; logs on stderr)
        ▼
mcp/            MCPServer: tools, resources, prompts. Validates input, maps errors.
        ▼
application/    EvaluationService · TraceService · RegressionService · factories · redaction · reports · container
        ▼
domain/         evaluation models + metrics · traces + analysis · regression · policies
        ▼
adapters/       agent (sample_support, http) · llm_judge (deterministic, Ollama, LiteLLM) · telemetry (OTLP/JSON)
        ▼
storage/        ArtifactRepository protocol → FileArtifactStore (write-once JSON)
        ▼
observability/  JSON logging to stderr with redaction
```

## Package boundaries

| Package | Responsibility | Depends on |
|---|---|---|
| `domain` | Pure models and algorithms with no I/O: metric calculation, span tree analysis, regression comparison, policy evaluation | pydantic |
| `adapters` | Talking to the outside world: agents, judges, trace formats | domain |
| `storage` | Persisting immutable artifacts | domain |
| `application` | Use cases that orchestrate adapters, domain and storage | all of the above |
| `mcp` | Protocol surface | application |
| `cli`, `demo` | Entry points | application, mcp |

`application/container.py` is the composition root. Tests build services the same way, with a temporary `data_dir`. `application/factories.py` builds agents and judges from settings (including per-host agent headers), `application/redaction.py` redacts attempts and spans before storage, and `application/reports.py` holds the Markdown/JSON export shared by the MCP `export_report` tool and the CLI `export` command.

## Shared identifiers (how the three tools connect)

```text
run_agent_evaluation ──► EvaluationRun(run_id, dataset_hash, config_hash)
                           └─ CaseResult.attempts[i].trace_id ──► Trace(run_id, case_id)
                                                                     ▲
ingest_otlp_traces ─────────────────────────────────────────────────┘
capture_agent_baseline(run_id) ──► Baseline(source_run_id, dataset_hash, config_hash)
detect_agent_regressions(baseline_id, run_id) ──► RegressionReport(report_id)
generate_release_assessment(report_id) ──► ReleaseAssessment(policy_hash, decision)
```

- The trace ID for an evaluation attempt is `stable_hash(run_id, case_id, attempt)`, so traces from evaluation runs and OTLP-ingested traces are analyzed by the same code.
- A baseline stores the first attempt's tool trajectory, output, latency and cost for each case. Repeats only feed the pass rate.

## Evaluation execution

- Cases run concurrently under a semaphore (`max_concurrency`). Each attempt has its own timeout, and a failed case never affects other cases: any exception from an agent adapter, including unexpected ones, is recorded on that attempt (`adapter_error`). Only a bug in the toolkit itself aborts the run, and then the remaining cases are cancelled (`asyncio.TaskGroup`).
- Attempts are scored on the agent's raw output; outputs, tool-call arguments and result summaries are redacted only afterwards, before storage.
- Retries happen only for errors the adapter marks transient (network errors, HTTP 5xx/429), and only up to `RunConfig.retries_on_transient_error` (default 0). Timeouts, whether from the run's per-case limit or the HTTP connect timeout, are recorded as `timeout` and never retried.
- A judge failure is logged. It does not fail the case, and the rubric score is simply left out.
- HTTP adapters measure latency around each call (the sample agent reports simulated latency). A timeout counts at the timeout value in the latency percentiles and in `timeout_rate`.
- After each case, an optional progress callback is called; the MCP tool forwards it as `notifications/progress`. Errors in the callback are logged and never fail the run.
- With an `idempotency_key`, the run ID is claimed with an atomic key file, together with a fingerprint of the request, after the agent and judge have been built and before execution starts. A later call with the same key and request returns the stored run; a different request is a conflict. If the run fails before it is stored, the key is released, and a claim older than `idempotency_claim_ttl_seconds` is treated as abandoned.

## Trace analysis rules

| Finding | Kind | Rule |
|---|---|---|
| Bottleneck | observed | A non-agent span's exclusive time is at least 20% of the trace and at least 100 ms |
| Retry | observed | Identical sibling tool/retrieval calls (same name and **captured** arguments) after a failed attempt |
| Unnecessary retry | inferred | An identical sibling tool/retrieval call (same name and captured arguments) after an attempt that already succeeded. Spans without captured arguments are never grouped, because agent loops repeat `chat` and tool calls by design |
| Error | observed | Span status is `error` |
| Root-cause candidate | inferred | The deepest error span that has no erroring descendants |
| Data quality | observed | Duplicate IDs, missing parents, parent cycles (broken at their earliest span, which is then treated as a root), multiple roots, negative durations, child spans outside their parent |

Exclusive (self) time is the span's duration minus the union of its child intervals, clipped to the span. Overlapping children are therefore never counted twice. The critical path follows the child that finishes last at each level, and it is reported as a candidate.

## Persistence

`FileArtifactStore` writes `<data_dir>/<kind>/<id>.json` through a temp file plus `os.link`. The write is atomic and fails if the target already exists, which is what makes artifacts immutable. IDs are validated against `^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$`, which blocks path traversal. A PostgreSQL implementation of `ArtifactRepository` is the planned next step (see DECISIONS.md).
