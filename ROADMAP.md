# AgentOps Toolkit — Roadmap

**Identity:** The reliability engineering toolkit for AI agents  
**Tagline:** Test, observe and improve AI agents before they fail in production.  
**Audience:** AI engineering, AI platform, QA, and enterprise teams building agentic applications.

> This roadmap defines a demo-ready, framework-independent MCP toolkit with three connected capabilities: evaluate agent quality, investigate execution traces, and guard releases against behavioral regressions. The first milestone is a reproducible local demo; enterprise hardening follows.

## 1. Product scope and demo outcome

### Product promise

AgentOps Toolkit helps teams answer three questions:

1. **Did the agent do the right thing?** — `agent-eval-engine`
2. **Why did this execution behave that way?** — `agent-trace-intelligence`
3. **Did a change make the agent worse, and should release be blocked?** — `agent-regression-guard`

The three tools form a quality lifecycle:

```text
Agent endpoint + test dataset
          │
          ▼
  Evaluation engine ──► quality scores / failed cases
          │                         │
          ▼                         ▼
 Trace intelligence ◄──── execution evidence
          │
          ▼
 Regression guard ──► release assessment / CI gate
          │
          ▼
 PostgreSQL + trace/artifact storage + OpenTelemetry
```

### Demo-ready definition

A user can clone the repository, install documented prerequisites, run a local demo without paid credentials, connect an MCP client over STDIO, and:

- Evaluate a sample support agent against 50 reproducible cases using two prompt versions.
- See task success, tool-call correctness, latency, and cost comparisons.
- Inspect failed cases and the underlying execution trajectory.
- Investigate a deliberately slow run and identify a slow retrieval call plus unnecessary retries.
- Capture a baseline, introduce an incorrect tool selection, and see a simulated release blocked by a regression threshold.
- Export a human-readable and machine-readable report.

The demo must distinguish **mock/demo adapters** from real integrations. Mock data should exercise the same application interfaces as real providers, not become the only implementation.

### Out of scope for the first demo

- A hosted multi-tenant SaaS product or production-grade billing.
- Support for every agent framework or tracing vendor.
- Autonomous remediation or deployment actions.
- Guaranteed correctness from an LLM judge.
- Full enterprise SSO/RBAC, high availability, or large-scale ingestion.
- A web dashboard unless it is needed after the MCP workflow is working.

## 2. Repository audit and planning — Phase 0

Before implementing, inspect the actual repository and preserve useful existing work.

- [ ] Record branch, commit, working tree, current README, package metadata, tests, and scripts.
- [ ] Map existing modules, imports, configuration, integrations, and persistence.
- [ ] Identify existing MCP SDK usage and verify it against the current official Python SDK.
- [ ] Record supported Python version, dependency manager, formatting, lint, and test commands.
- [ ] Identify secrets, credentials, external services, and data handling paths.
- [ ] Check dependency and model/provider licenses.
- [ ] Establish a clean baseline CI workflow.
- [ ] Create `docs/DECISIONS.md`, `docs/ARCHITECTURE.md`, and `docs/IMPLEMENTATION_PLAN.md`.

**Exit criteria:** repository structure and current behavior are documented; each major technology choice has a rationale and a validation task.

## 3. Technology stack

Use Python as the primary implementation language. Keep the MCP server thin and put reusable behavior in application services.

| Concern | Recommended stack | Notes |
|---|---|---|
| Language | Python 3.12+ | Confirm the selected SDK and dependency compatibility before pinning. |
| MCP | Official Python MCP SDK, FastMCP | Use the SDK's supported primitives and current protocol version. |
| Schemas | Pydantic v2 | Validate tool inputs, configuration, and structured outputs. |
| HTTP clients | `httpx` | Timeouts, connection pooling, bounded retries. |
| Evaluation | `pytest`, `pandas`, LiteLLM | Keep deterministic metrics separate from model-judged metrics. |
| LLM judge | LiteLLM behind an adapter | Optional provider; demo must work with deterministic judges/mocks. |
| Trace ingestion | OpenTelemetry SDK/API and OTLP | Normalize spans into a provider-neutral internal model. |
| Trace storage | PostgreSQL for demo; ClickHouse as a scale option | Start with one persistence backend, not both. |
| Database access | SQLAlchemy 2 + Alembic | Typed persistence and versioned schema changes. |
| Cache/queues | Redis, optional | Do not require it for the first local demo unless a concrete workload needs it. |
| Logging | `structlog` or standard structured logging | Never log secrets or raw prompts by default. |
| Metrics/tracing | OpenTelemetry; Prometheus-compatible metrics if needed | Instrument the toolkit itself. |
| Testing | `pytest`, `pytest-cov`, `pytest-asyncio` | Unit, integration, protocol, and demo tests. |
| Quality | Ruff, mypy or Pyright | Select one type checker and enforce it in CI. |
| Config | `pydantic-settings`, `.env.example` | Environment-based secrets; safe defaults. |
| Packaging | `pyproject.toml` + `uv` | Pin dependencies and commit the lockfile. |
| Local deployment | Docker + Docker Compose | Reproducible demo and optional PostgreSQL. |
| CI/CD | GitHub Actions | Lint, typecheck, tests, build, dependency/security checks. |
| Optional tracing UI | Langfuse integration; Grafana for telemetry views | Integrate through adapters; do not make either mandatory. |

### Dependency policy

- Confirm exact package names, versions, licenses, and compatibility during Phase 0.
- Add dependencies only when a milestone requires them.
- Use lockfiles for reproducibility.
- Keep provider SDKs behind adapters.
- Do not require an API key for the baseline demo.
- Avoid adding FastAPI unless a separate REST/health endpoint is actually required; MCP is the primary interface.
- Avoid adding Redis until async jobs, coordination, or caching justify it.

## 4. Architecture

### 4.1 Standard MCP server architecture

```text
MCP Client
Claude Desktop / Cursor / VS Code / custom agent
                  │
                  ▼
MCP Protocol Server
Tool discovery · Tool calls · Resources · Prompts
                  │
                  ▼
Input & Security Boundary
Pydantic validation · authn/authz · limits · redaction
                  │
                  ▼
Application Services
Evaluation · Trace analysis · Regression assessment
                  │
                  ▼
Domain & Analysis
Metrics · trajectory comparison · failure-chain logic
                  │
                  ▼
Integration Adapters
Agent endpoint · LLM judge · OTLP · storage · CI
                  │
                  ▼
Persistence
PostgreSQL · report artifacts · optional Redis
                  │
                  ▼
Observability & Audit
Structured logs · OpenTelemetry · metrics · audit events
```

**Design rule:** MCP exposes capabilities; it does not contain the entire business algorithm. For example, `analyze_agent_trace` validates input and calls a trace-analysis service. The service normalizes spans, correlates parent/child relationships, computes latency attribution, identifies evidence-backed failure candidates, and returns a typed result. This allows the same service to be reused from tests, a future REST API, or a scheduled job.

### 4.2 Suggested package boundaries

- `mcp/`: tool registration, resources, prompts, transport setup.
- `application/`: orchestration and use cases.
- `domain/`: core entities, metrics, policies, comparison logic.
- `adapters/`: agent endpoints, LLM provider, OTLP, database, CI.
- `storage/`: repositories and migrations.
- `observability/`: logs, metrics, tracing, audit.
- `config/`: validated settings and safe defaults.

### 4.3 Data flow and persistence

- Evaluation datasets and run metadata are versioned and stored with immutable identifiers.
- Each evaluation case stores input, expected outcome/rubric, actual output, trajectory, metric results, and error classification.
- Trace ingestion maps provider-specific spans into a normalized span model while retaining source identifiers.
- Baselines refer to immutable evaluation/trace artifacts and configuration hashes.
- Regression reports store threshold decisions and evidence; they do not silently overwrite prior baselines.
- Store large artifacts separately when needed; use PostgreSQL metadata and local artifact files for the demo.
- Make retention configurable. Redact secrets and sensitive prompt fields before persistence.

### 4.4 MCP transport strategy

- **STDIO:** first-class local development and desktop-client demo.
- **Streamable HTTP:** remote/multi-user deployment phase, with authentication and authorization designed before exposure.
- Do not treat MCP tool annotations as an authorization mechanism.
- STDIO credentials should come from the environment or local secret configuration; do not assume the HTTP OAuth flow applies to STDIO.
- Validate transport/auth details against the current official MCP specification and SDK release during implementation.

## 5. Tool specifications

### 5.1 `agent-eval-engine`

**Purpose:** Evaluate agent behavior against reproducible cases, expected outcomes, and business-specific metrics.

#### Core features

1. Dataset-based evaluation against an agent endpoint or adapter.
2. Repeated runs for variance and reproducibility.
3. Configurable LLM-as-judge rubric, with deterministic metrics where possible.
4. Tool-call name, argument, ordering, and outcome correctness.
5. Prompt/model/configuration comparison.
6. Exportable JSON and Markdown reports.
7. Failed-case inspection with trajectory and metric evidence.

#### MCP surface

| Primitive | Name | Purpose |
|---|---|---|
| Tool | `run_agent_evaluation` | Execute a dataset against an agent and persist the run. |
| Tool | `compare_evaluation_runs` | Compare metrics, cases, tool behavior, latency, and cost. |
| Tool | `inspect_failed_cases` | Return selected failed cases with evidence and trajectories. |
| Resource | `evaluation://datasets/{dataset_id}` | Dataset metadata and cases, subject to access policy. |
| Resource | `evaluation://reports/{run_id}` | Immutable evaluation report. |
| Prompt | `generate_evaluation_rubric` | Help draft a rubric from task goals and success criteria. |

#### Input and output design

`run_agent_evaluation` should accept a dataset ID or validated inline cases, agent endpoint/adapter reference, run configuration, repeat count, and metric selection. It should return a run ID, status, aggregate metrics, and report resource URI. Never accept arbitrary shell commands as an agent execution mechanism.

Metrics should include task success, tool-call correctness, output rubric score, latency, token/cost estimates where available, and error rate. Keep deterministic and judge-derived scores separately labeled.

**Demo:** Run 50 customer-support cases with two prompt versions. Show a quality improvement alongside increased tool-call errors.

**Complexity:** Advanced.  
**Business value:** Prevents costly quality regressions and makes agent behavior measurable.  
**Differentiation:** Evaluates actual trajectories and tool use, not only final text.

### 5.2 `agent-trace-intelligence`

**Purpose:** Reconstruct and explain complex execution paths across tools, models, and external services.

#### Core features

1. OpenTelemetry/OTLP trace ingestion.
2. Tool-call sequence reconstruction.
3. Latency and token/cost attribution.
4. Failure-chain identification.
5. Trace comparison across executions.
6. Evidence-based root-cause candidate summaries.
7. Provider-neutral normalized trace model.

#### MCP surface

| Primitive | Name | Purpose |
|---|---|---|
| Tool | `analyze_agent_trace` | Analyze one trace and return timeline, bottlenecks, and evidence. |
| Tool | `compare_agent_traces` | Compare two executions and explain material differences. |
| Tool | `identify_failure_chain` | Trace a failure through parent/child spans and tool results. |
| Resource | `trace://summaries/{trace_id}` | Normalized trace summary. |
| Resource | `trace://timelines/{trace_id}` | Ordered execution timeline. |
| Resource | `trace://dependencies/{trace_id}` | Observed service/tool dependency edges. |

#### Analysis requirements

- Preserve trace/span IDs and parent relationships.
- Distinguish observed facts from inferred root-cause candidates.
- Attribute inclusive and exclusive duration carefully; avoid double-counting nested spans.
- Report missing spans, clock/timestamp issues, and incomplete traces.
- Redact sensitive attributes and support configurable retention.

**Demo:** A 12-second agent response is traced to a slow retrieval operation and two unnecessary retries. The report links each claim to spans and timestamps.

**Complexity:** Advanced.  
**Business value:** Reduces investigation time and infrastructure cost.  
**Differentiation:** Works across frameworks and tracing vendors rather than requiring one vendor's UI.

### 5.3 `agent-regression-guard`

**Purpose:** Detect dangerous behavioral changes before deployment.

#### Core features

1. Capture immutable behavior baselines.
2. Compare tool-call trajectories and arguments.
3. Compare semantic output with configurable tolerances.
4. Detect latency and cost regressions.
5. Apply release thresholds and policies.
6. Produce CI-friendly release assessments.
7. Keep historical baselines and reports.

#### MCP surface

| Primitive | Name | Purpose |
|---|---|---|
| Tool | `capture_agent_baseline` | Store a baseline from a successful evaluation or trace set. |
| Tool | `detect_agent_regressions` | Compare candidate behavior against a baseline. |
| Tool | `generate_release_assessment` | Apply policy thresholds and return pass/warn/block. |
| Resource | `regression://baselines/{baseline_id}` | Baseline metadata and artifact references. |
| Resource | `regression://reports/{assessment_id}` | Immutable regression report. |

#### Release policy

Policies should define thresholds for task success, critical tool-call errors, latency, and cost. Support `pass`, `warn`, and `block`; return the exact threshold and evidence behind each decision. A CI gate must use deterministic policy evaluation, not an LLM's unstructured opinion.

**Demo:** Change a prompt so the agent calls the wrong tool. The guard detects the trajectory regression and blocks a simulated release.

**Complexity:** Advanced.  
**Business value:** Reduces production failures from untested agent changes.  
**Differentiation:** Behavioral regression protection beyond ordinary unit tests.

## 6. Repository structure

Adapt existing code rather than replacing it wholesale. Suggested target:

```text
agentops-toolkit/
├── README.md
├── ROADMAP.md
├── PROJECT_CONTEXT.md
├── pyproject.toml
├── uv.lock
├── .env.example
├── .gitignore
├── LICENSE
├── CONTRIBUTING.md
├── SECURITY.md
├── Dockerfile
├── docker-compose.yml
├── src/
│   └── agentops_toolkit/
│       ├── __init__.py
│       ├── server.py
│       ├── config.py
│       ├── mcp/
│       │   ├── tools/
│       │   │   ├── evaluation.py
│       │   │   ├── trace_intelligence.py
│       │   │   └── regression_guard.py
│       │   ├── resources.py
│       │   └── prompts.py
│       ├── application/
│       │   ├── evaluation_service.py
│       │   ├── trace_service.py
│       │   └── regression_service.py
│       ├── domain/
│       │   ├── evaluation.py
│       │   ├── traces.py
│       │   ├── regression.py
│       │   └── policies.py
│       ├── adapters/
│       │   ├── agent/
│       │   ├── llm_judge/
│       │   ├── telemetry/
│       │   ├── storage/
│       │   └── ci/
│       ├── storage/
│       │   ├── models.py
│       │   ├── repositories.py
│       │   └── migrations/
│       └── observability/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── protocol/
│   ├── e2e/
│   └── fixtures/
├── examples/
│   ├── sample_agent/
│   ├── datasets/
│   └── mcp-client-config/
├── demo/
│   ├── README.md
│   ├── run_demo.py
│   └── expected-results/
├── docs/
│   ├── ARCHITECTURE.md
│   ├── SECURITY.md
│   ├── EVALUATION_METHODOLOGY.md
│   ├── MCP_CLIENT_SETUP.md
│   ├── DEMO_GUIDE.md
│   ├── IMPLEMENTATION_PLAN.md
│   ├── DECISIONS.md
│   └── research/
└── .github/
    └── workflows/
        ├── ci.yml
        └── security.yml
```

Do not commit `.env`, tokens, customer traces, private datasets, or generated large artifacts. Include sanitized fixtures that can be redistributed.

## 7. Phased implementation plan

### Phase 1 — Foundation and MCP vertical slice

- [ ] Create package, dependency lock, settings, logging, and CLI entry point.
- [ ] Implement MCP server over STDIO.
- [ ] Add one harmless example tool and one resource to verify client interoperability.
- [ ] Add Pydantic schemas and consistent error handling.
- [ ] Add unit and protocol tests.
- [ ] Document local setup and client configuration.

**Exit:** a clean clone launches the MCP server and a supported client can discover and invoke the example capability.

### Phase 2 — Evaluation engine MVP

- [ ] Define dataset, case, run, trajectory, metric, and report domain models.
- [ ] Implement an agent adapter interface and deterministic sample agent.
- [ ] Load a versioned 50-case support dataset.
- [ ] Execute cases with timeouts, bounded concurrency, retries only where safe, and per-case isolation.
- [ ] Implement task success and tool-call correctness metrics.
- [ ] Add optional LiteLLM judge adapter with rubric versioning and judge metadata.
- [ ] Store run/case/report metadata in PostgreSQL; support local JSON artifacts.
- [ ] Implement `run_agent_evaluation`, `compare_evaluation_runs`, and `inspect_failed_cases`.
- [ ] Add reproducibility tests and report export.

**Exit:** two prompt versions can be evaluated and compared from an MCP client with inspectable failures.

### Phase 3 — Trace intelligence MVP

- [ ] Define normalized trace/span schemas.
- [ ] Ingest OTLP spans and sanitized fixture traces.
- [ ] Reconstruct parent/child and tool-call sequences.
- [ ] Compute span durations, critical path candidates, and latency attribution.
- [ ] Detect timeout/error/retry patterns with deterministic rules.
- [ ] Implement trace comparison and failure-chain tools.
- [ ] Add evidence references to every root-cause candidate.
- [ ] Add optional Langfuse adapter only after the provider-neutral path works.

**Exit:** the demo trace yields an accurate timeline and identifies the slow retrieval span and retries with evidence.

### Phase 4 — Regression guard MVP

- [ ] Define immutable baseline and candidate artifact formats.
- [ ] Capture baselines from evaluation runs.
- [ ] Compare tool-call sequence, arguments, task metrics, latency, and cost.
- [ ] Implement configurable deterministic thresholds and policy versions.
- [ ] Implement pass/warn/block release assessment.
- [ ] Add JSON output and a GitHub Actions example.
- [ ] Test false positives, missing metrics, and incompatible baselines.

**Exit:** the deliberately incorrect tool-call change is detected and a simulated release is blocked for a clear reason.

### Phase 5 — Integrated demo and documentation

- [ ] Wire all three services to shared run, trace, and artifact identifiers.
- [ ] Create a single scripted demo with expected results.
- [ ] Provide a local-only mode using deterministic fixtures and no API key.
- [ ] Provide optional real-agent/LLM integration via environment configuration.
- [ ] Add architecture and sequence diagrams.
- [ ] Document MCP client setup, tool catalog, security, limitations, and troubleshooting.
- [ ] Add demo screenshots or a short recording only after behavior is stable.
- [ ] Test the entire flow from a clean checkout.

**Exit:** a new user can complete the demo by following README instructions without undocumented manual steps.

### Phase 6 — Hardening and enterprise path

- [ ] Add remote Streamable HTTP transport only with authentication and authorization.
- [ ] Add tenant boundaries and audit policy if multi-user deployment is pursued.
- [ ] Add rate limits, request limits, and retention controls.
- [ ] Add scalable trace storage (evaluate ClickHouse using measured volume).
- [ ] Add human review queues and cost-aware evaluation.
- [ ] Add anomaly detection and trace replay as separate, measured extensions.
- [ ] Add CI evaluation gates and optional canary deployment integration.
- [ ] Add operational runbooks, backup/restore, and upgrade policy.

## 8. Testing and quality gates

### Unit tests

- Pydantic input/output validation and error cases.
- Metric calculations and threshold boundary conditions.
- Span parent/child reconstruction, duration calculations, and retry grouping.
- Baseline compatibility and deterministic release decisions.
- Redaction, retention, and authorization policy helpers.

### Integration tests

- PostgreSQL repositories and Alembic migrations.
- Agent endpoint adapter with a local test server.
- OTLP ingestion and normalization.
- Optional LLM judge adapter with mocked provider responses.
- Artifact creation, retrieval, and export.

### MCP protocol tests

- Tool/resource/prompt discovery.
- Valid and invalid tool calls.
- Structured result shape and error behavior.
- Large result pagination/limits.
- STDIO startup/shutdown and clean stderr/stdout separation.

### End-to-end tests

- Run evaluation → inspect failed case → analyze associated trace → capture baseline → detect regression → generate release assessment.
- Run without provider credentials.
- Verify secrets and sensitive fixture values are not emitted in logs or reports.

### CI gates

- Ruff lint/format check.
- Type checking.
- Unit and integration tests.
- Coverage for core domain logic.
- MCP protocol tests.
- Dependency and secret scanning.
- Docker build and demo smoke test.

## 9. Security, privacy, and reliability requirements

- Validate every tool input and enforce size/time limits.
- Use least privilege and deny-by-default authorization for remote deployments.
- Treat tool descriptions and annotations as metadata, not security controls.
- Redact credentials, PII, and sensitive prompt fields before logs/storage.
- Make external network access explicit and configurable.
- Use timeouts and bounded retries; avoid retrying non-idempotent operations blindly.
- Add idempotency keys to run creation and any future write operation.
- Separate observed trace evidence from generated explanations.
- Do not allow the LLM judge to decide release policy by itself.
- Keep audit records for release assessments and privileged actions.
- Pin dependencies, scan images, and run containers as non-root.
- Document data retention and deletion behavior.
- Never include real customer data in demo fixtures.

## 10. Demo script

1. Start the local stack and connect an MCP client over STDIO.
2. Run evaluation on the sample support agent with prompt A.
3. Run the same 50 cases with prompt B.
4. Compare success, tool-call errors, latency, and judge rubric scores.
5. Inspect a failed case and follow its execution evidence.
6. Analyze the intentionally slow trace; show retrieval latency and retry spans.
7. Capture a baseline from the known-good run.
8. Switch to the intentionally faulty prompt/agent version.
9. Detect the tool-call regression and generate a `block` release assessment.
10. Export the report and explain the evidence and thresholds.

The demo should clearly label synthetic traces and simulated release actions.

## 11. Definition of done

A demo release is ready when:

- [ ] Clean setup works from documented instructions.
- [ ] All three tool groups are discoverable and callable through MCP.
- [ ] The 50-case evaluation comparison is reproducible.
- [ ] Failed cases include useful trajectory and metric evidence.
- [ ] Trace analysis identifies the planted bottleneck and retries.
- [ ] Regression guard blocks the planted behavior change using deterministic policy.
- [ ] Reports are exportable and link back to immutable run/baseline identifiers.
- [ ] Local demo works without paid API credentials.
- [ ] Tests and CI pass.
- [ ] README documents setup, architecture, tools, demo, security, limitations, and next steps.

## 12. Recommended first sprint

1. Audit the current repository and record its actual state.
2. Create the package skeleton, lockfile, config, logging, and CI.
3. Implement a minimal STDIO MCP server with one typed tool and one resource.
4. Create a deterministic sample agent and sanitized 50-case dataset.
5. Implement evaluation domain models and core metrics before adding LLM judging.
6. Complete the first end-to-end evaluation run and report.
7. Only then add trace ingestion and regression guard in the sequence above.

**Key sequencing principle:** make evaluation artifacts the shared foundation. Trace intelligence supplies execution evidence, and regression guard consumes immutable evaluation/trace artifacts. This keeps the three tools cohesive while allowing each service to evolve independently.
