# Implementation plan and status

Phase numbering follows [ROADMAP.md](../ROADMAP.md).

| Phase | Status | Notes |
|---|---|---|
| 0 Repository audit | Done | The repository started with only ROADMAP.md. The decisions are recorded in DECISIONS.md |
| 1 Foundation and MCP vertical slice | Done | uv project, settings, JSON logging to stderr, STDIO server, protocol tests (in-memory and subprocess) |
| 2 Evaluation engine MVP | Done, except PostgreSQL | Runs are stored in the write-once file store (D2) |
| 3 Trace intelligence MVP | Done, except the Langfuse adapter | OTLP/JSON ingestion through a tool and the CLI; no OTLP receiver endpoint |
| 4 Regression guard MVP | Done | CLI `gate` with committed baseline files; CI runs the example gate end to end |
| 5 Integrated demo and docs | Done | The demo is pinned by expected results. No screenshots or recording yet |
| 6 Hardening | Not started | |

## Next steps

1. `PostgresArtifactRepository` (SQLAlchemy 2 + Alembic) behind `ArtifactRepository`, plus a Compose service and integration tests.
2. OTLP/HTTP receiver, and a Langfuse import adapter.
3. Retention and deletion controls for artifacts.
4. Streamable HTTP transport with authentication and authorization.
5. Embedding-based semantic output comparison behind an adapter, kept out of the gate by default.
