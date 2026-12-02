# Contributing

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest --cov
```

- Keep MCP tools thin. Put behavior in `application/` (orchestration) or `domain/` (pure logic), and test it there.
- Put new providers (agents, judges, trace sources, storage) behind the interfaces in `adapters/` and `storage/`. Mock adapters must implement the same interface as real ones.
- Release-relevant metrics must be deterministic. Anything an LLM produces must be labelled `judge` and kept out of policy evaluation.
- Fixtures must be synthetic. If you change the sample agent or fixtures, regenerate with `uv run python examples/generate_fixtures.py` and update `demo/expected-results/summary.json` on purpose. Never update it just to make a test pass.
- Record significant technology choices in `docs/DECISIONS.md`.
