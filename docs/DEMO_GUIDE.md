# Demo guide

All data in this demo is **synthetic**, and the release gate is **simulated**.

## Scripted

```bash
uv run agentops-toolkit demo          # narrated
uv run agentops-toolkit demo --json   # machine-readable summary
docker compose run --rm demo          # same, in a container
```

The deterministic part of the summary must equal [demo/expected-results/summary.json](../demo/expected-results/summary.json). `tests/e2e/test_demo.py` enforces this.

| Step | Expected result |
|---|---|
| Prompt A vs B | Task success 0.76 → 0.92. Rubric (judge) 0.20 → 0.93. Tool-call correctness 1.00 → 0.70 (the quality gain comes with more tool-call errors) |
| Failed cases (B) | 4 refunds skip `lookup_order` (`missing:lookup_order`) |
| Slow trace | 12 000 ms total. `retrieval.policy_search` takes 7 500 ms of exclusive time (62%). 2 unnecessary `lookup_order` retries waste 980 ms |
| Failure trace | Root-cause candidate `GET /orders/{id}` (504), which propagated through `tool.lookup_order` to the agent |
| Regression guard | Re-run of A → **pass**. `v3-faulty` → **block**: 10 critical tool regressions (`create_ticket` instead of `issue_refund`) and a task success drop of 0.20 |

## Interactive (MCP client)

1. "Run an evaluation on support-v1 with prompt v1, then with prompt v2."
2. "Compare the two runs. Which is better, and what got worse?"
3. "Show me the failed cases for the v2 run and open the trace for the first one."
4. "Ingest src/agentops_toolkit/samples/traces/slow-refund.otlp.json and explain why it took 12 seconds." (Paste the file contents. The tool takes the payload itself, not a path.)
5. "Capture a baseline from the v1 run."
6. "Evaluate prompt v3-faulty, detect regressions against the baseline and generate a release assessment."
7. "Export the regression report."
