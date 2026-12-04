# Release gate in CI

The gate compares a candidate evaluation run with a **baseline committed next to the agent**,
so it works on a fresh CI runner with an empty data directory.

| File | Purpose |
|---|---|
| [run_gate.sh](run_gate.sh) | Evaluates the agent at `AGENT_URL` and runs `gate --baseline-file`. Exit 0 pass, 1 block, 2 input error |
| [baselines/assistant-v1.json](baselines/assistant-v1.json) | Baseline of the example assistant (`examples/agent_wrapper`, rule backend) |
| [policy.json](policy.json) | Release policy. Latency and cost rules are off because the example agent answers in under a millisecond, where percentage changes are noise |
| [regenerate_baseline.sh](regenerate_baseline.sh) | Re-creates the baseline from the known-good agent |
| [agent-release-gate.yml](agent-release-gate.yml) | GitHub Actions workflow to copy into the agent's repository |

Try it locally:

```bash
uv run python examples/agent_wrapper/server.py --backend rule --port 8085 --token ci-token &
export AGENTOPS_DATA_DIR=$(mktemp -d) AGENTOPS_ALLOWED_AGENT_HOSTS='["127.0.0.1"]' \
  AGENTOPS_AGENT_HEADERS='{"Authorization": "Bearer ci-token"}' \
  AGENTOPS_DATASET_DIRS='["examples/agent_wrapper/datasets"]' AGENT_URL=http://127.0.0.1:8085/run
PATH="$PWD/.venv/bin:$PATH" examples/ci/run_gate.sh    # -> "decision": "pass", exit 0
```

To capture a baseline for your own agent, evaluate a known-good version and export it:

```bash
agentops-toolkit baseline capture --run <run_id> --output baselines/my-agent.json
```

Baselines are immutable: importing the same file again is a no-op, and a different
baseline under an existing ID is refused.
