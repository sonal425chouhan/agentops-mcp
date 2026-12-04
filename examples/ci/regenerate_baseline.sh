#!/usr/bin/env bash
# Re-create baselines/assistant-v1.json from the known-good example agent.
# Run from the repository root: examples/ci/regenerate_baseline.sh
set -euo pipefail

export AGENTOPS_DATA_DIR="$(mktemp -d)"
export AGENTOPS_ALLOWED_AGENT_HOSTS='["127.0.0.1"]'
export AGENTOPS_AGENT_HEADERS='{"Authorization": "Bearer ci-token"}'
export AGENTOPS_DATASET_DIRS='["examples/agent_wrapper/datasets"]'

uv run python examples/agent_wrapper/server.py --backend rule --port 8085 --token ci-token &
WRAPPER=$!
trap 'kill $WRAPPER; rm -rf "$AGENTOPS_DATA_DIR"' EXIT
sleep 2

RUN_ID=$(uv run agentops-toolkit eval --dataset assistant-v1 --adapter http \
  --endpoint http://127.0.0.1:8085/run --prompt-version rule-v1 \
  | uv run python -c "import json, sys; print(json.load(sys.stdin)['run_id'])")
uv run agentops-toolkit baseline capture --run "$RUN_ID" --label "example assistant (rule backend)" \
  --output examples/ci/baselines/assistant-v1.json
