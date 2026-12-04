#!/usr/bin/env bash
# Evaluate the agent behind AGENT_URL and gate it against a committed baseline.
# Exit codes: 0 pass, 1 block, 2 input/configuration error.
#
#   AGENT_URL=http://127.0.0.1:8085/run examples/ci/run_gate.sh
#
# The agent's host must be in AGENTOPS_ALLOWED_AGENT_HOSTS; credentials go in
# AGENTOPS_AGENT_HEADERS (one host) or AGENTOPS_AGENT_HOST_HEADERS.
set -euo pipefail

: "${AGENT_URL:?set AGENT_URL to the agent endpoint}"
DATASET="${DATASET:-assistant-v1}"
BASELINE_FILE="${BASELINE_FILE:-examples/ci/baselines/assistant-v1.json}"
POLICY_FILE="${POLICY_FILE:-examples/ci/policy.json}"
PROMPT_VERSION="${PROMPT_VERSION:-candidate}"

RUN_ID=$(agentops-toolkit eval --dataset "$DATASET" --adapter http --endpoint "$AGENT_URL" \
  --prompt-version "$PROMPT_VERSION" \
  | python3 -c "import json, sys; print(json.load(sys.stdin)['run_id'])")
echo "candidate run: $RUN_ID" >&2

agentops-toolkit gate --baseline-file "$BASELINE_FILE" --run "$RUN_ID" --policy "$POLICY_FILE" --real
