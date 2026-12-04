# MCP client setup

The server speaks MCP over STDIO. Logs go to stderr and only protocol messages go to stdout. Replace `/absolute/path/to/agentops-toolkit` with your clone's path.

## Claude Code

```bash
claude mcp add agentops-toolkit -- uv run --directory /absolute/path/to/agentops-toolkit agentops-toolkit serve
```

## Claude Desktop

Merge [examples/mcp-client-config/claude_desktop_config.json](../examples/mcp-client-config/claude_desktop_config.json) into `claude_desktop_config.json`, then restart the app.

## VS Code

Copy [examples/mcp-client-config/vscode-mcp.json](../examples/mcp-client-config/vscode-mcp.json) to `.vscode/mcp.json` in the toolkit workspace.

## Cursor

Add the same `command`/`args`/`env` block as for Claude Desktop under `mcpServers` in `~/.cursor/mcp.json`.

## Docker

```bash
docker build -t agentops-toolkit .
# Client command: docker run -i --rm -v agentops-data:/data agentops-toolkit serve
```

## Verify the connection

Ask the client to call `list_artifacts` with `kind="datasets"`. It should return `support-v1`. Then try:

> Run an evaluation of the sample support agent on support-v1 with prompt v1 and then v2, and compare them.

## Evaluating an arbitrary HTTP agent

For agents that do not speak the toolkit's canonical HTTP contract, call `run_agent_evaluation` with
`agent_adapter="generic_http"` and an `agent_parameters` mapping instead of adding a wrapper:

```json
{
  "dataset_id": "my-agent-v1",
  "agent_adapter": "generic_http",
  "endpoint": "http://127.0.0.1:8000/chat",
  "agent_parameters": {
    "preset": "fastapi_chat",
    "response": {"output": "response"}
  }
}
```

Presets are `fastapi_chat`, `openai_chat`, `ollama_chat` and `text_only`; `request` and `response`
override preset fields. Custom template values go under `parameters`. Keep `AGENTOPS_ALLOWED_AGENT_HOSTS` set to the agent host, and put its auth headers in `AGENTOPS_AGENT_HOST_HEADERS`.

Long evaluations report progress after each case when the client sends a progress token.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| The client reports invalid JSON or the server disconnects | Something wrote to stdout. Make sure nothing in your environment prints on startup, such as a shell profile run by a wrapper script |
| `Dataset 'x' not found` | Put `<id>.json` in `src/agentops_toolkit/samples/datasets/`, or set `AGENTOPS_DATASET_DIRS='["/path"]'` |
| `Agent host … is not allowed` | Add the host to `AGENTOPS_ALLOWED_AGENT_HOSTS='["agent.internal"]'` |
| `This idempotency key was already used for a different request` | The key was already used for another request. Use a new key |
| `A caller-supplied policy may only tighten the server policy` | The policy passed to `generate_release_assessment` is looser than `AGENTOPS_POLICY_FILE`. Tighten it or change the server's policy file |
| Rubric scores are missing when using `judge="llm"` | Check that Ollama is running at `AGENTOPS_JUDGE_BASE_URL` (default `http://localhost:11434`) and the model is installed (`ollama pull qwen3:1.7b`), or use `judge="deterministic"`. Judge failures do not fail the case. |
| `judge='llm' ... requires AGENTOPS_JUDGE_MODEL` with LiteLLM | Set `AGENTOPS_JUDGE_MODEL`, install `litellm`, or switch to the default Ollama provider. |
