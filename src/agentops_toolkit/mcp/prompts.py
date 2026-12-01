"""MCP prompts: reusable instructions a client can fill in."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer


def register(server: MCPServer) -> None:
    @server.prompt(title="Generate evaluation rubric")
    def generate_evaluation_rubric(task_goal: str, success_criteria: str = "", domain: str = "") -> str:
        """Draft a rubric (and deterministic checks) for evaluating an agent on a task."""
        return f"""Help me design an evaluation rubric for an AI agent.

Task goal: {task_goal}
Known success criteria: {success_criteria or "(none given)"}
Domain: {domain or "(unspecified)"}

Produce JSON compatible with the AgentOps Toolkit dataset format:
1. "rubric": 3-6 criteria, each {{"id", "description", "any_of": [phrases a deterministic judge can match], "weight"}}.
2. For each criterion, say whether it can be checked deterministically (exact content, tool calls,
   arguments) or needs judgment. Prefer deterministic checks; judged criteria are reported separately
   and never drive release decisions.
3. 3 example cases, each with "case_id", "input", "expected_tool_calls" (name, arguments subset,
   critical), "forbidden_tools", and "must_include".
Keep fixtures synthetic: no real customer data."""

    @server.prompt(title="Investigate a failed evaluation run")
    def investigate_evaluation_run(run_id: str) -> str:
        """Guided investigation of an evaluation run's failures using the toolkit's tools."""
        return f"""Investigate evaluation run {run_id} with the AgentOps tools:
1. Call inspect_failed_cases(run_id="{run_id}") and group failures by failure_reason_counts.
2. For the largest group, open one case's trace with analyze_agent_trace and, if it errored,
   identify_failure_chain.
3. Report: what failed, the evidence (case IDs, span IDs, timestamps), and which claims are
   observed vs inferred. Do not speculate beyond the evidence."""
