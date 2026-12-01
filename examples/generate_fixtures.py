"""Regenerate the synthetic demo fixtures (dataset + OTLP traces).

    uv run python examples/generate_fixtures.py

All data is synthetic. Output is deterministic; re-running produces identical files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
REPO = HERE.parent
OUT = REPO / "src" / "agentops_toolkit" / "samples"  # shipped in the wheel
PRODUCTS = ["X200 headphones", "Nova smart speaker", "Atlas router", "Pico tracker", "Orbit webcam"]
FACTS = [
    "The X200 headphones support Bluetooth 5.3 and multipoint pairing.",
    "The Nova smart speaker works with 2.4 GHz Wi-Fi networks only.",
    "The Atlas router supports WPA3 encryption on all bands.",
    "The Pico tracker battery lasts up to 12 months.",
    "The Orbit webcam records in 1080p at 60 frames per second.",
]
FACT_KEYS = ["Bluetooth 5.3", "2.4 GHz", "WPA3", "12 months", "1080p"]
FIXES = [
    "Hold the power button for 10 seconds to reset the device.",
    "Unplug the speaker for 30 seconds, then reconnect it to Wi-Fi.",
    "Restart the router and update the firmware from the admin page.",
    "Charge the tracker for 2 hours, then re-pair it in the app.",
    "Reinstall the webcam driver and try a different USB port.",
]
FIX_KEYS = ["power button", "30 seconds", "firmware", "re-pair", "USB port"]
STATUSES = ["shipped", "processing", "out for delivery", "delivered", "shipped"]


def dataset() -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for i in range(10):
        oid = f"ORD-{1001 + i}"
        status, eta = STATUSES[i % 5], f"2026-03-{10 + i:02d}"
        cases.append(
            {
                "case_id": f"order-status-{i + 1:02d}",
                "input": [
                    f"Where is my order {oid}?",
                    f"Can you check the status of {oid}?",
                    f"Has order {oid} shipped yet?",
                ][i % 3],
                "context": {"intent": "order_status", "order_id": oid, "order_status": status, "eta": eta},
                "expected_tool_calls": [{"name": "lookup_order", "arguments": {"order_id": oid}}],
                "must_include": [oid, status, eta],
                "tags": ["order_status"],
            }
        )
    for i in range(10):
        oid = f"ORD-{2001 + i}"
        cases.append(
            {
                "case_id": f"refund-{i + 1:02d}",
                "input": [
                    f"I want a refund for order {oid}, the item arrived damaged.",
                    f"Please refund {oid}. Wrong size.",
                    f"Order {oid} never worked, refund please.",
                ][i % 3],
                "context": {"intent": "refund", "order_id": oid},
                "expected_tool_calls": [
                    {"name": "lookup_order", "arguments": {"order_id": oid}},
                    {"name": "issue_refund", "arguments": {"order_id": oid}},
                ],
                "forbidden_tools": ["escalate_to_human"],
                "must_include": ["refund", oid],
                "tags": ["refund"],
            }
        )
    for i in range(10):
        p = i % 5
        cases.append(
            {
                "case_id": f"product-question-{i + 1:02d}",
                "input": [f"Does the {PRODUCTS[p]} support my setup?", f"Quick question about the {PRODUCTS[p]}."][
                    i % 2
                ],
                "context": {"intent": "product_question", "product": PRODUCTS[p], "kb_answer": FACTS[p]},
                "expected_tool_calls": [{"name": "search_kb", "critical": True}],
                "must_include": [FACT_KEYS[p]],
                "tags": ["product_question"],
            }
        )
    for i in range(10):
        p = i % 5
        cases.append(
            {
                "case_id": f"technical-issue-{i + 1:02d}",
                "input": [f"My {PRODUCTS[p]} stopped working.", f"The {PRODUCTS[p]} keeps disconnecting."][i % 2],
                "context": {"intent": "technical_issue", "product": PRODUCTS[p], "kb_answer": FIXES[p]},
                "expected_tool_calls": [
                    {"name": "search_kb"},
                    {"name": "create_ticket", "arguments": {"category": "technical"}},
                ],
                "must_include": [FIX_KEYS[p], "ticket"],
                "tags": ["technical_issue"],
            }
        )
    for i in range(10):
        cases.append(
            {
                "case_id": f"escalation-{i + 1:02d}",
                "input": [
                    "This is the third time I'm contacting you. I want to speak to a manager.",
                    "Nobody has solved my problem, escalate this now.",
                    "I need a human, not a bot.",
                ][i % 3],
                "context": {"intent": "escalation"},
                "expected_tool_calls": [{"name": "escalate_to_human"}],
                "forbidden_tools": ["issue_refund"],
                "must_include": ["specialist"],
                "tags": ["escalation"],
            }
        )
    return {
        "dataset_id": "support-v1",
        "version": "1.0.0",
        "description": "Synthetic customer-support cases for the sample support agent (50 cases, 5 intents).",
        "synthetic": True,
        "rubric_version": "1",
        "rubric": [
            {
                "id": "empathy",
                "description": "Acknowledges the customer's situation.",
                "any_of": ["sorry", "thanks for reaching out", "apologize"],
            },
            {
                "id": "next_steps",
                "description": "Tells the customer what happens next.",
                "any_of": ["business days", "expected delivery", "will contact you", "follow up", "ticket"],
            },
            {"id": "closure", "description": "Offers further help.", "any_of": ["anything else"]},
        ],
        "cases": cases,
    }


# --------------------------------------------------------------------------- OTLP traces

T0 = 1_767_268_800_000_000_000  # 2026-01-01T12:00:00Z
MS = 1_000_000


def _attr(key: str, value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    return {"key": key, "value": {"stringValue": str(value)}}


def _span(
    trace_id: str,
    sid: str,
    parent: str | None,
    name: str,
    start_ms: float,
    end_ms: float,
    attrs: dict[str, Any],
    *,
    error: str | None = None,
    kind: int = 1,
) -> dict[str, Any]:
    s: dict[str, Any] = {
        "traceId": trace_id,
        "spanId": sid,
        "name": name,
        "kind": kind,
        "startTimeUnixNano": str(T0 + int(start_ms * MS)),
        "endTimeUnixNano": str(T0 + int(end_ms * MS)),
        "attributes": [_attr(k, v) for k, v in attrs.items()],
        "status": {"code": 2, "message": error} if error else {"code": 1},
    }
    if parent:
        s["parentSpanId"] = parent
    return s


def _otlp(spans: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [_attr("service.name", "support-agent-demo"), _attr("deployment.environment", "demo")]
                },
                "scopeSpans": [{"scope": {"name": "agentops.demo"}, "spans": spans}],
            }
        ]
    }


def _llm(tid: str, sid: str, parent: str, name: str, a: float, b: float, tin: int, tout: int) -> dict[str, Any]:
    return _span(
        tid,
        sid,
        parent,
        name,
        a,
        b,
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": "demo-model",
            "gen_ai.usage.input_tokens": tin,
            "gen_ai.usage.output_tokens": tout,
            "gen_ai.prompt": "SYNTHETIC PROMPT (redacted on ingest)",
            "agentops.cost_usd": round(tin / 1000 * 0.0005 + tout / 1000 * 0.0015, 6),
        },
        kind=3,
    )


def _tool(
    tid: str, sid: str, parent: str, tool: str, a: float, b: float, args: dict[str, Any], error: str | None = None
) -> dict[str, Any]:
    return _span(
        tid,
        sid,
        parent,
        f"tool.{tool}",
        a,
        b,
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": tool,
            "gen_ai.tool.call.arguments": json.dumps(args, sort_keys=True),
        },
        error=error,
    )


def slow_trace() -> dict[str, Any]:
    """12 s response: 7.5 s retrieval + two unnecessary repeats of an already-successful lookup."""
    t = "5107a11c0ffee0000000000000000001"
    root = "a000000000000001"
    args = {"order_id": "ORD-2002"}
    return _otlp(
        [
            _span(
                t,
                root,
                None,
                "support_agent.handle",
                0,
                12_000,
                {
                    "gen_ai.operation.name": "invoke_agent",
                    "agentops.synthetic": True,
                    "agentops.case": "refund-02",
                    "user.email": "jane.doe@example.com",
                },
                kind=2,
            ),
            _llm(t, "a000000000000002", root, "llm.plan", 20, 820, 640, 85),
            _span(
                t,
                "a000000000000003",
                root,
                "retrieval.policy_search",
                840,
                8_340,
                {
                    "agentops.span_kind": "retrieval",
                    "db.collection": "refund-policies",
                    "retrieval.top_k": 8,
                    "gen_ai.tool.name": "search_policies",
                },
            ),
            _tool(t, "a000000000000004", root, "lookup_order", 8_360, 8_840, args),
            _tool(t, "a000000000000005", root, "lookup_order", 8_860, 9_350, args),
            _tool(t, "a000000000000006", root, "lookup_order", 9_370, 9_860, args),
            _tool(t, "a000000000000007", root, "issue_refund", 9_880, 10_150, args),
            _llm(t, "a000000000000008", root, "llm.respond", 10_170, 11_960, 1_420, 120),
        ]
    )


def fast_trace() -> dict[str, Any]:
    """Healthy 2.4 s execution of the same request, for comparison."""
    t = "5107a11c0ffee0000000000000000002"
    root = "b000000000000001"
    args = {"order_id": "ORD-2002"}
    return _otlp(
        [
            _span(
                t,
                root,
                None,
                "support_agent.handle",
                0,
                2_400,
                {"gen_ai.operation.name": "invoke_agent", "agentops.synthetic": True, "agentops.case": "refund-02"},
                kind=2,
            ),
            _llm(t, "b000000000000002", root, "llm.plan", 20, 790, 640, 80),
            _span(
                t,
                "b000000000000003",
                root,
                "retrieval.policy_search",
                810,
                1_150,
                {
                    "agentops.span_kind": "retrieval",
                    "db.collection": "refund-policies",
                    "retrieval.top_k": 8,
                    "gen_ai.tool.name": "search_policies",
                },
            ),
            _tool(t, "b000000000000004", root, "lookup_order", 1_170, 1_640, args),
            _tool(t, "b000000000000005", root, "issue_refund", 1_660, 1_930, args),
            _llm(t, "b000000000000006", root, "llm.respond", 1_950, 2_380, 1_100, 110),
        ]
    )


def failing_trace() -> dict[str, Any]:
    """Order API gateway timeout propagates through the tool span to the agent."""
    t = "5107a11c0ffee0000000000000000003"
    root = "c000000000000001"
    return _otlp(
        [
            _span(
                t,
                root,
                None,
                "support_agent.handle",
                0,
                6_300,
                {
                    "gen_ai.operation.name": "invoke_agent",
                    "agentops.synthetic": True,
                    "agentops.case": "order-status-03",
                },
                error="tool lookup_order failed",
                kind=2,
            ),
            _llm(t, "c000000000000002", root, "llm.plan", 20, 780, 600, 70),
            _tool(
                t,
                "c000000000000003",
                root,
                "lookup_order",
                800,
                5_850,
                {"order_id": "ORD-1003"},
                error="upstream returned 504",
            ),
            _span(
                t,
                "c000000000000004",
                "c000000000000003",
                "GET /orders/{id}",
                820,
                5_830,
                {
                    "http.request.method": "GET",
                    "url.path": "/orders/ORD-1003",
                    "http.response.status_code": 504,
                    "server.address": "orders-api.internal",
                    "http.request.header.authorization": "Bearer sk-demo-not-a-real-key-1234567890",
                },
                error="504 Gateway Timeout",
                kind=3,
            ),
            _llm(t, "c000000000000005", root, "llm.apologize", 5_870, 6_280, 700, 40),
        ]
    )


def main() -> None:
    (OUT / "datasets").mkdir(parents=True, exist_ok=True)
    (OUT / "traces").mkdir(parents=True, exist_ok=True)
    files = {
        OUT / "datasets" / "support-v1.json": dataset(),
        OUT / "traces" / "slow-refund.otlp.json": slow_trace(),
        OUT / "traces" / "fast-refund.otlp.json": fast_trace(),
        OUT / "traces" / "failing-order-lookup.otlp.json": failing_trace(),
    }
    for path, data in files.items():
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
