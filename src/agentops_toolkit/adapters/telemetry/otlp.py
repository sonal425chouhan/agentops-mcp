"""OTLP/JSON trace ingestion into the provider-neutral span model.

Accepts the OTLP/JSON encoding of ``ExportTraceServiceRequest``
(``{"resourceSpans": [{"resource": ..., "scopeSpans": [{"spans": [...]}]}]}``).
Trace and span IDs are hex strings per the OTLP/JSON spec.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime
from typing import Any

from agentops_toolkit.domain.common import ValidationFailedError, redact_mapping, redact_text
from agentops_toolkit.domain.traces import Span, SpanKind, Trace

_OTLP_KIND = {0: "UNSPECIFIED", 1: "INTERNAL", 2: "SERVER", 3: "CLIENT", 4: "PRODUCER", 5: "CONSUMER"}
_STATUS = {
    0: "unset",
    1: "ok",
    2: "error",
    "STATUS_CODE_UNSET": "unset",
    "STATUS_CODE_OK": "ok",
    "STATUS_CODE_ERROR": "error",
}
_KINDS: set[str] = {"agent", "llm", "tool", "retrieval", "http", "db", "internal"}


def _any_value(v: dict[str, Any]) -> Any:
    if "stringValue" in v:
        return v["stringValue"]
    if "intValue" in v:
        return int(v["intValue"])
    if "doubleValue" in v:
        return float(v["doubleValue"])
    if "boolValue" in v:
        return bool(v["boolValue"])
    if "arrayValue" in v:
        return [_any_value(x) for x in v["arrayValue"].get("values", [])]
    if "kvlistValue" in v:
        return _attributes(v["kvlistValue"].get("values", []))
    if "bytesValue" in v:
        return "[bytes]"
    return None


def _attributes(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {a["key"]: _any_value(a.get("value", {})) for a in items if "key" in a}


def classify(name: str, attrs: dict[str, Any], otlp_kind: str) -> SpanKind:
    explicit = attrs.get("agentops.span_kind")
    if isinstance(explicit, str) and explicit in _KINDS:
        return explicit  # type: ignore[return-value]
    op = str(attrs.get("gen_ai.operation.name", "")).lower()
    if op in ("chat", "text_completion", "generate_content", "embeddings"):
        return "llm"
    if op == "execute_tool":
        return "tool"
    if op in ("invoke_agent", "create_agent"):
        return "agent"
    if "db.system" in attrs or "db.system.name" in attrs:
        return "db"
    if "http.request.method" in attrs or "http.method" in attrs:
        return "http"
    lowered = name.lower()
    if "retriev" in lowered or "vector" in lowered:
        return "retrieval"
    return "internal"


_HEX_ID = re.compile(r"^[0-9a-fA-F]+$")


def _hex_id(value: Any, field: str, length: int) -> str:
    text = str(value)
    if len(text) != length or not _HEX_ID.match(text):
        raise ValueError(
            f"{field} must be {length} hex characters (OTLP/JSON encoding), got {text!r}; "
            "base64 IDs from protobuf-JSON exporters are not supported"
        )
    return text.lower()


def _normalize_kind(kind_raw: Any) -> str:
    if isinstance(kind_raw, int):
        return _OTLP_KIND.get(kind_raw, str(kind_raw))
    text = str(kind_raw).upper()
    return text.removeprefix("SPAN_KIND_")


def _list(container: dict[str, Any], *keys: str) -> list[Any]:
    for key in keys:
        if key in container:
            value = container[key]
            if not isinstance(value, list):
                raise ValueError(f"'{key}' must be a list")
            return value
    return []


def _parse_span(raw: Any, service: Any, keep_prompts: bool) -> Span:
    if not isinstance(raw, dict):
        raise ValueError("span must be an object")
    attrs = _attributes(_list(raw, "attributes"))
    otlp_kind = _normalize_kind(raw.get("kind", 0))
    status = raw.get("status") or {}
    if not isinstance(status, dict):
        raise ValueError("'status' must be an object")
    message = status.get("message")
    name = str(raw["name"])
    return Span(
        trace_id=_hex_id(raw["traceId"], "traceId", 32),
        span_id=_hex_id(raw["spanId"], "spanId", 16),
        parent_span_id=_hex_id(raw["parentSpanId"], "parentSpanId", 16) if raw.get("parentSpanId") else None,
        name=redact_text(name),
        kind=classify(name, attrs, otlp_kind),
        start_ns=int(raw["startTimeUnixNano"]),
        end_ns=int(raw["endTimeUnixNano"]),
        status=_STATUS.get(status.get("code", 0), "unset"),
        status_message=redact_text(str(message)) if message else None,
        attributes=redact_mapping(attrs, keep_prompts=keep_prompts),
        service=str(service) if service is not None else None,
        source_kind=otlp_kind,
    )


def parse_otlp_json(
    payload: dict[str, Any],
    *,
    keep_prompts: bool = False,
    max_spans: int = 5000,
    synthetic: bool = False,
    ingested_at: datetime,
) -> list[Trace]:
    """Parse and validate the whole payload before anything is stored (all-or-nothing ingest)."""
    if not isinstance(payload, dict) or "resourceSpans" not in payload:
        raise ValidationFailedError("Payload is not OTLP/JSON: missing 'resourceSpans'.")
    by_trace: dict[str, list[Span]] = defaultdict(list)
    count = 0
    try:
        for rs in _list(payload, "resourceSpans"):
            if not isinstance(rs, dict):
                raise ValueError("resourceSpans entries must be objects")
            resource = rs.get("resource") or {}
            service = _attributes(_list(resource, "attributes")).get("service.name")
            for ss in _list(rs, "scopeSpans", "instrumentationLibrarySpans"):
                if not isinstance(ss, dict):
                    raise ValueError("scopeSpans entries must be objects")
                for raw in _list(ss, "spans"):
                    count += 1
                    if count > max_spans:
                        raise ValidationFailedError(f"Trace payload exceeds the {max_spans}-span limit.")
                    try:
                        span = _parse_span(raw, service, keep_prompts)
                    except (KeyError, ValueError, TypeError, AttributeError) as exc:
                        raise ValidationFailedError(f"Invalid OTLP span #{count}: {exc}") from exc
                    by_trace[span.trace_id].append(span)
    except (ValueError, TypeError, AttributeError) as exc:  # ValidationFailedError is not caught here
        raise ValidationFailedError(f"Malformed OTLP/JSON payload: {exc}") from exc
    if not by_trace:
        raise ValidationFailedError("OTLP payload contained no spans.")
    return [
        Trace(
            trace_id=tid,
            source="otlp-json",
            synthetic=synthetic or any(s.attributes.get("agentops.synthetic") is True for s in spans),
            ingested_at=ingested_at,
            spans=spans,
        )
        for tid, spans in by_trace.items()
    ]
