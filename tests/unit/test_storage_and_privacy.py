from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentops_toolkit.adapters.telemetry.otlp import parse_otlp_json
from agentops_toolkit.config import SAMPLES_DIR
from agentops_toolkit.domain.common import (
    REDACTED,
    ConflictError,
    NotFoundError,
    ValidationFailedError,
    redact_mapping,
    utcnow,
)
from agentops_toolkit.domain.policies import ReleasePolicy
from agentops_toolkit.storage.artifacts import FileArtifactStore


def test_store_is_write_once(tmp_path: Path) -> None:
    store = FileArtifactStore(tmp_path)
    store.put("assessments", "a1", ReleasePolicy())
    with pytest.raises(ConflictError):
        store.put("assessments", "a1", ReleasePolicy(version="2"))
    assert store.get("assessments", "a1", ReleasePolicy).version == "1"
    assert store.list_ids("assessments") == ["a1"]
    assert list((tmp_path / "assessments").glob(".tmp-*")) == []


@pytest.mark.parametrize("bad", ["../etc/passwd", "a/b", "", ".hidden", "x" * 200])
def test_store_rejects_unsafe_ids(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValidationFailedError):
        FileArtifactStore(tmp_path).get("runs", bad, ReleasePolicy)


def test_store_not_found(tmp_path: Path) -> None:
    with pytest.raises(NotFoundError):
        FileArtifactStore(tmp_path).get("runs", "missing", ReleasePolicy)


def test_claim_key_is_first_writer_wins(tmp_path: Path) -> None:
    store = FileArtifactStore(tmp_path)
    assert store.claim_key("ns", "k", "v1") == "v1"
    assert store.claim_key("ns", "k", "v2") == "v1"
    assert store.lookup_key("ns", "k") == "v1"
    assert store.lookup_key("ns", "other") is None


def test_key_binding_records_fingerprint_and_claim_time(tmp_path: Path) -> None:
    store = FileArtifactStore(tmp_path)
    store.claim_key("ns", "k", "v1", fingerprint="abc")
    binding = store.key_binding("ns", "k")
    assert binding is not None
    assert (binding.value, binding.fingerprint) == ("v1", "abc")
    assert binding.claimed_at is not None
    assert store.key_binding("ns", "other") is None


def test_redaction() -> None:
    data = redact_mapping(
        {
            "Authorization": "Bearer abc",
            "api_key": "x",
            "note": "contact jane@example.com with sk-abcdefghijklmnopqrstuv",
            "gen_ai.prompt": "secret prompt",
            "nested": {"password": "p", "ok": 1},
        }
    )
    assert data["Authorization"] == REDACTED and data["api_key"] == REDACTED
    assert "jane@example.com" not in data["note"] and "sk-abc" not in data["note"]
    assert data["gen_ai.prompt"] == REDACTED
    assert data["nested"] == {"password": REDACTED, "ok": 1}
    assert redact_mapping({"gen_ai.prompt": "keep"}, keep_prompts=True)["gen_ai.prompt"] == "keep"


def test_otlp_parsing_and_redaction() -> None:
    payload = json.loads((SAMPLES_DIR / "traces/failing-order-lookup.otlp.json").read_text())
    [trace] = parse_otlp_json(payload, ingested_at=utcnow())
    by_name = {s.name: s for s in trace.spans}
    http = by_name["GET /orders/{id}"]
    assert http.kind == "http" and http.status == "error"
    assert http.attributes["http.request.header.authorization"] == REDACTED
    assert by_name["llm.plan"].kind == "llm"
    assert by_name["llm.plan"].attributes["gen_ai.prompt"] == REDACTED
    assert by_name["tool.lookup_order"].kind == "tool"
    assert trace.synthetic
    assert http.service == "support-agent-demo"


def test_otlp_rejects_bad_payloads() -> None:
    with pytest.raises(ValidationFailedError):
        parse_otlp_json({"foo": 1}, ingested_at=utcnow())
    with pytest.raises(ValidationFailedError):
        parse_otlp_json({"resourceSpans": [{"scopeSpans": [{"spans": [{"name": "x"}]}]}]}, ingested_at=utcnow())
    many = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "ab" * 16,
                                "spanId": f"{i:016x}",
                                "name": "s",
                                "startTimeUnixNano": "1",
                                "endTimeUnixNano": "2",
                            }
                            for i in range(5)
                        ]
                    }
                ]
            }
        ]
    }
    with pytest.raises(ValidationFailedError, match="span limit"):
        parse_otlp_json(many, max_spans=3, ingested_at=utcnow())


@pytest.mark.parametrize(
    "key",
    [
        "password",
        "user_password_hash",
        "password_confirmation",
        "db_password_encrypted",
        "pwd",
        "passwd",
        "refresh_tokens",
        "access_tokens",
        "accessToken",
        "auth_token",
        "token",
        "api_key",
        "x-api-key",
        "apiKey",
        "Authorization",
        "http.request.header.authorization",
        "jwt",
        "client_secret",
        "private_key",
        "session_id",
        "cookie",
        "credentials",
    ],
)
def test_sensitive_keys_are_redacted(key: str) -> None:
    assert redact_mapping({key: "value"})[key] == REDACTED


@pytest.mark.parametrize(
    "key",
    [
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "llm.token_count.prompt",
        "llm.token_count.completion",
        "gen_ai.request.max_tokens",
        "totalTokens",
        "prompt_tokens",
        "tokenizer",
        "bypass",
        "author",
        "passenger",
        "compass",
    ],
)
def test_usage_counters_and_lookalikes_survive(key: str) -> None:
    assert redact_mapping({key: 42})[key] == 42


def test_jwt_values_and_urls_are_redacted() -> None:
    from agentops_toolkit.domain.common import redact_text, redact_url

    assert "eyJ" not in redact_text("id eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.abcDEF123")
    url = redact_url("https://user:hunter2@agent.local:8443/run?api_key=sk-zzz&q=ok&to=a@b.com")
    assert url == "https://agent.local:8443/run?api_key=[REDACTED]&q=ok&to=[EMAIL]"


def _otlp(spans: list[dict[str, object]]) -> dict[str, object]:
    return {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}


def _raw_span(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "traceId": "ab" * 16,
        "spanId": "cd" * 8,
        "name": "s",
        "startTimeUnixNano": "1",
        "endTimeUnixNano": "2",
    }
    return {**base, **overrides}


def test_otlp_redacts_span_names_and_status_messages() -> None:
    [t] = parse_otlp_json(
        _otlp([_raw_span(name="GET bob@corp.com", status={"code": 2, "message": "denied Bearer abcdefghijklmnop"})]),
        ingested_at=utcnow(),
    )
    assert t.spans[0].name == "GET [EMAIL]"
    assert t.spans[0].status_message == "denied [REDACTED]"


@pytest.mark.parametrize(
    "payload",
    [
        {"resourceSpans": "x"},
        {"resourceSpans": [{"scopeSpans": "x"}]},
        {"resourceSpans": [{"scopeSpans": [{"spans": ["x"]}]}]},
        _otlp([_raw_span(traceId="q83vEjRWeJA=")]),
        _otlp([_raw_span(spanId="xyz")]),
    ],
)
def test_otlp_malformed_payloads_raise_validation_errors(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationFailedError):
        parse_otlp_json(payload, ingested_at=utcnow())


def test_otlp_span_kind_normalization() -> None:
    [t] = parse_otlp_json(
        _otlp([_raw_span(kind=3), _raw_span(spanId="ef" * 8, kind="SPAN_KIND_CLIENT")]), ingested_at=utcnow()
    )
    assert [s.source_kind for s in t.spans] == ["CLIENT", "CLIENT"]


def test_release_key_only_unbinds_matching_value(tmp_path: Path) -> None:
    store = FileArtifactStore(tmp_path)
    store.claim_key("ns", "k", "v1")
    assert store.release_key("ns", "k", "other") is False
    assert store.release_key("ns", "k", "v1") is True
    assert store.claim_key("ns", "k", "v2") == "v2"


def test_logs_redact_tracebacks_and_text_format() -> None:
    import logging
    import sys

    from agentops_toolkit.observability.logging import JsonFormatter, RedactingTextFormatter

    try:
        raise RuntimeError("Bearer sk-abcdefghijklmnop1234 alice@example.com")
    except RuntimeError:
        record = logging.LogRecord("x", logging.ERROR, __file__, 1, "crash for bob@example.com", None, sys.exc_info())
    as_json = JsonFormatter().format(record)
    as_text = RedactingTextFormatter("%(message)s").format(record)
    for out in (as_json, as_text):
        assert "sk-abcdefghijklmnop1234" not in out
        assert "alice@example.com" not in out and "bob@example.com" not in out
