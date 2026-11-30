"""Shared domain primitives: identifiers, hashing, errors, redaction, evidence."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import secrets
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")


class AgentOpsError(Exception):
    """Base class for errors that are safe to show to an MCP client."""

    code: str = "agentops_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(AgentOpsError):
    code = "not_found"


class ValidationFailedError(AgentOpsError):
    code = "validation_failed"


class ConflictError(AgentOpsError):
    code = "conflict"


class IncompatibleArtifactsError(AgentOpsError):
    code = "incompatible_artifacts"


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    """Time-ordered, collision-resistant identifier, e.g. ``run_20261104T133000Z_a1b2c3d4``."""
    stamp = utcnow().strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{stamp}_{secrets.token_hex(4)}"


def validate_id(value: str, *, what: str = "identifier") -> str:
    if not ID_PATTERN.match(value):
        raise ValidationFailedError(
            f"Invalid {what} {value!r}: use 1-128 characters from [A-Za-z0-9_.-], starting with a letter or digit."
        )
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def stable_hash(value: Any, length: int = 16) -> str:
    """Deterministic content hash used for config/dataset fingerprints."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()[:length]


# --------------------------------------------------------------------------- redaction

REDACTED = "[REDACTED]"

# Keys are split into lowercase segments on separators and camelCase boundaries, so
# ``user_password_hash``, ``x-api-key`` and ``accessToken`` match while ``bypass``,
# ``tokenizer`` and ``author`` do not.
_SEGMENT_SPLIT = re.compile(r"[^a-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SENSITIVE_SUBSTRINGS = ("password", "passwd", "passphrase", "secret", "credential", "authorization")
_SENSITIVE_SEGMENTS = {"pwd", "pass", "auth", "cookie", "cookies", "jwt", "bearer", "apikey", "privatekey"}
_SENSITIVE_PAIRS = {("api", "key"), ("private", "key"), ("access", "key"), ("session", "id")}
# A ``token(s)`` segment next to one of these is a usage counter or limit, not a credential:
# gen_ai.usage.input_tokens, llm.token_count.prompt, max_tokens, num_tokens, totalTokens.
_TOKEN_COUNTER_QUALIFIERS = {
    "usage",
    "count",
    "input",
    "output",
    "prompt",
    "completion",
    "total",
    "max",
    "min",
    "num",
    "reasoning",
    "cached",
    "cache",
    "limit",
}


def _key_segments(key: str) -> list[str]:
    return [seg for seg in _SEGMENT_SPLIT.split(_CAMEL.sub("_", key).lower()) if seg]


def is_sensitive_key(key: str) -> bool:
    segments = _key_segments(key)
    for i, seg in enumerate(segments):
        if seg in _SENSITIVE_SEGMENTS or any(sub in seg for sub in _SENSITIVE_SUBSTRINGS):
            return True
        if i + 1 < len(segments) and (seg, segments[i + 1]) in _SENSITIVE_PAIRS:
            return True
        if seg in ("token", "tokens") or seg.endswith(("token", "tokens")):
            neighbours = set(segments[max(0, i - 1) : i] + segments[i + 1 : i + 2])
            compound_counter = seg[: -len("tokens") if seg.endswith("tokens") else -len("token")]
            if "usage" in segments or neighbours & _TOKEN_COUNTER_QUALIFIERS:
                continue
            if compound_counter in _TOKEN_COUNTER_QUALIFIERS:  # e.g. "maxtokens" from "MAXTOKENS"
                continue
            return True
    return False


_PROMPT_KEY = re.compile(
    r"(gen_ai\.(prompt|completion|input\.messages|output\.messages|system_instructions)"
    r"|llm\.(prompts?|completions?|input_messages|output_messages)"
    r"|(^|\.)(input|output)\.value$)",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"(Bearer\s+[A-Za-z0-9\-._~+/]+=*|sk-[A-Za-z0-9_\-]{16,}|AKIA[0-9A-Z]{16}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}|xox[abpr]-[A-Za-z0-9\-]{10,}"
    r"|eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]*)"
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def is_loopback_host(host: str) -> bool:
    """True for ``localhost`` and loopback IP literals (127.0.0.0/8, ::1)."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def redact_text(text: str) -> str:
    text = _SECRET_VALUE.sub(REDACTED, text)
    return _EMAIL.sub("[EMAIL]", text)


def redact_value(key: str, value: Any, *, keep_prompts: bool = False) -> Any:
    if is_sensitive_key(key):
        return REDACTED
    if not keep_prompts and _PROMPT_KEY.search(key):
        return REDACTED
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return redact_mapping(value, keep_prompts=keep_prompts)
    if isinstance(value, list):
        return [redact_value(key, v, keep_prompts=keep_prompts) for v in value]
    return value


def redact_mapping(data: dict[str, Any], *, keep_prompts: bool = False) -> dict[str, Any]:
    return {k: redact_value(k, v, keep_prompts=keep_prompts) for k, v in data.items()}


def redact_url(url: str) -> str:
    """Drop userinfo and redact sensitive query parameters (and secret-looking values) in a URL."""
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

    try:
        parts = urlsplit(url)
    except ValueError:
        return redact_text(url)
    netloc = parts.hostname or ""
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    query = urlencode(
        [(k, REDACTED if is_sensitive_key(k) else redact_text(v)) for k, v in parse_qsl(parts.query, True)],
        safe="[]",
    )
    return redact_text(urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment)))


# --------------------------------------------------------------------------- evidence

ClaimKind = Literal["observed", "inferred"]


class Evidence(FrozenModel):
    """A pointer to the concrete artifact that supports a claim."""

    artifact: Literal["span", "case", "metric", "threshold", "trace"]
    ref: str = Field(description="Span ID, case ID, metric name, or rule name.")
    detail: str
    data: dict[str, Any] = Field(default_factory=dict)
