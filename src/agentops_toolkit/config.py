"""Validated settings with safe defaults.

All settings are read from environment variables prefixed with ``AGENTOPS_`` (or a
local ``.env`` file). Nothing here requires a paid credential: the default
configuration runs the deterministic sample agent and the deterministic judge.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # source checkout only (tests, demo expected results)
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"  # shipped inside the package/wheel


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENTOPS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Field(
        default=Path(".agentops-data"),
        description="Root directory for immutable run, trace, baseline and report artifacts.",
    )
    dataset_dirs: list[Path] = Field(
        default_factory=lambda: [SAMPLES_DIR / "datasets"],
        description="Directories searched for <dataset_id>.json evaluation datasets.",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "text"] = "json"

    # Execution limits
    max_inline_cases: int = Field(default=200, ge=1)
    max_dataset_cases: int = Field(default=1000, ge=1)
    max_repeat_count: int = Field(default=10, ge=1)
    case_timeout_seconds: float = Field(default=30.0, gt=0)
    max_concurrency: int = Field(default=8, ge=1)
    max_trace_spans: int = Field(default=5000, ge=1)
    max_payload_bytes: int = Field(default=2_000_000, ge=1)
    max_result_items: int = Field(default=50, ge=1)
    idempotency_claim_ttl_seconds: float = Field(
        default=6 * 3600,
        gt=0,
        description="An idempotency claim whose run was never stored is released after this long (crash recovery).",
    )

    # Release policy used when none is given. MCP clients may only supply stricter policies.
    policy_file: Path | None = Field(default=None, description="JSON ReleasePolicy owned by the operator.")

    # Privacy
    store_prompt_content: bool = Field(
        default=False,
        description="Persist raw prompt/completion span attributes. Off by default.",
    )

    # Network: HTTP agent endpoints are refused unless explicitly allowed.
    allowed_agent_hosts: list[str] = Field(default_factory=list)
    agent_headers: dict[str, SecretStr] = Field(
        default_factory=dict,
        description=(
            'HTTP headers for the agent, e.g. {"Authorization": "Bearer ..."} (JSON). Only used when exactly one '
            "host is allow-listed, so a credential cannot be sent to another host. Never stored or logged; "
            "refused over plain HTTP to non-loopback hosts."
        ),
    )
    agent_host_headers: dict[str, dict[str, SecretStr]] = Field(
        default_factory=dict,
        description='Headers per agent host, e.g. {"agent.internal": {"Authorization": "Bearer ..."}} (JSON).',
    )

    # Optional LLM judge. The default provider is a local Ollama server.
    judge_provider: Literal["ollama", "litellm"] = "ollama"
    judge_model: str | None = Field(
        default=None, description="Unset => provider default (Ollama: qwen3:1.7b). Required for litellm."
    )
    judge_base_url: str = "http://localhost:11434"
    judge_timeout_seconds: float = Field(default=60.0, gt=0)
    judge_max_concurrency: int = Field(
        default=2, ge=1, description="Concurrent judge calls; keep low for a local Ollama server."
    )
    judge_api_key: SecretStr | None = None

    # Cost estimation for agents that report tokens but not cost (USD per 1K tokens). Unset means
    # no estimate: a made-up price would make the cost gate compare invented numbers.
    default_input_cost_per_1k: float | None = Field(default=None, ge=0)
    default_output_cost_per_1k: float | None = Field(default=None, ge=0)


DEFAULT_OLLAMA_JUDGE_MODEL = "qwen3:1.7b"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
