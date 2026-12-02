from __future__ import annotations

import pytest

from agentops_toolkit.application.container import Services
from agentops_toolkit.demo import deterministic_view, load_expected, run_demo

pytestmark = pytest.mark.e2e

SECRETS = ["jane.doe@example.com", "sk-demo-not-a-real-key", "SYNTHETIC PROMPT"]


async def test_demo_matches_expected_results(services: Services) -> None:
    summary = await run_demo(services, verbose=False)
    assert deterministic_view(summary) == load_expected()


async def test_demo_runs_without_credentials_and_leaks_no_secrets(services: Services) -> None:
    assert services.settings.judge_api_key is None
    await run_demo(services, verbose=False)
    for path in services.settings.data_dir.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            for secret in SECRETS:
                assert secret not in text, f"{secret!r} leaked into {path}"
