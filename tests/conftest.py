from __future__ import annotations

from pathlib import Path

import pytest

from agentops_toolkit.application.container import Services, build_services
from agentops_toolkit.config import PROJECT_ROOT, SAMPLES_DIR, Settings

FIXTURES = PROJECT_ROOT / "tests" / "fixtures"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        dataset_dirs=[SAMPLES_DIR / "datasets", FIXTURES / "datasets"],
        log_level="WARNING",
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture
def services(settings: Settings) -> Services:
    return build_services(settings)
