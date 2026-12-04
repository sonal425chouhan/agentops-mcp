"""The committed CI example (examples/ci) must keep working: baseline, policy and gate."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from pathlib import Path

from pydantic import SecretStr

from agentops_toolkit.application.container import build_services
from agentops_toolkit.application.datasets import DatasetCatalog
from agentops_toolkit.application.evaluation_service import RunEvaluationRequest
from agentops_toolkit.config import PROJECT_ROOT, Settings
from agentops_toolkit.domain.evaluation import AgentRef
from agentops_toolkit.domain.policies import ReleasePolicy
from agentops_toolkit.domain.regression import Baseline

CI = PROJECT_ROOT / "examples" / "ci"
DATASETS = PROJECT_ROOT / "examples" / "agent_wrapper" / "datasets"


def test_committed_baseline_matches_the_dataset_it_gates() -> None:
    baseline = Baseline.model_validate_json((CI / "baselines" / "assistant-v1.json").read_text())
    dataset = DatasetCatalog([DATASETS], max_cases=1000).load("assistant-v1")
    # If this fails, the dataset changed: run examples/ci/regenerate_baseline.sh.
    assert baseline.dataset_hash == dataset.content_hash
    assert baseline.aggregate.task_success_rate == 1.0
    ReleasePolicy.model_validate_json((CI / "policy.json").read_text())


async def test_known_good_agent_passes_the_committed_gate(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("ci_wrapper", PROJECT_ROOT / "examples/agent_wrapper/server.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    server = module.make_server("127.0.0.1", 0, module.run_rule_based, token="ci-token")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        settings = Settings(
            data_dir=tmp_path / "fresh-runner",
            dataset_dirs=[DATASETS],
            allowed_agent_hosts=["127.0.0.1"],
            agent_headers={"Authorization": SecretStr("Bearer ci-token")},
            log_level="WARNING",
            _env_file=None,  # type: ignore[call-arg]
        )
        services = build_services(settings)
        run = await services.evaluation.run(
            RunEvaluationRequest(
                dataset_id="assistant-v1",
                agent=AgentRef(
                    adapter="http", endpoint=f"http://127.0.0.1:{server.server_address[1]}/run", prompt_version="ci"
                ),
            )
        )
        baseline = Baseline.model_validate(json.loads((CI / "baselines" / "assistant-v1.json").read_text()))
        imported = services.regression.import_baseline(baseline)
        report = services.regression.detect(imported.baseline_id, run.run_id)
        policy = ReleasePolicy.model_validate_json((CI / "policy.json").read_text())
        assessment = services.regression.assess(report.report_id, policy)
        assert assessment.decision == "pass", assessment.summary
    finally:
        server.shutdown()
        server.server_close()
