"""Composition root: builds services from settings."""

from __future__ import annotations

from dataclasses import dataclass

from agentops_toolkit.application.datasets import DatasetCatalog
from agentops_toolkit.application.evaluation_service import EvaluationService
from agentops_toolkit.application.regression_service import RegressionService
from agentops_toolkit.application.trace_service import TraceService
from agentops_toolkit.config import Settings
from agentops_toolkit.storage.artifacts import FileArtifactStore


@dataclass(frozen=True)
class Services:
    settings: Settings
    store: FileArtifactStore
    datasets: DatasetCatalog
    evaluation: EvaluationService
    traces: TraceService
    regression: RegressionService


def build_services(settings: Settings) -> Services:
    store = FileArtifactStore(settings.data_dir)
    datasets = DatasetCatalog(settings.dataset_dirs, max_cases=settings.max_dataset_cases)
    return Services(
        settings=settings,
        store=store,
        datasets=datasets,
        evaluation=EvaluationService(settings, store, datasets),
        traces=TraceService(settings, store),
        regression=RegressionService(store, policy_file=settings.policy_file),
    )
