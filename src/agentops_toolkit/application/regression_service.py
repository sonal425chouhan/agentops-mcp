"""Regression guard use cases: baselines, regression detection, release assessment."""

from __future__ import annotations

from agentops_toolkit.domain.common import ValidationFailedError, new_id, utcnow
from agentops_toolkit.domain.evaluation import EvaluationRun
from agentops_toolkit.domain.policies import ReleaseAssessment, ReleasePolicy, assess_release
from agentops_toolkit.domain.regression import Baseline, RegressionReport, detect_regressions, snapshot_run
from agentops_toolkit.storage.artifacts import ArtifactRepository


class RegressionService:
    def __init__(self, store: ArtifactRepository) -> None:
        self.store = store

    def capture_baseline(self, run_id: str, *, label: str = "") -> Baseline:
        run = self.store.get("runs", run_id, EvaluationRun)
        if run.status != "completed":
            raise ValidationFailedError(
                f"Run {run_id} has status '{run.status}'; only completed runs can become baselines."
            )
        baseline = Baseline(
            baseline_id=new_id("baseline"),
            created_at=utcnow(),
            label=label or f"{run.agent.label} on {run.dataset_id}",
            source_run_id=run.run_id,
            dataset_id=run.dataset_id,
            dataset_version=run.dataset_version,
            dataset_hash=run.dataset_hash,
            agent=run.agent,
            config_hash=run.config_hash,
            aggregate=run.aggregate,
            cases=snapshot_run(run),
        )
        self.store.put("baselines", baseline.baseline_id, baseline)
        return baseline

    def get_baseline(self, baseline_id: str) -> Baseline:
        return self.store.get("baselines", baseline_id, Baseline)

    def detect(
        self, baseline_id: str, candidate_run_id: str, *, output_similarity_tolerance: float = 0.5
    ) -> RegressionReport:
        baseline = self.get_baseline(baseline_id)
        run = self.store.get("runs", candidate_run_id, EvaluationRun)
        report = detect_regressions(
            new_id("regression"), utcnow(), baseline, run, output_similarity_tolerance=output_similarity_tolerance
        )
        self.store.put("regression_reports", report.report_id, report)
        return report

    def get_report(self, report_id: str) -> RegressionReport:
        return self.store.get("regression_reports", report_id, RegressionReport)

    def assess(
        self, report_id: str, policy: ReleasePolicy | None = None, *, simulated: bool = True
    ) -> ReleaseAssessment:
        report = self.get_report(report_id)
        assessment = assess_release(
            new_id("assessment"), utcnow(), report, policy or ReleasePolicy(), simulated=simulated
        )
        self.store.put("assessments", assessment.assessment_id, assessment)
        return assessment

    def get_assessment(self, assessment_id: str) -> ReleaseAssessment:
        return self.store.get("assessments", assessment_id, ReleaseAssessment)
