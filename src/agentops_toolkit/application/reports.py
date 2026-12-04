"""Human-readable (Markdown) and machine-readable (JSON) report export."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from agentops_toolkit.domain.common import validate_id
from agentops_toolkit.domain.evaluation import EvaluationRun, RunComparison
from agentops_toolkit.domain.policies import ReleaseAssessment
from agentops_toolkit.domain.regression import RegressionReport
from agentops_toolkit.domain.traces import TraceAnalysis

if TYPE_CHECKING:
    from agentops_toolkit.application.container import Services

ReportKind = Literal["evaluation", "comparison", "trace", "regression", "assessment"]
ExportKind = Literal["evaluation", "trace", "regression"]


def _fmt(v: float | int | None, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{digits}g}" if isinstance(v, float) else str(v)


def evaluation_markdown(run: EvaluationRun) -> str:
    a = run.aggregate
    lines = [
        f"# Evaluation report `{run.run_id}`",
        "",
        f"- Dataset: `{run.dataset_id}` v{run.dataset_version} (hash `{run.dataset_hash}`)"
        + (" — **synthetic**" if run.synthetic_dataset else ""),
        f"- Agent: `{run.agent.label}` · config hash `{run.config_hash}` · status **{run.status}**",
        f"- Judge: `{run.judge.get('source', 'none')}` · repeats: {run.config.repeat_count}",
        "",
        "## Deterministic metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Task success rate | {_fmt(a.task_success_rate)} |",
        f"| Tool-call correctness rate | {_fmt(a.tool_call_correctness_rate)} |",
        f"| Tool-call score (mean) | {_fmt(a.tool_call_score_mean)} |",
        f"| Critical tool errors | {a.critical_tool_error_count} |",
        f"| Error rate | {_fmt(a.error_rate)} |",
        f"| Latency p50 / p95 (ms) | {_fmt(a.latency_ms_p50, 6)} / {_fmt(a.latency_ms_p95, 6)} |",
        f"| Mean cost (USD) | {_fmt(a.mean_cost_usd)} |",
        f"| Flaky cases | {a.flaky_case_count} |",
        "",
        "## Judge-derived metrics",
        "",
        f"Rubric score (mean): **{_fmt(a.rubric_score_mean)}** from `{a.rubric_source or 'none'}`. "
        "Judge scores do not affect task success or release decisions.",
        "",
        f"Judged attempts: {a.rubric_judged_count} of {a.attempt_count}"
        + (
            f" — **{a.rubric_failed_count} judge failure(s) excluded from the mean**." if a.rubric_failed_count else "."
        ),
        "",
    ]
    failed = [c for c in run.cases if not c.task_success]
    lines += [f"## Failed cases ({len(failed)})", ""]
    if failed:
        lines += ["| Case | Reasons | Tools called |", "|---|---|---|"]
        for c in failed[:50]:
            at = c.attempts[0]
            lines.append(
                f"| `{c.case_id}` | {'; '.join(at.failure_reasons)} | "
                f"{', '.join(t.name for t in at.tool_calls) or '—'} |"
            )
    return "\n".join(lines) + "\n"


def comparison_markdown(cmp: RunComparison) -> str:
    lines = [f"# Run comparison `{cmp.run_a}` → `{cmp.run_b}`", "", cmp.summary, ""]
    lines += [f"> ⚠ {w}" for w in cmp.warnings]
    lines += ["", "| Metric | Kind | A | B | Δ | Better |", "|---|---|---|---|---|---|"]
    for d in cmp.deltas:
        lines.append(f"| {d.metric} | {d.kind} | {_fmt(d.run_a)} | {_fmt(d.run_b)} | {_fmt(d.delta)} | {d.better} |")
    if cmp.case_changes:
        lines += ["", "## Case changes", "", "| Case | Change | A tools | B tools |", "|---|---|---|---|"]
        for c in cmp.case_changes:
            lines.append(f"| `{c.case_id}` | {c.change} | {', '.join(c.run_a_tools)} | {', '.join(c.run_b_tools)} |")
    return "\n".join(lines) + "\n"


def trace_markdown(t: TraceAnalysis) -> str:
    lines = [f"# Trace analysis `{t.trace_id}`", "", t.summary, ""]
    if t.synthetic:
        lines += ["> Synthetic trace.", ""]
    lines += ["## Findings", ""]
    for f in t.findings + t.data_quality:
        lines.append(f"- **[{f.kind}] {f.category}** — {f.statement} _(rule: {f.rule})_")
        for e in f.evidence:
            d = e.data
            lines.append(
                f"  - span `{e.ref}` {d.get('name', '')}: {e.detail}, "
                f"{d.get('duration_ms', '?')} ms, start_ns={d.get('start_ns', '?')}"
            )
    lines += [
        "",
        "## Time attribution by span kind",
        "",
        "| Kind | Spans | Self time (ms) | Share |",
        "|---|---|---|---|",
    ]
    for r in t.attribution_by_kind:
        lines.append(f"| {r.key} | {r.span_count} | {r.self_time_ms:.0f} | {r.self_time_pct:.1f}% |")
    return "\n".join(lines) + "\n"


def regression_markdown(r: RegressionReport, assessment: ReleaseAssessment | None = None) -> str:
    lines = [
        f"# Regression report `{r.report_id}`",
        "",
        f"Baseline `{r.baseline_id}` vs candidate run `{r.candidate_run_id}`.",
        "",
        r.summary,
        "",
    ]
    lines += [f"> ⚠ {w}" for w in r.compatibility_warnings]
    if assessment:
        lines += [
            "",
            f"## Release decision: **{assessment.decision.upper()}**"
            + (" (simulated)" if assessment.simulated else ""),
            "",
            f"Policy `{assessment.policy.policy_id}` v{assessment.policy.version} (hash "
            f"`{assessment.policy_hash}`), assessment `{assessment.assessment_id}`.",
            "",
            "| Rule | Observed | Warn ≥ | Block ≥ | Outcome |",
            "|---|---|---|---|---|",
        ]
        for rule in assessment.rules:
            lines.append(
                f"| {rule.rule} | {_fmt(rule.observed)} | {_fmt(rule.warn_threshold)} | "
                f"{_fmt(rule.block_threshold)} | **{rule.outcome}** |"
            )
    lines += ["", "## Metric changes", "", "| Metric | Baseline | Candidate | Δ | Δ% |", "|---|---|---|---|---|"]
    for m in r.metric_changes:
        lines.append(
            f"| {m.metric} | {_fmt(m.baseline)} | {_fmt(m.candidate)} | {_fmt(m.delta)} | {_fmt(m.delta_pct)} |"
        )
    lines += ["", "## Findings", ""]
    for f in r.findings[:100]:
        lines.append(f"- **{f.severity}** `{f.category}` {f.statement}")
    return "\n".join(lines) + "\n"


def write_export(export_dir: Path, name: str, model: BaseModel, markdown: str) -> dict[str, str]:
    validate_id(name, what="export name")
    export_dir.mkdir(parents=True, exist_ok=True)
    json_path = export_dir / f"{name}.json"
    md_path = export_dir / f"{name}.md"
    json_path.write_text(model.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}


def export_artifact(
    services: Services, kind: ExportKind, artifact_id: str, export_dir: Path
) -> tuple[dict[str, str], str]:
    """Write JSON + Markdown for a run, trace or assessment; return the file paths and the Markdown."""
    if kind == "evaluation":
        run = services.evaluation.get_run(artifact_id)
        md = evaluation_markdown(run)
        return write_export(export_dir, f"evaluation-{artifact_id}", run, md), md
    if kind == "trace":
        analysis = services.traces.analyze(artifact_id)
        md = trace_markdown(analysis)
        return write_export(export_dir, f"trace-{artifact_id}", analysis, md), md
    assessment = services.regression.get_assessment(artifact_id)
    md = regression_markdown(services.regression.get_report(assessment.report_id), assessment)
    return write_export(export_dir, f"assessment-{artifact_id}", assessment, md), md
