"""Command-line entry point: ``agentops-toolkit [serve|eval|ingest-otlp|baseline|gate|export|demo]``."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError
from pydantic_settings import SettingsError

from agentops_toolkit.application import reports
from agentops_toolkit.application.container import Services, build_services
from agentops_toolkit.application.evaluation_service import RunEvaluationRequest
from agentops_toolkit.config import Settings, get_settings
from agentops_toolkit.domain.common import AgentOpsError
from agentops_toolkit.domain.evaluation import AgentRef, RunConfig
from agentops_toolkit.domain.policies import ReleasePolicy
from agentops_toolkit.domain.regression import Baseline
from agentops_toolkit.observability.logging import configure_logging

EXIT_INPUT_ERROR = 2


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agentops-toolkit", description=__doc__)
    sub = p.add_subparsers(dest="command")

    sub.add_parser("serve", help="Run the MCP server over STDIO (default).")

    e = sub.add_parser("eval", help="Run an evaluation and print the summary as JSON.")
    e.add_argument("--dataset", default="support-v1")
    e.add_argument("--adapter", choices=["sample_support", "http", "generic_http"], default="sample_support")
    e.add_argument("--prompt-version", default="v1")
    e.add_argument("--endpoint")
    e.add_argument("--agent-parameters", help="JSON object (or @path) passed to the agent adapter.")
    e.add_argument("--model", help="Model identifier passed to the agent.")
    e.add_argument("--repeat", type=int, default=1)
    e.add_argument("--judge", choices=["deterministic", "llm", "none"], default="deterministic")
    e.add_argument("--concurrency", type=int, help="Concurrent cases (default AGENTOPS_MAX_CONCURRENCY).")
    e.add_argument("--timeout", type=float, help="Per-case timeout in seconds (default AGENTOPS_CASE_TIMEOUT_SECONDS).")
    e.add_argument("--idempotency-key", help="Repeat-safe key: the same request with the same key reuses the run.")

    i = sub.add_parser("ingest-otlp", help="Ingest an OTLP/JSON trace file.")
    i.add_argument("file", type=Path)
    i.add_argument("--synthetic", action="store_true")

    b = sub.add_parser("baseline", help="Capture, export or import behavioral baselines.")
    bsub = b.add_subparsers(dest="baseline_command", required=True)
    bc = bsub.add_parser("capture", help="Capture a baseline from a completed run and print it as JSON.")
    bc.add_argument("--run", required=True, help="Completed evaluation run ID.")
    bc.add_argument("--label", default="")
    bc.add_argument("--output", type=Path, help="Also write the baseline JSON to this file.")
    be = bsub.add_parser("export", help="Print (or write) a stored baseline as JSON.")
    be.add_argument("baseline_id")
    be.add_argument("--output", type=Path, help="Write to this file instead of stdout.")
    bi = bsub.add_parser("import", help="Store a baseline JSON file (idempotent).")
    bi.add_argument("file", type=Path)

    g = sub.add_parser("gate", help="CI release gate: compare a run with a baseline and apply policy.")
    src = g.add_mutually_exclusive_group(required=True)
    src.add_argument("--baseline", help="ID of a baseline in the data directory.")
    src.add_argument("--baseline-file", type=Path, help="Baseline JSON file (e.g. committed to the agent repo).")
    g.add_argument("--run", required=True, help="Candidate evaluation run ID.")
    g.add_argument("--policy", type=Path, help="JSON file with a ReleasePolicy.")
    g.add_argument("--fail-on", choices=["warn", "block"], default="block")
    g.add_argument("--real", action="store_true", help="Mark the assessment as gating a real release.")

    x = sub.add_parser("export", help="Write a JSON + Markdown report for a run, trace or assessment.")
    x.add_argument("kind", choices=["evaluation", "trace", "regression"])
    x.add_argument("artifact_id", help="Run ID, trace ID or assessment ID.")
    x.add_argument("--dir", type=Path, help="Output directory (default <AGENTOPS_DATA_DIR>/exports).")

    d = sub.add_parser("demo", help="Run the end-to-end demo with synthetic data.")
    d.add_argument("--json", action="store_true", help="Print the summary as JSON instead of narration.")
    return p


def _serve(settings: Settings) -> int:
    from agentops_toolkit.mcp.server import build_server

    build_server(build_services(settings)).run("stdio")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        settings = get_settings()
    except (ValidationError, SettingsError) as exc:
        detail = _validation_summary(exc) if isinstance(exc, ValidationError) else str(exc)
        return _input_error(f"[invalid_settings] {detail}")
    configure_logging(settings.log_level, settings.log_format)
    services = build_services(settings)
    try:
        if args.command in (None, "serve"):
            return _serve(settings)

        if args.command == "eval":
            agent_parameters = _load_json_object(args.agent_parameters)
            if agent_parameters is not None and not isinstance(agent_parameters, dict):
                return _input_error("[validation_failed] --agent-parameters must be a JSON object")
            run = asyncio.run(
                services.evaluation.run(
                    RunEvaluationRequest(
                        dataset_id=args.dataset,
                        agent=AgentRef(
                            adapter=args.adapter,
                            prompt_version=args.prompt_version,
                            endpoint=args.endpoint,
                            model=args.model,
                            parameters=agent_parameters or {},
                        ),
                        config=RunConfig(
                            repeat_count=args.repeat,
                            judge=args.judge,
                            concurrency=args.concurrency,
                            timeout_seconds=args.timeout,
                        ),
                        idempotency_key=args.idempotency_key,
                    )
                )
            )
            print(
                json.dumps(
                    {"run_id": run.run_id, "status": run.status, "aggregate": run.aggregate.model_dump(mode="json")},
                    indent=2,
                )
            )
            return 0 if run.status != "failed" else 1

        if args.command == "ingest-otlp":
            result = services.traces.ingest_otlp(json.loads(args.file.read_text()), synthetic=args.synthetic)
            print(result.model_dump_json(indent=2))
            return 0

        if args.command == "baseline":
            return _baseline(services, args)

        if args.command == "gate":
            policy = ReleasePolicy.model_validate_json(args.policy.read_text()) if args.policy else None
            baseline_id = args.baseline
            if args.baseline_file:
                baseline = Baseline.model_validate_json(args.baseline_file.read_text(encoding="utf-8"))
                baseline_id = services.regression.import_baseline(baseline).baseline_id
            report = services.regression.detect(baseline_id, args.run)
            assessment = services.regression.assess(report.report_id, policy, simulated=not args.real)
            files = reports.write_export(
                settings.data_dir / "exports",
                f"assessment-{assessment.assessment_id}",
                assessment,
                reports.regression_markdown(report, assessment),
            )
            print(
                json.dumps(
                    {
                        "decision": assessment.decision,
                        "assessment_id": assessment.assessment_id,
                        "summary": assessment.summary,
                        "report": files,
                    },
                    indent=2,
                )
            )
            failing = {"block"} if args.fail_on == "block" else {"warn", "block"}
            return 1 if assessment.decision in failing else 0

        if args.command == "export":
            files, _ = reports.export_artifact(
                services, args.kind, args.artifact_id, args.dir or settings.data_dir / "exports"
            )
            print(json.dumps(files, indent=2))
            return 0

        if args.command == "demo":
            from agentops_toolkit.demo import run_demo

            summary = asyncio.run(run_demo(services, verbose=not args.json))
            if args.json:
                print(json.dumps(summary, indent=2))
            return 0
    except AgentOpsError as exc:
        return _input_error(f"[{exc.code}] {exc.message}")
    except ValidationError as exc:
        return _input_error(f"[validation_failed] {_validation_summary(exc)}")
    except json.JSONDecodeError as exc:
        return _input_error(f"[invalid_json] {exc}")
    except OSError as exc:
        return _input_error(f"[io_error] {exc.strerror or exc}: {exc.filename or ''}".rstrip(": "))
    return 0


def _baseline(services: Services, args: argparse.Namespace) -> int:
    if args.baseline_command == "import":
        baseline = Baseline.model_validate_json(args.file.read_text(encoding="utf-8"))
        stored = services.regression.import_baseline(baseline)
        print(json.dumps({"baseline_id": stored.baseline_id, "dataset_id": stored.dataset_id}, indent=2))
        return 0
    if args.baseline_command == "capture":
        baseline = services.regression.capture_baseline(args.run, label=args.label)
    else:
        baseline = services.regression.get_baseline(args.baseline_id)
    text = baseline.model_dump_json(indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
        print(json.dumps({"baseline_id": baseline.baseline_id, "file": str(args.output)}, indent=2))
    else:
        print(text)
    return 0


def _load_json_object(raw: str | None) -> dict[str, Any] | list[Any] | str | int | float | bool | None:
    if raw is None:
        return None
    text = Path(raw[1:]).read_text() if raw.startswith("@") else raw
    value: Any = json.loads(text)
    return cast(dict[str, Any] | list[Any] | str | int | float | bool | None, value)


def _input_error(message: str) -> int:
    """Input/configuration problems exit 2, so CI never confuses them with a release block (1)."""
    print(f"error {message}", file=sys.stderr)
    return EXIT_INPUT_ERROR


def _validation_summary(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}" for e in exc.errors()[:10])


if __name__ == "__main__":
    sys.exit(main())
