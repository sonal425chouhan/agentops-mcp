from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from agentops_toolkit import cli
from agentops_toolkit.config import SAMPLES_DIR, get_settings
from agentops_toolkit.observability.logging import JsonFormatter


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTOPS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AGENTOPS_LOG_LEVEL", "WARNING")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str]:
    code = cli.main(list(args))
    return code, capsys.readouterr().out


def test_eval_ingest_and_gate_exit_codes(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, out = run(capsys, "eval", "--prompt-version", "v1")
    assert code == 0
    good = json.loads(out)["run_id"]
    _, out = run(capsys, "eval", "--prompt-version", "v3-faulty")
    faulty = json.loads(out)["run_id"]

    services = cli.build_services(get_settings())
    baseline = services.regression.capture_baseline(good).baseline_id

    code, out = run(capsys, "gate", "--baseline", baseline, "--run", good)
    assert code == 0 and json.loads(out)["decision"] == "pass"
    code, out = run(capsys, "gate", "--baseline", baseline, "--run", faulty)
    result = json.loads(out)
    assert code == 1 and result["decision"] == "block"
    assert Path(result["report"]["markdown"]).exists()

    policy = tmp_path / "lenient.json"
    policy.write_text(json.dumps({"critical_tool_regressions": {"warn": 1}, "task_success_drop": {"warn": 0.01}}))
    code, out = run(capsys, "gate", "--baseline", baseline, "--run", faulty, "--policy", str(policy))
    assert code == 0 and json.loads(out)["decision"] == "warn"
    code, _ = run(capsys, "gate", "--baseline", baseline, "--run", faulty, "--policy", str(policy), "--fail-on", "warn")
    assert code == 1

    code, out = run(capsys, "ingest-otlp", str(SAMPLES_DIR / "traces/slow-refund.otlp.json"))
    assert code == 0 and json.loads(out)["span_count"] == 8


def test_input_errors_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["gate", "--baseline", "missing", "--run", "missing"]) == 2
    assert "not_found" in capsys.readouterr().err


def test_demo_json(capsys: pytest.CaptureFixture[str]) -> None:
    code, out = run(capsys, "demo", "--json")
    assert code == 0 and json.loads(out)["regression"]["faulty_candidate_decision"] == "block"


def test_json_logs_are_redacted() -> None:
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "call with Bearer abc.def", None, None)
    record.api_key = "sk-abcdefghijklmnopqrstuv"
    record.run_id = "run_1"
    payload = json.loads(JsonFormatter().format(record))
    assert payload["api_key"] == "[REDACTED]"
    assert "abc.def" not in payload["msg"]
    assert payload["run_id"] == "run_1"


@pytest.mark.parametrize(
    "args",
    [
        ["gate", "--baseline", "b", "--run", "r", "--policy", "/nonexistent/policy.json"],
        ["eval", "--repeat", "0"],
        ["eval", "--adapter", "http"],
        ["ingest-otlp", "/nonexistent/trace.json"],
    ],
)
def test_input_errors_never_exit_1(args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(args) == 2
    assert capsys.readouterr().err.startswith("error [")


def test_invalid_policy_and_malformed_json_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad_policy = tmp_path / "policy.json"
    bad_policy.write_text('{"criticl_tool_regressions": {"block": 1}}')
    assert cli.main(["gate", "--baseline", "b", "--run", "r", "--policy", str(bad_policy)]) == 2
    broken = tmp_path / "trace.json"
    broken.write_text("{not json")
    assert cli.main(["ingest-otlp", str(broken)]) == 2
    shape = tmp_path / "shape.json"
    shape.write_text('{"resourceSpans": "x"}')
    assert cli.main(["ingest-otlp", str(shape)]) == 2


def test_agent_parameters_accepts_json_or_file(tmp_path: Path) -> None:
    assert cli._load_json_object(None) is None
    assert cli._load_json_object('{"preset": "fastapi_chat"}') == {"preset": "fastapi_chat"}
    params = tmp_path / "params.json"
    params.write_text("[1, 2]")
    assert cli._load_json_object(f"@{params}") == [1, 2]


def test_eval_rejects_non_object_agent_parameters(capsys: pytest.CaptureFixture[str]) -> None:
    code, _ = run(capsys, "eval", "--agent-parameters", "[1]")
    assert code == 2


def test_invalid_settings_exit_2(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("AGENTOPS_ALLOWED_AGENT_HOSTS", "not-a-json-list")
    get_settings.cache_clear()
    assert cli.main(["eval"]) == 2
    assert "invalid_settings" in capsys.readouterr().err


def test_baseline_file_makes_the_gate_portable(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Machine A: evaluate the known-good agent and export its baseline to a file.
    _, out = run(capsys, "eval", "--prompt-version", "v1")
    good = json.loads(out)["run_id"]
    baseline_file = tmp_path / "baseline.json"
    code, out = run(capsys, "baseline", "capture", "--run", good, "--output", str(baseline_file))
    assert code == 0
    baseline_id = json.loads(out)["baseline_id"]
    code, out = run(capsys, "baseline", "export", baseline_id)
    assert code == 0 and json.loads(out)["baseline_id"] == baseline_id

    # Machine B (e.g. a fresh CI runner): empty data directory, only the committed file.
    monkeypatch.setenv("AGENTOPS_DATA_DIR", str(tmp_path / "ci-data"))
    get_settings.cache_clear()
    _, out = run(capsys, "eval", "--prompt-version", "v3-faulty")
    faulty = json.loads(out)["run_id"]
    code, out = run(capsys, "gate", "--baseline-file", str(baseline_file), "--run", faulty)
    assert code == 1 and json.loads(out)["decision"] == "block"

    # Importing the same baseline again is a no-op; a tampered copy is refused.
    code, _ = run(capsys, "baseline", "import", str(baseline_file))
    assert code == 0
    tampered = json.loads(baseline_file.read_text())
    tampered["label"] = "edited"
    other = tmp_path / "tampered.json"
    other.write_text(json.dumps(tampered))
    assert cli.main(["baseline", "import", str(other)]) == 2
    assert "immutable" in capsys.readouterr().err


def test_gate_requires_exactly_one_baseline_source(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["gate", "--run", "r"])


def test_export_writes_markdown_and_json(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    _, out = run(capsys, "eval", "--prompt-version", "v1")
    run_id = json.loads(out)["run_id"]
    code, out = run(capsys, "export", "evaluation", run_id, "--dir", str(tmp_path / "out"))
    files = json.loads(out)
    assert code == 0
    assert Path(files["markdown"]).read_text().startswith(f"# Evaluation report `{run_id}`")
    assert json.loads(Path(files["json"]).read_text())["run_id"] == run_id
    assert cli.main(["export", "evaluation", "run_missing"]) == 2
