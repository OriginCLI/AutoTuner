from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import cast

from tests.factories import make_real_trial
from typer.testing import CliRunner

from local_ai_autotuner.adapters.fake.demo import create_demo_spec
from local_ai_autotuner.adapters.llama_cpp.adapter import LlamaCppBinaries
from local_ai_autotuner.adapters.llama_cpp.discovery import LlamaCppRuntimeProbe
from local_ai_autotuner.application.baseline import BaselineConfiguration
from local_ai_autotuner.application.models import RuntimeExecutables
from local_ai_autotuner.application.service import ApplicationService
from local_ai_autotuner.cli.app import create_cli
from local_ai_autotuner.domain.trials import TrialRecord
from local_ai_autotuner.telemetry.providers import NullTelemetryProvider


def _service(tmp_path: Path) -> ApplicationService:
    return ApplicationService(
        telemetry=NullTelemetryProvider("test environment"),
        executables=RuntimeExecutables(
            llama_bench=tmp_path / "llama-bench.exe",
            llama_server=tmp_path / "llama-server.exe",
        ),
    )


def test_help_lists_foundational_commands(tmp_path: Path) -> None:
    result = CliRunner().invoke(create_cli(_service(tmp_path)), ["--help"])

    assert result.exit_code == 0
    assert "doctor" in result.output
    assert "inspect" in result.output
    assert "baseline" in result.output


def test_doctor_emits_structured_capability_report(tmp_path: Path) -> None:
    result = CliRunner().invoke(create_cli(_service(tmp_path)), ["doctor", "--json"])

    assert result.exit_code == 0
    report = json.loads(result.output)
    assert report["application_version"]
    assert report["telemetry"]["available"] is False
    assert report["llama_bench"]["exists"] is False


def test_inspect_reports_exact_gguf_identity(tmp_path: Path) -> None:
    model = tmp_path / "tiny model.gguf"
    model.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 0))

    result = CliRunner().invoke(create_cli(_service(tmp_path)), ["inspect", str(model)])

    assert result.exit_code == 0
    report = json.loads(result.output)
    assert report["path"] == str(model.resolve())
    assert report["metadata"]["format"] == "gguf"
    assert len(report["sha256"]) == 64


def test_inspect_returns_actionable_error_for_missing_model(tmp_path: Path) -> None:
    missing = tmp_path / "missing.gguf"

    result = CliRunner().invoke(create_cli(_service(tmp_path)), ["inspect", str(missing)])

    assert result.exit_code == 2
    assert "does not exist" in result.output


def _probe(runtime: Path) -> LlamaCppRuntimeProbe:
    return LlamaCppRuntimeProbe(
        directory=runtime,
        binaries=LlamaCppBinaries(
            bench=runtime / "llama-bench.exe",
            server=runtime / "llama-server.exe",
        ),
        help_exit_code=0,
        help_text="--output <json|jsonl> --list-devices",
        supported_output_formats=("json", "jsonl"),
        device_probe_attempted=True,
        device_exit_code=0,
        device_output="0 = Test NVIDIA GPU",
        build_version=None,
        build_version_note="available in benchmark output",
    )


def test_doctor_probes_an_explicit_standalone_runtime_directory(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"

    async def probe(path: Path) -> LlamaCppRuntimeProbe:
        assert path == runtime
        return _probe(runtime)

    service = ApplicationService(
        telemetry=NullTelemetryProvider("test"),
        probe_runtime=probe,
    )

    result = CliRunner().invoke(
        create_cli(service),
        ["doctor", "--llama-dir", str(runtime), "--json"],
    )

    assert result.exit_code == 0
    report = json.loads(result.output)
    assert report["llama_cpp_probe"]["directory"] == str(runtime)
    assert report["llama_cpp_probe"]["supported_output_formats"] == ["json", "jsonl"]


class StubBaselineService:
    def __init__(self, result: TrialRecord) -> None:
        self.result = result
        self.closed = False

    async def run_diagnostic(self, spec: object) -> TrialRecord:
        del spec
        return self.result

    def close(self) -> None:
        self.closed = True


def test_baseline_refuses_real_execution_without_deliberate_opt_in(tmp_path: Path) -> None:
    calls: list[BaselineConfiguration] = []

    async def factory(configuration: BaselineConfiguration):  # type: ignore[no-untyped-def]
        calls.append(configuration)
        raise AssertionError("factory must not run without opt-in")

    result = CliRunner().invoke(
        create_cli(_service(tmp_path), baseline_factory=factory),
        ["baseline", str(tmp_path / "model.gguf"), "--llama-dir", str(tmp_path)],
    )

    assert result.exit_code == 2
    assert "REAL LLAMA.CPP BASELINE" in result.output
    assert "CPU/GPU/RAM" in result.output
    assert "not optimization" in result.output
    assert "--execute" in result.output
    assert calls == []


def test_baseline_runs_through_application_service_and_renders_metrics(tmp_path: Path) -> None:
    stub = StubBaselineService(make_real_trial())
    configurations: list[BaselineConfiguration] = []
    runtime = tmp_path / "runtime"
    database = tmp_path / "chosen.db"

    async def factory(configuration: BaselineConfiguration):  # type: ignore[no-untyped-def]
        configurations.append(configuration)
        return (
            cast(ApplicationService, stub),
            create_demo_spec(),
            _probe(runtime),
        )

    result = CliRunner().invoke(
        create_cli(_service(tmp_path), baseline_factory=factory),
        [
            "baseline",
            str(tmp_path / "model.gguf"),
            "--llama-dir",
            str(runtime),
            "--database",
            str(database),
            "--repetitions",
            "3",
            "--execute",
        ],
    )

    assert result.exit_code == 0
    assert "REAL LLAMA.CPP BASELINE" in result.output
    assert "Trial 0 / Native Baseline" in result.output
    assert "Prefill: 920.25 tokens/s" in result.output
    assert "Decode: 55.50 tokens/s" in result.output
    assert "llama-bench: SUCCEEDED" in result.output
    assert "llama-server: SUCCEEDED" in result.output
    assert "Required context: 8192 tokens — validated" in result.output
    assert "TTFT: 40.00 ms" in result.output
    assert "Local GPU memory: 20.00 GiB / 22.00 GiB" in result.output
    assert "Shared/non-local GPU memory: 3.00 GiB / 31.00 GiB" in result.output
    assert "RAM: 3.00 GiB" in result.output
    assert "Temperature: 63.0 C" in result.output
    assert "Warnings: none" in result.output
    assert configurations == [
        BaselineConfiguration(
            model_path=tmp_path / "model.gguf",
            llama_dir=runtime,
            database_path=database,
            repetitions=3,
        )
    ]
    assert stub.closed


def test_baseline_json_output_is_a_complete_persisted_trial_record(tmp_path: Path) -> None:
    trial = make_real_trial()
    stub = StubBaselineService(trial)

    async def factory(configuration: BaselineConfiguration):  # type: ignore[no-untyped-def]
        del configuration
        return (
            cast(ApplicationService, stub),
            create_demo_spec(),
            _probe(tmp_path),
        )

    result = CliRunner().invoke(
        create_cli(_service(tmp_path), baseline_factory=factory),
        [
            "baseline",
            str(tmp_path / "model.gguf"),
            "--llama-dir",
            str(tmp_path),
            "--execute",
            "--json",
        ],
    )

    assert result.exit_code == 0
    assert json.loads(result.output) == json.loads(trial.model_dump_json())
    assert stub.closed
