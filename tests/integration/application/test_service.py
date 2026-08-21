from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from uuid import UUID

import pytest
from tests.factories import NOW, make_trial

from local_ai_autotuner.adapters.fake.runner import FakeMode, FakeRunner
from local_ai_autotuner.adapters.llama_cpp.adapter import LlamaCppBinaries
from local_ai_autotuner.adapters.llama_cpp.discovery import LlamaCppRuntimeProbe
from local_ai_autotuner.application.factory import _configured_executables
from local_ai_autotuner.application.models import (
    DiagnosticSpec,
    RuntimeExecutables,
)
from local_ai_autotuner.application.service import ApplicationService
from local_ai_autotuner.domain.trials import FailureClassification, TrialStatus
from local_ai_autotuner.storage.sqlite import SQLiteTrialRepository
from local_ai_autotuner.telemetry.providers import NullTelemetryProvider


def _spec() -> DiagnosticSpec:
    trial = make_trial()
    return DiagnosticSpec(
        model=trial.model,
        hardware=trial.hardware,
        environment=trial.environment,
        workload=trial.workload,
        preference=trial.preference,
        canonical_config=trial.canonical_config,
        native_config=trial.native_config,
        repetitions=trial.repetitions,
        benchmark_version=trial.benchmark_version,
        sequence_number=0,
    )


@pytest.mark.asyncio
async def test_service_journals_fake_success_end_to_end(tmp_path: Path) -> None:
    database = tmp_path / "results.db"
    ticks = iter((NOW, NOW + timedelta(seconds=1), NOW + timedelta(seconds=2)))
    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        service = ApplicationService(
            repository=repository,
            runner=FakeRunner(FakeMode.SUCCESS),
            telemetry=NullTelemetryProvider("not required by fake runner"),
            now=lambda: next(ticks),
            new_uuid=lambda: UUID("00000000-0000-0000-0000-000000000010"),
        )

        result = await service.run_diagnostic(_spec())
        restored = repository.get(result.trial_id)

    assert result.status is TrialStatus.SUCCEEDED
    assert result.metrics is not None
    assert result.native_config == {"runtime_mode": "AUTO", "fake_mode": "success"}
    assert restored == result


@pytest.mark.asyncio
async def test_service_persists_classified_fake_failure(tmp_path: Path) -> None:
    database = tmp_path / "results.db"
    ticks = iter((NOW, NOW + timedelta(seconds=1), NOW + timedelta(seconds=2)))
    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        service = ApplicationService(
            repository=repository,
            runner=FakeRunner(FakeMode.GPU_OOM),
            telemetry=NullTelemetryProvider("not required by fake runner"),
            now=lambda: next(ticks),
        )

        result = await service.run_diagnostic(_spec())

    assert result.status is TrialStatus.FAILED
    assert result.failure is not None
    assert result.failure.classification is FailureClassification.GPU_OOM


def test_doctor_reports_capabilities_without_claiming_missing_runtime(tmp_path: Path) -> None:
    service = ApplicationService(
        telemetry=NullTelemetryProvider("no NVIDIA device"),
        executables=RuntimeExecutables(
            llama_bench=tmp_path / "missing llama-bench.exe",
            llama_server=tmp_path / "missing llama-server.exe",
        ),
    )

    report = service.doctor()

    assert report.os.system
    assert not report.telemetry.available
    assert not report.llama_bench.exists
    assert not report.llama_server.exists
    assert "not found" in report.llama_bench.note


@pytest.mark.asyncio
async def test_service_terminalizes_and_reraises_runner_exceptions(tmp_path: Path) -> None:
    class ExplodingRunner:
        async def run(self, request: object) -> object:
            del request
            raise RuntimeError("runner exploded")

    database = tmp_path / "results.db"
    ticks = iter((NOW, NOW + timedelta(seconds=1), NOW + timedelta(seconds=2)))
    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        service = ApplicationService(
            repository=repository,
            runner=ExplodingRunner(),  # type: ignore[arg-type]
            now=lambda: next(ticks),
            new_uuid=lambda: UUID("00000000-0000-0000-0000-000000000010"),
        )

        with pytest.raises(RuntimeError, match="runner exploded"):
            await service.run_diagnostic(_spec())
        restored = repository.get(UUID("00000000-0000-0000-0000-000000000010"))

    assert restored is not None
    assert restored.status is TrialStatus.FAILED
    assert restored.failure is not None
    assert restored.failure.classification is FailureClassification.PROCESS_CRASH


def test_inspect_model_uses_the_application_boundary(tmp_path: Path) -> None:
    inspected = make_trial().model
    calls: list[Path] = []

    def inspector(path: Path):  # type: ignore[no-untyped-def]
        calls.append(path)
        return inspected

    service = ApplicationService(inspect_model=inspector)
    requested = tmp_path / "model.gguf"

    result = service.inspect(requested)

    assert result == inspected
    assert calls == [requested]


def test_runtime_executables_are_configured_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = tmp_path / "llama-bench.exe"
    monkeypatch.setenv("AUTOTUNE_LLAMA_BENCH", str(bench))
    monkeypatch.delenv("AUTOTUNE_LLAMA_SERVER", raising=False)

    configured = _configured_executables()

    assert configured.llama_bench == bench
    assert configured.llama_server is None


def test_doctor_distinguishes_regular_files_from_executables(tmp_path: Path) -> None:
    regular_file = tmp_path / "llama-bench.txt"
    regular_file.write_text("not executable", encoding="utf-8")
    service = ApplicationService(
        executables=RuntimeExecutables(llama_bench=regular_file),
    )

    status = service.doctor().llama_bench

    assert status.exists
    assert not status.executable
    assert "not executable" in status.note


@pytest.mark.asyncio
async def test_doctor_with_runtime_adds_explicit_probe_without_changing_basic_doctor(
    tmp_path: Path,
) -> None:
    runtime = tmp_path / "runtime"
    expected = LlamaCppRuntimeProbe(
        directory=runtime.resolve(),
        binaries=LlamaCppBinaries(bench=runtime / "llama-bench.exe", server=None),
        help_exit_code=0,
        help_text="--output <json>",
        supported_output_formats=("json",),
        device_probe_attempted=False,
        device_output="",
        build_version=None,
        build_version_note="available in benchmark output",
    )
    calls: list[Path] = []

    async def probe(path: Path) -> LlamaCppRuntimeProbe:
        calls.append(path)
        return expected

    service = ApplicationService(
        telemetry=NullTelemetryProvider("test"),
        probe_runtime=probe,
    )

    basic = service.doctor()
    detailed = await service.doctor_with_runtime(runtime)

    assert basic.llama_cpp_probe is None
    assert detailed.llama_cpp_probe == expected
    assert calls == [runtime]


@pytest.mark.asyncio
async def test_service_terminalizes_cancelled_running_trial(tmp_path: Path) -> None:
    started = asyncio.Event()

    class CancelledRunner:
        async def run(self, request: object) -> object:
            del request
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    database = tmp_path / "results.db"
    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        service = ApplicationService(
            repository=repository,
            runner=CancelledRunner(),  # type: ignore[arg-type]
            new_uuid=lambda: UUID("00000000-0000-0000-0000-000000000010"),
        )
        task = asyncio.create_task(service.run_diagnostic(_spec()))
        await started.wait()
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task
        restored = repository.get(UUID("00000000-0000-0000-0000-000000000010"))

    assert restored is not None
    assert restored.status is TrialStatus.FAILED
    assert restored.failure is not None
    assert restored.failure.classification is FailureClassification.CANCELLED
