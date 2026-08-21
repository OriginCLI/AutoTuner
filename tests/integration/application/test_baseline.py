from __future__ import annotations

import hashlib
import sqlite3
import struct
from pathlib import Path

import pytest
from tests.integration.experiments.test_llama_cpp_runner import (
    FixtureExecutor,
    RecordingTelemetryProvider,
)

from local_ai_autotuner.adapters.llama_cpp.adapter import LlamaCppBinaries
from local_ai_autotuner.adapters.llama_cpp.discovery import LlamaCppRuntimeProbe
from local_ai_autotuner.application.baseline import BaselineConfiguration
from local_ai_autotuner.application.factory import create_baseline_service
from local_ai_autotuner.application.service import ApplicationConfigurationError
from local_ai_autotuner.domain.trials import TrialStatus
from local_ai_autotuner.storage.sqlite import SQLiteTrialRepository


def _write_fixture_assets(tmp_path: Path) -> tuple[Path, Path, bytes, Path, Path]:
    runtime = tmp_path / "standalone llama cpp"
    runtime.mkdir()
    bench = runtime / "llama-bench.exe"
    bench_bytes = b"selected standalone llama-bench"
    bench.write_bytes(bench_bytes)
    server = runtime / "llama-server.exe"
    server.write_bytes(b"selected standalone llama-server")
    model = tmp_path / "real model.gguf"
    model.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 0))
    return runtime, bench, bench_bytes, server, model


@pytest.mark.asyncio
async def test_real_baseline_composition_persists_complete_trial_zero(tmp_path: Path) -> None:
    runtime, bench, bench_bytes, server, model = _write_fixture_assets(tmp_path)
    database = tmp_path / "results.db"
    probe = LlamaCppRuntimeProbe(
        directory=runtime,
        binaries=LlamaCppBinaries(bench=bench, server=server),
        help_exit_code=0,
        help_text="--output <json> --list-devices",
        supported_output_formats=("json",),
        device_probe_attempted=True,
        device_exit_code=0,
        device_output="0 = Test NVIDIA GPU",
        build_version=None,
        build_version_note="available in benchmark output",
    )
    executor = FixtureExecutor("success", delay=0.04)
    telemetry = RecordingTelemetryProvider()

    service, spec, returned_probe = await create_baseline_service(
        BaselineConfiguration(
            model_path=model,
            llama_dir=runtime,
            database_path=database,
            repetitions=3,
        ),
        executor=executor,
        telemetry=telemetry,
        probe=probe,
    )
    try:
        result = await service.run_diagnostic(spec)
    finally:
        service.close()
    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        restored = repository.get(result.trial_id)

    assert returned_probe == probe
    assert spec.sequence_number == 0
    assert spec.canonical_config.model_dump(exclude_none=True) == {}
    assert spec.workload.name == "short-chat-baseline-v1"
    assert spec.workload.required_context_tokens == 4096
    assert spec.repetitions == 3
    assert spec.model.path == model.resolve()
    assert spec.environment.runtime is not None
    assert spec.environment.runtime.executable_path == bench.resolve()
    assert spec.environment.runtime.executable_sha256 == hashlib.sha256(bench_bytes).hexdigest()
    assert spec.hardware.gpus[0].name == "Test NVIDIA GPU"
    assert result.status is TrialStatus.SUCCEEDED
    assert result.is_baseline
    assert result.sequence_number == 0
    assert result.statistics is not None
    assert len(result.repetition_metrics) == 3
    assert result.native_config["build_commit"] == "8cf427ff"
    assert result.native_config["native_rows"]
    assert result.resources is not None
    assert result.resources.telemetry
    assert result.server_validation is not None
    assert result.server_validation.context_validation_succeeded
    assert len(result.processes) == 2
    assert restored == result

    connection = sqlite3.connect(database)
    try:
        stored_status = connection.execute(
            "SELECT status FROM trials WHERE trial_id = ?", (str(result.trial_id),)
        ).fetchone()[0]
    finally:
        connection.close()
    assert stored_status == TrialStatus.SUCCEEDED.value


@pytest.mark.asyncio
async def test_real_baseline_requires_discovered_llama_server(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    bench = runtime / "llama-bench.exe"
    bench.write_bytes(b"bench")
    probe = LlamaCppRuntimeProbe(
        directory=runtime,
        binaries=LlamaCppBinaries(bench=bench),
        help_exit_code=0,
        help_text="--output <json>",
        supported_output_formats=("json",),
        device_probe_attempted=False,
        device_output="not attempted",
        build_version_note="test",
    )

    with pytest.raises(ApplicationConfigurationError, match="llama-server"):
        await create_baseline_service(
            BaselineConfiguration(
                model_path=tmp_path / "missing.gguf",
                llama_dir=runtime,
            ),
            executor=FixtureExecutor("success"),
            telemetry=RecordingTelemetryProvider(),
            probe=probe,
        )
