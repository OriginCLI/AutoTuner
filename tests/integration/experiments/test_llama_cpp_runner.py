from __future__ import annotations

import asyncio
import ctypes
import os
import signal
import sys
from datetime import datetime
from pathlib import Path

import pytest
from tests.factories import make_trial

from local_ai_autotuner.adapters.llama_cpp.adapter import (
    LlamaCppAdapter,
    LlamaCppBinaries,
    LlamaCppExecutionSettings,
)
from local_ai_autotuner.domain.configuration import CanonicalConfig
from local_ai_autotuner.domain.identity import GpuDevice
from local_ai_autotuner.domain.trials import (
    FailureClassification,
    ServerValidationStatus,
    TelemetrySample,
    TrialStatus,
)
from local_ai_autotuner.experiments.runner import RunRequest
from local_ai_autotuner.experiments.subprocess import (
    ManagedProcess,
    ProcessRequest,
    ProcessResult,
    SubprocessExecutor,
)
from local_ai_autotuner.telemetry.models import TelemetryAvailability


class FixtureExecutor:
    def __init__(
        self,
        mode: str,
        *,
        delay: float = 0,
        pid_file: Path | None = None,
        server_mode: str = "normal",
        server_pid_file: Path | None = None,
    ) -> None:
        self.mode = mode
        self.delay = delay
        self.pid_file = pid_file
        self.server_mode = server_mode
        self.server_pid_file = server_pid_file
        self.requests: list[ProcessRequest] = []
        self.started_requests: list[ProcessRequest] = []
        self._server_start_count = 0
        self._executor = SubprocessExecutor()

    async def run(self, request: ProcessRequest) -> ProcessResult:
        self.requests.append(request)
        arguments = request.arguments
        fixture_arguments = (
            sys.executable,
            "-m",
            "tests.integration.experiments.llama_bench_process",
            "--mode",
            self.mode,
            "--prompt",
            arguments[arguments.index("--n-prompt") + 1],
            "--generation",
            arguments[arguments.index("--n-gen") + 1],
            "--repetitions",
            arguments[arguments.index("--repetitions") + 1],
            "--model",
            arguments[arguments.index("--model") + 1],
            "--delay",
            str(self.delay),
        )
        if self.pid_file is not None:
            fixture_arguments += ("--pid-file", str(self.pid_file))
        return await self._executor.run(
            request.model_copy(update={"arguments": fixture_arguments, "cwd": Path.cwd()})
        )

    async def start(self, request: ProcessRequest) -> ManagedProcess:
        arguments = request.arguments
        if "--n-prompt" in arguments:
            self.requests.append(request)
            fixture_arguments = (
                sys.executable,
                "-m",
                "tests.integration.experiments.llama_bench_process",
                "--mode",
                self.mode,
                "--prompt",
                arguments[arguments.index("--n-prompt") + 1],
                "--generation",
                arguments[arguments.index("--n-gen") + 1],
                "--repetitions",
                arguments[arguments.index("--repetitions") + 1],
                "--model",
                arguments[arguments.index("--model") + 1],
                "--delay",
                str(self.delay),
            )
            if self.pid_file is not None:
                fixture_arguments += ("--pid-file", str(self.pid_file))
            return await self._executor.start(
                request.model_copy(update={"arguments": fixture_arguments, "cwd": Path.cwd()})
            )
        self.started_requests.append(request)
        self._server_start_count += 1
        effective_server_mode = self.server_mode
        if self.server_mode == "bind_failure_once" and self._server_start_count == 1:
            effective_server_mode = "bind_failure"
        elif self.server_mode == "bind_failure_once":
            effective_server_mode = "normal"
        fixture_arguments = (
            sys.executable,
            "-m",
            "tests.integration.experiments.llama_server_process",
            "--mode",
            effective_server_mode,
            "--port",
            arguments[arguments.index("--port") + 1],
            "--ctx-size",
            arguments[arguments.index("--ctx-size") + 1],
            "--parallel",
            arguments[arguments.index("--parallel") + 1],
        )
        if self.server_pid_file is not None:
            fixture_arguments += ("--pid-file", str(self.server_pid_file))
        return await self._executor.start(
            request.model_copy(update={"arguments": fixture_arguments, "cwd": Path.cwd()})
        )


class RecordingTelemetryProvider:
    def __init__(self) -> None:
        self.sample_count = 0

    def availability(self) -> TelemetryAvailability:
        return TelemetryAvailability(
            provider="NVML",
            available=True,
            reason="test provider",
            device_count=1,
        )

    def sample(self, timestamp: datetime) -> tuple[TelemetrySample, ...]:
        self.sample_count += 1
        return (
            TelemetrySample(
                timestamp=timestamp,
                gpu_index=0,
                gpu_memory_used_bytes=1_000 + self.sample_count,
                gpu_utilization_percent=80,
                temperature_c=65,
                power_watts=200,
                graphics_clock_mhz=2_500,
                memory_clock_mhz=10_500,
            ),
        )

    def close(self) -> None:
        return None

    def hardware_devices(self) -> tuple[GpuDevice, ...]:
        return (
            GpuDevice(
                index=0,
                name="Test NVIDIA GPU",
                vendor="NVIDIA",
                memory_total_bytes=24 * 1024**3,
                driver_version="999.1",
                pci_bus_id="0000:01:00.0",
            ),
        )


def _request(tmp_path: Path) -> RunRequest:
    trial = make_trial()
    model = tmp_path / "real model with spaces.gguf"
    model.write_bytes(b"fixture")
    return RunRequest(
        trial_id=trial.trial_id,
        model_path=model,
        canonical_config=CanonicalConfig(),
        workload=trial.workload,
        repetitions=3,
    )


def _adapter(
    executor: FixtureExecutor,
    telemetry: RecordingTelemetryProvider | None = None,
    *,
    timeout_seconds: float = 2,
    max_output_bytes: int = 1024 * 1024,
) -> LlamaCppAdapter:
    return LlamaCppAdapter(
        binaries=LlamaCppBinaries(
            bench=Path("C:/standalone/llama-bench.exe"),
            server=Path("C:/standalone/llama-server.exe"),
        ),
        runtime_version="unprobed",
        executor=executor,
        telemetry=telemetry,
        settings=LlamaCppExecutionSettings(
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_output_bytes,
            telemetry_interval_seconds=0.01,
            readiness_timeout_seconds=1.0,
            request_timeout_seconds=0.25,
            shutdown_timeout_seconds=2,
        ),
    )


@pytest.mark.asyncio
async def test_real_adapter_runs_one_native_json_benchmark_and_captures_telemetry(
    tmp_path: Path,
) -> None:
    executor = FixtureExecutor("success", delay=0.08)
    telemetry = RecordingTelemetryProvider()

    outcome = await _adapter(executor, telemetry).run(_request(tmp_path))

    assert outcome.status is TrialStatus.SUCCEEDED
    assert len(executor.requests) == 1
    assert len(executor.started_requests) == 1
    launched = executor.requests[0].arguments
    assert launched[-2:] == ("--output", "json")
    assert "--no-warmup" not in launched
    assert outcome.repetitions == 3
    assert len(outcome.repetition_metrics) == 3
    assert outcome.metrics is not None
    assert outcome.metrics.ttft_ms is not None
    assert outcome.statistics is not None
    assert not outcome.statistics.unstable
    assert outcome.native_config["runtime_mode"] == "NATIVE_AUTO"
    assert outcome.native_config["parser_schema"] == "llama-bench-json-v1"
    assert outcome.native_config["autotuner_overrides"] == {}
    assert outcome.native_config["warmup"] == "llama-bench native warmup"
    assert outcome.native_config["native_rows"]
    assert outcome.resources is not None
    assert len(outcome.resources.telemetry) >= 2
    assert outcome.resources.peak_vram_bytes is not None
    assert outcome.resources.peak_ram_bytes is None
    assert not outcome.resources.shared_gpu_memory_available
    assert outcome.resources.telemetry_provider == "NVML"
    assert outcome.server_validation is not None
    assert outcome.server_validation.status is ServerValidationStatus.SUCCEEDED
    assert outcome.server_validation.context_validation_succeeded
    assert outcome.server_validation.applied_context_tokens == 8192
    assert outcome.server_validation.measurements[0].ttft_ms > 0
    assert len(outcome.processes) == 2


@pytest.mark.asyncio
async def test_server_retries_a_raced_ephemeral_port_and_preserves_both_processes(
    tmp_path: Path,
) -> None:
    executor = FixtureExecutor("success", server_mode="bind_failure_once")

    outcome = await _adapter(executor).run(_request(tmp_path))

    assert outcome.status is TrialStatus.SUCCEEDED
    assert len(executor.started_requests) == 2
    assert len(outcome.processes) == 3
    assert outcome.processes[1].exit_code == 98
    assert "address already in use" in outcome.processes[1].stderr


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server_mode", "classification"),
    [
        ("readiness_failure", FailureClassification.SERVER_READINESS_FAILED),
        ("request_timeout", FailureClassification.TIMEOUT),
        ("crash", FailureClassification.PROCESS_CRASH),
        ("context_failure", FailureClassification.CONTEXT_VALIDATION_FAILED),
        ("malformed", FailureClassification.INVALID_OUTPUT),
    ],
)
async def test_real_adapter_invalidates_when_server_validation_fails(
    tmp_path: Path,
    server_mode: str,
    classification: FailureClassification,
) -> None:
    outcome = await _adapter(FixtureExecutor("success", server_mode=server_mode)).run(
        _request(tmp_path)
    )

    assert outcome.status is TrialStatus.INVALIDATED
    assert outcome.failure is not None
    assert outcome.failure.classification is classification
    assert outcome.server_validation is not None
    assert outcome.server_validation.status is ServerValidationStatus.FAILED
    assert not outcome.server_validation.context_validation_succeeded
    assert len(outcome.processes) == 2


@pytest.mark.asyncio
async def test_real_adapter_measures_delayed_first_token_from_server_fixture(
    tmp_path: Path,
) -> None:
    outcome = await _adapter(FixtureExecutor("success", server_mode="delayed")).run(
        _request(tmp_path)
    )

    assert outcome.status is TrialStatus.SUCCEEDED
    assert outcome.server_validation is not None
    assert outcome.server_validation.measurements[0].ttft_ms >= 60


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "classification", "timeout_seconds", "output_limit"),
    [
        ("failure", FailureClassification.GPU_OOM, 2, 1024 * 1024),
        ("partial", FailureClassification.INVALID_OUTPUT, 2, 1024 * 1024),
        ("overflow", FailureClassification.INVALID_OUTPUT, 2, 512),
        ("hang", FailureClassification.TIMEOUT, 0.1, 1024 * 1024),
    ],
)
async def test_real_adapter_classifies_process_and_output_failures(
    tmp_path: Path,
    mode: str,
    classification: FailureClassification,
    timeout_seconds: float,
    output_limit: int,
) -> None:
    outcome = await _adapter(
        FixtureExecutor(mode),
        timeout_seconds=timeout_seconds,
        max_output_bytes=output_limit,
    ).run(_request(tmp_path))

    assert outcome.status is TrialStatus.FAILED
    assert outcome.failure is not None
    assert outcome.failure.classification is classification
    assert outcome.process.arguments
    assert outcome.resources is not None
    assert not outcome.resources.telemetry_available


@pytest.mark.asyncio
async def test_unstable_native_samples_are_invalidated_but_preserved(tmp_path: Path) -> None:
    outcome = await _adapter(FixtureExecutor("unstable")).run(_request(tmp_path))

    assert outcome.status is TrialStatus.INVALIDATED
    assert outcome.failure is not None
    assert outcome.failure.classification is FailureClassification.MEASUREMENT_INVALID
    assert outcome.statistics is not None
    assert outcome.statistics.unstable
    assert len(outcome.repetition_metrics) == 3


@pytest.mark.asyncio
async def test_real_adapter_requires_at_least_three_measured_repetitions(tmp_path: Path) -> None:
    request = _request(tmp_path).model_copy(update={"repetitions": 2})

    with pytest.raises(ValueError, match="at least 3"):
        await _adapter(FixtureExecutor("success")).run(request)


def _process_exists(pid: int) -> bool:
    if os.name == "nt":
        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(  # type: ignore[attr-defined]
            process_query_limited_information, False, pid
        )
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)  # type: ignore[attr-defined]
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def _wait_for_file(path: Path) -> None:
    for _ in range(200):
        if await asyncio.to_thread(path.exists):
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"child did not create PID file: {path}")


async def _wait_for_exit(pid: int) -> None:
    for _ in range(200):
        if not _process_exists(pid):
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"child process {pid} is still running")


@pytest.mark.asyncio
async def test_cancelling_real_adapter_cleans_up_the_child_process(tmp_path: Path) -> None:
    pid_file = tmp_path / "llama-bench.pid"
    executor = FixtureExecutor("hang", pid_file=pid_file)
    task = asyncio.create_task(_adapter(executor, timeout_seconds=30).run(_request(tmp_path)))
    await _wait_for_file(pid_file)
    pid = int(pid_file.read_text(encoding="utf-8"))

    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await _wait_for_exit(pid)
    finally:
        if _process_exists(pid):
            os.kill(pid, signal.SIGTERM)


@pytest.mark.asyncio
async def test_cancelling_during_server_request_cleans_up_llama_server(tmp_path: Path) -> None:
    pid_file = tmp_path / "llama-server.pid"
    executor = FixtureExecutor(
        "success",
        server_mode="request_timeout",
        server_pid_file=pid_file,
    )
    task = asyncio.create_task(_adapter(executor, timeout_seconds=30).run(_request(tmp_path)))
    await _wait_for_file(pid_file)
    pid = int(pid_file.read_text(encoding="utf-8"))

    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await _wait_for_exit(pid)
    finally:
        if _process_exists(pid):
            os.kill(pid, signal.SIGTERM)
