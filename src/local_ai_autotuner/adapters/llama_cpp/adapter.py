"""Canonical-to-llama.cpp command translation and v0.1 adapter boundary."""

from __future__ import annotations

import asyncio
import secrets
import socket
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from pydantic import Field, JsonValue, TypeAdapter

from local_ai_autotuner.adapters.llama_cpp.parser import (
    LLAMA_BENCH_JSON_SCHEMA,
    LlamaBenchOutputError,
    LlamaBenchReport,
    parse_llama_bench_json,
)
from local_ai_autotuner.adapters.llama_cpp.server import (
    LlamaServerClient,
    LlamaServerHttpError,
    LlamaServerProcessExitedError,
    LlamaServerProtocolError,
    LlamaServerReadinessError,
    LlamaServerRequestTimeoutError,
)
from local_ai_autotuner.domain.base import DomainModel
from local_ai_autotuner.domain.capabilities import (
    CapabilityManifest,
    TunableScope,
    TunableSpec,
    TunableType,
)
from local_ai_autotuner.domain.configuration import CanonicalConfig
from local_ai_autotuner.domain.trials import (
    FailureClassification,
    ResourceUsage,
    ServerStreamMeasurement,
    ServerValidationStatus,
    ServerWorkloadValidation,
    TelemetryPhase,
    TrialFailure,
    TrialStatus,
)
from local_ai_autotuner.experiments.runner import RunOutcome, RunRequest
from local_ai_autotuner.experiments.subprocess import (
    ManagedProcess,
    ProcessRequest,
    ProcessResult,
    SubprocessExecutor,
)
from local_ai_autotuner.experiments.telemetry import (
    ManagedProcessExecutor,
    OperationTelemetryError,
    TelemetryCapture,
    execute_operation_with_telemetry,
    execute_with_telemetry,
)
from local_ai_autotuner.telemetry.diagnostics import diagnose_shared_memory_spill
from local_ai_autotuner.telemetry.models import TelemetryAvailability
from local_ai_autotuner.telemetry.providers import NullTelemetryProvider, TelemetryProvider

MAX_PORT = 65_535
MINIMUM_BASELINE_REPETITIONS = 3
DEFAULT_TIMEOUT_SECONDS = 15 * 60
DEFAULT_MAX_OUTPUT_BYTES = 4 * 1024 * 1024
DEFAULT_TELEMETRY_INTERVAL_SECONDS = 0.25
DEFAULT_READINESS_TIMEOUT_SECONDS = 120.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 120.0
DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 10.0
SERVER_START_ATTEMPTS = 3
_JSON_DICT_ADAPTER = TypeAdapter(dict[str, JsonValue])


class LlamaCppExecutionUnavailableError(RuntimeError):
    """The selected llama.cpp runtime lacks a requested executable."""


class LlamaContextValidationError(RuntimeError):
    """The request did not prove the applied runtime context requirement."""


class LlamaServerShutdownTimeoutError(RuntimeError):
    """The server cleanup exceeded its configured caller-facing bound."""


class LlamaCppBinaries(DomainModel):
    """Configured direct llama.cpp executable paths."""

    bench: Path
    server: Path | None = None


class LlamaCppExecutionSettings(DomainModel):
    """Safety bounds and sampling cadence for one real benchmark."""

    timeout_seconds: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0)
    max_output_bytes: int = Field(default=DEFAULT_MAX_OUTPUT_BYTES, gt=0)
    telemetry_interval_seconds: float = Field(default=DEFAULT_TELEMETRY_INTERVAL_SECONDS, gt=0)
    readiness_timeout_seconds: float = Field(default=DEFAULT_READINESS_TIMEOUT_SECONDS, gt=0)
    request_timeout_seconds: float = Field(default=DEFAULT_REQUEST_TIMEOUT_SECONDS, gt=0)
    shutdown_timeout_seconds: float = Field(default=DEFAULT_SHUTDOWN_TIMEOUT_SECONDS, gt=0)


@dataclass(frozen=True)
class _ServerPhaseResult:
    validation: ServerWorkloadValidation
    capture: TelemetryCapture
    process: ProcessResult | None
    error: Exception | None = None
    processes: tuple[ProcessResult, ...] = ()


@dataclass(frozen=True)
class _ServerStartupResult:
    managed: ManagedProcess | None
    client: LlamaServerClient | None
    readiness_ms: float | None
    processes: tuple[ProcessResult, ...] = ()
    error: Exception | None = None


class LlamaCppAdapter:
    """Direct supervised llama-bench adapter and future llama-server boundary."""

    def __init__(
        self,
        *,
        binaries: LlamaCppBinaries,
        runtime_version: str,
        executor: ManagedProcessExecutor | None = None,
        telemetry: TelemetryProvider | None = None,
        settings: LlamaCppExecutionSettings | None = None,
    ) -> None:
        self.binaries = binaries
        self.runtime_version = runtime_version
        self._executor = executor or SubprocessExecutor()
        self._telemetry = telemetry or NullTelemetryProvider("telemetry is not configured")
        self._settings = settings or LlamaCppExecutionSettings()

    @property
    def capabilities(self) -> CapabilityManifest:
        return CapabilityManifest(
            adapter_name="llama_cpp",
            runtime_name="llama.cpp",
            runtime_version=self.runtime_version,
            commands=("bench", "server"),
            platforms=("windows", "linux"),
            tunables=(
                TunableSpec(
                    name="gpu_layers",
                    type=TunableType.INTEGER,
                    minimum=0,
                    scope=TunableScope.MODEL_LOAD,
                    performance_sensitive=True,
                    output_quality_sensitive=False,
                    platforms=("windows", "linux"),
                ),
                TunableSpec(
                    name="batch_size",
                    type=TunableType.INTEGER,
                    minimum=1,
                    scope=TunableScope.RUNTIME,
                    performance_sensitive=True,
                    output_quality_sensitive=False,
                    platforms=("windows", "linux"),
                ),
                TunableSpec(
                    name="micro_batch_size",
                    type=TunableType.INTEGER,
                    minimum=1,
                    scope=TunableScope.RUNTIME,
                    performance_sensitive=True,
                    output_quality_sensitive=False,
                    platforms=("windows", "linux"),
                ),
                TunableSpec(
                    name="flash_attention",
                    type=TunableType.BOOLEAN,
                    scope=TunableScope.MODEL_LOAD,
                    performance_sensitive=True,
                    output_quality_sensitive=False,
                    platforms=("windows", "linux"),
                ),
                TunableSpec(
                    name="threads",
                    type=TunableType.INTEGER,
                    minimum=1,
                    scope=TunableScope.RUNTIME,
                    performance_sensitive=True,
                    output_quality_sensitive=False,
                    platforms=("windows", "linux"),
                ),
            ),
        )

    def build_bench_command(self, request: RunRequest) -> tuple[str, ...]:
        """Build a llama-bench argument array for separate prefill/decode tests."""

        arguments = [
            str(self.binaries.bench),
            "--model",
            str(_validated_model_path(request.model_path)),
            "--n-prompt",
            str(max(request.workload.representative_prompt_tokens)),
            "--n-gen",
            str(max(request.workload.generation_tokens)),
            "--repetitions",
            str(request.repetitions),
        ]
        arguments.extend(_canonical_arguments(request.canonical_config))
        arguments.extend(("--output", "json"))
        return tuple(arguments)

    def build_server_command(
        self,
        request: RunRequest,
        *,
        port: int,
        api_key: str | None = None,
    ) -> tuple[str, ...]:
        """Build a localhost llama-server argument array for workload measurements."""

        if self.binaries.server is None:
            raise LlamaCppExecutionUnavailableError("llama-server is not configured")
        if not 1 <= port <= MAX_PORT:
            raise ValueError("server port must be between 1 and 65535")
        total_context = request.workload.required_context_tokens * request.workload.concurrency
        arguments = [
            str(self.binaries.server),
            "--model",
            str(_validated_model_path(request.model_path)),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            str(total_context),
            "--parallel",
            str(request.workload.concurrency),
        ]
        arguments.extend(_canonical_arguments(request.canonical_config))
        if api_key is not None:
            arguments.extend(("--api-key", api_key))
        return tuple(arguments)

    async def run(self, request: RunRequest) -> RunOutcome:
        """Run one native baseline and normalize its structured measurements."""

        if request.repetitions < MINIMUM_BASELINE_REPETITIONS:
            raise ValueError("real llama.cpp baselines require at least 3 measured repetitions")
        process, capture = await execute_with_telemetry(
            executor=self._executor,
            request=ProcessRequest(
                arguments=self.build_bench_command(request),
                timeout_seconds=self._settings.timeout_seconds,
                max_output_bytes=self._settings.max_output_bytes,
                cwd=self.binaries.bench.parent,
            ),
            telemetry=self._telemetry,
            interval_seconds=self._settings.telemetry_interval_seconds,
            phase=TelemetryPhase.LLAMA_BENCH,
        )
        resources = capture.to_resource_usage()
        process_failure = _process_failure(process, request, resources)
        if process_failure is not None:
            return process_failure
        try:
            report = parse_llama_bench_json(
                process.stdout,
                expected_prompt_tokens=max(request.workload.representative_prompt_tokens),
                expected_generation_tokens=max(request.workload.generation_tokens),
                expected_repetitions=request.repetitions,
            )
            _validate_report_model(report, request.model_path)
        except LlamaBenchOutputError as exc:
            return _failed_outcome(
                process=process,
                request=request,
                resources=resources,
                classification=FailureClassification.INVALID_OUTPUT,
                message=str(exc),
            )

        server_phase = await self._run_server_phase(request, capture)
        combined_capture = _combine_captures(capture, server_phase.capture)
        resources = combined_capture.to_resource_usage()
        native_config = _native_config(request, report, combined_capture)
        native_config = _with_server_native_config(native_config, server_phase.validation)
        processes = (process, *server_phase.processes)
        if server_phase.error is not None:
            return _server_invalidated_outcome(
                process=process,
                processes=processes,
                request=request,
                report=report,
                resources=resources,
                native_config=native_config,
                phase=server_phase,
            )
        measurement = server_phase.validation.measurements[0]
        metrics = report.metrics.model_copy(update={"ttft_ms": measurement.ttft_ms})
        spill_diagnosis = diagnose_shared_memory_spill(
            resources,
            benchmark_decode_tokens_per_second=report.metrics.decode_tokens_per_second,
            server_decode_tokens_per_second=measurement.wall_clock_decode_tokens_per_second,
        )
        if report.statistics.unstable:
            return RunOutcome(
                status=TrialStatus.INVALIDATED,
                repetitions=request.repetitions,
                native_config=native_config,
                process=process,
                metrics=metrics,
                repetition_metrics=report.repetition_metrics,
                statistics=report.statistics,
                resources=resources,
                spill_diagnosis=spill_diagnosis,
                server_validation=server_phase.validation,
                processes=processes,
                failure=TrialFailure(
                    classification=FailureClassification.MEASUREMENT_INVALID,
                    message="llama-bench measurements exceeded the baseline stability threshold",
                    exit_code=process.exit_code,
                    details={"reasons": list(report.statistics.instability_reasons)},
                ),
            )
        return RunOutcome(
            status=TrialStatus.SUCCEEDED,
            repetitions=request.repetitions,
            native_config=native_config,
            process=process,
            metrics=metrics,
            repetition_metrics=report.repetition_metrics,
            statistics=report.statistics,
            resources=resources,
            spill_diagnosis=spill_diagnosis,
            server_validation=server_phase.validation,
            processes=processes,
        )

    async def _run_server_phase(  # noqa: PLR0912, PLR0915
        self,
        request: RunRequest,
        bench_capture: TelemetryCapture,
    ) -> _ServerPhaseResult:
        requested_context = request.workload.required_context_tokens
        requested_prompt = max(request.workload.representative_prompt_tokens)
        requested_generation = max(request.workload.generation_tokens)
        empty_capture = TelemetryCapture(availability=bench_capture.availability)
        if self.binaries.server is None:
            unavailable_error = LlamaCppExecutionUnavailableError("llama-server is not configured")
            return _ServerPhaseResult(
                validation=_failed_server_validation(
                    request,
                    status=ServerValidationStatus.UNAVAILABLE,
                    error=unavailable_error,
                ),
                capture=empty_capture,
                process=None,
                error=unavailable_error,
            )
        managed: ManagedProcess | None = None
        server_processes: list[ProcessResult] = []
        request_capture = empty_capture
        readiness_ms: float | None = None
        reported_context: int | None = None
        measurement: ServerStreamMeasurement | None = None
        error: Exception | None = None
        server_process: ProcessResult | None = None
        server_exited_early = False
        try:
            startup = await self._start_server_with_port_retry(request)
            managed = startup.managed
            server_processes.extend(startup.processes)
            server_process = server_processes[-1] if server_processes else None
            readiness_ms = startup.readiness_ms
            server_exited_early = isinstance(startup.error, LlamaServerProcessExitedError)
            if startup.error is not None:
                raise startup.error  # noqa: TRY301
            if managed is None or startup.client is None:
                raise RuntimeError(  # noqa: TRY301
                    "llama-server startup returned no managed process"
                )
            client = startup.client
            reported_context = await client.reported_context_tokens(
                timeout_seconds=self._settings.request_timeout_seconds
            )
            if reported_context < requested_context:
                raise LlamaContextValidationError(  # noqa: TRY301
                    "llama-server reported less per-slot context than the workload requires"
                )
            exact_prompt = await client.exact_prompt_tokens(
                requested_tokens=requested_prompt,
                timeout_seconds=self._settings.request_timeout_seconds,
            )
            try:
                measurement, request_capture = await execute_operation_with_telemetry(
                    client.stream_completion(
                        prompt=exact_prompt,
                        max_tokens=requested_generation,
                        timeout_seconds=self._settings.request_timeout_seconds,
                    ),
                    telemetry=self._telemetry,
                    interval_seconds=self._settings.telemetry_interval_seconds,
                    process_id=managed.pid,
                    phase=TelemetryPhase.LLAMA_SERVER_REQUEST,
                )
            except OperationTelemetryError as exc:
                request_capture = exc.capture
                error = exc.cause
            if error is None and measurement is not None:
                error = _context_validation_error(
                    measurement.prompt_tokens,
                    measurement.generated_tokens,
                    requested_prompt,
                    requested_generation,
                    requested_context,
                    reported_context,
                )
        except Exception as exc:
            error = exc
        finally:
            if managed is not None:
                server_exited_early = managed.returncode is not None
                try:
                    server_process = await self._shutdown_server(managed)
                except LlamaServerShutdownTimeoutError as exc:
                    error = error or exc
                else:
                    server_processes.append(server_process)
        if server_process is not None:
            if server_process.timed_out:
                error = error or LlamaServerRequestTimeoutError(
                    "llama-server exceeded its supervised lifetime timeout"
                )
            elif server_process.output_limited or server_process.pipe_drain_timed_out:
                error = error or LlamaServerProtocolError(
                    "llama-server output exceeded safe bounds or retained process pipes"
                )
            elif server_exited_early:
                error = error or RuntimeError(
                    f"llama-server exited unexpectedly with code {server_process.exit_code}: "
                    f"{server_process.stderr}"
                )
        if error is not None or measurement is None:
            current_error = error or LlamaServerProtocolError("server produced no measurement")
            return _ServerPhaseResult(
                validation=_failed_server_validation(
                    request,
                    status=ServerValidationStatus.FAILED,
                    error=current_error,
                    readiness_ms=readiness_ms,
                    reported_context_tokens=reported_context,
                    measurement=measurement,
                ),
                capture=request_capture,
                process=server_process,
                error=current_error,
                processes=tuple(server_processes),
            )
        applied_context = requested_context * request.workload.concurrency
        validation = ServerWorkloadValidation(
            status=ServerValidationStatus.SUCCEEDED,
            requested_context_tokens=requested_context,
            applied_context_tokens=applied_context,
            reported_context_tokens=reported_context,
            requested_prompt_tokens=requested_prompt,
            requested_generation_tokens=requested_generation,
            observed_prompt_tokens=measurement.prompt_tokens,
            observed_generation_tokens=measurement.generated_tokens,
            context_validation_succeeded=True,
            request_succeeded=True,
            readiness_ms=readiness_ms,
            measurements=(measurement,),
        )
        return _ServerPhaseResult(
            validation=validation,
            capture=request_capture,
            process=server_process,
            processes=tuple(server_processes),
        )

    async def _start_server_with_port_retry(self, request: RunRequest) -> _ServerStartupResult:
        server_path = self.binaries.server
        if server_path is None:
            raise LlamaCppExecutionUnavailableError("llama-server is not configured")
        attempted_processes: list[ProcessResult] = []
        for startup_attempt in range(SERVER_START_ATTEMPTS):
            port = _reserve_loopback_port()
            api_key = secrets.token_urlsafe(32)
            command = self.build_server_command(request, port=port, api_key=api_key)
            current = await self._executor.start(
                ProcessRequest(
                    arguments=command,
                    timeout_seconds=self._settings.timeout_seconds,
                    max_output_bytes=self._settings.max_output_bytes,
                    cwd=server_path.parent,
                )
            )
            client = LlamaServerClient(
                port=port,
                api_key=api_key,
                max_response_bytes=self._settings.max_output_bytes,
            )
            try:
                readiness_ms = await client.wait_until_ready(
                    timeout_seconds=self._settings.readiness_timeout_seconds,
                    is_process_running=partial(_managed_process_is_running, current),
                )
            except asyncio.CancelledError:
                with suppress(LlamaServerShutdownTimeoutError):
                    await asyncio.shield(self._shutdown_server(current))
                raise
            except LlamaServerProcessExitedError as exc:
                try:
                    process = await self._shutdown_server(current)
                except LlamaServerShutdownTimeoutError as shutdown_error:
                    return _ServerStartupResult(
                        managed=None,
                        client=None,
                        readiness_ms=None,
                        processes=tuple(attempted_processes),
                        error=shutdown_error,
                    )
                attempted_processes.append(process)
                if startup_attempt + 1 < SERVER_START_ATTEMPTS and _is_port_bind_failure(process):
                    continue
                return _ServerStartupResult(
                    managed=None,
                    client=None,
                    readiness_ms=None,
                    processes=tuple(attempted_processes),
                    error=exc,
                )
            except Exception as exc:
                return _ServerStartupResult(
                    managed=current,
                    client=client,
                    readiness_ms=None,
                    processes=tuple(attempted_processes),
                    error=exc,
                )
            return _ServerStartupResult(
                managed=current,
                client=client,
                readiness_ms=readiness_ms,
                processes=tuple(attempted_processes),
            )
        raise AssertionError("server startup retry loop exhausted without a result")

    async def _shutdown_server(self, managed: ManagedProcess) -> ProcessResult:
        termination = asyncio.create_task(managed.terminate())
        try:
            return await asyncio.wait_for(
                asyncio.shield(termination),
                timeout=self._settings.shutdown_timeout_seconds,
            )
        except TimeoutError:
            termination.cancel()
            termination.add_done_callback(_consume_background_task)
            raise LlamaServerShutdownTimeoutError(
                "llama-server cleanup exceeded "
                f"{self._settings.shutdown_timeout_seconds:.3f} seconds"
            ) from None
        except asyncio.CancelledError:
            await asyncio.shield(termination)
            raise


def _validated_model_path(path: Path) -> Path:
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError(f"model path does not exist: {path}") from exc
    if not resolved.is_file():
        raise ValueError(f"model path is not a regular file: {resolved}")
    return resolved


def _canonical_arguments(config: CanonicalConfig) -> tuple[str, ...]:
    arguments: list[str] = []
    if config.gpu_layers is not None:
        arguments.extend(("--n-gpu-layers", str(config.gpu_layers)))
    if config.batch_size is not None:
        arguments.extend(("--batch-size", str(config.batch_size)))
    if config.micro_batch_size is not None:
        arguments.extend(("--ubatch-size", str(config.micro_batch_size)))
    if config.flash_attention is not None:
        arguments.extend(("--flash-attn", "on" if config.flash_attention else "off"))
    if config.threads is not None:
        arguments.extend(("--threads", str(config.threads)))
    return tuple(arguments)


def _process_failure(
    process: ProcessResult,
    request: RunRequest,
    resources: ResourceUsage,
) -> RunOutcome | None:
    if process.timed_out:
        return _failed_outcome(
            process=process,
            request=request,
            resources=resources,
            classification=FailureClassification.TIMEOUT,
            message="llama-bench exceeded the execution timeout",
        )
    if process.output_limited or process.pipe_drain_timed_out:
        return _failed_outcome(
            process=process,
            request=request,
            resources=resources,
            classification=FailureClassification.INVALID_OUTPUT,
            message="llama-bench output exceeded safe bounds or retained process pipes",
        )
    if process.exit_code != 0:
        return _failed_outcome(
            process=process,
            request=request,
            resources=resources,
            classification=_classify_process_failure(process.stderr),
            message=f"llama-bench exited with code {process.exit_code}",
        )
    return None


def _failed_outcome(
    *,
    process: ProcessResult,
    request: RunRequest,
    resources: ResourceUsage,
    classification: FailureClassification,
    message: str,
) -> RunOutcome:
    return RunOutcome(
        status=TrialStatus.FAILED,
        repetitions=request.repetitions,
        native_config=_failure_native_config(request, resources),
        process=process,
        resources=resources,
        failure=TrialFailure(
            classification=classification,
            message=message,
            exit_code=process.exit_code,
            details={
                "timed_out": process.timed_out,
                "output_limited": process.output_limited,
                "pipe_drain_timed_out": process.pipe_drain_timed_out,
                "stderr": process.stderr,
            },
        ),
    )


def _classify_process_failure(stderr: str) -> FailureClassification:
    normalized = stderr.casefold()
    if "out of memory" in normalized and any(
        marker in normalized for marker in ("cuda", "vulkan", "gpu")
    ):
        return FailureClassification.GPU_OOM
    if "cannot allocate memory" in normalized or "system out of memory" in normalized:
        return FailureClassification.SYSTEM_OOM
    if "failed to load model" in normalized or "error loading model" in normalized:
        return FailureClassification.LOAD_FAILURE
    return FailureClassification.PROCESS_CRASH


def _validate_report_model(report: LlamaBenchReport, expected_path: Path) -> None:
    if Path(report.model_filename).resolve() != expected_path.resolve():
        raise LlamaBenchOutputError(
            "llama-bench output model path does not match the selected GGUF artifact"
        )


def _failure_native_config(
    request: RunRequest,
    resources: ResourceUsage,
) -> dict[str, JsonValue]:
    return _JSON_DICT_ADAPTER.validate_python(
        {
            "runtime_mode": "NATIVE_AUTO",
            "warmup": "llama-bench native warmup",
            "workload_required": _workload_required(request),
            "autotuner_overrides": request.canonical_config.model_dump(exclude_none=True),
            "telemetry": {
                "provider": resources.telemetry_provider,
                "available": resources.telemetry_available,
                "reason": resources.telemetry_note,
            },
        }
    )


def _native_config(
    request: RunRequest,
    report: LlamaBenchReport,
    capture: TelemetryCapture,
) -> dict[str, JsonValue]:
    return _JSON_DICT_ADAPTER.validate_python(
        {
            "runtime_mode": "NATIVE_AUTO",
            "runtime_version": _runtime_build_version(report),
            "parser_schema": LLAMA_BENCH_JSON_SCHEMA,
            "warmup": "llama-bench native warmup",
            "workload_required": _workload_required(request),
            "autotuner_overrides": request.canonical_config.model_dump(exclude_none=True),
            "build_commit": report.build_commit,
            "build_number": report.build_number,
            "backends": list(report.backends),
            "native_rows": list(report.native_rows),
            "telemetry": capture.availability.model_dump(mode="json"),
        }
    )


def _runtime_build_version(report: LlamaBenchReport) -> str:
    """Return the runtime build identity exposed by native benchmark output."""

    return f"{report.build_commit} ({report.build_number})"


def _workload_required(request: RunRequest) -> dict[str, int]:
    return {
        "prompt_tokens": max(request.workload.representative_prompt_tokens),
        "generation_tokens": max(request.workload.generation_tokens),
        "repetitions": request.repetitions,
        "required_context_tokens": request.workload.required_context_tokens,
    }


def _reserve_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    return int(port)


def _is_port_bind_failure(process: ProcessResult) -> bool:
    output = f"{process.stdout}\n{process.stderr}".casefold()
    return any(
        marker in output
        for marker in (
            "address already in use",
            "address in use",
            "bind failed",
            "failed to bind",
            "wsaeaddrinuse",
        )
    )


def _consume_background_task(task: asyncio.Task[ProcessResult]) -> None:
    with suppress(asyncio.CancelledError):
        task.exception()


def _managed_process_is_running(process: ManagedProcess) -> bool:
    return process.running


def _context_validation_error(  # noqa: PLR0913, PLR0917
    prompt_tokens: int | None,
    generated_tokens: int | None,
    requested_prompt_tokens: int,
    requested_generation_tokens: int,
    requested_context_tokens: int,
    reported_context_tokens: int,
) -> LlamaContextValidationError | None:
    if prompt_tokens is None or generated_tokens is None:
        return LlamaContextValidationError(
            "llama-server did not report prompt and generated token usage"
        )
    if reported_context_tokens < requested_context_tokens:
        return LlamaContextValidationError(
            "llama-server reported less per-slot context than the workload requires"
        )
    if prompt_tokens < requested_prompt_tokens:
        return LlamaContextValidationError(
            "llama-server evaluated fewer prompt tokens than the workload requires"
        )
    if generated_tokens < requested_generation_tokens:
        return LlamaContextValidationError(
            "llama-server generated fewer tokens than the workload requires"
        )
    if prompt_tokens + generated_tokens > requested_context_tokens:
        return LlamaContextValidationError(
            "observed request exceeded the applied per-slot context requirement"
        )
    return None


def _failed_server_validation(  # noqa: PLR0913
    request: RunRequest,
    *,
    status: ServerValidationStatus,
    error: Exception,
    readiness_ms: float | None = None,
    reported_context_tokens: int | None = None,
    measurement: ServerStreamMeasurement | None = None,
) -> ServerWorkloadValidation:
    applied_context = None
    if status is not ServerValidationStatus.UNAVAILABLE:
        applied_context = request.workload.required_context_tokens * request.workload.concurrency
    return ServerWorkloadValidation(
        status=status,
        requested_context_tokens=request.workload.required_context_tokens,
        applied_context_tokens=applied_context,
        reported_context_tokens=reported_context_tokens,
        requested_prompt_tokens=max(request.workload.representative_prompt_tokens),
        requested_generation_tokens=max(request.workload.generation_tokens),
        observed_prompt_tokens=measurement.prompt_tokens if measurement is not None else None,
        observed_generation_tokens=(
            measurement.generated_tokens if measurement is not None else None
        ),
        context_validation_succeeded=False,
        request_succeeded=measurement is not None,
        readiness_ms=readiness_ms,
        measurements=(measurement,) if measurement is not None else (),
        error=f"{type(error).__name__}: {error}",
    )


def _combine_captures(*captures: TelemetryCapture) -> TelemetryCapture:
    providers = tuple(
        dict.fromkeys(
            capture.availability.provider for capture in captures if capture.availability.available
        )
    )
    available = any(capture.availability.available for capture in captures)
    reasons = tuple(dict.fromkeys(capture.availability.reason for capture in captures))
    return TelemetryCapture(
        availability=TelemetryAvailability(
            provider="+".join(providers) if providers else "unknown",
            available=available,
            reason="; ".join(reasons),
            device_count=max(
                (capture.availability.device_count for capture in captures),
                default=0,
            ),
            platform=next(
                (
                    capture.availability.platform
                    for capture in captures
                    if capture.availability.platform is not None
                ),
                None,
            ),
        ),
        samples=tuple(sample for capture in captures for sample in capture.samples),
        errors=tuple(error for capture in captures for error in capture.errors),
    )


def _with_server_native_config(
    native_config: dict[str, JsonValue], validation: ServerWorkloadValidation
) -> dict[str, JsonValue]:
    return _JSON_DICT_ADAPTER.validate_python(
        native_config
        | {
            "server_validation": validation.model_dump(mode="json"),
            "ttft_boundary": "request dispatch to first generated content event",
        }
    )


def _server_invalidated_outcome(  # noqa: PLR0913 - canonical phase evidence is explicit
    *,
    process: ProcessResult,
    processes: tuple[ProcessResult, ...],
    request: RunRequest,
    report: LlamaBenchReport,
    resources: ResourceUsage,
    native_config: dict[str, JsonValue],
    phase: _ServerPhaseResult,
) -> RunOutcome:
    error = phase.error or RuntimeError("unknown llama-server validation failure")
    return RunOutcome(
        status=TrialStatus.INVALIDATED,
        repetitions=request.repetitions,
        native_config=native_config,
        process=process,
        processes=processes,
        metrics=report.metrics,
        repetition_metrics=report.repetition_metrics,
        statistics=report.statistics,
        resources=resources,
        server_validation=phase.validation,
        failure=TrialFailure(
            classification=_classify_server_failure(error),
            message=f"llama-server workload validation failed: {error}",
            exit_code=phase.process.exit_code if phase.process is not None else None,
            details={
                "server_validation": phase.validation.model_dump(mode="json"),
                "exception_type": type(error).__name__,
            },
        ),
    )


def _classify_server_failure(error: Exception) -> FailureClassification:
    if isinstance(error, (LlamaServerRequestTimeoutError, LlamaServerShutdownTimeoutError)):
        classification = FailureClassification.TIMEOUT
    elif isinstance(error, LlamaServerProcessExitedError):
        classification = FailureClassification.PROCESS_CRASH
    elif isinstance(error, LlamaContextValidationError) or (
        isinstance(error, LlamaServerHttpError) and "context" in str(error).casefold()
    ):
        classification = FailureClassification.CONTEXT_VALIDATION_FAILED
    elif isinstance(error, LlamaServerProtocolError):
        classification = FailureClassification.INVALID_OUTPUT
    elif isinstance(error, (LlamaServerReadinessError, LlamaCppExecutionUnavailableError)):
        classification = FailureClassification.SERVER_READINESS_FAILED
    elif isinstance(error, LlamaServerHttpError):
        classification = FailureClassification.SERVER_REQUEST_FAILED
    else:
        classification = FailureClassification.PROCESS_CRASH
    return classification
