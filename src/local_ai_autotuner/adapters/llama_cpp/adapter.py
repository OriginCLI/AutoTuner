"""Canonical-to-llama.cpp command translation and v0.1 adapter boundary."""

from __future__ import annotations

from pathlib import Path

from pydantic import JsonValue, TypeAdapter

from local_ai_autotuner.adapters.llama_cpp.parser import (
    LLAMA_BENCH_JSON_SCHEMA,
    LlamaBenchOutputError,
    LlamaBenchReport,
    parse_llama_bench_json,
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
    TrialFailure,
    TrialStatus,
)
from local_ai_autotuner.experiments.runner import RunOutcome, RunRequest
from local_ai_autotuner.experiments.subprocess import (
    ProcessRequest,
    ProcessResult,
    SubprocessExecutor,
)
from local_ai_autotuner.experiments.telemetry import (
    ProcessExecutor,
    TelemetryCapture,
    execute_with_telemetry,
)
from local_ai_autotuner.telemetry.providers import NullTelemetryProvider, TelemetryProvider

MAX_PORT = 65_535
MINIMUM_BASELINE_REPETITIONS = 3
DEFAULT_TIMEOUT_SECONDS = 15 * 60
DEFAULT_MAX_OUTPUT_BYTES = 4 * 1024 * 1024
DEFAULT_TELEMETRY_INTERVAL_SECONDS = 0.25
_JSON_DICT_ADAPTER = TypeAdapter(dict[str, JsonValue])


class LlamaCppExecutionUnavailableError(RuntimeError):
    """The selected llama.cpp runtime lacks a requested executable."""


class LlamaCppBinaries(DomainModel):
    """Configured direct llama.cpp executable paths."""

    bench: Path
    server: Path | None = None


class LlamaCppExecutionSettings(DomainModel):
    """Safety bounds and sampling cadence for one real benchmark."""

    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    telemetry_interval_seconds: float = DEFAULT_TELEMETRY_INTERVAL_SECONDS


class LlamaCppAdapter:
    """Direct supervised llama-bench adapter and future llama-server boundary."""

    def __init__(
        self,
        *,
        binaries: LlamaCppBinaries,
        runtime_version: str,
        executor: ProcessExecutor | None = None,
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

    def build_server_command(self, request: RunRequest, *, port: int) -> tuple[str, ...]:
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

        native_config = _native_config(request, report, capture)
        if report.statistics.unstable:
            return RunOutcome(
                status=TrialStatus.INVALIDATED,
                repetitions=request.repetitions,
                native_config=native_config,
                process=process,
                metrics=report.metrics,
                repetition_metrics=report.repetition_metrics,
                statistics=report.statistics,
                resources=resources,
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
            metrics=report.metrics,
            repetition_metrics=report.repetition_metrics,
            statistics=report.statistics,
            resources=resources,
        )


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
