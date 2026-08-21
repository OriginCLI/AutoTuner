"""Low-overhead telemetry sampling around one supervised child process."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, TypeVar, cast

from local_ai_autotuner.domain.base import DomainModel
from local_ai_autotuner.domain.trials import ResourceUsage, TelemetryPhase, TelemetrySample
from local_ai_autotuner.experiments.subprocess import (
    ManagedProcess,
    ProcessRequest,
    ProcessResult,
)
from local_ai_autotuner.telemetry.exceptions import TelemetryUnavailableError
from local_ai_autotuner.telemetry.models import TelemetryAvailability
from local_ai_autotuner.telemetry.providers import (
    ProcessTelemetryProvider,
    TelemetryProvider,
)


class ProcessExecutor(Protocol):
    """Executor interface needed by process telemetry orchestration."""

    async def run(self, request: ProcessRequest) -> ProcessResult: ...


class ManagedProcessExecutor(ProcessExecutor, Protocol):
    """Executor boundary for a caller-driven long-running supervised child."""

    async def start(self, request: ProcessRequest) -> ManagedProcess: ...


class OperationTelemetryError(RuntimeError):
    """An async operation failed after retaining its request-time telemetry."""

    def __init__(self, cause: Exception, capture: TelemetryCapture) -> None:
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.cause = cause
        self.capture = capture


class TelemetryCapture(DomainModel):
    """Availability, samples, and bounded errors observed during one process."""

    availability: TelemetryAvailability
    samples: tuple[TelemetrySample, ...] = ()
    errors: tuple[str, ...] = ()

    def to_resource_usage(self) -> ResourceUsage:
        """Summarize observed resources without inventing missing measurements."""

        ram_values = tuple(
            sample.process_rss_bytes
            for sample in self.samples
            if sample.process_rss_bytes is not None
        )
        vram_values = tuple(
            sample.gpu_memory_used_bytes
            for sample in self.samples
            if sample.gpu_memory_used_bytes is not None
        )
        local_usage_values = tuple(
            sample.local_memory_usage_bytes
            for sample in self.samples
            if sample.local_memory_usage_bytes is not None
        )
        local_budget_values = tuple(
            sample.local_memory_budget_bytes
            for sample in self.samples
            if sample.local_memory_budget_bytes is not None
        )
        non_local_usage_values = tuple(
            sample.non_local_memory_usage_bytes
            for sample in self.samples
            if sample.non_local_memory_usage_bytes is not None
        )
        non_local_budget_values = tuple(
            sample.non_local_memory_budget_bytes
            for sample in self.samples
            if sample.non_local_memory_budget_bytes is not None
        )
        note = self.availability.reason
        if self.errors:
            note += "; sampling warnings: " + "; ".join(self.errors)
        return ResourceUsage(
            peak_ram_bytes=max(ram_values) if ram_values else None,
            peak_vram_bytes=max(vram_values) if vram_values else None,
            peak_local_gpu_memory_bytes=max(local_usage_values) if local_usage_values else None,
            minimum_local_gpu_memory_budget_bytes=(
                min(local_budget_values) if local_budget_values else None
            ),
            peak_non_local_gpu_memory_bytes=(
                max(non_local_usage_values) if non_local_usage_values else None
            ),
            minimum_non_local_gpu_memory_budget_bytes=(
                min(non_local_budget_values) if non_local_budget_values else None
            ),
            telemetry=self.samples,
            telemetry_provider=self.availability.provider,
            telemetry_available=self.availability.available,
            telemetry_note=note,
            shared_gpu_memory_available=any(
                sample.shared_memory_bytes is not None
                or sample.non_local_memory_usage_bytes is not None
                for sample in self.samples
            ),
        )


_T = TypeVar("_T")


@dataclass
class _SamplerState:
    stop: asyncio.Event
    availability: TelemetryAvailability
    telemetry: TelemetryProvider
    clock: Callable[[], datetime]
    interval_seconds: float
    samples: list[TelemetrySample]
    errors: list[str]
    process_id: int | None
    phase: TelemetryPhase | None


async def execute_operation_with_telemetry(  # noqa: PLR0913
    operation: Awaitable[_T],
    *,
    telemetry: TelemetryProvider,
    interval_seconds: float,
    process_id: int | None = None,
    phase: TelemetryPhase | None = None,
    now: Callable[[], datetime] | None = None,
) -> tuple[_T, TelemetryCapture]:
    """Capture telemetry around a bounded async request, retaining it on failure."""

    if interval_seconds <= 0:
        raise ValueError("telemetry interval must be positive")
    clock = now or (lambda: datetime.now(UTC))
    availability = _telemetry_availability(telemetry)
    operation_task = asyncio.ensure_future(operation)
    stop = asyncio.Event()
    samples: list[TelemetrySample] = []
    errors: list[str] = []
    sampler_state = _SamplerState(
        stop=stop,
        availability=availability,
        telemetry=telemetry,
        clock=clock,
        interval_seconds=interval_seconds,
        samples=samples,
        errors=errors,
        process_id=process_id,
        phase=phase,
    )
    sampler_task = asyncio.create_task(_sample_until_stopped(operation_task, sampler_state))
    result: _T | None = None
    failure: Exception | None = None
    try:
        result = await operation_task
    except asyncio.CancelledError:
        operation_task.cancel()
        raise
    except Exception as exc:
        failure = exc
    finally:
        stop.set()
        await asyncio.gather(sampler_task, return_exceptions=True)
    capture = TelemetryCapture(
        availability=await asyncio.to_thread(_telemetry_availability, telemetry),
        samples=tuple(samples),
        errors=tuple(errors),
    )
    if failure is not None:
        raise OperationTelemetryError(failure, capture) from failure
    return cast(_T, result), capture


async def execute_with_telemetry(  # noqa: PLR0913
    *,
    executor: ManagedProcessExecutor,
    request: ProcessRequest,
    telemetry: TelemetryProvider,
    interval_seconds: float,
    phase: TelemetryPhase | None = None,
    now: Callable[[], datetime] | None = None,
) -> tuple[ProcessResult, TelemetryCapture]:
    """Execute one process while polling the configured provider until it exits."""

    if interval_seconds <= 0:
        raise ValueError("telemetry interval must be positive")
    clock = now or (lambda: datetime.now(UTC))
    availability = _telemetry_availability(telemetry)

    managed = await executor.start(request)
    process_task = asyncio.create_task(managed.wait())
    stop = asyncio.Event()
    samples: list[TelemetrySample] = []
    errors: list[str] = []

    async def sample_until_stopped() -> None:
        if not availability.available:
            return
        while not stop.is_set() and not process_task.done():
            try:
                samples.extend(
                    await _sample_provider(
                        telemetry,
                        clock(),
                        process_id=managed.pid,
                        phase=phase,
                    )
                )
            except TelemetryUnavailableError as exc:
                _record_sampling_error(errors, str(exc))
            except Exception as exc:  # external APIs expose backend-specific errors
                _record_sampling_error(errors, f"{type(exc).__name__}: {exc}")
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval_seconds)
            except TimeoutError:
                continue

    sampler_task = asyncio.create_task(sample_until_stopped())
    try:
        process = await process_task
    finally:
        stop.set()
        await asyncio.gather(sampler_task, return_exceptions=True)
    return process, TelemetryCapture(
        availability=await asyncio.to_thread(_telemetry_availability, telemetry),
        samples=tuple(samples),
        errors=tuple(errors),
    )


def _telemetry_availability(telemetry: TelemetryProvider) -> TelemetryAvailability:
    try:
        return telemetry.availability()
    except Exception as exc:  # external telemetry APIs expose backend-specific errors
        return TelemetryAvailability(
            provider="unknown",
            available=False,
            reason=f"telemetry availability failed: {type(exc).__name__}: {exc}",
        )


async def _sample_until_stopped(operation_task: asyncio.Future[Any], state: _SamplerState) -> None:
    if not state.availability.available:
        return
    while not state.stop.is_set() and not operation_task.done():
        try:
            state.samples.extend(
                await _sample_provider(
                    state.telemetry,
                    state.clock(),
                    process_id=state.process_id,
                    phase=state.phase,
                )
            )
        except TelemetryUnavailableError as exc:
            _record_sampling_error(state.errors, str(exc))
        except Exception as exc:  # external APIs expose backend-specific errors
            _record_sampling_error(state.errors, f"{type(exc).__name__}: {exc}")
        try:
            await asyncio.wait_for(
                state.stop.wait(),
                timeout=state.interval_seconds,
            )
        except TimeoutError:
            continue


async def _sample_provider(
    telemetry: TelemetryProvider,
    timestamp: datetime,
    *,
    process_id: int | None,
    phase: TelemetryPhase | None,
) -> tuple[TelemetrySample, ...]:
    def read() -> tuple[TelemetrySample, ...]:
        if process_id is not None and isinstance(telemetry, ProcessTelemetryProvider):
            current = telemetry.sample_process(timestamp, process_id)
        else:
            current = telemetry.sample(timestamp)
        if phase is None:
            return current
        return tuple(sample.model_copy(update={"telemetry_phase": phase}) for sample in current)

    return await asyncio.to_thread(read)


def _record_sampling_error(errors: list[str], message: str) -> None:
    if message not in errors:
        errors.append(message)
