"""Low-overhead telemetry sampling around one supervised child process."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol

from local_ai_autotuner.domain.base import DomainModel
from local_ai_autotuner.domain.trials import ResourceUsage, TelemetrySample
from local_ai_autotuner.experiments.subprocess import ProcessRequest, ProcessResult
from local_ai_autotuner.telemetry.models import TelemetryAvailability
from local_ai_autotuner.telemetry.providers import (
    TelemetryProvider,
    TelemetryUnavailableError,
)


class ProcessExecutor(Protocol):
    """Executor interface needed by process telemetry orchestration."""

    async def run(self, request: ProcessRequest) -> ProcessResult: ...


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
        note = self.availability.reason
        if self.errors:
            note += "; sampling stopped: " + "; ".join(self.errors)
        return ResourceUsage(
            peak_ram_bytes=max(ram_values) if ram_values else None,
            peak_vram_bytes=max(vram_values) if vram_values else None,
            telemetry=self.samples,
            telemetry_provider=self.availability.provider,
            telemetry_available=self.availability.available,
            telemetry_note=note,
            shared_gpu_memory_available=any(
                sample.shared_memory_bytes is not None for sample in self.samples
            ),
        )


async def execute_with_telemetry(
    *,
    executor: ProcessExecutor,
    request: ProcessRequest,
    telemetry: TelemetryProvider,
    interval_seconds: float,
    now: Callable[[], datetime] | None = None,
) -> tuple[ProcessResult, TelemetryCapture]:
    """Execute one process while polling the configured provider until it exits."""

    if interval_seconds <= 0:
        raise ValueError("telemetry interval must be positive")
    clock = now or (lambda: datetime.now(UTC))
    try:
        availability = telemetry.availability()
    except Exception as exc:  # external telemetry APIs expose backend-specific errors
        availability = TelemetryAvailability(
            provider="unknown",
            available=False,
            reason=f"telemetry availability failed: {type(exc).__name__}: {exc}",
        )

    process_task = asyncio.create_task(executor.run(request))
    stop = asyncio.Event()
    samples: list[TelemetrySample] = []
    errors: list[str] = []

    async def sample_until_stopped() -> None:
        if not availability.available:
            return
        while not stop.is_set() and not process_task.done():
            try:
                samples.extend(telemetry.sample(clock()))
            except TelemetryUnavailableError as exc:
                errors.append(str(exc))
                return
            except Exception as exc:  # external APIs expose backend-specific errors
                errors.append(f"{type(exc).__name__}: {exc}")
                return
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
        availability=availability,
        samples=tuple(samples),
        errors=tuple(errors),
    )
