import asyncio
import time
from datetime import UTC, datetime, timedelta
from time import perf_counter

import pytest

from local_ai_autotuner.domain.trials import TelemetryPhase, TelemetrySample
from local_ai_autotuner.experiments.telemetry import (
    OperationTelemetryError,
    TelemetryCapture,
    execute_operation_with_telemetry,
)
from local_ai_autotuner.telemetry.exceptions import TelemetryUnavailableError
from local_ai_autotuner.telemetry.models import TelemetryAvailability


def test_capture_summarizes_local_and_non_local_memory_over_time() -> None:
    started = datetime(2026, 8, 21, 12, tzinfo=UTC)
    capture = TelemetryCapture(
        availability=TelemetryAvailability(
            provider="NVML+DXGI",
            available=True,
            reason="test",
            device_count=1,
            platform="windows",
        ),
        samples=(
            TelemetrySample(
                timestamp=started,
                local_memory_budget_bytes=22 * 1024**3,
                local_memory_usage_bytes=18 * 1024**3,
                non_local_memory_budget_bytes=31 * 1024**3,
                non_local_memory_usage_bytes=1 * 1024**3,
            ),
            TelemetrySample(
                timestamp=started + timedelta(seconds=1),
                local_memory_budget_bytes=21 * 1024**3,
                local_memory_usage_bytes=20 * 1024**3,
                non_local_memory_budget_bytes=30 * 1024**3,
                non_local_memory_usage_bytes=3 * 1024**3,
            ),
        ),
    )

    resources = capture.to_resource_usage()

    assert resources.peak_local_gpu_memory_bytes == 20 * 1024**3
    assert resources.minimum_local_gpu_memory_budget_bytes == 21 * 1024**3
    assert resources.peak_non_local_gpu_memory_bytes == 3 * 1024**3
    assert resources.minimum_non_local_gpu_memory_budget_bytes == 30 * 1024**3
    assert resources.shared_gpu_memory_available


class RecordingProvider:
    def __init__(self) -> None:
        self.samples = 0

    def availability(self) -> TelemetryAvailability:
        return TelemetryAvailability(provider="test", available=True, reason="test")

    def sample(self, timestamp: datetime) -> tuple[TelemetrySample, ...]:
        self.samples += 1
        return (TelemetrySample(timestamp=timestamp, local_memory_usage_bytes=self.samples),)

    def hardware_devices(self):
        return ()

    def close(self) -> None:
        return None


class RecordingProcessProvider(RecordingProvider):
    def __init__(self, *, delay_seconds: float = 0) -> None:
        super().__init__()
        self.delay_seconds = delay_seconds
        self.process_ids: list[int] = []

    def sample_process(self, timestamp: datetime, process_id: int) -> tuple[TelemetrySample, ...]:
        self.process_ids.append(process_id)
        time.sleep(self.delay_seconds)
        return (
            TelemetrySample(
                timestamp=timestamp,
                gpu_memory_process_id=process_id,
                local_memory_usage_bytes=self.samples,
            ),
        )


class InitiallyUnavailableProvider(RecordingProvider):
    def sample(self, timestamp: datetime) -> tuple[TelemetrySample, ...]:
        self.samples += 1
        if self.samples == 1:
            raise TelemetryUnavailableError("target process has not opened the adapter yet")
        return (TelemetrySample(timestamp=timestamp, local_memory_usage_bytes=self.samples),)


class LateWarningProvider(RecordingProvider):
    def __init__(self) -> None:
        super().__init__()
        self.warning = False

    def availability(self) -> TelemetryAvailability:
        reason = "target D3DKMT sampling failed" if self.warning else "initially healthy"
        return TelemetryAvailability(provider="NVML+DXGI", available=True, reason=reason)

    def sample(self, timestamp: datetime) -> tuple[TelemetrySample, ...]:
        self.warning = True
        return super().sample(timestamp)


@pytest.mark.asyncio
async def test_operation_capture_samples_until_async_request_finishes() -> None:
    provider = RecordingProvider()

    async def operation() -> str:
        await asyncio.sleep(0.04)
        return "ok"

    result, capture = await execute_operation_with_telemetry(
        operation(),
        telemetry=provider,
        interval_seconds=0.01,
    )

    assert result == "ok"
    assert len(capture.samples) >= 2


@pytest.mark.asyncio
async def test_operation_capture_preserves_samples_when_request_fails() -> None:
    provider = RecordingProvider()

    async def operation() -> None:
        await asyncio.sleep(0.02)
        raise ValueError("request failed")

    with pytest.raises(OperationTelemetryError) as failure:
        await execute_operation_with_telemetry(
            operation(),
            telemetry=provider,
            interval_seconds=0.005,
        )

    assert isinstance(failure.value.cause, ValueError)
    assert failure.value.capture.samples


@pytest.mark.asyncio
async def test_operation_capture_retries_transient_target_sampling_failures() -> None:
    provider = InitiallyUnavailableProvider()

    async def operation() -> None:
        await asyncio.sleep(0.04)

    _, capture = await execute_operation_with_telemetry(
        operation(),
        telemetry=provider,
        interval_seconds=0.005,
    )

    assert capture.samples
    assert capture.errors == ("target process has not opened the adapter yet",)


@pytest.mark.asyncio
async def test_operation_capture_persists_provider_warnings_discovered_during_sampling() -> None:
    provider = LateWarningProvider()

    async def operation() -> None:
        await asyncio.sleep(0.02)

    _, capture = await execute_operation_with_telemetry(
        operation(),
        telemetry=provider,
        interval_seconds=0.005,
    )

    assert capture.samples
    assert capture.availability.reason == "target D3DKMT sampling failed"
    assert "target D3DKMT sampling failed" in capture.to_resource_usage().telemetry_note


@pytest.mark.asyncio
async def test_operation_capture_targets_process_and_keeps_blocking_sampling_off_loop() -> None:
    provider = RecordingProcessProvider(delay_seconds=0.05)

    async def operation() -> float:
        started = perf_counter()
        await asyncio.sleep(0.01)
        return perf_counter() - started

    operation_elapsed, capture = await execute_operation_with_telemetry(
        operation(),
        telemetry=provider,
        interval_seconds=0.005,
        process_id=4321,
        phase=TelemetryPhase.LLAMA_SERVER_REQUEST,
    )

    assert operation_elapsed < 0.04
    assert provider.process_ids == [4321]
    assert capture.samples[0].gpu_memory_process_id == 4321
    assert capture.samples[0].telemetry_phase is TelemetryPhase.LLAMA_SERVER_REQUEST
