from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

import local_ai_autotuner.telemetry.providers as providers_module
from local_ai_autotuner.domain.identity import GpuDevice
from local_ai_autotuner.domain.trials import GpuMemoryUsageScope, TelemetrySample
from local_ai_autotuner.telemetry.models import GpuTelemetryReading, TelemetryAvailability
from local_ai_autotuner.telemetry.providers import (
    NullTelemetryProvider,
    NvmlTelemetryProvider,
    TelemetryUnavailableError,
    WindowsTelemetryProvider,
)


class FakeNvmlBackend:
    def __init__(self, *, fail: bool = False, fail_count: bool = False) -> None:
        self.fail = fail
        self.fail_count = fail_count
        self.closed = False

    def initialize(self) -> None:
        if self.fail:
            raise RuntimeError("NVML unavailable")

    def device_count(self) -> int:
        if self.fail_count:
            raise RuntimeError("device query failed")
        return 1

    def read_device(self, index: int) -> GpuTelemetryReading:
        assert index == 0
        return GpuTelemetryReading(
            gpu_index=0,
            memory_used_bytes=6 * 1024**3,
            utilization_percent=87.5,
            temperature_c=68,
            power_watts=215.25,
            graphics_clock_mhz=2_505,
            memory_clock_mhz=10_501,
        )

    def read_device_identity(self, index: int) -> GpuDevice:
        assert index == 0
        return GpuDevice(
            index=0,
            name="Test NVIDIA GPU",
            vendor="NVIDIA",
            memory_total_bytes=24 * 1024**3,
            driver_version="999.1",
            pci_bus_id="0000:01:00.0",
        )

    def shutdown(self) -> None:
        self.closed = True


def test_null_provider_reports_explicit_unavailability() -> None:
    provider = NullTelemetryProvider("NVML is not installed")

    availability = provider.availability()

    assert not availability.available
    assert availability.provider == "none"
    assert "not installed" in availability.reason
    assert provider.sample(datetime.now(UTC)) == ()


def test_nvml_provider_normalizes_device_samples() -> None:
    backend = FakeNvmlBackend()
    provider = NvmlTelemetryProvider(backend=backend)
    timestamp = datetime(2026, 8, 21, 12, tzinfo=UTC)

    availability = provider.availability()
    samples = provider.sample(timestamp)
    devices = provider.hardware_devices()
    provider.close()

    assert availability.available
    assert availability.device_count == 1
    assert samples[0].gpu_index == 0
    assert samples[0].gpu_memory_used_bytes == 6 * 1024**3
    assert samples[0].gpu_utilization_percent == 87.5
    assert samples[0].telemetry_sources == ("NVML",)
    assert samples[0].graphics_clock_mhz == 2_505
    assert samples[0].memory_clock_mhz == 10_501
    assert samples[0].timestamp == timestamp
    assert devices[0].name == "Test NVIDIA GPU"
    assert devices[0].memory_total_bytes == 24 * 1024**3
    assert backend.closed


def test_nvml_initialization_failure_is_explicit() -> None:
    provider = NvmlTelemetryProvider(backend=FakeNvmlBackend(fail=True))

    availability = provider.availability()

    assert not availability.available
    assert "NVML unavailable" in availability.reason
    with pytest.raises(TelemetryUnavailableError, match="NVML unavailable"):
        provider.sample(datetime.now(UTC))


def test_nvml_device_count_failure_is_explicit() -> None:
    provider = NvmlTelemetryProvider(backend=FakeNvmlBackend(fail_count=True))

    availability = provider.availability()

    assert not availability.available
    assert "device query failed" in availability.reason


def test_windows_provider_delegates_without_claiming_dxgi_support() -> None:
    provider = WindowsTelemetryProvider(
        delegate=NullTelemetryProvider("no NVIDIA device"),
        dxgi=NullTelemetryProvider("DXGI unavailable"),
    )

    availability = provider.availability()

    assert availability.platform == "windows"
    assert not availability.available


class FakeDxgiProvider:
    def __init__(self, *, memory_total_bytes: int = 24 * 1024**3, fail: bool = False) -> None:
        self.memory_total_bytes = memory_total_bytes
        self.fail = fail

    def availability(self):
        return TelemetryAvailability(
            provider="DXGI",
            available=not self.fail,
            reason="DXGI ready" if not self.fail else "DXGI failed",
            device_count=1 if not self.fail else 0,
            platform="windows",
        )

    def sample(self, timestamp: datetime):
        if self.fail:
            raise TelemetryUnavailableError("DXGI failed")
        return (
            TelemetrySample(
                timestamp=timestamp,
                gpu_index=0,
                adapter_luid="00000000:00001234",
                telemetry_sources=("DXGI",),
                physical_dedicated_memory_bytes=self.memory_total_bytes,
                local_memory_budget_bytes=22 * 1024**3,
                local_memory_usage_bytes=20 * 1024**3,
                non_local_memory_budget_bytes=31 * 1024**3,
                non_local_memory_usage_bytes=3 * 1024**3,
                shared_memory_bytes=3 * 1024**3,
            ),
        )

    def sample_process(self, timestamp: datetime, process_id: int):
        return tuple(
            sample.model_copy(
                update={
                    "telemetry_sources": ("DXGI", "D3DKMT"),
                    "gpu_memory_process_id": process_id,
                    "gpu_memory_usage_scope": GpuMemoryUsageScope.TARGET_PROCESS,
                }
            )
            for sample in self.sample(timestamp)
        )

    def hardware_devices(self):
        return (
            GpuDevice(
                index=0,
                name="NVIDIA Test GPU",
                vendor="NVIDIA",
                memory_total_bytes=self.memory_total_bytes,
            ),
        )

    def close(self) -> None:
        return None


def test_windows_provider_merges_unambiguously_matching_nvml_and_dxgi_samples() -> None:
    provider = WindowsTelemetryProvider(
        delegate=NvmlTelemetryProvider(backend=FakeNvmlBackend()),
        dxgi=FakeDxgiProvider(),
    )

    availability = provider.availability()
    samples = provider.sample(datetime(2026, 8, 21, 12, tzinfo=UTC))

    assert availability.available
    assert availability.provider == "NVML+DXGI"
    assert len(samples) == 1
    assert samples[0].telemetry_sources == ("NVML", "DXGI")
    assert samples[0].gpu_utilization_percent == 87.5
    assert samples[0].local_memory_usage_bytes == 20 * 1024**3
    assert samples[0].non_local_memory_usage_bytes == 3 * 1024**3


def test_windows_provider_keeps_adapter_mismatch_explicit_and_unmerged() -> None:
    provider = WindowsTelemetryProvider(
        delegate=NvmlTelemetryProvider(backend=FakeNvmlBackend()),
        dxgi=FakeDxgiProvider(memory_total_bytes=16 * 1024**3),
    )

    availability = provider.availability()
    samples = provider.sample(datetime(2026, 8, 21, 12, tzinfo=UTC))

    assert availability.available
    assert "adapter correlation unavailable" in availability.reason
    assert len(samples) == 2
    assert {sample.telemetry_sources for sample in samples} == {("NVML",), ("DXGI",)}


def test_windows_provider_retains_nvml_when_dxgi_api_fails() -> None:
    provider = WindowsTelemetryProvider(
        delegate=NvmlTelemetryProvider(backend=FakeNvmlBackend()),
        dxgi=FakeDxgiProvider(fail=True),
    )

    samples = provider.sample(datetime(2026, 8, 21, 12, tzinfo=UTC))

    assert len(samples) == 1
    assert samples[0].telemetry_sources == ("NVML",)


def test_windows_provider_targets_child_process_memory() -> None:
    provider = WindowsTelemetryProvider(
        delegate=NvmlTelemetryProvider(backend=FakeNvmlBackend()),
        dxgi=FakeDxgiProvider(),
    )

    samples = provider.sample_process(
        datetime(2026, 8, 21, 12, tzinfo=UTC),
        process_id=4321,
    )

    assert len(samples) == 1
    assert samples[0].telemetry_sources == ("NVML", "DXGI", "D3DKMT")
    assert samples[0].gpu_memory_process_id == 4321
    assert samples[0].gpu_memory_usage_scope is GpuMemoryUsageScope.TARGET_PROCESS


class TargetFailureDxgiProvider(FakeDxgiProvider):
    def sample_process(self, timestamp: datetime, process_id: int):
        del timestamp, process_id
        raise TelemetryUnavailableError("target process has not registered GPU state")


def test_windows_provider_exposes_target_process_sampling_degradation() -> None:
    provider = WindowsTelemetryProvider(
        delegate=NvmlTelemetryProvider(backend=FakeNvmlBackend()),
        dxgi=TargetFailureDxgiProvider(),
    )

    samples = provider.sample_process(
        datetime(2026, 8, 21, 12, tzinfo=UTC),
        process_id=4321,
    )
    availability = provider.availability()

    assert len(samples) == 1
    assert samples[0].telemetry_sources == ("NVML",)
    assert "target process has not registered GPU state" in availability.reason


class IdentityFailureProvider:
    def availability(self) -> TelemetryAvailability:
        return TelemetryAvailability(provider="NVML", available=True, reason="sampling ready")

    def sample(self, timestamp: datetime) -> tuple[TelemetrySample, ...]:
        return (
            TelemetrySample(
                timestamp=timestamp,
                gpu_index=0,
                telemetry_sources=("NVML",),
                gpu_utilization_percent=50,
            ),
        )

    def hardware_devices(self) -> tuple[GpuDevice, ...]:
        raise RuntimeError("identity query failed")

    def close(self) -> None:
        return None


def test_windows_provider_keeps_samples_when_identity_correlation_fails() -> None:
    provider = WindowsTelemetryProvider(
        delegate=IdentityFailureProvider(),
        dxgi=FakeDxgiProvider(),
    )

    availability = provider.availability()
    samples = provider.sample(datetime(2026, 8, 21, 12, tzinfo=UTC))

    assert availability.available
    assert "identity query failed" in availability.reason
    assert len(samples) == 2
    assert {sample.telemetry_sources for sample in samples} == {("NVML",), ("DXGI",)}


class _ClockNotSupportedError(Exception):
    pass


def _nvml_module(*, clock_supported: bool) -> SimpleNamespace:
    def get_clock(_handle: object, clock_kind: int) -> int:
        if not clock_supported:
            raise _ClockNotSupportedError
        return {0: 2_505, 1: 10_501}[clock_kind]

    return SimpleNamespace(
        NVMLError_NotSupported=_ClockNotSupportedError,
        NVML_TEMPERATURE_GPU=0,
        NVML_CLOCK_GRAPHICS=0,
        NVML_CLOCK_MEM=1,
        nvmlDeviceGetHandleByIndex=lambda _index: object(),
        nvmlDeviceGetMemoryInfo=lambda _handle: SimpleNamespace(used=123),
        nvmlDeviceGetUtilizationRates=lambda _handle: SimpleNamespace(gpu=45),
        nvmlDeviceGetTemperature=lambda _handle, _sensor: 67,
        nvmlDeviceGetPowerUsage=lambda _handle: 125_000,
        nvmlDeviceGetClockInfo=get_clock,
        nvmlDeviceGetName=lambda _handle: b"Test NVIDIA GPU",
        nvmlSystemGetDriverVersion=lambda: b"999.1",
        nvmlDeviceGetPciInfo=lambda _handle: SimpleNamespace(busId=b"0000:01:00.0"),
    )


@pytest.mark.parametrize(
    ("clock_supported", "expected_graphics", "expected_memory"),
    [(True, 2_505, 10_501), (False, None, None)],
)
def test_pynvml_backend_reports_clocks_only_when_supported(
    clock_supported: bool,
    expected_graphics: int | None,
    expected_memory: int | None,
) -> None:
    backend = providers_module._PynvmlBackend()
    backend._module = _nvml_module(clock_supported=clock_supported)

    reading = backend.read_device(0)

    assert reading.graphics_clock_mhz == expected_graphics
    assert reading.memory_clock_mhz == expected_memory


def test_pynvml_backend_captures_exact_device_identity() -> None:
    module = _nvml_module(clock_supported=True)
    module.nvmlDeviceGetMemoryInfo = lambda _handle: SimpleNamespace(
        used=123,
        total=24 * 1024**3,
    )
    backend = providers_module._PynvmlBackend()
    backend._module = module

    device = backend.read_device_identity(0)

    assert device.name == "Test NVIDIA GPU"
    assert device.vendor == "NVIDIA"
    assert device.memory_total_bytes == 24 * 1024**3
    assert device.driver_version == "999.1"
    assert device.pci_bus_id == "0000:01:00.0"
