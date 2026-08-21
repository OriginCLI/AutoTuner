from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

import local_ai_autotuner.telemetry.providers as providers_module
from local_ai_autotuner.domain.identity import GpuDevice
from local_ai_autotuner.telemetry.models import GpuTelemetryReading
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
    provider = WindowsTelemetryProvider(delegate=NullTelemetryProvider("no NVIDIA device"))

    availability = provider.availability()

    assert availability.platform == "windows"
    assert availability.future_provider == "DXGI"
    assert not availability.available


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
