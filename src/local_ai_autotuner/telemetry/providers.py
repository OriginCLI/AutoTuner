"""NVML telemetry and platform abstraction seams."""

from __future__ import annotations

from datetime import datetime
from importlib import import_module
from types import ModuleType
from typing import Protocol

from local_ai_autotuner.domain.identity import GpuDevice
from local_ai_autotuner.domain.trials import TelemetrySample
from local_ai_autotuner.telemetry.models import GpuTelemetryReading, TelemetryAvailability


class TelemetryUnavailableError(RuntimeError):
    """The requested telemetry provider cannot collect samples."""


class NvmlBackend(Protocol):
    """Small testable boundary around the optional pynvml package."""

    def initialize(self) -> None: ...

    def device_count(self) -> int: ...

    def read_device(self, index: int) -> GpuTelemetryReading: ...

    def read_device_identity(self, index: int) -> GpuDevice: ...

    def shutdown(self) -> None: ...


class TelemetryProvider(Protocol):
    """Normalized telemetry interface used by experiment orchestration."""

    def availability(self) -> TelemetryAvailability: ...

    def sample(self, timestamp: datetime) -> tuple[TelemetrySample, ...]: ...

    def hardware_devices(self) -> tuple[GpuDevice, ...]: ...

    def close(self) -> None: ...


class NullTelemetryProvider:
    """Explicit no-telemetry provider for unsupported environments."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def availability(self) -> TelemetryAvailability:
        return TelemetryAvailability(provider="none", available=False, reason=self.reason)

    def sample(self, timestamp: datetime) -> tuple[TelemetrySample, ...]:
        del timestamp
        return ()

    def close(self) -> None:
        return None

    def hardware_devices(self) -> tuple[GpuDevice, ...]:
        return ()


class NvmlTelemetryProvider:
    """NVIDIA telemetry provider backed by NVML."""

    def __init__(self, *, backend: NvmlBackend | None = None) -> None:
        self._backend = backend or _PynvmlBackend()
        self._initialized = False
        self._initialization_error: str | None = None

    def availability(self) -> TelemetryAvailability:
        if not self._initialized and self._initialization_error is None:
            try:
                self._backend.initialize()
                self._initialized = True
            except Exception as exc:  # external driver API exposes backend-specific errors
                self._initialization_error = f"{type(exc).__name__}: {exc}"
        if self._initialization_error is not None:
            return TelemetryAvailability(
                provider="NVML",
                available=False,
                reason=self._initialization_error,
            )
        try:
            count = self._backend.device_count()
        except Exception as exc:  # external driver API exposes backend-specific errors
            self._initialization_error = f"{type(exc).__name__}: {exc}"
            return TelemetryAvailability(
                provider="NVML",
                available=False,
                reason=self._initialization_error,
            )
        return TelemetryAvailability(
            provider="NVML",
            available=count > 0,
            reason="NVML initialized" if count > 0 else "NVML found no NVIDIA devices",
            device_count=count,
        )

    def sample(self, timestamp: datetime) -> tuple[TelemetrySample, ...]:
        availability = self.availability()
        if not availability.available:
            raise TelemetryUnavailableError(availability.reason)
        samples: list[TelemetrySample] = []
        for index in range(availability.device_count):
            reading = self._backend.read_device(index)
            samples.append(
                TelemetrySample(
                    timestamp=timestamp,
                    gpu_index=reading.gpu_index,
                    gpu_memory_used_bytes=reading.memory_used_bytes,
                    gpu_utilization_percent=reading.utilization_percent,
                    temperature_c=reading.temperature_c,
                    power_watts=reading.power_watts,
                    graphics_clock_mhz=reading.graphics_clock_mhz,
                    memory_clock_mhz=reading.memory_clock_mhz,
                )
            )
        return tuple(samples)

    def hardware_devices(self) -> tuple[GpuDevice, ...]:
        availability = self.availability()
        if not availability.available:
            return ()
        return tuple(
            self._backend.read_device_identity(index) for index in range(availability.device_count)
        )

    def close(self) -> None:
        if self._initialized:
            self._backend.shutdown()
            self._initialized = False


class WindowsTelemetryProvider:
    """Windows telemetry boundary that can later compose NVML and DXGI."""

    def __init__(self, *, delegate: TelemetryProvider) -> None:
        self._delegate = delegate

    def availability(self) -> TelemetryAvailability:
        return self._delegate.availability().model_copy(
            update={"platform": "windows", "future_provider": "DXGI"}
        )

    def sample(self, timestamp: datetime) -> tuple[TelemetrySample, ...]:
        return self._delegate.sample(timestamp)

    def hardware_devices(self) -> tuple[GpuDevice, ...]:
        return self._delegate.hardware_devices()

    def close(self) -> None:
        self._delegate.close()


class _PynvmlBackend:
    """Lazy runtime bridge to nvidia-ml-py."""

    def __init__(self) -> None:
        self._module: ModuleType | None = None

    def _nvml(self) -> ModuleType:
        if self._module is None:
            self._module = import_module("pynvml")
        return self._module

    def initialize(self) -> None:
        self._nvml().nvmlInit()

    def device_count(self) -> int:
        return int(self._nvml().nvmlDeviceGetCount())

    def read_device(self, index: int) -> GpuTelemetryReading:
        nvml = self._nvml()
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        memory = nvml.nvmlDeviceGetMemoryInfo(handle)
        utilization = nvml.nvmlDeviceGetUtilizationRates(handle)
        temperature = nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU)
        try:
            power_watts = float(nvml.nvmlDeviceGetPowerUsage(handle)) / 1000
        except nvml.NVMLError_NotSupported:
            power_watts = None
        graphics_clock_mhz = _read_nvml_clock(nvml, handle, "NVML_CLOCK_GRAPHICS")
        memory_clock_mhz = _read_nvml_clock(nvml, handle, "NVML_CLOCK_MEM")
        return GpuTelemetryReading(
            gpu_index=index,
            memory_used_bytes=int(memory.used),
            utilization_percent=float(utilization.gpu),
            temperature_c=float(temperature),
            power_watts=power_watts,
            graphics_clock_mhz=graphics_clock_mhz,
            memory_clock_mhz=memory_clock_mhz,
        )

    def read_device_identity(self, index: int) -> GpuDevice:
        nvml = self._nvml()
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        memory = nvml.nvmlDeviceGetMemoryInfo(handle)
        pci_info = nvml.nvmlDeviceGetPciInfo(handle)
        return GpuDevice(
            index=index,
            name=_nvml_text(nvml.nvmlDeviceGetName(handle)),
            vendor="NVIDIA",
            memory_total_bytes=int(memory.total),
            driver_version=_nvml_text(nvml.nvmlSystemGetDriverVersion()),
            pci_bus_id=_nvml_text(pci_info.busId),
        )

    def shutdown(self) -> None:
        self._nvml().nvmlShutdown()


def _read_nvml_clock(nvml: ModuleType, handle: object, clock_name: str) -> float | None:
    try:
        clock_kind = getattr(nvml, clock_name)
        return float(nvml.nvmlDeviceGetClockInfo(handle, clock_kind))
    except AttributeError:
        return None
    except nvml.NVMLError_NotSupported:
        return None


def _nvml_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)
