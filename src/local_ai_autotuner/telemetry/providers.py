"""NVML telemetry and platform abstraction seams."""

from __future__ import annotations

from datetime import datetime
from importlib import import_module
from types import ModuleType
from typing import Protocol, runtime_checkable

from local_ai_autotuner.domain.identity import GpuDevice
from local_ai_autotuner.domain.trials import TelemetrySample
from local_ai_autotuner.telemetry.dxgi import DxgiTelemetryProvider
from local_ai_autotuner.telemetry.exceptions import TelemetryUnavailableError
from local_ai_autotuner.telemetry.models import GpuTelemetryReading, TelemetryAvailability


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


@runtime_checkable
class ProcessTelemetryProvider(Protocol):
    """Optional provider capability for one explicit supervised child PID."""

    def sample_process(
        self, timestamp: datetime, process_id: int
    ) -> tuple[TelemetrySample, ...]: ...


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
                    telemetry_sources=("NVML",),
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
    """Compose complementary NVML and DXGI observations on Windows."""

    def __init__(
        self,
        *,
        delegate: TelemetryProvider,
        dxgi: TelemetryProvider | None = None,
    ) -> None:
        if dxgi is None:
            dxgi = DxgiTelemetryProvider()
        self._delegate = delegate
        self._dxgi = dxgi
        self._sampling_errors: tuple[str, ...] = ()

    def availability(self) -> TelemetryAvailability:
        delegate = _safe_availability(self._delegate, "NVML")
        dxgi = _safe_availability(self._dxgi, "DXGI")
        available = tuple(item for item in (delegate, dxgi) if item.available)
        provider = "+".join(item.provider for item in available) or "Windows telemetry"
        reasons = [f"{delegate.provider}: {delegate.reason}", f"{dxgi.provider}: {dxgi.reason}"]
        mapping, mapping_error = self._adapter_mapping()
        if delegate.available and dxgi.available and mapping is None:
            reasons.append("adapter correlation unavailable; sources remain separate")
        if mapping_error is not None:
            reasons.append(mapping_error)
        reasons.extend(self._sampling_errors)
        return TelemetryAvailability(
            provider=provider,
            available=bool(available),
            reason="; ".join(reasons),
            device_count=max((item.device_count for item in available), default=0),
            platform="windows",
        )

    def sample(self, timestamp: datetime) -> tuple[TelemetrySample, ...]:
        return self._sample(timestamp, process_id=None)

    def sample_process(self, timestamp: datetime, process_id: int) -> tuple[TelemetrySample, ...]:
        """Compose generic NVML data with target-process WDDM memory facts."""

        if process_id <= 0:
            raise ValueError("target process id must be positive")
        return self._sample(timestamp, process_id=process_id)

    def _sample(
        self, timestamp: datetime, *, process_id: int | None
    ) -> tuple[TelemetrySample, ...]:
        delegate_samples, delegate_error = _safe_sample(self._delegate, timestamp)
        if process_id is None:
            dxgi_samples, dxgi_error = _safe_sample(self._dxgi, timestamp)
        else:
            dxgi_samples, dxgi_error = _safe_process_sample(
                self._dxgi,
                timestamp,
                process_id,
            )
        mapping, mapping_error = self._adapter_mapping()
        self._sampling_errors = tuple(
            error for error in (delegate_error, dxgi_error, mapping_error) if error is not None
        )
        if not delegate_samples and not dxgi_samples:
            reason = "; ".join(self._sampling_errors) or self.availability().reason
            raise TelemetryUnavailableError(reason)
        if not delegate_samples or not dxgi_samples or mapping is None:
            return delegate_samples + dxgi_samples
        delegate_by_index = {sample.gpu_index: sample for sample in delegate_samples}
        dxgi_by_index = {sample.gpu_index: sample for sample in dxgi_samples}
        merged: list[TelemetrySample] = []
        used_dxgi: set[int] = set()
        for delegate_index, dxgi_index in mapping.items():
            delegate_sample = delegate_by_index.get(delegate_index)
            dxgi_sample = dxgi_by_index.get(dxgi_index)
            if delegate_sample is None or dxgi_sample is None:
                continue
            merged.append(_merge_gpu_samples(delegate_sample, dxgi_sample))
            used_dxgi.add(dxgi_index)
        merged.extend(sample for sample in delegate_samples if sample.gpu_index not in mapping)
        merged.extend(sample for sample in dxgi_samples if sample.gpu_index not in used_dxgi)
        return tuple(merged)

    def hardware_devices(self) -> tuple[GpuDevice, ...]:
        delegated, _delegate_error = _safe_hardware_devices(self._delegate)
        dxgi, _dxgi_error = _safe_hardware_devices(self._dxgi)
        return delegated or dxgi

    def close(self) -> None:
        self._delegate.close()
        self._dxgi.close()

    def _adapter_mapping(self) -> tuple[dict[int, int] | None, str | None]:
        delegate_devices, delegate_error = _safe_hardware_devices(self._delegate)
        dxgi_devices, dxgi_error = _safe_hardware_devices(self._dxgi)
        errors = tuple(error for error in (delegate_error, dxgi_error) if error is not None)
        mapping_error = "; ".join(errors) if errors else None
        if not delegate_devices or not dxgi_devices:
            return None, mapping_error
        mapping: dict[int, int] = {}
        used_dxgi: set[int] = set()
        for delegated in delegate_devices:
            candidates = tuple(
                candidate
                for candidate in dxgi_devices
                if candidate.index not in used_dxgi and _same_adapter(delegated, candidate)
            )
            if len(candidates) != 1:
                return None, mapping_error
            match = candidates[0]
            mapping[delegated.index] = match.index
            used_dxgi.add(match.index)
        complete = mapping if len(mapping) == len(dxgi_devices) else None
        return complete, mapping_error


def _safe_availability(provider: TelemetryProvider, name: str) -> TelemetryAvailability:
    try:
        return provider.availability()
    except Exception as exc:  # platform telemetry may expose backend-specific failures
        return TelemetryAvailability(
            provider=name,
            available=False,
            reason=f"availability failed: {type(exc).__name__}: {exc}",
            platform="windows",
        )


def _safe_sample(
    provider: TelemetryProvider, timestamp: datetime
) -> tuple[tuple[TelemetrySample, ...], str | None]:
    availability = _safe_availability(provider, type(provider).__name__)
    if not availability.available:
        return (), f"{availability.provider}: {availability.reason}"
    try:
        return provider.sample(timestamp), None
    except Exception as exc:  # platform telemetry may expose backend-specific failures
        return (), f"{availability.provider}: {type(exc).__name__}: {exc}"


def _safe_process_sample(
    provider: TelemetryProvider,
    timestamp: datetime,
    process_id: int,
) -> tuple[tuple[TelemetrySample, ...], str | None]:
    availability = _safe_availability(provider, type(provider).__name__)
    if not availability.available:
        return (), f"{availability.provider}: {availability.reason}"
    if not isinstance(provider, ProcessTelemetryProvider):
        return (), f"{availability.provider}: target-process sampling is unavailable"
    try:
        return provider.sample_process(timestamp, process_id), None
    except Exception as exc:  # WDDM calls expose NTSTATUS and loader-specific failures
        return (), f"{availability.provider}: {type(exc).__name__}: {exc}"


def _safe_hardware_devices(
    provider: TelemetryProvider,
) -> tuple[tuple[GpuDevice, ...], str | None]:
    try:
        return provider.hardware_devices(), None
    except Exception as exc:  # identity APIs can fail independently of sampling
        return (), f"adapter identity failed: {type(exc).__name__}: {exc}"


def _same_adapter(left: GpuDevice, right: GpuDevice) -> bool:
    return (
        left.vendor.casefold() == right.vendor.casefold()
        and left.memory_total_bytes == right.memory_total_bytes
    )


def _merge_gpu_samples(nvml: TelemetrySample, dxgi: TelemetrySample) -> TelemetrySample:
    return dxgi.model_copy(
        update={
            "gpu_index": nvml.gpu_index,
            "telemetry_sources": tuple(
                dict.fromkeys(nvml.telemetry_sources + dxgi.telemetry_sources)
            ),
            "process_rss_bytes": nvml.process_rss_bytes,
            "system_ram_used_bytes": nvml.system_ram_used_bytes,
            "gpu_memory_used_bytes": nvml.gpu_memory_used_bytes,
            "gpu_utilization_percent": nvml.gpu_utilization_percent,
            "temperature_c": nvml.temperature_c,
            "power_watts": nvml.power_watts,
            "graphics_clock_mhz": nvml.graphics_clock_mhz,
            "memory_clock_mhz": nvml.memory_clock_mhz,
        }
    )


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
