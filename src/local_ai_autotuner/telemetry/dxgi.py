"""Narrow ctypes bridge for authoritative Windows DXGI memory budgets."""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Callable
from datetime import datetime
from typing import Any, Protocol
from uuid import UUID

from local_ai_autotuner.domain.identity import GpuDevice
from local_ai_autotuner.domain.trials import GpuMemoryUsageScope, TelemetrySample
from local_ai_autotuner.telemetry.exceptions import TelemetryUnavailableError
from local_ai_autotuner.telemetry.models import (
    DxgiAdapterMemoryReading,
    TelemetryAvailability,
    VideoMemoryBudget,
)

DXGI_ERROR_NOT_FOUND = 0x887A0002
DXGI_ADAPTER_FLAG_SOFTWARE = 2
DXGI_MEMORY_SEGMENT_GROUP_LOCAL = 0
DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL = 1
IID_IDXGI_FACTORY1 = UUID("770aae78-f26f-4dba-a829-253c83d1b387")
IID_IDXGI_ADAPTER3 = UUID("645967a4-1392-4310-a798-8053ce3e93fd")


class DxgiMemoryBackend(Protocol):
    """Injectable boundary around DXGI adapter enumeration and queries."""

    def read_adapters(self) -> tuple[DxgiAdapterMemoryReading, ...]: ...

    def read_process_adapters(self, process_id: int) -> tuple[DxgiAdapterMemoryReading, ...]: ...


class _DxgiApi(Protocol):
    def read_adapters(self) -> tuple[DxgiAdapterMemoryReading, ...]: ...

    def read_process_adapters(self, process_id: int) -> tuple[DxgiAdapterMemoryReading, ...]: ...


class CtypesDxgiBackend:
    """Load the small DXGI COM surface needed by AutoTuner."""

    def __init__(
        self,
        *,
        platform_name: str | None = None,
        api_factory: Callable[[], _DxgiApi] | None = None,
    ) -> None:
        self._platform_name = platform_name or sys.platform
        self._api_factory = api_factory

    def read_adapters(self) -> tuple[DxgiAdapterMemoryReading, ...]:
        if self._platform_name != "win32":
            raise OSError("DXGI video-memory telemetry requires Windows")
        api = self._api_factory() if self._api_factory is not None else _CtypesDxgiApi()
        readings = api.read_adapters()
        if not readings:
            raise OSError("DXGI found no hardware adapters with video-memory budgets")
        return readings

    def read_process_adapters(self, process_id: int) -> tuple[DxgiAdapterMemoryReading, ...]:
        if process_id <= 0:
            raise ValueError("target process id must be positive")
        if self._platform_name != "win32":
            raise OSError("D3DKMT video-memory telemetry requires Windows")
        api = self._api_factory() if self._api_factory is not None else _CtypesDxgiApi()
        readings = api.read_process_adapters(process_id)
        if not readings:
            raise OSError("D3DKMT found no hardware adapters with target-process budgets")
        return readings


class DxgiTelemetryProvider:
    """Normalize DXGI local/non-local memory into application telemetry."""

    def __init__(self, *, backend: DxgiMemoryBackend | None = None) -> None:
        self._backend = backend or CtypesDxgiBackend()
        self._last_error: str | None = None

    def availability(self) -> TelemetryAvailability:
        try:
            readings = self._backend.read_adapters()
            self._backend.read_process_adapters(os.getpid())
        except Exception as exc:  # DXGI exposes HRESULT and loader-specific failures
            self._last_error = f"{type(exc).__name__}: {exc}"
            return TelemetryAvailability(
                provider="DXGI",
                available=False,
                reason=self._last_error,
                platform="windows",
            )
        self._last_error = None
        return TelemetryAvailability(
            provider="DXGI",
            available=bool(readings),
            reason="DXGI discovery and target-process D3DKMT video-memory query available",
            device_count=len(readings),
            platform="windows",
        )

    def sample(self, timestamp: datetime) -> tuple[TelemetrySample, ...]:
        availability = self.availability()
        if not availability.available:
            raise TelemetryUnavailableError(availability.reason)
        return tuple(
            _to_sample(
                reading,
                timestamp,
                process_id=os.getpid(),
                target_process=False,
            )
            for reading in self._backend.read_adapters()
        )

    def sample_process(self, timestamp: datetime, process_id: int) -> tuple[TelemetrySample, ...]:
        """Query WDDM budgets and usage for one supervised child process."""

        try:
            readings = self._backend.read_process_adapters(process_id)
        except Exception as exc:  # D3DKMT exposes NTSTATUS and loader-specific failures
            raise TelemetryUnavailableError(f"{type(exc).__name__}: {exc}") from exc
        return tuple(
            _to_sample(
                reading,
                timestamp,
                process_id=process_id,
                target_process=True,
            )
            for reading in readings
        )

    def hardware_devices(self) -> tuple[GpuDevice, ...]:
        try:
            readings = self._backend.read_adapters()
        except Exception:  # availability carries the actionable reason
            return ()
        return tuple(
            GpuDevice(
                index=reading.adapter_index,
                name=reading.description,
                vendor=_vendor_name(reading.vendor_id),
                memory_total_bytes=reading.physical_dedicated_memory_bytes,
            )
            for reading in readings
        )

    def close(self) -> None:
        return None


def _to_sample(
    reading: DxgiAdapterMemoryReading,
    timestamp: datetime,
    *,
    process_id: int,
    target_process: bool,
) -> TelemetrySample:
    return TelemetrySample(
        timestamp=timestamp,
        gpu_index=reading.adapter_index,
        adapter_luid=reading.adapter_luid,
        telemetry_sources=("DXGI", "D3DKMT") if target_process else ("DXGI",),
        gpu_memory_process_id=process_id,
        gpu_memory_usage_scope=(
            GpuMemoryUsageScope.TARGET_PROCESS
            if target_process
            else GpuMemoryUsageScope.CALLING_PROCESS
        ),
        shared_memory_bytes=reading.non_local.current_usage_bytes,
        physical_dedicated_memory_bytes=reading.physical_dedicated_memory_bytes,
        local_memory_budget_bytes=reading.local.budget_bytes,
        local_memory_usage_bytes=reading.local.current_usage_bytes,
        local_available_for_reservation_bytes=reading.local.available_for_reservation_bytes,
        local_current_reservation_bytes=reading.local.current_reservation_bytes,
        non_local_memory_budget_bytes=reading.non_local.budget_bytes,
        non_local_memory_usage_bytes=reading.non_local.current_usage_bytes,
        non_local_available_for_reservation_bytes=(
            reading.non_local.available_for_reservation_bytes
        ),
        non_local_current_reservation_bytes=reading.non_local.current_reservation_bytes,
    )


def _vendor_name(vendor_id: int) -> str:
    return {
        0x1002: "AMD",
        0x10DE: "NVIDIA",
        0x8086: "Intel",
    }.get(vendor_id, f"PCI vendor 0x{vendor_id:04X}")


class _Guid(ctypes.Structure):
    _fields_ = [
        ("data1", ctypes.c_uint32),
        ("data2", ctypes.c_uint16),
        ("data3", ctypes.c_uint16),
        ("data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_uuid(cls, value: UUID) -> _Guid:
        raw = value.bytes_le
        return cls(
            int.from_bytes(raw[0:4], "little"),
            int.from_bytes(raw[4:6], "little"),
            int.from_bytes(raw[6:8], "little"),
            (ctypes.c_ubyte * 8)(*raw[8:]),
        )


class _Luid(ctypes.Structure):
    _fields_ = [("low_part", ctypes.c_uint32), ("high_part", ctypes.c_int32)]


class _DxgiAdapterDesc1(ctypes.Structure):
    _fields_ = [
        ("description", ctypes.c_wchar * 128),
        ("vendor_id", ctypes.c_uint32),
        ("device_id", ctypes.c_uint32),
        ("subsystem_id", ctypes.c_uint32),
        ("revision", ctypes.c_uint32),
        ("dedicated_video_memory", ctypes.c_size_t),
        ("dedicated_system_memory", ctypes.c_size_t),
        ("shared_system_memory", ctypes.c_size_t),
        ("adapter_luid", _Luid),
        ("flags", ctypes.c_uint32),
    ]


class _DxgiQueryVideoMemoryInfo(ctypes.Structure):
    _fields_ = [
        ("budget", ctypes.c_uint64),
        ("current_usage", ctypes.c_uint64),
        ("available_for_reservation", ctypes.c_uint64),
        ("current_reservation", ctypes.c_uint64),
    ]


class _D3dkmtOpenAdapterFromLuid(ctypes.Structure):
    _fields_ = [("adapter_luid", _Luid), ("adapter_handle", ctypes.c_uint32)]


class _D3dkmtCloseAdapter(ctypes.Structure):
    _fields_ = [("adapter_handle", ctypes.c_uint32)]


class _D3dkmtQueryVideoMemoryInfo(ctypes.Structure):
    _fields_ = [
        ("process_handle", ctypes.c_void_p),
        ("adapter_handle", ctypes.c_uint32),
        ("memory_segment_group", ctypes.c_int),
        ("budget", ctypes.c_uint64),
        ("current_usage", ctypes.c_uint64),
        ("current_reservation", ctypes.c_uint64),
        ("available_for_reservation", ctypes.c_uint64),
        ("physical_adapter_index", ctypes.c_uint32),
    ]


class _CtypesDxgiApi:
    """Own COM references while enumerating current process memory budgets."""

    def __init__(self) -> None:
        try:
            self._dll = ctypes.WinDLL("dxgi.dll")
        except (AttributeError, OSError) as exc:
            raise OSError(f"could not load dxgi.dll: {exc}") from exc

    def read_adapters(self) -> tuple[DxgiAdapterMemoryReading, ...]:
        return self._read_adapters(process_query=None)

    def read_process_adapters(self, process_id: int) -> tuple[DxgiAdapterMemoryReading, ...]:
        with _D3dkmtProcessQuery(process_id) as process_query:
            return self._read_adapters(process_query=process_query)

    def _read_adapters(
        self, *, process_query: _D3dkmtProcessQuery | None
    ) -> tuple[DxgiAdapterMemoryReading, ...]:
        factory = ctypes.c_void_p()
        create_factory = self._dll.CreateDXGIFactory1
        create_factory.argtypes = [ctypes.POINTER(_Guid), ctypes.POINTER(ctypes.c_void_p)]
        create_factory.restype = ctypes.c_long
        factory_iid = _Guid.from_uuid(IID_IDXGI_FACTORY1)
        _check_hresult(create_factory(ctypes.byref(factory_iid), ctypes.byref(factory)))
        readings: list[DxgiAdapterMemoryReading] = []
        try:
            index = 0
            while True:
                adapter = ctypes.c_void_p()
                result = _invoke(
                    factory,
                    12,
                    ctypes.c_long,
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_void_p),
                )(factory, index, ctypes.byref(adapter))
                if _unsigned_hresult(result) == DXGI_ERROR_NOT_FOUND:
                    break
                _check_hresult(result)
                try:
                    reading = self._read_adapter(index, adapter, process_query=process_query)
                    if reading is not None:
                        readings.append(reading)
                finally:
                    _release(adapter)
                index += 1
        finally:
            _release(factory)
        return tuple(readings)

    def _read_adapter(
        self,
        index: int,
        adapter: ctypes.c_void_p,
        *,
        process_query: _D3dkmtProcessQuery | None,
    ) -> DxgiAdapterMemoryReading | None:
        description = _DxgiAdapterDesc1()
        _check_hresult(
            _invoke(
                adapter,
                10,
                ctypes.c_long,
                ctypes.POINTER(_DxgiAdapterDesc1),
            )(adapter, ctypes.byref(description))
        )
        if description.flags & DXGI_ADAPTER_FLAG_SOFTWARE:
            return None
        if process_query is None:
            local, non_local = _query_calling_process_memory(adapter)
        else:
            local = process_query.query(
                description.adapter_luid,
                DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
            )
            non_local = process_query.query(
                description.adapter_luid,
                DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
            )
        return DxgiAdapterMemoryReading(
            adapter_index=index,
            adapter_luid=_format_luid(description.adapter_luid),
            description=description.description.rstrip("\x00"),
            vendor_id=description.vendor_id,
            device_id=description.device_id,
            physical_dedicated_memory_bytes=description.dedicated_video_memory,
            shared_system_memory_bytes=description.shared_system_memory,
            local=local,
            non_local=non_local,
        )


def _query_calling_process_memory(
    adapter: ctypes.c_void_p,
) -> tuple[VideoMemoryBudget, VideoMemoryBudget]:
    adapter3 = ctypes.c_void_p()
    adapter3_iid = _Guid.from_uuid(IID_IDXGI_ADAPTER3)
    _check_hresult(
        _invoke(
            adapter,
            0,
            ctypes.c_long,
            ctypes.POINTER(_Guid),
            ctypes.POINTER(ctypes.c_void_p),
        )(adapter, ctypes.byref(adapter3_iid), ctypes.byref(adapter3))
    )
    try:
        return (
            _query_memory(adapter3, DXGI_MEMORY_SEGMENT_GROUP_LOCAL),
            _query_memory(adapter3, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL),
        )
    finally:
        _release(adapter3)


def _query_memory(adapter: ctypes.c_void_p, group: int) -> VideoMemoryBudget:
    info = _DxgiQueryVideoMemoryInfo()
    _check_hresult(
        _invoke(
            adapter,
            14,
            ctypes.c_long,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(_DxgiQueryVideoMemoryInfo),
        )(adapter, 0, group, ctypes.byref(info))
    )
    return VideoMemoryBudget(
        budget_bytes=info.budget,
        current_usage_bytes=info.current_usage,
        available_for_reservation_bytes=info.available_for_reservation,
        current_reservation_bytes=info.current_reservation,
    )


class _D3dkmtProcessQuery:
    """Query one target process through the supported WDDM thunk API."""

    PROCESS_QUERY_INFORMATION = 0x0400

    def __init__(self, process_id: int) -> None:
        try:
            self._gdi32 = ctypes.WinDLL("gdi32.dll")
            self._kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
        except (AttributeError, OSError) as exc:
            raise OSError(f"could not load WDDM query libraries: {exc}") from exc
        open_process = self._kernel32.OpenProcess
        open_process.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        open_process.restype = ctypes.c_void_p
        self._process_handle = ctypes.c_void_p(
            open_process(self.PROCESS_QUERY_INFORMATION, False, process_id)
        )
        if not self._process_handle.value:
            error = ctypes.get_last_error()
            raise OSError(error, f"could not open target process {process_id}")

    def __enter__(self) -> _D3dkmtProcessQuery:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def query(self, adapter_luid: _Luid, group: int) -> VideoMemoryBudget:
        opened = _D3dkmtOpenAdapterFromLuid(adapter_luid=adapter_luid)
        open_adapter = self._gdi32.D3DKMTOpenAdapterFromLuid
        open_adapter.argtypes = [ctypes.POINTER(_D3dkmtOpenAdapterFromLuid)]
        open_adapter.restype = ctypes.c_long
        _check_ntstatus(open_adapter(ctypes.byref(opened)), "D3DKMTOpenAdapterFromLuid")
        try:
            query = _D3dkmtQueryVideoMemoryInfo(
                process_handle=self._process_handle,
                adapter_handle=opened.adapter_handle,
                memory_segment_group=group,
                physical_adapter_index=0,
            )
            query_memory = self._gdi32.D3DKMTQueryVideoMemoryInfo
            query_memory.argtypes = [ctypes.POINTER(_D3dkmtQueryVideoMemoryInfo)]
            query_memory.restype = ctypes.c_long
            _check_ntstatus(
                query_memory(ctypes.byref(query)),
                "D3DKMTQueryVideoMemoryInfo",
            )
            return VideoMemoryBudget(
                budget_bytes=query.budget,
                current_usage_bytes=query.current_usage,
                available_for_reservation_bytes=query.available_for_reservation,
                current_reservation_bytes=query.current_reservation,
            )
        finally:
            close = _D3dkmtCloseAdapter(adapter_handle=opened.adapter_handle)
            close_adapter = self._gdi32.D3DKMTCloseAdapter
            close_adapter.argtypes = [ctypes.POINTER(_D3dkmtCloseAdapter)]
            close_adapter.restype = ctypes.c_long
            _check_ntstatus(close_adapter(ctypes.byref(close)), "D3DKMTCloseAdapter")

    def close(self) -> None:
        if self._process_handle.value:
            close_handle = self._kernel32.CloseHandle
            close_handle.argtypes = [ctypes.c_void_p]
            close_handle.restype = ctypes.c_int
            close_handle(self._process_handle)
            self._process_handle = ctypes.c_void_p()


def _invoke(
    instance: ctypes.c_void_p,
    index: int,
    restype: type[Any],
    *argtypes: type[Any],
) -> Callable[..., int]:
    function_type = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    vtable = ctypes.cast(instance, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return function_type(vtable[index])


def _release(instance: ctypes.c_void_p) -> None:
    if instance.value:
        _invoke(instance, 2, ctypes.c_uint32)(instance)


def _check_hresult(result: int) -> None:
    if result < 0:
        raise OSError(f"DXGI call failed with HRESULT 0x{_unsigned_hresult(result):08X}")


def _check_ntstatus(result: int, operation: str) -> None:
    if result < 0:
        raise OSError(f"{operation} failed with NTSTATUS 0x{result & 0xFFFFFFFF:08X}")


def _unsigned_hresult(result: int) -> int:
    return result & 0xFFFFFFFF


def _format_luid(value: _Luid) -> str:
    return f"{value.high_part & 0xFFFFFFFF:08X}:{value.low_part:08X}"
