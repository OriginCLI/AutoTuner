from __future__ import annotations

from datetime import UTC, datetime

import pytest

from local_ai_autotuner.telemetry.dxgi import (
    CtypesDxgiBackend,
    DxgiTelemetryProvider,
)
from local_ai_autotuner.telemetry.models import (
    DxgiAdapterMemoryReading,
    VideoMemoryBudget,
)
from local_ai_autotuner.telemetry.providers import TelemetryUnavailableError


def _reading() -> DxgiAdapterMemoryReading:
    return DxgiAdapterMemoryReading(
        adapter_index=0,
        adapter_luid="00000000:00001234",
        description="NVIDIA Test GPU",
        vendor_id=0x10DE,
        device_id=0x2684,
        physical_dedicated_memory_bytes=24 * 1024**3,
        shared_system_memory_bytes=32 * 1024**3,
        local=VideoMemoryBudget(
            budget_bytes=22 * 1024**3,
            current_usage_bytes=20 * 1024**3,
            available_for_reservation_bytes=2 * 1024**3,
            current_reservation_bytes=1 * 1024**3,
        ),
        non_local=VideoMemoryBudget(
            budget_bytes=31 * 1024**3,
            current_usage_bytes=3 * 1024**3,
            available_for_reservation_bytes=4 * 1024**3,
            current_reservation_bytes=512 * 1024**2,
        ),
    )


class FakeDxgiBackend:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail

    def read_adapters(self) -> tuple[DxgiAdapterMemoryReading, ...]:
        if self.fail:
            raise OSError("QueryVideoMemoryInfo failed")
        return (_reading(),)

    def read_process_adapters(self, process_id: int) -> tuple[DxgiAdapterMemoryReading, ...]:
        if self.fail:
            raise OSError("D3DKMTQueryVideoMemoryInfo failed")
        return (
            _reading().model_copy(
                update={
                    "local": _reading().local.model_copy(
                        update={"current_usage_bytes": process_id}
                    ),
                    "non_local": _reading().non_local.model_copy(
                        update={"current_usage_bytes": process_id * 2}
                    ),
                }
            ),
        )


def test_dxgi_provider_normalizes_local_and_non_local_memory() -> None:
    provider = DxgiTelemetryProvider(backend=FakeDxgiBackend())
    timestamp = datetime(2026, 8, 21, 12, tzinfo=UTC)

    availability = provider.availability()
    sample = provider.sample(timestamp)[0]
    device = provider.hardware_devices()[0]

    assert availability.available
    assert availability.provider == "DXGI"
    assert sample.timestamp == timestamp
    assert sample.adapter_luid == "00000000:00001234"
    assert sample.telemetry_sources == ("DXGI",)
    assert sample.gpu_memory_process_id is not None
    assert sample.gpu_memory_usage_scope == "CALLING_PROCESS"
    assert sample.physical_dedicated_memory_bytes == 24 * 1024**3
    assert sample.local_memory_budget_bytes == 22 * 1024**3
    assert sample.local_memory_usage_bytes == 20 * 1024**3
    assert sample.local_available_for_reservation_bytes == 2 * 1024**3
    assert sample.local_current_reservation_bytes == 1 * 1024**3
    assert sample.non_local_memory_budget_bytes == 31 * 1024**3
    assert sample.non_local_memory_usage_bytes == 3 * 1024**3
    assert sample.non_local_available_for_reservation_bytes == 4 * 1024**3
    assert sample.non_local_current_reservation_bytes == 512 * 1024**2
    assert sample.shared_memory_bytes == 3 * 1024**3
    assert device.name == "NVIDIA Test GPU"
    assert device.vendor == "NVIDIA"


def test_dxgi_provider_queries_target_process_budget_and_usage() -> None:
    provider = DxgiTelemetryProvider(backend=FakeDxgiBackend())
    timestamp = datetime(2026, 8, 21, 12, tzinfo=UTC)

    sample = provider.sample_process(timestamp, process_id=4321)[0]

    assert sample.telemetry_sources == ("DXGI", "D3DKMT")
    assert sample.gpu_memory_process_id == 4321
    assert sample.gpu_memory_usage_scope == "TARGET_PROCESS"
    assert sample.local_memory_budget_bytes == 22 * 1024**3
    assert sample.local_memory_usage_bytes == 4321
    assert sample.non_local_memory_budget_bytes == 31 * 1024**3
    assert sample.non_local_memory_usage_bytes == 8642


def test_dxgi_provider_reports_api_failure_without_fabricating_metrics() -> None:
    provider = DxgiTelemetryProvider(backend=FakeDxgiBackend(fail=True))

    availability = provider.availability()

    assert not availability.available
    assert "QueryVideoMemoryInfo failed" in availability.reason
    with pytest.raises(TelemetryUnavailableError, match="QueryVideoMemoryInfo failed"):
        provider.sample(datetime.now(UTC))


def test_ctypes_dxgi_backend_is_explicitly_unavailable_off_windows() -> None:
    backend = CtypesDxgiBackend(platform_name="linux")

    with pytest.raises(OSError, match="Windows"):
        backend.read_adapters()
    with pytest.raises(OSError, match="Windows"):
        backend.read_process_adapters(1234)


def test_ctypes_dxgi_backend_surfaces_api_initialization_failure() -> None:
    def fail_factory() -> object:
        raise OSError("DXGI factory unavailable")

    backend = CtypesDxgiBackend(platform_name="win32", api_factory=fail_factory)

    with pytest.raises(OSError, match="DXGI factory unavailable"):
        backend.read_adapters()
