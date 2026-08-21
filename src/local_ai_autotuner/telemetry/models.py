"""Provider-facing telemetry values."""

from pydantic import Field

from local_ai_autotuner.domain.base import DomainModel


class GpuTelemetryReading(DomainModel):
    """Raw normalized values returned by a GPU telemetry backend."""

    gpu_index: int = Field(ge=0)
    memory_used_bytes: int = Field(ge=0)
    utilization_percent: float = Field(ge=0, le=100)
    temperature_c: float | None = None
    power_watts: float | None = Field(default=None, ge=0)
    graphics_clock_mhz: float | None = Field(default=None, gt=0)
    memory_clock_mhz: float | None = Field(default=None, gt=0)


class VideoMemoryBudget(DomainModel):
    """One authoritative DXGI memory-segment budget reading."""

    budget_bytes: int = Field(ge=0)
    current_usage_bytes: int = Field(ge=0)
    available_for_reservation_bytes: int = Field(ge=0)
    current_reservation_bytes: int = Field(ge=0)


class DxgiAdapterMemoryReading(DomainModel):
    """Physical identity and process memory budgets for one DXGI adapter."""

    adapter_index: int = Field(ge=0)
    adapter_luid: str = Field(min_length=1)
    description: str = Field(min_length=1)
    vendor_id: int = Field(ge=0)
    device_id: int = Field(ge=0)
    physical_dedicated_memory_bytes: int = Field(ge=0)
    shared_system_memory_bytes: int = Field(ge=0)
    local: VideoMemoryBudget
    non_local: VideoMemoryBudget


class TelemetryAvailability(DomainModel):
    """Explicit telemetry capability status for diagnostics."""

    provider: str = Field(min_length=1)
    available: bool
    reason: str = Field(min_length=1)
    device_count: int = Field(default=0, ge=0)
    platform: str | None = None
    future_provider: str | None = None
