"""Experiment trial lifecycle, measurement, telemetry, and failure contracts."""

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import Field, JsonValue, field_validator, model_validator

from local_ai_autotuner.domain.base import DomainModel
from local_ai_autotuner.domain.configuration import CanonicalConfig
from local_ai_autotuner.domain.identity import (
    EnvironmentIdentity,
    ModelArtifactIdentity,
    PhysicalHardware,
)
from local_ai_autotuner.domain.workload import UserPreference, Workload


class FailureClassification(StrEnum):
    """Stable failure classes suitable for persistence and analysis."""

    LOAD_FAILURE = "LOAD_FAILURE"
    GPU_OOM = "GPU_OOM"
    SYSTEM_OOM = "SYSTEM_OOM"
    SHARED_MEMORY_SPILL = "SHARED_MEMORY_SPILL"
    TIMEOUT = "TIMEOUT"
    PROCESS_CRASH = "PROCESS_CRASH"
    HANG = "HANG"
    DRIVER_RESET_SUSPECTED = "DRIVER_RESET_SUSPECTED"
    INVALID_OUTPUT = "INVALID_OUTPUT"
    THERMAL_INVALIDATION = "THERMAL_INVALIDATION"
    MEASUREMENT_INVALID = "MEASUREMENT_INVALID"
    CANCELLED = "CANCELLED"


FAILURE_CLASSIFICATIONS: frozenset[FailureClassification] = frozenset(FailureClassification)


class TrialStatus(StrEnum):
    """Persistent trial lifecycle states."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    INVALIDATED = "INVALIDATED"


class PerformanceMetrics(DomainModel):
    """Normalized inference measurements."""

    decode_tokens_per_second: float = Field(gt=0)
    prefill_tokens_per_second: float = Field(gt=0)
    ttft_ms: float | None = Field(default=None, gt=0)


class MetricDistribution(DomainModel):
    """Aggregate distribution for one positive throughput metric."""

    mean: float = Field(gt=0)
    median: float = Field(gt=0)
    iqr: float = Field(ge=0)
    minimum: float = Field(gt=0)
    maximum: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_order(self) -> "MetricDistribution":
        if not self.minimum <= self.median <= self.maximum:
            raise ValueError("distribution requires minimum <= median <= maximum")
        if self.iqr > self.maximum - self.minimum:
            raise ValueError("distribution IQR cannot exceed its observed range")
        return self


class MeasurementStatistics(DomainModel):
    """Aggregate baseline statistics and explicit instability evidence."""

    prefill: MetricDistribution
    decode: MetricDistribution
    unstable: bool = False
    instability_reasons: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_instability_reasons(self) -> "MeasurementStatistics":
        if self.unstable and not self.instability_reasons:
            raise ValueError("unstable measurements require instability reasons")
        if not self.unstable and self.instability_reasons:
            raise ValueError("stable measurements cannot have instability reasons")
        return self


class TelemetrySample(DomainModel):
    """One normalized resource sample captured during a trial."""

    timestamp: datetime
    gpu_index: int | None = Field(default=None, ge=0)
    process_rss_bytes: int | None = Field(default=None, ge=0)
    system_ram_used_bytes: int | None = Field(default=None, ge=0)
    gpu_memory_used_bytes: int | None = Field(default=None, ge=0)
    shared_memory_bytes: int | None = Field(default=None, ge=0)
    gpu_utilization_percent: float | None = Field(default=None, ge=0, le=100)
    temperature_c: float | None = None
    power_watts: float | None = Field(default=None, ge=0)
    graphics_clock_mhz: float | None = Field(default=None, gt=0)
    memory_clock_mhz: float | None = Field(default=None, gt=0)

    @field_validator("timestamp")
    @classmethod
    def timestamp_must_be_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        return value


class ResourceUsage(DomainModel):
    """Peak resource use and raw normalized telemetry for a trial."""

    peak_ram_bytes: int | None = Field(default=None, ge=0)
    peak_vram_bytes: int | None = Field(default=None, ge=0)
    telemetry: tuple[TelemetrySample, ...] = ()
    telemetry_provider: str = Field(default="unknown", min_length=1)
    telemetry_available: bool = False
    telemetry_note: str = Field(default="telemetry was not recorded", min_length=1)
    shared_gpu_memory_available: bool = False


class TrialFailure(DomainModel):
    """Classified terminal failure with preserved process evidence."""

    classification: FailureClassification
    message: str = Field(min_length=1)
    exit_code: int | None = None
    details: dict[str, JsonValue] = Field(default_factory=dict)


class ProcessEvidence(DomainModel):
    """Bounded, shell-free child-process evidence retained by the journal."""

    arguments: tuple[str, ...] = Field(min_length=1)
    pid: int = Field(gt=0)
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float = Field(ge=0)
    timed_out: bool = False
    output_limited: bool = False
    pipe_drain_timed_out: bool = False


class TrialRecord(DomainModel):
    """Complete immutable snapshot for one attempted configuration."""

    schema_version: int = Field(default=1, ge=1)
    trial_id: UUID
    experiment_id: UUID
    sequence_number: int = Field(ge=0)
    is_baseline: bool
    canonical_config: CanonicalConfig
    native_config: dict[str, JsonValue]
    repetitions: int = Field(gt=0)
    model: ModelArtifactIdentity
    hardware: PhysicalHardware
    environment: EnvironmentIdentity
    workload: Workload
    preference: UserPreference
    benchmark_version: str = Field(min_length=1)
    status: TrialStatus = TrialStatus.PENDING
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    metrics: PerformanceMetrics | None = None
    repetition_metrics: tuple[PerformanceMetrics, ...] = ()
    statistics: MeasurementStatistics | None = None
    resources: ResourceUsage | None = None
    failure: TrialFailure | None = None
    process: ProcessEvidence | None = None

    @field_validator("created_at", "started_at", "finished_at")
    @classmethod
    def timestamps_must_be_timezone_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("trial timestamps must be timezone-aware")
        return value

    @model_validator(mode="after")
    def validate_lifecycle(self) -> "TrialRecord":
        """Keep persisted lifecycle state internally consistent."""

        if self.is_baseline != (self.sequence_number == 0):
            raise ValueError("sequence 0 must be the baseline and only the baseline")
        self._validate_chronology()
        validators = {
            TrialStatus.PENDING: self._validate_pending,
            TrialStatus.RUNNING: self._validate_running,
            TrialStatus.SUCCEEDED: self._validate_succeeded,
            TrialStatus.FAILED: self._validate_failed,
            TrialStatus.INVALIDATED: self._validate_invalidated,
        }
        validators[self.status]()
        return self

    def _validate_chronology(self) -> None:
        if self.started_at is not None and self.started_at < self.created_at:
            raise ValueError("trial timestamps must be chronological")
        if self.finished_at is not None and (
            self.finished_at < self.created_at
            or (self.started_at is not None and self.finished_at < self.started_at)
        ):
            raise ValueError("trial timestamps must be chronological")

    def _validate_pending(self) -> None:
        if self.started_at is not None or self.finished_at is not None:
            raise ValueError("pending trials cannot have execution timestamps")
        self._reject_terminal_evidence("pending")

    def _validate_running(self) -> None:
        if self.started_at is None or self.finished_at is not None:
            raise ValueError("running trials require started_at and no finished_at")
        self._reject_terminal_evidence("running")

    def _validate_succeeded(self) -> None:
        self._require_terminal_timestamps("successful")
        if self.metrics is None or self.resources is None:
            raise ValueError("successful trials require metrics and resources")
        if self.failure is not None:
            raise ValueError("successful trials cannot contain a failure")
        if self.process is None:
            raise ValueError("successful trials require process evidence")
        self._validate_repetition_count()

    def _validate_failed(self) -> None:
        self._require_terminal_timestamps("failed")
        if self.failure is None:
            raise ValueError("failed or invalidated trials require a failure")
        if self.metrics is not None or self.statistics is not None or self.repetition_metrics:
            raise ValueError("failed trials cannot contain successful measurements")

    def _validate_invalidated(self) -> None:
        self._require_terminal_timestamps("invalidated")
        if self.failure is None:
            raise ValueError("failed or invalidated trials require a failure")
        has_metrics = any(
            (self.metrics is not None, self.statistics is not None, self.resources is not None)
        )
        if has_metrics and (self.metrics is None or self.resources is None):
            raise ValueError("invalidated measurement evidence must be complete")
        if has_metrics:
            self._validate_repetition_count()
        elif self.repetition_metrics:
            raise ValueError("invalidated repetition metrics require aggregate metrics")

    def _reject_terminal_evidence(self, state: str) -> None:
        if any(
            (
                self.metrics is not None,
                bool(self.repetition_metrics),
                self.statistics is not None,
                self.resources is not None,
                self.failure is not None,
                self.process is not None,
            )
        ):
            raise ValueError(f"{state} trials cannot contain terminal evidence")

    def _require_terminal_timestamps(self, state: str) -> None:
        if self.started_at is None or self.finished_at is None:
            raise ValueError(f"{state} trials require execution timestamps")

    def _validate_repetition_count(self) -> None:
        if len(self.repetition_metrics) != self.repetitions:
            raise ValueError("trial repetitions require one measurement each")
