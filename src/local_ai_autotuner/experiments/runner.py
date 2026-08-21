"""Runtime-independent runner adapter protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable
from uuid import UUID

from pydantic import Field, JsonValue, model_validator

from local_ai_autotuner.domain.base import DomainModel
from local_ai_autotuner.domain.capabilities import CapabilityManifest
from local_ai_autotuner.domain.configuration import CanonicalConfig
from local_ai_autotuner.domain.trials import (
    MeasurementStatistics,
    PerformanceMetrics,
    ResourceUsage,
    ServerWorkloadValidation,
    SpillDiagnosis,
    TrialFailure,
    TrialStatus,
)
from local_ai_autotuner.domain.workload import Workload
from local_ai_autotuner.experiments.subprocess import ProcessResult


class RunRequest(DomainModel):
    """Canonical inputs supplied to any runner adapter."""

    trial_id: UUID
    model_path: Path
    canonical_config: CanonicalConfig
    workload: Workload
    repetitions: int = Field(gt=0)


class RunOutcome(DomainModel):
    """Normalized terminal outcome returned by a runner adapter."""

    status: TrialStatus
    repetitions: int = Field(gt=0)
    native_config: dict[str, JsonValue]
    process: ProcessResult
    metrics: PerformanceMetrics | None = None
    repetition_metrics: tuple[PerformanceMetrics, ...] = ()
    statistics: MeasurementStatistics | None = None
    resources: ResourceUsage | None = None
    spill_diagnosis: SpillDiagnosis | None = None
    server_validation: ServerWorkloadValidation | None = None
    failure: TrialFailure | None = None
    processes: tuple[ProcessResult, ...] = ()

    @model_validator(mode="after")
    def validate_terminal_outcome(self) -> RunOutcome:
        if self.status is TrialStatus.SUCCEEDED:
            if self.metrics is None or self.resources is None:
                raise ValueError("successful runner outcomes require metrics and resources")
            if self.failure is not None:
                raise ValueError("successful runner outcomes cannot contain failures")
            if len(self.repetition_metrics) != self.repetitions:
                raise ValueError("successful runner outcomes require one metric per repetition")
        elif self.status is TrialStatus.FAILED:
            if self.failure is None:
                raise ValueError("failed runner outcomes require a classified failure")
            if self.metrics is not None or self.statistics is not None or self.repetition_metrics:
                raise ValueError("failed runner outcomes cannot contain successful measurements")
        elif self.status is TrialStatus.INVALIDATED:
            if (
                self.metrics is None
                or self.statistics is None
                or self.resources is None
                or self.failure is None
            ):
                raise ValueError(
                    "invalidated runner outcomes require measurements, statistics, "
                    "resources, and failure"
                )
            if len(self.repetition_metrics) != self.repetitions:
                raise ValueError("invalidated runner outcomes require one metric per repetition")
        else:
            raise ValueError("runner outcomes must be terminal")
        return self


@runtime_checkable
class RunnerAdapter(Protocol):
    """Interface shared by fake and real inference runtime adapters."""

    @property
    def capabilities(self) -> CapabilityManifest:
        """Describe the runtime features available through this adapter."""

    async def run(self, request: RunRequest) -> RunOutcome:
        """Execute one canonical configuration in an isolated child process."""
