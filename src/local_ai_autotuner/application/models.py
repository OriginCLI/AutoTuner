"""Input and output models for application use cases."""

from pathlib import Path

from pydantic import Field, JsonValue

from local_ai_autotuner.adapters.llama_cpp.discovery import LlamaCppRuntimeProbe
from local_ai_autotuner.domain.base import DomainModel
from local_ai_autotuner.domain.configuration import CanonicalConfig
from local_ai_autotuner.domain.identity import (
    EnvironmentIdentity,
    ModelArtifactIdentity,
    OperatingSystemIdentity,
    PhysicalHardware,
)
from local_ai_autotuner.domain.workload import UserPreference, Workload
from local_ai_autotuner.telemetry.models import TelemetryAvailability


class DiagnosticSpec(DomainModel):
    """Validated inputs needed to construct and execute one journaled trial."""

    model: ModelArtifactIdentity
    hardware: PhysicalHardware
    environment: EnvironmentIdentity
    workload: Workload
    preference: UserPreference
    canonical_config: CanonicalConfig
    native_config: dict[str, JsonValue]
    repetitions: int = Field(gt=0)
    benchmark_version: str = Field(min_length=1)
    sequence_number: int = Field(default=0, ge=0)


class ExecutableStatus(DomainModel):
    """Configured runtime executable status without inferred capability claims."""

    path: Path | None
    configured: bool
    exists: bool
    executable: bool
    note: str = Field(min_length=1)


class RuntimeExecutables(DomainModel):
    """Independently configured runtime paths for application diagnostics."""

    llama_bench: Path | None = None
    llama_server: Path | None = None


class DoctorReport(DomainModel):
    """Non-destructive local environment diagnostic."""

    application_version: str
    os: OperatingSystemIdentity
    python_version: str
    telemetry: TelemetryAvailability
    llama_bench: ExecutableStatus
    llama_server: ExecutableStatus
    llama_cpp_probe: LlamaCppRuntimeProbe | None = None
