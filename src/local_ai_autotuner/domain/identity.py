"""Model, hardware, operating-system, and runtime identities."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from local_ai_autotuner.domain.base import DomainModel

SHA256_PATTERN = r"^[0-9a-f]{64}$"


class ParsedModelMetadata(DomainModel):
    """Safely parsed metadata from a supported model artifact."""

    format: Literal["gguf"]
    version: int = Field(ge=1)
    tensor_count: int = Field(ge=0)
    metadata_kv_count: int = Field(ge=0)
    architecture: str | None = None
    name: str | None = None
    quantization: str | None = None


class ModelArtifactIdentity(DomainModel):
    """Identity of one exact local model artifact."""

    path: Path
    size_bytes: int = Field(ge=0)
    modified_at_ns: int = Field(ge=0)
    sha256: str = Field(pattern=SHA256_PATTERN)
    metadata: ParsedModelMetadata


class CpuInfo(DomainModel):
    """Physical CPU facts relevant to repeatable measurements."""

    model: str = Field(min_length=1)
    logical_cores: int = Field(gt=0)
    physical_cores: int | None = Field(default=None, gt=0)


class GpuDevice(DomainModel):
    """One physical GPU visible to the host."""

    index: int = Field(ge=0)
    name: str = Field(min_length=1)
    vendor: str = Field(min_length=1)
    memory_total_bytes: int = Field(ge=0)
    driver_version: str | None = None
    pci_bus_id: str | None = None


class PhysicalHardware(DomainModel):
    """Hardware snapshot used to qualify a trial result."""

    cpu: CpuInfo
    memory_total_bytes: int = Field(gt=0)
    gpus: tuple[GpuDevice, ...] = ()


class OperatingSystemIdentity(DomainModel):
    """Operating-system identity captured for a trial."""

    system: str = Field(min_length=1)
    release: str = Field(min_length=1)
    version: str = Field(min_length=1)
    machine: str = Field(min_length=1)


class RuntimeIdentity(DomainModel):
    """Exact inference runtime executable identity."""

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    executable_path: Path
    executable_sha256: str = Field(pattern=SHA256_PATTERN)


class BackendBuildInformation(DomainModel):
    """Build facts that can alter backend performance or capability."""

    build_id: str = Field(min_length=1)
    commit: str | None = None
    compiler: str | None = None
    features: tuple[str, ...] = ()


class EnvironmentIdentity(DomainModel):
    """Software environment snapshot for a repeatable trial."""

    os: OperatingSystemIdentity
    python_version: str = Field(min_length=1)
    driver_version: str | None = None
    runtime: RuntimeIdentity | None = None
    backend: BackendBuildInformation | None = None
