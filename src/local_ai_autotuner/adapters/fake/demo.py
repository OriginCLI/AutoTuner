"""Clearly labeled fake data for the initial Textual vertical slice."""

from __future__ import annotations

from pathlib import Path

from local_ai_autotuner.application.models import DiagnosticSpec
from local_ai_autotuner.domain.configuration import CanonicalConfig
from local_ai_autotuner.domain.identity import (
    CpuInfo,
    EnvironmentIdentity,
    ModelArtifactIdentity,
    ParsedModelMetadata,
    PhysicalHardware,
)
from local_ai_autotuner.domain.workload import (
    CacheBehavior,
    UserPreference,
    Workload,
    WorkloadKind,
)
from local_ai_autotuner.identity.environment import (
    detect_operating_system,
    detect_python_version,
)


def create_demo_spec() -> DiagnosticSpec:
    """Return explicit fake identities for the v0.1 TUI demonstration."""

    return DiagnosticSpec(
        model=ModelArtifactIdentity(
            path=Path("[fake-model].gguf"),
            size_bytes=0,
            modified_at_ns=0,
            sha256="0" * 64,
            metadata=ParsedModelMetadata(
                format="gguf",
                version=3,
                tensor_count=0,
                metadata_kv_count=0,
                architecture="fake",
                name="Fake diagnostic model",
            ),
        ),
        hardware=PhysicalHardware(
            cpu=CpuInfo(model="Fake CPU", logical_cores=8, physical_cores=4),
            memory_total_bytes=16 * 1024**3,
        ),
        environment=EnvironmentIdentity(
            os=detect_operating_system(),
            python_version=detect_python_version(),
        ),
        workload=Workload(
            name="fake-chat-4k",
            kind=WorkloadKind.CHAT,
            required_context_tokens=4096,
            representative_prompt_tokens=(512,),
            generation_tokens=(256,),
            concurrency=1,
            cache_behavior=CacheBehavior.REUSE_PREFIX,
        ),
        preference=UserPreference.BALANCED,
        canonical_config=CanonicalConfig(),
        native_config={"runtime_mode": "FAKE_AUTO"},
        repetitions=3,
        benchmark_version="fake-runner/1",
    )
