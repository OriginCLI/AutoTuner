"""Canonical configuration and identity assembly for real Trial 0."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field

from local_ai_autotuner.adapters.llama_cpp.adapter import (
    LlamaCppBinaries,
    LlamaCppExecutionSettings,
)
from local_ai_autotuner.application.models import DiagnosticSpec
from local_ai_autotuner.domain.base import DomainModel
from local_ai_autotuner.domain.configuration import CanonicalConfig
from local_ai_autotuner.domain.identity import EnvironmentIdentity
from local_ai_autotuner.domain.workload import (
    CacheBehavior,
    UserPreference,
    Workload,
    WorkloadKind,
)
from local_ai_autotuner.identity.environment import (
    detect_operating_system,
    detect_physical_hardware,
    detect_python_version,
    identify_runtime,
)
from local_ai_autotuner.identity.gguf import inspect_gguf
from local_ai_autotuner.telemetry.providers import TelemetryProvider


class BaselineConfiguration(DomainModel):
    """Explicit local inputs and safety limits for one real Trial 0."""

    model_path: Path
    llama_dir: Path
    database_path: Path | None = None
    repetitions: int = Field(default=5, ge=3)
    execution: LlamaCppExecutionSettings = Field(default_factory=LlamaCppExecutionSettings)


def create_short_chat_workload() -> Workload:
    """Return the single quick representative workload supported by this milestone."""

    return Workload(
        name="short-chat-baseline-v1",
        kind=WorkloadKind.CHAT,
        required_context_tokens=4096,
        representative_prompt_tokens=(512,),
        generation_tokens=(128,),
        concurrency=1,
        cache_behavior=CacheBehavior.REUSE_PREFIX,
    )


def create_baseline_spec(
    *,
    configuration: BaselineConfiguration,
    binaries: LlamaCppBinaries,
    telemetry: TelemetryProvider,
) -> DiagnosticSpec:
    """Capture immutable pre-launch identities and the canonical native baseline."""

    runtime = identify_runtime("llama.cpp", binaries.bench)
    gpus = telemetry.hardware_devices()
    driver_version = next(
        (gpu.driver_version for gpu in gpus if gpu.driver_version is not None),
        None,
    )
    workload = create_short_chat_workload()
    return DiagnosticSpec(
        model=inspect_gguf(configuration.model_path),
        hardware=detect_physical_hardware(gpus=gpus),
        environment=EnvironmentIdentity(
            os=detect_operating_system(),
            python_version=detect_python_version(),
            driver_version=driver_version,
            runtime=runtime,
        ),
        workload=workload,
        preference=UserPreference.BALANCED,
        canonical_config=CanonicalConfig(),
        native_config={
            "runtime_mode": "NATIVE_AUTO",
            "runtime_build": "pending structured benchmark output",
            "workload_required": {
                "prompt_tokens": max(workload.representative_prompt_tokens),
                "generation_tokens": max(workload.generation_tokens),
                "required_context_tokens": workload.required_context_tokens,
            },
            "autotuner_overrides": {},
        },
        repetitions=configuration.repetitions,
        benchmark_version=f"llama-bench-executable-sha256:{runtime.executable_sha256}",
        sequence_number=0,
    )
