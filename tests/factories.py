from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

from local_ai_autotuner.domain.configuration import CanonicalConfig
from local_ai_autotuner.domain.identity import (
    CpuInfo,
    EnvironmentIdentity,
    ModelArtifactIdentity,
    OperatingSystemIdentity,
    ParsedModelMetadata,
    PhysicalHardware,
)
from local_ai_autotuner.domain.trials import (
    FailureClassification,
    PerformanceMetrics,
    ProcessEvidence,
    ResourceUsage,
    ServerStreamMeasurement,
    ServerValidationStatus,
    ServerWorkloadValidation,
    TelemetrySample,
    TrialFailure,
    TrialRecord,
    TrialStatus,
)
from local_ai_autotuner.domain.workload import (
    CacheBehavior,
    UserPreference,
    Workload,
    WorkloadKind,
)

NOW = datetime(2026, 8, 21, 12, tzinfo=UTC)
DEFAULT_TRIAL_ID = UUID("00000000-0000-0000-0000-000000000001")


def make_trial(
    *,
    status: TrialStatus = TrialStatus.PENDING,
    sequence_number: int = 0,
    trial_id: UUID = DEFAULT_TRIAL_ID,
) -> TrialRecord:
    """Build a valid deterministic trial in the requested lifecycle state."""

    started_at = NOW if status is not TrialStatus.PENDING else None
    finished_at = NOW if status in {TrialStatus.SUCCEEDED, TrialStatus.FAILED} else None
    metrics = None
    resources = None
    failure = None
    process = None
    repetition_metrics: tuple[PerformanceMetrics, ...] = ()
    if status is TrialStatus.SUCCEEDED:
        metrics = PerformanceMetrics(
            decode_tokens_per_second=55.5,
            prefill_tokens_per_second=920.25,
            ttft_ms=38.0,
        )
        resources = ResourceUsage(peak_ram_bytes=3 * 1024**3, peak_vram_bytes=8 * 1024**3)
        repetition_metrics = (metrics,) * 3
        process = ProcessEvidence(
            arguments=("fake-runner",),
            pid=42,
            exit_code=0,
            stdout="{}",
            stderr="",
            duration_seconds=1,
        )
    elif status is TrialStatus.FAILED:
        failure = TrialFailure(
            classification=FailureClassification.GPU_OOM,
            message="fake allocation failure",
            exit_code=1,
        )

    return TrialRecord(
        trial_id=trial_id,
        experiment_id=UUID("00000000-0000-0000-0000-000000000002"),
        sequence_number=sequence_number,
        is_baseline=sequence_number == 0,
        canonical_config=CanonicalConfig(),
        native_config={"runtime_mode": "AUTO"},
        repetitions=3,
        model=ModelArtifactIdentity(
            path=Path("C:/Models/test.gguf"),
            size_bytes=1024,
            modified_at_ns=123456789,
            sha256="a" * 64,
            metadata=ParsedModelMetadata(
                format="gguf",
                version=3,
                tensor_count=42,
                metadata_kv_count=8,
                architecture="llama",
            ),
        ),
        hardware=PhysicalHardware(
            cpu=CpuInfo(model="Test CPU", logical_cores=16, physical_cores=8),
            memory_total_bytes=32 * 1024**3,
        ),
        environment=EnvironmentIdentity(
            os=OperatingSystemIdentity(
                system="Windows", release="11", version="test", machine="AMD64"
            ),
            python_version="3.13.11",
        ),
        workload=Workload(
            name="coding-8k",
            kind=WorkloadKind.CODING,
            required_context_tokens=8192,
            representative_prompt_tokens=(512, 2048),
            generation_tokens=(128, 512),
            concurrency=1,
            cache_behavior=CacheBehavior.REUSE_PREFIX,
        ),
        preference=UserPreference.BALANCED,
        benchmark_version="fake-runner/1",
        status=status,
        created_at=NOW,
        started_at=started_at,
        finished_at=finished_at,
        metrics=metrics,
        repetition_metrics=repetition_metrics,
        resources=resources,
        failure=failure,
        process=process,
    )


def make_real_trial() -> TrialRecord:
    """Build a successful Trial 0 with complementary bench/server/DXGI evidence."""

    trial = make_trial(status=TrialStatus.SUCCEEDED)
    assert trial.metrics is not None
    assert trial.resources is not None
    assert trial.process is not None
    measurement = ServerStreamMeasurement(
        request_started_at=NOW,
        first_content_at=NOW + timedelta(milliseconds=40),
        completed_at=NOW + timedelta(milliseconds=120),
        ttft_ms=40,
        generation_duration_ms=80,
        wall_clock_decode_tokens=127,
        wall_clock_decode_tokens_per_second=100,
        generated_content_events=4,
        generated_text_characters=24,
        prompt_tokens=512,
        generated_tokens=128,
        timing_boundary="request dispatch to first generated content event",
    )
    server_validation = ServerWorkloadValidation(
        status=ServerValidationStatus.SUCCEEDED,
        requested_context_tokens=trial.workload.required_context_tokens,
        applied_context_tokens=trial.workload.required_context_tokens,
        reported_context_tokens=trial.workload.required_context_tokens,
        requested_prompt_tokens=512,
        requested_generation_tokens=128,
        observed_prompt_tokens=512,
        observed_generation_tokens=128,
        context_validation_succeeded=True,
        request_succeeded=True,
        readiness_ms=250,
        measurements=(measurement,),
    )
    telemetry = TelemetrySample(
        timestamp=NOW,
        gpu_index=0,
        adapter_luid="00000000:00001234",
        telemetry_sources=("NVML", "DXGI"),
        gpu_memory_used_bytes=8 * 1024**3,
        physical_dedicated_memory_bytes=24 * 1024**3,
        local_memory_usage_bytes=20 * 1024**3,
        local_memory_budget_bytes=22 * 1024**3,
        non_local_memory_usage_bytes=3 * 1024**3,
        non_local_memory_budget_bytes=31 * 1024**3,
        shared_memory_bytes=3 * 1024**3,
        gpu_utilization_percent=72,
        temperature_c=63,
        power_watts=185,
        graphics_clock_mhz=1800,
        memory_clock_mhz=9500,
    )
    resources = trial.resources.model_copy(
        update={
            "peak_ram_bytes": 3 * 1024**3,
            "telemetry": (telemetry,),
            "telemetry_provider": "NVML+DXGI",
            "telemetry_available": True,
            "telemetry_note": "NVML and DXGI available",
            "shared_gpu_memory_available": True,
            "peak_local_gpu_memory_bytes": 20 * 1024**3,
            "minimum_local_gpu_memory_budget_bytes": 22 * 1024**3,
            "peak_non_local_gpu_memory_bytes": 3 * 1024**3,
            "minimum_non_local_gpu_memory_budget_bytes": 31 * 1024**3,
        }
    )
    server_process = trial.process.model_copy(
        update={"arguments": ("llama-server", "--host", "127.0.0.1")}
    )
    return trial.model_copy(
        update={
            "metrics": trial.metrics.model_copy(update={"ttft_ms": 40}),
            "resources": resources,
            "server_validation": server_validation,
            "processes": (trial.process, server_process),
        }
    )
