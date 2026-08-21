from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import ValidationError

from local_ai_autotuner.domain.configuration import CanonicalConfig
from local_ai_autotuner.domain.identity import (
    BackendBuildInformation,
    CpuInfo,
    EnvironmentIdentity,
    GpuDevice,
    ModelArtifactIdentity,
    OperatingSystemIdentity,
    ParsedModelMetadata,
    PhysicalHardware,
    RuntimeIdentity,
)
from local_ai_autotuner.domain.trials import (
    FAILURE_CLASSIFICATIONS,
    FailureClassification,
    MeasurementStatistics,
    MetricDistribution,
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


def _model() -> ModelArtifactIdentity:
    return ModelArtifactIdentity(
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
            name="fixture",
        ),
    )


def _hardware() -> PhysicalHardware:
    return PhysicalHardware(
        cpu=CpuInfo(model="Test CPU", logical_cores=16, physical_cores=8),
        memory_total_bytes=32 * 1024**3,
        gpus=(
            GpuDevice(
                index=0,
                name="Test NVIDIA GPU",
                vendor="NVIDIA",
                memory_total_bytes=12 * 1024**3,
                driver_version="999.1",
            ),
        ),
    )


def _environment() -> EnvironmentIdentity:
    return EnvironmentIdentity(
        os=OperatingSystemIdentity(system="Windows", release="11", version="test", machine="AMD64"),
        python_version="3.13.11",
        driver_version="999.1",
        runtime=RuntimeIdentity(
            name="llama.cpp",
            version="b1234",
            executable_path=Path("C:/llama/llama-bench.exe"),
            executable_sha256="b" * 64,
        ),
        backend=BackendBuildInformation(
            build_id="cuda-test",
            commit="abc123",
            compiler="MSVC",
            features=("CUDA", "AVX2"),
        ),
    )


def _workload() -> Workload:
    return Workload(
        name="coding-8k",
        kind=WorkloadKind.CODING,
        required_context_tokens=8192,
        representative_prompt_tokens=(512, 2048),
        generation_tokens=(128, 512),
        concurrency=1,
        cache_behavior=CacheBehavior.REUSE_PREFIX,
    )


def _base_trial_data() -> dict[str, object]:
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    return {
        "trial_id": UUID("00000000-0000-0000-0000-000000000001"),
        "experiment_id": UUID("00000000-0000-0000-0000-000000000002"),
        "sequence_number": 0,
        "is_baseline": True,
        "canonical_config": CanonicalConfig(),
        "native_config": {"runtime_mode": "AUTO"},
        "repetitions": 3,
        "model": _model(),
        "hardware": _hardware(),
        "environment": _environment(),
        "workload": _workload(),
        "preference": UserPreference.BALANCED,
        "benchmark_version": "fake-runner/1",
        "created_at": now,
    }


def test_workload_keeps_requirements_separate_from_preference() -> None:
    workload = _workload()

    assert workload.required_context_tokens == 8192
    assert "preference" not in type(workload).model_fields
    assert UserPreference.LOW_MEMORY.value == "low_memory"


def test_workload_rejects_prompt_and_generation_that_exceed_context() -> None:
    with pytest.raises(ValidationError, match="required context"):
        Workload(
            name="invalid",
            kind=WorkloadKind.CHAT,
            required_context_tokens=1024,
            representative_prompt_tokens=(900,),
            generation_tokens=(200,),
            concurrency=1,
            cache_behavior=CacheBehavior.DISABLED,
        )


def test_canonical_config_uses_none_for_native_auto_and_forbids_raw_flags() -> None:
    config = CanonicalConfig()

    assert config.gpu_layers is None
    assert config.batch_size is None
    assert config.flash_attention is None
    assert "context_size" not in type(config).model_fields

    with pytest.raises(ValidationError):
        CanonicalConfig(**{"--n-gpu-layers": 34})


def test_exact_model_identity_round_trips_as_json() -> None:
    model = _model()

    restored = ModelArtifactIdentity.model_validate_json(model.model_dump_json())

    assert restored == model
    assert restored.sha256 == "a" * 64


def test_model_identity_rejects_non_sha256_digest() -> None:
    data = _model().model_dump()
    data["sha256"] = "not-a-digest"

    with pytest.raises(ValidationError):
        ModelArtifactIdentity.model_validate(data)


def test_failure_taxonomy_matches_the_source_contract() -> None:
    assert {
        FailureClassification.LOAD_FAILURE,
        FailureClassification.GPU_OOM,
        FailureClassification.SYSTEM_OOM,
        FailureClassification.SHARED_MEMORY_SPILL,
        FailureClassification.TIMEOUT,
        FailureClassification.PROCESS_CRASH,
        FailureClassification.HANG,
        FailureClassification.DRIVER_RESET_SUSPECTED,
        FailureClassification.INVALID_OUTPUT,
        FailureClassification.SERVER_READINESS_FAILED,
        FailureClassification.SERVER_REQUEST_FAILED,
        FailureClassification.CONTEXT_VALIDATION_FAILED,
        FailureClassification.THERMAL_INVALIDATION,
        FailureClassification.MEASUREMENT_INVALID,
        FailureClassification.CANCELLED,
    } == FAILURE_CLASSIFICATIONS


def _statistics(*, unstable: bool = False) -> MeasurementStatistics:
    return MeasurementStatistics(
        prefill=MetricDistribution(
            mean=920.25,
            median=921.0,
            iqr=12.5,
            minimum=900.0,
            maximum=935.0,
        ),
        decode=MetricDistribution(
            mean=55.5,
            median=55.75,
            iqr=0.8,
            minimum=54.8,
            maximum=56.2,
        ),
        unstable=unstable,
        instability_reasons=("prefill relative IQR exceeds 10%",) if unstable else (),
    )


def test_measurement_statistics_validate_distribution_shape_and_instability() -> None:
    statistics = _statistics(unstable=True)

    assert statistics.prefill.median == 921.0
    assert statistics.decode.iqr == 0.8
    assert statistics.unstable

    with pytest.raises(ValidationError, match=r"minimum.*median.*maximum"):
        MetricDistribution(mean=2, median=1, iqr=0, minimum=2, maximum=3)

    with pytest.raises(ValidationError, match="instability reasons"):
        MeasurementStatistics(
            prefill=statistics.prefill,
            decode=statistics.decode,
            unstable=True,
        )


def test_resource_usage_does_not_invent_unavailable_ram_or_shared_gpu_memory() -> None:
    resources = ResourceUsage(
        peak_ram_bytes=None,
        peak_vram_bytes=8 * 1024**3,
        telemetry_provider="NVML",
        telemetry_available=True,
        telemetry_note="NVML initialized",
        shared_gpu_memory_available=False,
    )

    assert resources.peak_ram_bytes is None
    assert not resources.shared_gpu_memory_available


def test_telemetry_sample_preserves_authoritative_windows_memory_fields() -> None:
    sample = TelemetrySample(
        timestamp=datetime(2026, 8, 21, 12, tzinfo=UTC),
        gpu_index=0,
        adapter_luid="00000000:00001234",
        telemetry_sources=("DXGI", "NVML"),
        physical_dedicated_memory_bytes=24 * 1024**3,
        local_memory_budget_bytes=22 * 1024**3,
        local_memory_usage_bytes=20 * 1024**3,
        local_available_for_reservation_bytes=2 * 1024**3,
        local_current_reservation_bytes=1 * 1024**3,
        non_local_memory_budget_bytes=31 * 1024**3,
        non_local_memory_usage_bytes=3 * 1024**3,
        non_local_available_for_reservation_bytes=4 * 1024**3,
        non_local_current_reservation_bytes=512 * 1024**2,
    )

    assert sample.physical_dedicated_memory_bytes == 24 * 1024**3
    assert sample.local_memory_budget_bytes == 22 * 1024**3
    assert sample.local_memory_usage_bytes == 20 * 1024**3
    assert sample.local_available_for_reservation_bytes == 2 * 1024**3
    assert sample.local_current_reservation_bytes == 1 * 1024**3
    assert sample.non_local_memory_budget_bytes == 31 * 1024**3
    assert sample.non_local_memory_usage_bytes == 3 * 1024**3
    assert sample.non_local_available_for_reservation_bytes == 4 * 1024**3
    assert sample.non_local_current_reservation_bytes == 512 * 1024**2
    assert sample.telemetry_sources == ("DXGI", "NVML")


def test_resource_usage_summarizes_windows_memory_without_guessing() -> None:
    resources = ResourceUsage(
        peak_local_gpu_memory_bytes=20 * 1024**3,
        minimum_local_gpu_memory_budget_bytes=22 * 1024**3,
        peak_non_local_gpu_memory_bytes=3 * 1024**3,
        minimum_non_local_gpu_memory_budget_bytes=31 * 1024**3,
        shared_gpu_memory_available=True,
    )

    assert resources.peak_local_gpu_memory_bytes == 20 * 1024**3
    assert resources.minimum_local_gpu_memory_budget_bytes == 22 * 1024**3
    assert resources.peak_non_local_gpu_memory_bytes == 3 * 1024**3
    assert resources.minimum_non_local_gpu_memory_budget_bytes == 31 * 1024**3


def test_server_validation_preserves_context_and_stream_measurement() -> None:
    started = datetime(2026, 8, 21, 12, tzinfo=UTC)
    measurement = ServerStreamMeasurement(
        request_started_at=started,
        first_content_at=started + timedelta(milliseconds=40),
        completed_at=started + timedelta(milliseconds=100),
        ttft_ms=40,
        generation_duration_ms=60,
        wall_clock_decode_tokens=127,
        wall_clock_decode_tokens_per_second=100,
        generated_content_events=2,
        generated_text_characters=12,
        prompt_tokens=512,
        generated_tokens=128,
        timing_boundary="request dispatch to first generated content event",
    )
    validation = ServerWorkloadValidation(
        status=ServerValidationStatus.SUCCEEDED,
        requested_context_tokens=4096,
        applied_context_tokens=4096,
        reported_context_tokens=4096,
        requested_prompt_tokens=512,
        requested_generation_tokens=128,
        observed_prompt_tokens=512,
        observed_generation_tokens=128,
        context_validation_succeeded=True,
        request_succeeded=True,
        readiness_ms=250,
        measurements=(measurement,),
    )

    assert validation.context_validation_succeeded
    assert validation.measurements[0].ttft_ms == 40


def test_successful_server_validation_requires_applied_context_and_measurement() -> None:
    with pytest.raises(ValidationError, match="successful server validation"):
        ServerWorkloadValidation(
            status=ServerValidationStatus.SUCCEEDED,
            requested_context_tokens=4096,
            requested_prompt_tokens=512,
            requested_generation_tokens=128,
            context_validation_succeeded=True,
            request_succeeded=True,
        )


def test_successful_trial_requires_metrics_and_resources() -> None:
    data = _base_trial_data()
    data.update(
        status=TrialStatus.SUCCEEDED,
        started_at=data["created_at"],
        finished_at=data["created_at"],
    )

    with pytest.raises(ValidationError, match="metrics and resources"):
        TrialRecord.model_validate(data)


def test_failed_trial_requires_classified_failure() -> None:
    data = _base_trial_data()
    data.update(
        status=TrialStatus.FAILED,
        started_at=data["created_at"],
        finished_at=data["created_at"],
    )

    with pytest.raises(ValidationError, match="failure"):
        TrialRecord.model_validate(data)


def test_trial_snapshot_round_trips_without_losing_native_configuration() -> None:
    data = _base_trial_data()
    data.update(
        status=TrialStatus.SUCCEEDED,
        started_at=data["created_at"],
        finished_at=data["created_at"],
        metrics=PerformanceMetrics(
            decode_tokens_per_second=55.5,
            prefill_tokens_per_second=920.25,
            ttft_ms=38.0,
        ),
        resources=ResourceUsage(
            peak_ram_bytes=3 * 1024**3,
            peak_vram_bytes=8 * 1024**3,
            telemetry=(),
        ),
        repetition_metrics=(
            PerformanceMetrics(
                decode_tokens_per_second=55.5,
                prefill_tokens_per_second=920.25,
                ttft_ms=38.0,
            ),
        )
        * 3,
        process=ProcessEvidence(
            arguments=("fake-runner",),
            pid=42,
            exit_code=0,
            stdout="{}",
            stderr="",
            duration_seconds=1.0,
        ),
        statistics=_statistics(),
    )
    trial = TrialRecord.model_validate(data)

    restored = TrialRecord.model_validate_json(trial.model_dump_json())

    assert restored == trial
    assert restored.native_config == {"runtime_mode": "AUTO"}
    assert restored.statistics == _statistics()


def test_non_baseline_trial_cannot_use_sequence_zero() -> None:
    data = _base_trial_data()
    data.update(
        is_baseline=False,
        status=TrialStatus.FAILED,
        started_at=data["created_at"],
        finished_at=data["created_at"],
        failure=TrialFailure(
            classification=FailureClassification.GPU_OOM,
            message="allocation failed",
            exit_code=1,
        ),
    )

    with pytest.raises(ValidationError, match="sequence 0"):
        TrialRecord.model_validate(data)


def test_trial_rejects_out_of_order_lifecycle_timestamps() -> None:
    data = _base_trial_data()
    data.update(
        status=TrialStatus.SUCCEEDED,
        started_at=data["created_at"],
        finished_at=data["created_at"] - timedelta(seconds=1),
        metrics=PerformanceMetrics(
            decode_tokens_per_second=55.5,
            prefill_tokens_per_second=920.25,
        ),
        resources=ResourceUsage(peak_ram_bytes=1, telemetry=()),
    )

    with pytest.raises(ValidationError, match="chronological"):
        TrialRecord.model_validate(data)


def test_running_trial_rejects_terminal_measurement_fields() -> None:
    data = _base_trial_data()
    data.update(
        status=TrialStatus.RUNNING,
        started_at=data["created_at"],
        metrics=PerformanceMetrics(
            decode_tokens_per_second=1,
            prefill_tokens_per_second=1,
        ),
    )

    with pytest.raises(ValidationError, match="terminal evidence"):
        TrialRecord.model_validate(data)


def test_successful_trial_requires_one_measurement_per_repetition() -> None:
    data = _base_trial_data()
    metric = PerformanceMetrics(
        decode_tokens_per_second=1,
        prefill_tokens_per_second=1,
    )
    data.update(
        status=TrialStatus.SUCCEEDED,
        started_at=data["created_at"],
        finished_at=data["created_at"],
        metrics=metric,
        repetition_metrics=(metric,),
        resources=ResourceUsage(peak_ram_bytes=1),
        process=ProcessEvidence(
            arguments=("fake-runner",),
            pid=42,
            exit_code=0,
            stdout="{}",
            stderr="",
            duration_seconds=1,
        ),
    )

    with pytest.raises(ValidationError, match="repetitions"):
        TrialRecord.model_validate(data)
