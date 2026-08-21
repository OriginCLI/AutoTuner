from datetime import UTC, datetime, timedelta

from local_ai_autotuner.domain.trials import (
    GpuMemoryUsageScope,
    ResourceUsage,
    SpillDiagnosisClassification,
    TelemetryPhase,
    TelemetrySample,
)
from local_ai_autotuner.telemetry.diagnostics import diagnose_shared_memory_spill

GIB = 1024**3


def _resources(
    *,
    local_usage: int = 21 * GIB,
    local_budget: int = 22 * GIB,
    non_local_start: int = 1 * GIB,
    non_local_peak: int = 3 * GIB,
    second_luid: bool = False,
) -> ResourceUsage:
    started = datetime(2026, 8, 21, 12, tzinfo=UTC)
    samples = [
        TelemetrySample(
            timestamp=started,
            adapter_luid="00000000:00001234",
            telemetry_sources=("DXGI",),
            gpu_memory_process_id=4321,
            gpu_memory_usage_scope=GpuMemoryUsageScope.TARGET_PROCESS,
            telemetry_phase=TelemetryPhase.LLAMA_SERVER_REQUEST,
            local_memory_budget_bytes=local_budget,
            local_memory_usage_bytes=local_usage,
            non_local_memory_budget_bytes=31 * GIB,
            non_local_memory_usage_bytes=non_local_start,
        ),
        TelemetrySample(
            timestamp=started + timedelta(seconds=1),
            adapter_luid="00000000:00001234",
            telemetry_sources=("DXGI",),
            gpu_memory_process_id=4321,
            gpu_memory_usage_scope=GpuMemoryUsageScope.TARGET_PROCESS,
            telemetry_phase=TelemetryPhase.LLAMA_SERVER_REQUEST,
            local_memory_budget_bytes=local_budget,
            local_memory_usage_bytes=local_usage,
            non_local_memory_budget_bytes=31 * GIB,
            non_local_memory_usage_bytes=non_local_peak,
        ),
    ]
    if second_luid:
        samples.append(samples[-1].model_copy(update={"adapter_luid": "00000000:00005678"}))
    return ResourceUsage(
        telemetry=tuple(samples),
        telemetry_available=True,
        telemetry_provider="DXGI",
        telemetry_note="test",
        shared_gpu_memory_available=True,
    )


def test_classifier_derives_probable_spill_only_from_all_observed_signals() -> None:
    diagnosis = diagnose_shared_memory_spill(
        _resources(),
        benchmark_decode_tokens_per_second=100,
        server_decode_tokens_per_second=40,
    )

    assert diagnosis.derived is SpillDiagnosisClassification.PROBABLE_SHARED_MEMORY_SPILL
    assert diagnosis.observed.adapter_luid == "00000000:00001234"
    assert diagnosis.observed.local_pressure_ratio is not None
    assert diagnosis.observed.local_pressure_ratio >= 0.95
    assert diagnosis.observed.non_local_growth_bytes == 2 * GIB
    assert diagnosis.observed.throughput_ratio == 0.4


def test_classifier_does_not_infer_spill_below_local_budget_pressure() -> None:
    diagnosis = diagnose_shared_memory_spill(
        _resources(local_usage=16 * GIB),
        benchmark_decode_tokens_per_second=100,
        server_decode_tokens_per_second=40,
    )

    assert diagnosis.derived is None
    assert "local pressure" in diagnosis.reason


def test_classifier_does_not_infer_spill_without_non_local_growth() -> None:
    diagnosis = diagnose_shared_memory_spill(
        _resources(non_local_peak=1 * GIB),
        benchmark_decode_tokens_per_second=100,
        server_decode_tokens_per_second=40,
    )

    assert diagnosis.derived is None
    assert "non-local growth" in diagnosis.reason


def test_classifier_does_not_treat_a_non_local_decrease_as_growth() -> None:
    diagnosis = diagnose_shared_memory_spill(
        _resources(non_local_start=3 * GIB, non_local_peak=1 * GIB),
        benchmark_decode_tokens_per_second=100,
        server_decode_tokens_per_second=40,
    )

    assert diagnosis.derived is None
    assert diagnosis.observed.non_local_growth_bytes == 0
    assert "non-local growth" in diagnosis.reason


def test_classifier_does_not_infer_spill_without_throughput_collapse() -> None:
    diagnosis = diagnose_shared_memory_spill(
        _resources(),
        benchmark_decode_tokens_per_second=100,
        server_decode_tokens_per_second=80,
    )

    assert diagnosis.derived is None
    assert "throughput collapse" in diagnosis.reason


def test_classifier_reports_insufficient_evidence_for_unavailable_or_mismatched_adapter() -> None:
    unavailable = diagnose_shared_memory_spill(
        ResourceUsage(),
        benchmark_decode_tokens_per_second=100,
        server_decode_tokens_per_second=40,
    )
    mismatched = diagnose_shared_memory_spill(
        _resources(second_luid=True),
        benchmark_decode_tokens_per_second=100,
        server_decode_tokens_per_second=40,
    )

    assert unavailable.derived is None
    assert "insufficient" in unavailable.reason
    assert mismatched.derived is None
    assert "adapter" in mismatched.reason


def test_classifier_rejects_calling_process_or_cross_phase_samples() -> None:
    resources = _resources()
    caller_samples = tuple(
        sample.model_copy(update={"gpu_memory_usage_scope": GpuMemoryUsageScope.CALLING_PROCESS})
        for sample in resources.telemetry
    )
    bench_samples = tuple(
        sample.model_copy(update={"telemetry_phase": TelemetryPhase.LLAMA_BENCH})
        for sample in resources.telemetry
    )

    caller = diagnose_shared_memory_spill(
        resources.model_copy(update={"telemetry": caller_samples}),
        benchmark_decode_tokens_per_second=100,
        server_decode_tokens_per_second=40,
    )
    bench = diagnose_shared_memory_spill(
        resources.model_copy(update={"telemetry": bench_samples}),
        benchmark_decode_tokens_per_second=100,
        server_decode_tokens_per_second=40,
    )

    assert caller.derived is None
    assert bench.derived is None
    assert "target-process server-request" in caller.reason
    assert "target-process server-request" in bench.reason
