"""Conservative diagnoses derived from normalized telemetry and performance."""

from __future__ import annotations

from collections import defaultdict

from local_ai_autotuner.domain.trials import (
    GpuMemoryUsageScope,
    ResourceUsage,
    SpillDiagnosis,
    SpillDiagnosisClassification,
    SpillObservedFacts,
    TelemetryPhase,
    TelemetrySample,
)

DEFAULT_LOCAL_PRESSURE_THRESHOLD = 0.95
DEFAULT_MINIMUM_NON_LOCAL_GROWTH_BYTES = 256 * 1024**2
DEFAULT_NON_LOCAL_GROWTH_BUDGET_FRACTION = 0.05
DEFAULT_THROUGHPUT_RATIO_THRESHOLD = 0.5
MINIMUM_GROWTH_SAMPLES = 2


def diagnose_shared_memory_spill(
    resources: ResourceUsage,
    *,
    benchmark_decode_tokens_per_second: float | None,
    server_decode_tokens_per_second: float | None,
) -> SpillDiagnosis:
    """Classify probable spill only when memory pressure, growth, and collapse coexist."""

    groups = _usable_samples_by_adapter(resources.telemetry)
    empty = SpillObservedFacts(
        local_pressure_threshold=DEFAULT_LOCAL_PRESSURE_THRESHOLD,
        throughput_ratio_threshold=DEFAULT_THROUGHPUT_RATIO_THRESHOLD,
    )
    if not groups:
        return SpillDiagnosis(
            observed=empty,
            reason="insufficient target-process server-request WDDM telemetry",
        )
    if len(groups) != 1:
        return SpillDiagnosis(
            observed=empty,
            reason="adapter or process correlation is ambiguous across WDDM samples",
        )
    (adapter_luid, process_id), samples = next(iter(groups.items()))
    local_pairs = tuple(
        (sample.local_memory_usage_bytes, sample.local_memory_budget_bytes)
        for sample in samples
        if sample.local_memory_usage_bytes is not None
        and sample.local_memory_budget_bytes is not None
        and sample.local_memory_budget_bytes > 0
    )
    non_local_values = tuple(
        sample.non_local_memory_usage_bytes
        for sample in samples
        if sample.non_local_memory_usage_bytes is not None
    )
    if not local_pairs or len(non_local_values) < MINIMUM_GROWTH_SAMPLES:
        return SpillDiagnosis(
            observed=empty.model_copy(
                update={
                    "adapter_luid": adapter_luid,
                    "process_id": process_id,
                    "telemetry_phase": TelemetryPhase.LLAMA_SERVER_REQUEST,
                }
            ),
            reason="insufficient paired local budget and non-local growth telemetry",
        )
    peak_local_usage = max(usage for usage, _budget in local_pairs)
    minimum_local_budget = min(budget for _usage, budget in local_pairs)
    local_pressure_ratio = max(usage / budget for usage, budget in local_pairs)
    non_local_initial = non_local_values[0]
    non_local_peak = max(non_local_values)
    non_local_growth = max(0, non_local_peak - non_local_initial)
    non_local_growth_threshold = max(
        DEFAULT_MINIMUM_NON_LOCAL_GROWTH_BYTES,
        int(minimum_local_budget * DEFAULT_NON_LOCAL_GROWTH_BUDGET_FRACTION),
    )
    throughput_ratio = _throughput_ratio(
        benchmark_decode_tokens_per_second,
        server_decode_tokens_per_second,
    )
    observed = SpillObservedFacts(
        adapter_luid=adapter_luid,
        process_id=process_id,
        telemetry_phase=TelemetryPhase.LLAMA_SERVER_REQUEST,
        peak_local_usage_bytes=peak_local_usage,
        minimum_local_budget_bytes=minimum_local_budget,
        local_pressure_ratio=local_pressure_ratio,
        non_local_initial_bytes=non_local_initial,
        non_local_peak_bytes=non_local_peak,
        non_local_growth_bytes=non_local_growth,
        benchmark_decode_tokens_per_second=benchmark_decode_tokens_per_second,
        server_decode_tokens_per_second=server_decode_tokens_per_second,
        throughput_ratio=throughput_ratio,
        local_pressure_threshold=DEFAULT_LOCAL_PRESSURE_THRESHOLD,
        non_local_growth_threshold_bytes=non_local_growth_threshold,
        throughput_ratio_threshold=DEFAULT_THROUGHPUT_RATIO_THRESHOLD,
    )
    failed: list[str] = []
    if local_pressure_ratio < DEFAULT_LOCAL_PRESSURE_THRESHOLD:
        failed.append("local pressure below threshold")
    if non_local_growth < non_local_growth_threshold:
        failed.append("non-local growth below threshold")
    if throughput_ratio is None or throughput_ratio > DEFAULT_THROUGHPUT_RATIO_THRESHOLD:
        failed.append("throughput collapse not observed")
    if failed:
        return SpillDiagnosis(observed=observed, reason="; ".join(failed))
    return SpillDiagnosis(
        observed=observed,
        derived=SpillDiagnosisClassification.PROBABLE_SHARED_MEMORY_SPILL,
        reason="local budget pressure, non-local growth, and throughput collapse co-occurred",
    )


def _usable_samples_by_adapter(
    samples: tuple[TelemetrySample, ...],
) -> dict[tuple[str, int], tuple[TelemetrySample, ...]]:
    grouped: defaultdict[tuple[str, int], list[TelemetrySample]] = defaultdict(list)
    for sample in samples:
        if (
            sample.adapter_luid is not None
            and sample.gpu_memory_process_id is not None
            and sample.gpu_memory_usage_scope is GpuMemoryUsageScope.TARGET_PROCESS
            and sample.telemetry_phase is TelemetryPhase.LLAMA_SERVER_REQUEST
        ):
            grouped[(sample.adapter_luid, sample.gpu_memory_process_id)].append(sample)
    return {
        key: tuple(sorted(value, key=lambda sample: sample.timestamp))
        for key, value in grouped.items()
    }


def _throughput_ratio(benchmark: float | None, server: float | None) -> float | None:
    if benchmark is None or server is None or benchmark <= 0 or server <= 0:
        return None
    return server / benchmark
