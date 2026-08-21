"""Strict ingestion of native llama-bench JSON measurements."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from statistics import fmean, median, quantiles

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

from local_ai_autotuner.domain.base import DomainModel
from local_ai_autotuner.domain.trials import (
    MeasurementStatistics,
    MetricDistribution,
    PerformanceMetrics,
)

LLAMA_BENCH_JSON_SCHEMA = "llama-bench-json-v1"
RELATIVE_IQR_INSTABILITY_THRESHOLD = 0.10
EXPECTED_BENCHMARK_ROWS = 2


class LlamaBenchOutputError(ValueError):
    """Base class for unusable llama-bench structured output."""


class MalformedLlamaBenchOutputError(LlamaBenchOutputError):
    """llama-bench output is not syntactically valid JSON."""


class UnsupportedLlamaBenchSchemaError(LlamaBenchOutputError):
    """llama-bench output does not match the supported measurement schema."""


class _LlamaBenchRow(BaseModel):
    """Required stable fields; unknown native fields remain preserved separately."""

    model_config = ConfigDict(extra="allow", frozen=True, strict=True)

    build_commit: str = Field(min_length=1)
    build_number: int = Field(ge=0)
    cpu_info: str = Field(min_length=1)
    gpu_info: str | None = None
    backends: str = Field(min_length=1)
    model_filename: str = Field(min_length=1)
    model_type: str = Field(min_length=1)
    model_size: int = Field(gt=0)
    model_n_params: int = Field(gt=0)
    n_prompt: int = Field(ge=0)
    n_gen: int = Field(ge=0)
    test_time: str = Field(min_length=1)
    avg_ns: int = Field(gt=0)
    stddev_ns: int = Field(ge=0)
    avg_ts: float = Field(gt=0)
    stddev_ts: float = Field(ge=0)
    samples_ns: list[int] = Field(min_length=1)
    samples_ts: list[float] = Field(min_length=1)


class LlamaBenchReport(DomainModel):
    """Canonical and native evidence parsed from one llama-bench invocation."""

    schema_version: str = LLAMA_BENCH_JSON_SCHEMA
    build_commit: str
    build_number: int
    cpu_info: str
    gpu_info: str | None
    backends: tuple[str, ...]
    model_filename: str
    model_type: str
    model_size: int
    model_n_params: int
    prompt_tokens: int
    generation_tokens: int
    metrics: PerformanceMetrics
    repetition_metrics: tuple[PerformanceMetrics, ...]
    statistics: MeasurementStatistics
    native_rows: tuple[dict[str, JsonValue], ...]


_NATIVE_ROWS_ADAPTER = TypeAdapter(tuple[dict[str, JsonValue], ...])


def parse_llama_bench_json(
    output: str,
    *,
    expected_prompt_tokens: int,
    expected_generation_tokens: int,
    expected_repetitions: int,
) -> LlamaBenchReport:
    """Parse one prompt row and one generation row into canonical measurements."""

    try:
        raw = json.loads(output)
    except json.JSONDecodeError as exc:
        raise MalformedLlamaBenchOutputError(
            f"llama-bench output is not valid JSON: {exc.msg}"
        ) from exc
    if not isinstance(raw, list) or not raw or any(not isinstance(row, Mapping) for row in raw):
        raise UnsupportedLlamaBenchSchemaError(
            "unsupported llama-bench JSON schema: expected a non-empty array of objects"
        )

    try:
        rows = tuple(_LlamaBenchRow.model_validate(row) for row in raw)
        native_rows = _NATIVE_ROWS_ADAPTER.validate_python(raw)
    except ValidationError as exc:
        raise UnsupportedLlamaBenchSchemaError(
            f"unsupported llama-bench JSON schema: {exc.errors(include_url=False)}"
        ) from exc

    prompt_rows = tuple(
        row for row in rows if row.n_prompt == expected_prompt_tokens and row.n_gen == 0
    )
    generation_rows = tuple(
        row for row in rows if row.n_prompt == 0 and row.n_gen == expected_generation_tokens
    )
    if len(rows) != EXPECTED_BENCHMARK_ROWS or len(prompt_rows) != 1 or len(generation_rows) != 1:
        raise UnsupportedLlamaBenchSchemaError(
            "unsupported llama-bench schema: expected exactly one prompt row and one generation row"
        )
    prompt = prompt_rows[0]
    generation = generation_rows[0]
    _validate_common_identity(prompt, generation)
    _validate_repetitions(prompt, generation, expected_repetitions)

    repetition_metrics = tuple(
        PerformanceMetrics(
            prefill_tokens_per_second=prefill,
            decode_tokens_per_second=decode,
            ttft_ms=None,
        )
        for prefill, decode in zip(prompt.samples_ts, generation.samples_ts, strict=True)
    )
    prefill_distribution = _distribution(prompt.samples_ts)
    decode_distribution = _distribution(generation.samples_ts)
    reasons = tuple(
        reason
        for reason in (
            _instability_reason("prefill", prefill_distribution),
            _instability_reason("decode", decode_distribution),
        )
        if reason is not None
    )
    statistics = MeasurementStatistics(
        prefill=prefill_distribution,
        decode=decode_distribution,
        unstable=bool(reasons),
        instability_reasons=reasons,
    )
    return LlamaBenchReport(
        build_commit=prompt.build_commit,
        build_number=prompt.build_number,
        cpu_info=prompt.cpu_info,
        gpu_info=prompt.gpu_info,
        backends=_split_backends(prompt.backends),
        model_filename=prompt.model_filename,
        model_type=prompt.model_type,
        model_size=prompt.model_size,
        model_n_params=prompt.model_n_params,
        prompt_tokens=prompt.n_prompt,
        generation_tokens=generation.n_gen,
        metrics=PerformanceMetrics(
            prefill_tokens_per_second=prefill_distribution.median,
            decode_tokens_per_second=decode_distribution.median,
            ttft_ms=None,
        ),
        repetition_metrics=repetition_metrics,
        statistics=statistics,
        native_rows=native_rows,
    )


def _validate_common_identity(prompt: _LlamaBenchRow, generation: _LlamaBenchRow) -> None:
    identity_fields = (
        "build_commit",
        "build_number",
        "cpu_info",
        "gpu_info",
        "backends",
        "model_filename",
        "model_type",
        "model_size",
        "model_n_params",
    )
    mismatched = tuple(
        name for name in identity_fields if getattr(prompt, name) != getattr(generation, name)
    )
    if mismatched:
        raise UnsupportedLlamaBenchSchemaError(
            "unsupported llama-bench schema: rows disagree on " + ", ".join(mismatched)
        )


def _validate_repetitions(
    prompt: _LlamaBenchRow,
    generation: _LlamaBenchRow,
    expected_repetitions: int,
) -> None:
    lengths = {
        len(prompt.samples_ns),
        len(prompt.samples_ts),
        len(generation.samples_ns),
        len(generation.samples_ts),
    }
    if lengths != {expected_repetitions}:
        raise UnsupportedLlamaBenchSchemaError(
            f"unsupported llama-bench schema: expected {expected_repetitions} repetitions"
        )


def _distribution(values: Sequence[float]) -> MetricDistribution:
    ordered = sorted(values)
    quartiles = quantiles(ordered, n=4, method="inclusive")
    return MetricDistribution(
        mean=fmean(ordered),
        median=median(ordered),
        iqr=quartiles[2] - quartiles[0],
        minimum=ordered[0],
        maximum=ordered[-1],
    )


def _instability_reason(name: str, distribution: MetricDistribution) -> str | None:
    if distribution.iqr / distribution.median > RELATIVE_IQR_INSTABILITY_THRESHOLD:
        return f"{name} relative IQR exceeds 10%"
    return None


def _split_backends(value: str) -> tuple[str, ...]:
    backends = tuple(part.strip() for part in value.split(",") if part.strip())
    if not backends:
        raise UnsupportedLlamaBenchSchemaError(
            "unsupported llama-bench schema: backends cannot be empty"
        )
    return backends
