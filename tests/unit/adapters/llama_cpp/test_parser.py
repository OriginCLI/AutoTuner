from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean

import pytest

from local_ai_autotuner.adapters.llama_cpp.parser import (
    LLAMA_BENCH_JSON_SCHEMA,
    MalformedLlamaBenchOutputError,
    UnsupportedLlamaBenchSchemaError,
    parse_llama_bench_json,
)

FIXTURE_ROOT = Path(__file__).parents[3] / "fixtures" / "llama_bench"


def _official_output() -> str:
    return (FIXTURE_ROOT / "b5163-json.json").read_text(encoding="utf-8")


def _parse(output: str):  # type: ignore[no-untyped-def]
    return parse_llama_bench_json(
        output,
        expected_prompt_tokens=512,
        expected_generation_tokens=128,
        expected_repetitions=5,
    )


def test_parser_ingests_official_json_rows_and_pairs_native_repetitions() -> None:
    report = _parse(_official_output())

    assert report.schema_version == LLAMA_BENCH_JSON_SCHEMA
    assert report.build_commit == "8cf427ff"
    assert report.build_number == 5163
    assert report.backends == ("CUDA",)
    assert report.prompt_tokens == 512
    assert report.generation_tokens == 128
    assert len(report.repetition_metrics) == 5
    assert report.repetition_metrics[0].prefill_tokens_per_second == 6863.1
    assert report.repetition_metrics[0].decode_tokens_per_second == 119.03
    assert report.metrics.prefill_tokens_per_second == 7136.37
    assert report.metrics.decode_tokens_per_second == 119.03
    assert report.metrics.ttft_ms is None
    assert report.statistics.prefill.mean == pytest.approx(
        fmean((6863.1, 7147.55, 7136.37, 7115.79, 7237.21))
    )
    assert report.statistics.prefill.iqr == pytest.approx(31.76)
    assert report.statistics.decode.iqr == pytest.approx(1.123)
    assert not report.statistics.unstable
    assert report.native_rows[0]["flash_attn"] == -1


def test_parser_preserves_unknown_optional_native_fields_without_interpreting_them() -> None:
    rows = json.loads(_official_output())
    rows[0]["future_native_field"] = {"mode": "experimental"}
    rows[1]["future_native_field"] = {"mode": "experimental"}
    rows[0].pop("gpu_info")
    rows[1].pop("gpu_info")
    rows[0].pop("tensor_buft_overrides")
    rows[1].pop("tensor_buft_overrides")

    report = _parse(json.dumps(rows))

    assert report.gpu_info is None
    assert report.native_rows[0]["future_native_field"] == {"mode": "experimental"}
    assert "tensor_buft_overrides" not in report.native_rows[0]


def test_parser_rejects_malformed_or_partial_json() -> None:
    malformed = (FIXTURE_ROOT / "malformed.json").read_text(encoding="utf-8")

    with pytest.raises(MalformedLlamaBenchOutputError, match="JSON"):
        _parse(malformed)


@pytest.mark.parametrize("root", [{"rows": []}, [], ["not-a-row"]])
def test_parser_rejects_unsupported_root_shapes(root: object) -> None:
    with pytest.raises(UnsupportedLlamaBenchSchemaError, match="schema"):
        _parse(json.dumps(root))


def test_parser_rejects_ambiguous_benchmark_rows() -> None:
    rows = json.loads(_official_output())
    rows.append(rows[0])

    with pytest.raises(UnsupportedLlamaBenchSchemaError, match=r"prompt.*generation"):
        _parse(json.dumps(rows))


def test_parser_rejects_missing_required_fields_and_mismatched_samples() -> None:
    missing = json.loads(_official_output())
    missing[0].pop("samples_ts")
    with pytest.raises(UnsupportedLlamaBenchSchemaError, match="schema"):
        _parse(json.dumps(missing))

    mismatched = json.loads(_official_output())
    mismatched[1]["samples_ts"].pop()
    with pytest.raises(UnsupportedLlamaBenchSchemaError, match="5 repetitions"):
        _parse(json.dumps(mismatched))


def test_parser_flags_obviously_unstable_measurements() -> None:
    rows = json.loads(_official_output())
    rows[0]["samples_ts"] = [100.0, 100.0, 100.0, 200.0, 250.0]

    report = _parse(json.dumps(rows))

    assert report.statistics.unstable
    assert report.statistics.instability_reasons == ("prefill relative IQR exceeds 10%",)
