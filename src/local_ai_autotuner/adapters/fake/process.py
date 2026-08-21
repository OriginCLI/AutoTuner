"""Isolated deterministic fake inference process."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from typing import NoReturn

from local_ai_autotuner.adapters.fake.models import FakeMode


def _metric(decode: float, prefill: float, ttft: float) -> dict[str, float]:
    return {
        "decode_tokens_per_second": decode,
        "prefill_tokens_per_second": prefill,
        "ttft_ms": ttft,
    }


def _successful_payload(mode: FakeMode, repetitions: int) -> dict[str, object]:
    if mode is FakeMode.FASTER:
        metrics = _metric(72.0, 1100.0, 32.0)
        peak_vram = 8 * 1024**3
    elif mode is FakeMode.SLOWER:
        metrics = _metric(34.0, 610.0, 82.0)
        peak_vram = 4 * 1024**3
    else:
        metrics = _metric(50.0, 800.0, 50.0)
        peak_vram = 6 * 1024**3

    repetition_metrics = [metrics.copy() for _ in range(repetitions)]
    if mode is FakeMode.HIGH_VARIANCE:
        speeds = (20.0, 80.0, 30.0, 70.0, 25.0, 75.0)
        repetition_metrics = [
            _metric(speeds[index % len(speeds)], 800.0 + index, 50.0 + index)
            for index in range(repetitions)
        ]
        metrics = _metric(
            sum(item["decode_tokens_per_second"] for item in repetition_metrics) / repetitions,
            sum(item["prefill_tokens_per_second"] for item in repetition_metrics) / repetitions,
            sum(item["ttft_ms"] for item in repetition_metrics) / repetitions,
        )

    return {
        "status": "SUCCEEDED",
        "native_config": {"runtime_mode": "AUTO", "fake_mode": mode.value},
        "metrics": metrics,
        "repetition_metrics": repetition_metrics,
        "resources": {
            "peak_ram_bytes": 4 * 1024**3,
            "peak_vram_bytes": peak_vram,
            "telemetry": [],
        },
    }


def _failure_payload(mode: FakeMode) -> dict[str, object]:
    classifications = {
        FakeMode.GPU_OOM: "GPU_OOM",
        FakeMode.SYSTEM_OOM: "SYSTEM_OOM",
        FakeMode.MEMORY_SPILL: "SHARED_MEMORY_SPILL",
    }
    return {
        "status": "FAILED",
        "native_config": {"runtime_mode": "AUTO", "fake_mode": mode.value},
        "failure": {
            "classification": classifications[mode],
            "message": f"deterministic fake failure: {mode.value}",
            "exit_code": 2,
            "details": {"simulated": True},
        },
    }


def _parse_args(arguments: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=[mode.value for mode in FakeMode], required=True)
    parser.add_argument("--repetitions", type=int, required=True)
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> NoReturn:
    args = _parse_args(arguments)
    mode = FakeMode(args.mode)
    if args.repetitions <= 0:
        raise SystemExit(2)
    if mode is FakeMode.CRASH:
        os._exit(17)
    if mode in {FakeMode.HANG, FakeMode.TIMEOUT}:
        time.sleep(60)
    if mode is FakeMode.MALFORMED:
        print('{"status":')
        raise SystemExit(0)
    if mode in {FakeMode.GPU_OOM, FakeMode.SYSTEM_OOM, FakeMode.MEMORY_SPILL}:
        print(json.dumps(_failure_payload(mode), separators=(",", ":")))
        raise SystemExit(2)
    print(json.dumps(_successful_payload(mode, args.repetitions), separators=(",", ":")))
    raise SystemExit(0)


if __name__ == "__main__":
    main()
