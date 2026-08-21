"""Deterministic child process that behaves like llama-bench for integration tests."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from statistics import fmean, pstdev


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True)
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--repetitions", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--delay", type=float, default=0)
    parser.add_argument("--pid-file")
    return parser.parse_args()


def _samples(values: list[float], repetitions: int) -> list[float]:
    return [values[index % len(values)] for index in range(repetitions)]


def _timings(samples: list[float], tokens: int) -> list[int]:
    return [round(tokens / value * 1_000_000_000) for value in samples]


def _row(
    template: dict[str, object],
    *,
    token_counts: tuple[int, int],
    repetitions: int,
    model: str,
    unstable: bool,
) -> dict[str, object]:
    prompt, generation = token_counts
    is_prompt = prompt > 0
    if unstable and is_prompt:
        throughput = _samples([100.0, 200.0, 300.0], repetitions)
    else:
        source = template["samples_ts"]
        assert isinstance(source, list)
        throughput = _samples([float(value) for value in source], repetitions)
    token_count = prompt if is_prompt else generation
    timings = _timings(throughput, token_count)
    return template | {
        "model_filename": model,
        "n_prompt": prompt,
        "n_gen": generation,
        "samples_ts": throughput,
        "samples_ns": timings,
        "avg_ts": fmean(throughput),
        "stddev_ts": pstdev(throughput),
        "avg_ns": round(fmean(timings)),
        "stddev_ns": round(pstdev(timings)),
    }


def main() -> int:
    args = _arguments()
    if args.pid_file:
        Path(args.pid_file).write_text(str(os.getpid()), encoding="utf-8")
    if args.mode == "hang":
        time.sleep(60)
        return 0
    if args.mode == "failure":
        sys.stderr.write("CUDA error: out of memory while loading model\n")
        return 3
    if args.mode == "partial":
        sys.stdout.write("[{")
        return 0
    if args.mode == "overflow":
        sys.stdout.write("x" * 100_000)
        return 0
    if args.delay:
        time.sleep(args.delay)

    fixture = Path(__file__).parents[2] / "fixtures" / "llama_bench" / "b5163-json.json"
    templates = json.loads(fixture.read_text(encoding="utf-8"))
    rows = [
        _row(
            templates[0],
            token_counts=(args.prompt, 0),
            repetitions=args.repetitions,
            model=args.model,
            unstable=args.mode == "unstable",
        ),
        _row(
            templates[1],
            token_counts=(0, args.generation),
            repetitions=args.repetitions,
            model=args.model,
            unstable=False,
        ),
    ]
    sys.stdout.write(json.dumps(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
