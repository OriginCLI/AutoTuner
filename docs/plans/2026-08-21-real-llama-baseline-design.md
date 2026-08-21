# Real llama.cpp Trial 0 Design

## Scope

This milestone adds one real, opt-in baseline path. A caller supplies a local GGUF and a standalone llama.cpp directory. AutoTuner runs one fixed workload through `llama-bench`, converts native structured measurements into canonical types, journals Trial 0 in SQLite, and reports the result through the CLI and TUI. Search, tuning, downloads, alternate runtimes, and `llama-server` latency measurements remain excluded.

The detailed contract is the attached milestone brief. This design keeps the existing dependency direction: presentation calls the application service; the service journals a domain trial; the llama.cpp adapter owns native commands and parsing; the subprocess executor owns process isolation; SQLite stores the complete trial snapshot.

## Structured-output decision

Current upstream llama-bench supports CSV, JSON, JSONL, Markdown, and SQL output. Its JSON rows contain build, CPU, GPU, backend, model, native configuration, prompt/generation counts, aggregate timing, and the individual `samples_ns` and `samples_ts` repetitions. Prompt processing uses `n_prompt > 0, n_gen == 0`; token generation uses `n_prompt == 0, n_gen > 0`.

Three approaches were considered:

1. **One JSON invocation with native repetitions (selected).** One supervised process loads the model once, retains llama-bench's built-in warmup, returns both prompt and generation rows atomically, and exposes paired native repetition arrays. This minimizes model-load noise and preserves native benchmark behavior.
2. **JSONL streaming.** This can expose rows before process exit, but partial-row recovery adds complexity without improving the baseline result. The bounded supervisor already prevents unbounded output.
3. **One process per repetition.** This isolates failures but reloads the model for every sample, changes the measured protocol, and makes warmup behavior harder to compare.

The parser accepts one JSON array with exactly one compatible prompt row and one compatible generation row for the selected workload. It validates required fields and types, preserves the full native rows without interpreting unfamiliar optional fields, and rejects missing, ambiguous, or structurally changed fields. This policy detects incompatible changes without discarding harmless source evidence.

## Components and data flow

`adapters/llama_cpp/discovery.py` resolves `llama-bench` and optional `llama-server` beneath an explicit directory. It rejects missing or non-executable bench paths and never searches or changes another application's runtime. A bounded `--help` probe records supported output formats; `--list-devices` records backend/device text when the selected build supports it. The benchmark output supplies the exact build commit and number because current llama-bench has no documented standalone version flag.

`adapters/llama_cpp/parser.py` owns native JSON validation. It returns build/runtime facts, native configuration, prompt and generation token counts, paired canonical repetition metrics, median canonical metrics, mean and IQR distributions, an instability flag, and the original rows. It leaves TTFT unset.

`LlamaCppAdapter.run` builds one argument tuple, retains native AUTO values by omitting optional canonical flags, and requests `--output json`. It calls `SubprocessExecutor`; a concurrent sampler polls the injected telemetry provider at a conservative interval. It classifies timeout, output overflow, nonzero exit, malformed output, and unstable measurements without bypassing the application journal. The adapter returns bounded process evidence, distributions, telemetry samples, peaks, and native rows in `RunOutcome`.

The existing `ApplicationService` creates the pending record before calling the adapter, marks it running before launch, and writes one immutable terminal snapshot. A baseline factory inspects the GGUF, captures host/runtime/hardware identity, chooses the single short-chat workload, composes SQLite, telemetry, executor, and adapter, and returns a sequence-0 spec. No second persistence route is added.

The CLI adds `autotune doctor --llama-dir PATH` probing and `autotune baseline MODEL --llama-dir PATH --execute`, with `--json` and an optional database path. Omitting `--execute` refuses the run after explaining resource use. The TUI keeps its fake diagnostic and adds a separate real-baseline panel with model/runtime inputs, a deliberate launch control, status, telemetry availability, metrics, and failure text. Labels never mix fake and real results.

## Domain and persistence

The trial snapshot gains optional measurement-distribution data for mean, median, IQR, and instability. Real successful outcomes require the field at the adapter/application boundary; existing fake trials may omit it. Telemetry gains optional graphics and memory clock values. The native configuration records workload-required arguments, runtime-reported defaults, AutoTuner overrides, build/backend fields, warmup policy, parser schema, and raw native rows.

SQLite continues to store the authoritative Pydantic JSON snapshot. No relational schema change is needed unless a new query column becomes necessary. Generated interchange schemas are refreshed and their drift test remains the authority.

## Failures and cleanup

Discovery and opt-in errors fail before journaling. Once a trial is pending, every adapter result becomes `SUCCEEDED`, `FAILED`, or `INVALIDATED`. Timeout maps to `TIMEOUT`; output overflow and malformed or incompatible JSON map to `INVALID_OUTPUT`; nonzero process exit maps to the most specific existing failure class supported by stderr evidence, otherwise `PROCESS_CRASH`; unstable but otherwise valid results map to `INVALIDATED` with measurements retained. Cancellation propagates only after the executor kills the process tree. Telemetry failures are recorded as unavailable evidence and do not fabricate samples.

## Verification strategy

Tests follow red-green cycles. Versioned fixtures copied from current official upstream output cover valid rows, individual samples, optional-field omission, malformed JSON, partial JSON, incompatible shape, and ambiguous rows. Executor-backed integration fixtures cover success, exit failure, timeout, output limits, cancellation, and paths with spaces. Application tests prove pending-before-launch chronology and SQLite round trips. CLI and Textual Pilot tests prove deliberate opt-in and permanent REAL/FAKE separation.

Fast checks run focused pytest files after each slice. Final checks run Ruff, strict mypy, all pytest tests, schema drift, package build, clean-wheel installation, installed CLI commands, a live TUI smoke, and an orphan-process audit. A real run is a separate final gate: run it only when the user supplies a standalone runtime and GGUF, then record exact identities and measurements. Fixtures never satisfy that gate.

## Upstream evidence captured 2026-08-21

- [llama-bench README](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md): documents JSON/JSONL output, prompt (`pp`) and generation (`tg`) tests, built-in repetitions, individual samples, and the note that tokenization and sampling time are excluded.
- [llama-bench source](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/llama-bench.cpp): current usage exposes `--output`, `--output-err`, `--list-devices`, `--no-warmup`, native `n_gpu_layers=-1`, automatic devices and flash attention, and automatic load mode.
- No `llama-bench` or `llama-server` executable is configured through AutoTuner environment variables or available on this machine's `PATH` at design time.

