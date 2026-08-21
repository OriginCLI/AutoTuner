# Real llama.cpp Trial 0 Implementation Plan

> **For Codex:** REQUIRED SUB-SKILL: Use `executing-plans` to implement this plan task by task, and use `test-driven-development` for every behavior change.

**Goal:** Produce one persisted, reproducible, opt-in real llama.cpp Trial 0 baseline from a supplied GGUF and standalone runtime.

**Architecture:** Extend the existing llama.cpp adapter boundary with discovery, strict JSON parsing, supervised execution, and telemetry sampling. Reuse `ApplicationService`, `TrialRecord`, SQLite, Typer, and Textual; keep fake and real compositions separate.

**Tech Stack:** Python 3.11+, Pydantic v2, asyncio subprocesses, standard-library SQLite, Typer, Textual, pytest, Ruff, strict mypy.

**Worktree rule:** The repository has no commits and every file is untracked. Work in place, preserve all files, and do not commit, stage broadly, reset, or create a worktree.

**Execution order correction:** Complete Task 2 before Task 1 so the parser uses canonical distribution models from its first implementation. Then complete Task 3. This is the first execution batch.

---

### Task 1: Versioned llama-bench fixtures and strict parser

**Files:**
- Create: `tests/fixtures/llama_bench/b5163-json.json`
- Create: `tests/fixtures/llama_bench/malformed.json`
- Create: `tests/unit/adapters/llama_cpp/test_parser.py`
- Create: `src/local_ai_autotuner/adapters/llama_cpp/parser.py`

1. Add the official two-row JSON example as a fixture and derive malformed, partial, missing-optional, incompatible-root, ambiguous-row, and mismatched-sample fixtures in tests.
2. Write failing tests for `parse_llama_bench_json(text, expected_prompt_tokens, expected_generation_tokens, expected_repetitions)`.
3. Assert paired repetition metrics, median aggregate metrics, mean/median/IQR summaries, build identity, native row preservation, and `ttft_ms is None`.
4. Run `uv run pytest tests/unit/adapters/llama_cpp/test_parser.py -q`; confirm import/API failures.
5. Implement strict row models and dedicated `MalformedLlamaBenchOutputError` and `UnsupportedLlamaBenchSchemaError` exceptions.
6. Run the focused parser tests until green, then run `uv run ruff check` and `uv run mypy` on touched modules.

### Task 2: Canonical distribution and telemetry-clock models

**Files:**
- Modify: `src/local_ai_autotuner/domain/trials.py`
- Modify: `src/local_ai_autotuner/experiments/runner.py`
- Modify: `src/local_ai_autotuner/telemetry/models.py`
- Modify: `src/local_ai_autotuner/telemetry/providers.py`
- Modify: `tests/unit/domain/test_models.py`
- Modify: `tests/unit/telemetry/test_providers.py`
- Modify: `tests/factories.py`

1. Write failing domain tests for positive mean/median, nonnegative IQR, explicit instability, optional graphics/memory clocks, and successful real outcomes retaining statistics.
2. Run the focused tests and confirm missing-field failures.
3. Add `MetricDistribution`, `MeasurementStatistics`, optional trial/outcome statistics, and optional clock fields. Read NVML clocks when supported and return `None` on NVML's not-supported error.
4. Keep fake records valid without statistics and keep shared memory unset.
5. Run focused tests, schema drift tests, Ruff, and mypy.

### Task 3: Explicit runtime discovery and bounded probing

**Files:**
- Create: `src/local_ai_autotuner/adapters/llama_cpp/discovery.py`
- Create: `tests/unit/adapters/llama_cpp/test_discovery.py`
- Modify: `src/local_ai_autotuner/application/models.py`
- Modify: `src/local_ai_autotuner/application/service.py`

1. Write failing tests for Windows and POSIX executable names, required bench/optional server, missing directory, non-executable files, paths with spaces, help-format detection, and device-list evidence.
2. Model `LlamaCppRuntimeProbe` with resolved paths, help evidence, supported structured formats, device output, and explicit build-version unavailability before a benchmark.
3. Implement discovery without PATH scans, downloads, or external-runtime mutation. Execute probes through `SubprocessExecutor` with small time/output limits.
4. Extend doctor with an optional explicit runtime probe while preserving the current no-argument report.
5. Run focused tests, Ruff, and mypy.

### Task 4: Supervised real adapter execution and telemetry sampling

**Files:**
- Modify: `src/local_ai_autotuner/adapters/llama_cpp/adapter.py`
- Create: `src/local_ai_autotuner/experiments/telemetry.py`
- Create: `tests/integration/experiments/llama_bench_process.py`
- Create: `tests/integration/experiments/test_llama_cpp_runner.py`
- Modify: `tests/adapter_conformance/test_llama_cpp.py`

1. Write a child fixture that emits versioned JSON, fails, hangs, emits partial JSON, or exceeds output bounds.
2. Write failing adapter tests for one JSON command, native warmup retained, three samples, telemetry polling, timeout, failure classification, cancellation, safe model paths, raw evidence, and no orphan child.
3. Inject `SubprocessExecutor`, `TelemetryProvider`, timeout/output limits, sample interval, and clock into `LlamaCppAdapter`.
4. Implement concurrent telemetry polling and summarize peaks without guessing unavailable shared memory.
5. Parse success; classify timeout, output overflow, nonzero exit, malformed output, and instability. Preserve process evidence on every terminal outcome.
6. Run adapter/executor tests, Ruff, and mypy.

### Task 5: Real baseline composition and complete identities

**Files:**
- Create: `src/local_ai_autotuner/application/baseline.py`
- Modify: `src/local_ai_autotuner/application/factory.py`
- Modify: `src/local_ai_autotuner/identity/environment.py`
- Create: `tests/integration/application/test_baseline.py`
- Modify: `tests/integration/application/test_service.py`
- Modify: `schemas/*.json`

1. Write failing tests for the fixed short-chat workload, default `CanonicalConfig`, sequence zero, exact GGUF identity, runtime executable hash, host CPU/RAM identity, runtime/backend identity from parsed output, and SQLite round trip.
2. Add bounded standard-library host CPU/RAM detection and optional NVML GPU identity where available.
3. Compose repository, telemetry, executor, and llama adapter from the explicit runtime directory. Reuse `ApplicationService.run_diagnostic` rather than adding a second journal path.
4. Ensure the final trial records workload-required values, runtime-reported native values, zero AutoTuner overrides, parser version, build identity, raw rows, and telemetry summary.
5. Regenerate schemas with the existing reporting command and run application/storage/schema tests.

### Task 6: Deliberate CLI baseline and doctor probe

**Files:**
- Modify: `src/local_ai_autotuner/cli/app.py`
- Modify: `tests/integration/cli/test_cli.py`
- Modify: `README.md`
- Modify: `docs/development.md`

1. Write failing CLI tests for `doctor --llama-dir`, `baseline MODEL --llama-dir`, required `--execute`, `--json`, database selection, resource warning, success metrics, and structured errors.
2. Keep dependency injection available so tests call real application boundaries without real hardware.
3. Implement the async baseline invocation and close every owned service in `finally`.
4. Document the exact dry refusal and real command. Run CLI tests, help smoke, Ruff, and mypy.

### Task 7: Minimal real TUI flow with permanent fake separation

**Files:**
- Modify: `src/local_ai_autotuner/tui/app.py`
- Modify: `src/local_ai_autotuner/application/factory.py`
- Modify: `tests/integration/tui/test_app.py`

1. Write failing Textual Pilot tests for visible `FAKE DIAGNOSTIC` and `REAL LLAMA.CPP BASELINE` headings, model/runtime inputs, disabled/intentional launch state, running status, metrics, failure text, and shared-memory-unavailable text.
2. Refactor the existing fake button only as needed; retain its application-service path and labeling.
3. Add the smallest real panel and inject a baseline launcher callable for tests.
4. Run TUI tests, live TUI smoke, Ruff, and mypy.

### Task 8: Evidence ledger and final gates

**Files:**
- Modify: `docs/implementation-status.md`
- Modify: `docs/architecture.md`
- Create: `docs/llama-bench-evidence.md`

1. Record upstream links, inspected fields, parser policy, runtime-probe observations, requirement mapping, attempt results, and the next action after each slice.
2. Run `uv run ruff check .`, `uv run mypy`, `uv run pytest`, schema drift tests, and `uv build`.
3. Install the wheel into a clean Python 3.11 environment and run installed `autotune --help`, doctor, baseline refusal, and TUI smokes.
4. Audit for orphan processes and search for forbidden search/tuning/download/runtime integrations.
5. Recheck explicit local llama.cpp/GGUF availability. If present, run and record one real baseline. If absent, record the exact user command and keep live proof marked blocked.
6. Map every acceptance criterion to evidence. Remove abandoned scaffolding and report remaining limitations and Milestone 0 readiness without starting search.
