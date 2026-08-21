# Windows Memory and llama-server Measurement Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add authoritative Windows memory telemetry and supervised llama-server workload validation to canonical Trial 0 without adding search.

**Architecture:** Add an injectable ctypes DXGI/D3DKMT backend beneath the telemetry abstraction, extend the existing subprocess supervisor with managed-child lifecycle, and compose bench/server phase evidence in the existing adapter and TrialRecord. SQLite, CLI, and TUI continue to consume the same canonical record.

**Tech Stack:** Python 3.11+, ctypes/Win32 DXGI and D3DKMT, asyncio TCP/HTTP/SSE, Pydantic v2, pytest/pytest-asyncio, Typer, Textual, SQLite.

---

### Task 1: Extend canonical telemetry and phase contracts

**Files:**
- Modify: `src/local_ai_autotuner/domain/trials.py`
- Modify: `src/local_ai_autotuner/telemetry/models.py`
- Test: `tests/unit/domain/test_models.py`
- Test: `tests/unit/telemetry/test_providers.py`

1. Write failing tests for every local/non-local budget field, source/adapter identity, server
   validation evidence, separate native/external timing, spill observations, and lifecycle rules.
2. Run the focused tests and confirm missing fields/types cause the failures.
3. Add the minimal frozen Pydantic models and optional fields; retain backward-compatible defaults.
4. Run the focused tests until green, then run schema tests to expose expected drift.

### Task 2: Implement target-process DXGI/D3DKMT backend and provider composition

**Files:**
- Create: `src/local_ai_autotuner/telemetry/dxgi.py`
- Modify: `src/local_ai_autotuner/telemetry/providers.py`
- Modify: `src/local_ai_autotuner/application/factory.py`
- Test: `tests/unit/telemetry/test_dxgi.py`
- Test: `tests/unit/telemetry/test_providers.py`

1. Write failing backend-contract tests using injected factory/adapter operations for local and
   non-local values, unsupported platform, failed HRESULT, missing Adapter3, and COM release.
2. Write failing composition tests for NVML+DXGI/D3DKMT success, target-PID propagation,
   DXGI-only success, API degradation, unambiguous matching, and adapter mismatch.
3. Run tests and verify failures are caused by the absent backend/provider behavior.
4. Implement the minimal ctypes structures, GUIDs, vtable calls, D3DKMT target-process query,
   HRESULT/NTSTATUS handling, and releases.
5. Implement provider normalization and conservative merge/degradation behavior.
6. Run telemetry tests, strict mypy, and Ruff on touched files.

### Task 3: Implement conservative spill diagnosis

**Files:**
- Create: `src/local_ai_autotuner/telemetry/diagnostics.py`
- Test: `tests/unit/telemetry/test_diagnostics.py`

1. Write failing tests for probable spill, near-budget without non-local growth, growth without
   throughput collapse, unavailable metrics, and adapter mismatch.
2. Verify red, implement the minimal pure classifier, and preserve thresholds/observations.
3. Verify green and run all telemetry/domain tests.

### Task 4: Extend the existing supervisor for managed children

**Files:**
- Modify: `src/local_ai_autotuner/experiments/subprocess.py`
- Test: `tests/unit/experiments/test_subprocess_executor.py`
- Create: `tests/integration/experiments/llama_server_process.py`

1. Write failing tests that start a long-running child, inspect liveness, shut it down, bound its
   output, and cancel it while proving child-tree cleanup.
2. Verify red, then factor existing spawn/read/kill primitives into a managed process returned by
   the same executor.
3. Verify normal exit, timeout, cancellation, output overflow, and no-orphan behavior.

### Task 5: Add bounded loopback HTTP/SSE workload client

**Files:**
- Create: `src/local_ai_autotuner/adapters/llama_cpp/server.py`
- Create: `tests/unit/adapters/llama_cpp/test_server.py`
- Create: `tests/fixtures/llama_server/*.txt`

1. Write failing tests for health loading/ready, normal stream, delayed first token, malformed SSE,
   HTTP/context failure, request timeout, final native timing, and wall-clock measurements.
2. Verify red, then implement loopback-only URL validation, bounded HTTP parsing, SSE decoding,
   dispatch/first-content/completion timestamps, and native timing parsing.
3. Verify all client tests green without external network access.

### Task 6: Compose llama-bench and llama-server in one adapter outcome

**Files:**
- Modify: `src/local_ai_autotuner/adapters/llama_cpp/adapter.py`
- Modify: `src/local_ai_autotuner/experiments/runner.py`
- Modify: `src/local_ai_autotuner/application/service.py`
- Modify: `src/local_ai_autotuner/application/baseline.py`
- Test: `tests/adapter_conformance/test_llama_cpp.py`
- Test: `tests/integration/experiments/test_llama_cpp_runner.py`
- Test: `tests/integration/application/test_baseline.py`

1. Write failing tests proving loopback command/context, dynamic port use, readiness/request/crash
   classifications, separate timing, combined telemetry, canonical persistence, and server-required
   discovery.
2. Verify red, then run bench followed by managed server while preserving one RunOutcome.
3. Apply spill diagnosis after both phases and persist multiple process records.
4. Verify focused adapter/application/SQLite round trips and cancellation cleanup.

### Task 7: Extend CLI, TUI, schemas, and fixtures

**Files:**
- Modify: `src/local_ai_autotuner/cli/app.py`
- Modify: `src/local_ai_autotuner/tui/app.py`
- Modify: `tests/integration/cli/test_cli.py`
- Modify: `tests/integration/tui/test_app.py`
- Modify: `tests/factories.py`
- Modify: `schemas/trial-record.schema.json`

1. Write failing CLI and Pilot assertions for REAL LLAMA.CPP, both phase states, required-context
   result, TTFT, local budget/usage, non-local/shared usage, RAM, temperature, warnings, and
   unavailable labels.
2. Implement minimal rendering from canonical fields; keep JSON as complete TrialRecord output.
3. Regenerate schemas with `uv run python -m local_ai_autotuner.reporting.schema_export`.
4. Run CLI/TUI/schema tests and confirm fake/real separation remains green.

### Task 8: Live proof, documentation, and final gate

**Files:**
- Modify: `docs/architecture.md`
- Modify: `docs/development.md`
- Modify: `docs/implementation-status.md`
- Modify: `docs/llama-bench-evidence.md`
- Modify: `README.md`

1. Run live D3DKMT sampling against an accessible non-AutoTuner Windows process and record exact
   target PID/provider/value availability without claiming global usage.
2. Recheck configured/local llama.cpp and GGUF assets. If present, run the opt-in baseline and audit
   orphans; otherwise record exact commands and the live-proof limitation.
3. Run `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy`, `uv run pytest`,
   `uv run python -m build`, CLI JSON/human smokes, headless TUI/Pilot, and process inspection.
4. Update the 17-item evidence map, attempt ledger, gaps, and Milestone 0 readiness conclusion.
