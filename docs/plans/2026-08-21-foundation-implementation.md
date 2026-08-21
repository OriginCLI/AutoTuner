# Local AI AutoTuner Foundation Implementation Plan

> **For Codex:** Use test-driven-development for every behavior change and verification-before-completion before any completion claim.

**Goal:** Build the scoped v0.1 package foundation and prove one diagnostic trial through an isolated fake runner, SQLite, CLI, and Textual TUI.

**Architecture:** Typed runtime-independent domain models sit at the center. Application services depend on runner, telemetry, and persistence protocols; adapters translate those protocols to child processes and SQLite. Typer and Textual remain thin presentation layers over the same service.

**Tech Stack:** Python 3.11+, Pydantic v2, Typer, Textual, stdlib sqlite3/asyncio/hashlib, JSON Schema, pytest, pytest-asyncio, Ruff, mypy, and Hatchling.

---

### Task 1: Establish repository configuration and documentation

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `LICENSE`, `README.md`
- Create: `docs/architecture.md`, `docs/development.md`
- Maintain: `docs/implementation-status.md`

1. Define the package metadata, Python range, runtime dependencies, development tools, strict typing, and installed `autotune` entry point.
2. Create the package directory and empty namespace initializers required for test discovery.
3. Sync a local virtual environment and confirm the test tools start.
4. Record setup evidence and dependency decisions in the ledger.

### Task 2: Define domain contracts and checked-in schemas

**Files:**
- Test: `tests/unit/domain/test_models.py`, `tests/unit/domain/test_schemas.py`
- Create: `src/local_ai_autotuner/domain/*.py`
- Create: `src/local_ai_autotuner/reporting/schema_export.py`
- Create: `schemas/*.schema.json`

1. Write failing tests for validation, enum coverage, workload/preference separation, canonical AUTO values, trial snapshots, JSON round trips, and schema drift.
2. Run focused tests and confirm each failure reflects missing behavior.
3. Implement the smallest immutable Pydantic models that satisfy the tests.
4. Generate deterministic schemas and make the drift test pass.
5. Run focused tests, Ruff, and mypy.

### Task 3: Identify GGUF artifacts and system environments

**Files:**
- Test: `tests/unit/identity/test_gguf.py`, `tests/unit/identity/test_environment.py`
- Create: `src/local_ai_autotuner/identity/gguf.py`, `src/local_ai_autotuner/identity/environment.py`

1. Write failing tests using tiny binary GGUF fixtures and Windows-style paths.
2. Implement safe file validation, streaming SHA-256, minimal header parsing, and normalized environment identity.
3. Cover missing files, directories, bad magic, truncated headers, and unsupported versions.
4. Run focused tests and static checks.

### Task 4: Add SQLite migrations and the persistent trial journal

**Files:**
- Test: `tests/integration/storage/test_sqlite_repository.py`
- Create: `src/local_ai_autotuner/storage/sqlite.py`
- Create: `src/local_ai_autotuner/storage/migrations/001_initial.sql`

1. Write failing tests for migration idempotence, trial round trips, lifecycle transitions, reopen persistence, and recovery of an interrupted running trial.
2. Implement ordered transactional migrations, WAL/foreign-key/busy-timeout setup, and typed repository methods.
3. Make invalid transitions and corrupt payloads fail loudly.
4. Run focused tests and static checks.

### Task 5: Add process isolation, watchdogs, and fake runner modes

**Files:**
- Test: `tests/integration/experiments/test_fake_runner.py`
- Create: `src/local_ai_autotuner/experiments/runner.py`, `src/local_ai_autotuner/experiments/subprocess.py`
- Create: `src/local_ai_autotuner/adapters/fake/process.py`, `src/local_ai_autotuner/adapters/fake/runner.py`

1. Write failing async tests for success, faster/slower output, classified OOM/spill/crash, malformed output, high variance, and hang timeout.
2. Implement the runner protocol and bounded `create_subprocess_exec` executor without `shell=True`.
3. Implement deterministic child-process modes and strict result parsing.
4. Verify timeout cleanup leaves no live child and failure evidence is preserved.

### Task 6: Add the llama.cpp adapter and telemetry seams

**Files:**
- Test: `tests/adapter_conformance/test_llama_cpp.py`, `tests/unit/telemetry/test_providers.py`
- Create: `src/local_ai_autotuner/adapters/llama_cpp/*.py`
- Create: `src/local_ai_autotuner/telemetry/*.py`

1. Write failing tests for capability manifests, canonical-to-argument translation, model paths with spaces, unsupported values, and missing binaries.
2. Implement argument-array builders for bench/server and a subprocess-backed runner skeleton.
3. Add telemetry provider protocols, a null provider, optional NVML discovery, and a Windows provider seam.
4. Run conformance tests and static checks.

### Task 7: Build the application vertical slice

**Files:**
- Test: `tests/integration/application/test_service.py`
- Create: `src/local_ai_autotuner/application/service.py`, `src/local_ai_autotuner/application/models.py`

1. Write a failing end-to-end service test that creates an experiment, persists a pending/running trial, executes the fake runner, and persists the final result.
2. Implement constructor-injected service dependencies and explicit result/error models.
3. Add doctor and model-inspection use cases.
4. Run focused and full integration tests.

### Task 8: Add CLI and Textual presentation layers

**Files:**
- Test: `tests/integration/cli/test_cli.py`, `tests/integration/tui/test_app.py`
- Create: `src/local_ai_autotuner/cli/app.py`, `src/local_ai_autotuner/tui/app.py`

1. Write failing CLI tests for help, doctor, inspect success, and inspect errors.
2. Implement Typer handlers as presentation-only calls to the application service.
3. Write a failing Textual pilot test for required labels and the diagnostic action.
4. Implement the minimal app with an injected service and verify the call crosses the application boundary.
5. Run CLI/TUI focused tests and static checks.

### Task 9: Audit, clean, and verify

**Files:**
- Update: `README.md`, `docs/architecture.md`, `docs/development.md`, `docs/implementation-status.md`

1. Map every source-brief requirement and exclusion to a file, test, command, or explicit limitation.
2. Remove abandoned scaffolding and inspect all production modules for unsafe subprocess use, swallowed exceptions, fabricated metrics, UI business logic, and dependency inversions.
3. Run formatter, lint, mypy, full pytest, schema drift, build, clean-wheel install, CLI smoke commands, Textual pilot, fake runner, and SQLite reopen/recovery checks.
4. Record exact command output and known proxy limitations in the ledger.
5. Mark the goal complete only if the audit has no unmet scoped item.
