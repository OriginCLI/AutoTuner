# Local AI AutoTuner Foundation Design

## Scope

This design covers the v0.1 repository foundation and one fake-runner vertical slice. It does not implement configuration search, Optuna integration, model downloads, community data, additional runtimes, AMD telemetry, multimodal tuning, or a graphical desktop UI.

The slice proves one path:

```text
CLI or Textual TUI
        |
        v
Application service
        |
        v
Experiment service -> trial journal -> SQLite
        |
        v
Runner protocol -> isolated fake child process
```

The same runner boundary later accepts a direct llama.cpp adapter. Native llama.cpp automatic behavior remains the conceptual Trial 0 baseline; AutoTuner must compare against it rather than assume manual tuning wins.

## Chosen approach

Use Pydantic v2 for immutable domain models, validation, serialization, and JSON Schema generation. Use the standard-library `sqlite3` module with ordered SQL migrations instead of an ORM. Use Typer for the installed CLI and Textual for the initial TUI. Execute runtime processes through `asyncio.create_subprocess_exec` with argument arrays and explicit watchdog timeouts.

Two alternatives were rejected. Standard dataclasses plus hand-written JSON Schema would reduce dependencies but duplicate validation rules across Python and interchange formats. SQLAlchemy plus Alembic would offer richer persistence tooling but add an abstraction layer before v0.1 needs relational complexity. The selected middle path keeps dependencies modest while making boundaries explicit.

## Package boundaries

- `domain`: runtime-independent value objects and enums. It imports no adapters, UI, persistence, or process code.
- `identity`: safe local artifact hashing and minimal GGUF header parsing.
- `telemetry`: provider protocols, normalized samples, optional NVML discovery, and a Windows provider seam that can later host DXGI.
- `experiments`: orchestration contracts, subprocess watchdog behavior, and fake-runner integration.
- `optimization`: search-facing capability and Pareto concepts only; no optimizer loop in v0.1.
- `adapters`: external runtime translation. Only `adapters.llama_cpp` knows llama.cpp command-line flags.
- `storage`: SQLite migrations and repositories.
- `application`: use cases consumed by both CLI and TUI.
- `cli` and `tui`: presentation and input handling only.
- `reporting`: stable JSON output helpers.

Imports point inward: UI and adapters depend on application/domain contracts, never the reverse. Application services receive runner, telemetry, and repository dependencies through constructors.

## Domain and interchange model

Pydantic models use explicit enums, timezone-aware UTC timestamps, nonnegative numeric constraints, and `extra="forbid"`. Exact model identity combines the resolved path, byte size, nanosecond modification time, and SHA-256 digest. Parsed GGUF metadata records the header version, tensor count, metadata entry count, and any safely decoded fields that v0.1 supports.

`Workload` records hard use requirements such as context, prompt sizes, generation lengths, concurrency, and cache behavior. `UserPreference` selects among viable trade-offs and never rewrites workload requirements. `CanonicalConfig` represents runtime-independent settings; the llama.cpp adapter alone translates them to flags.

Trial records snapshot model, hardware, environment, runtime, workload, canonical and native configuration, benchmark identity, repetitions, metrics, telemetry, lifecycle status, and a typed failure. JSON Schemas are generated from the authoritative Python models and checked into `schemas/`; a test detects drift.

## Process and failure model

Every benchmark invocation runs as an isolated child process. The executor captures bounded stdout and stderr, enforces a timeout, terminates the process tree as safely as the platform permits, and returns structured process evidence. Adapters classify outcomes without matching user-controlled paths as shell text.

The fake runner launches a Python child module and supports deterministic modes for success, faster, slower, GPU OOM, system OOM, shared-memory spill, crash, hang/timeout, malformed output, and high variance. Production adapters never synthesize benchmark values. The llama.cpp skeleton builds argument arrays for `llama-bench` and `llama-server`; it does not require either binary to exist for command-construction tests.

## Persistence and recovery

SQLite uses WAL mode, foreign keys, a busy timeout, and ordered migrations stored as package resources. A schema-version table records applied migrations. Experiments and trials form the durable journal. The orchestrator writes a trial before launch, marks it running, then stores success or a classified failure in one transaction. Recovery finds trials left running after a process crash and marks them failed with recovery evidence rather than silently rerunning them.

## User surfaces

`autotune doctor` reports detected OS, Python, optional NVIDIA telemetry availability, and configured llama.cpp binaries without claiming unsupported hardware coverage. `autotune inspect <model>` validates a local path, hashes the exact artifact, and parses the minimal GGUF header. The TUI displays the requested five sections and routes its diagnostic button through the same application service used by the CLI.

## Verification strategy

Fast feedback uses focused pytest tests, Ruff, and mypy. The final gate builds the wheel and source distribution, installs the wheel into a clean environment, exercises the CLI, runs Textual through its headless pilot, executes fake success and failure processes, validates checked-in schemas, migrates and reopens SQLite, and audits every brief item in `docs/implementation-status.md`. Real llama.cpp, GPU stress, NVML hardware readings, and an interactive terminal screenshot remain explicitly labeled limitations unless available without new approval.
