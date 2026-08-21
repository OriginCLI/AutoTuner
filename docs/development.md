# Development Guide

## Prerequisites

- Python 3.11 or newer
- uv
- Windows 11 for the primary development path; Linux remains supported by the package boundaries

Clone the repository and create the locked environment:

```powershell
uv sync --all-extras
```

The NVIDIA extra installs `nvidia-ml-py`. NVML availability still depends on a compatible NVIDIA driver and device.

## Run the interfaces

```powershell
uv run autotune --help
uv run autotune doctor
uv run autotune doctor --json
uv run autotune doctor --llama-dir C:\llama.cpp\build\bin\Release --json
uv run autotune inspect C:\models\model.gguf
uv run python -m local_ai_autotuner.tui.app
```

Set direct llama.cpp executable paths for doctor output:

```powershell
$env:AUTOTUNE_LLAMA_BENCH = 'C:\llama.cpp\llama-bench.exe'
$env:AUTOTUNE_LLAMA_SERVER = 'C:\llama.cpp\llama-server.exe'
uv run autotune doctor
```

The TUI retains the original `FAKE DIAGNOSTIC` panel and adds a separate
`REAL LLAMA.CPP BASELINE` panel. The fake journal and the default real journal use the
platform user-data directory, not the repository, unless the real panel receives an explicit
database path.

## Run the real Trial 0 baseline

Supply both inputs yourself:

- an exact local GGUF file;
- a standalone llama.cpp directory that contains both `llama-bench` and `llama-server`
  (or their `.exe` variants).

AutoTuner does not bundle or download either input. Probe the runtime before launching
the model:

```powershell
uv run autotune doctor --llama-dir C:\llama.cpp\build\bin\Release
```

The probe must report `llama-bench` JSON structured-output support and discover
`llama-server`. It may also report the runtime build and devices when that llama.cpp build
exposes them.

The baseline command refuses to launch unless you pass `--execute`:

```powershell
uv run autotune baseline C:\models\model.gguf `
  --llama-dir C:\llama.cpp\build\bin\Release
```

After reviewing the warning, opt in explicitly:

```powershell
uv run autotune baseline C:\models\model.gguf `
  --llama-dir C:\llama.cpp\build\bin\Release `
  --repetitions 5 `
  --database .\baseline.db `
  --execute
```

The command runs one fixed `short-chat-baseline-v1` workload with a 4,096-token capacity
requirement, 512 prompt tokens, 128 generated tokens, concurrency 1, and llama.cpp's native
automatic settings. It records Trial 0 only; it does not optimize, search, or apply overrides.
The first phase performs at least three measured native `llama-bench` repetitions. The second
phase starts a supervised loopback-only `llama-server`, applies the required context, waits for
readiness, and streams one representative request. Both phases may stress CPU, GPU, and RAM.

Current `llama-bench` allocates context independently for each native benchmark row from that
row's prompt, generation, and depth values; it exposes no independent context-size flag for
this two-row protocol. AutoTuner does not claim that those rows allocated the required context.
Instead, the complementary server phase applies and validates the 4,096-token capacity. See
the [interface evidence](llama-bench-evidence.md).

Add `--json` for the complete `TrialRecord`. The human display separates benchmark and server
status, required-context validation, request-boundary TTFT, local and non-local WDDM memory,
RAM, temperature, and warnings. Unavailable evidence stays explicitly unavailable. The SQLite
journal retains terminal success, failure, invalidation, both process records, server/native
timings, metrics, statistics, identity, telemetry, and spill observations/diagnosis.

The TTFT boundary is exactly request dispatch to the first generated-content SSE event. Native
`llama-server` timing fields are stored separately from that external clock. The server-reported
per-slot context comes from `/props`; the exact prompt length comes from `/tokenize`; and
`ignore_eos` prevents a premature stop from masquerading as a full generation. Post-TTFT
throughput counts the generated tokens after the first content token. A probable shared-memory
spill requires corroborating target-server-PID local pressure, non-local growth from the initial
sample, and a severe server-versus-benchmark decode slowdown; no single telemetry counter is
treated as proof.

In the TUI, enter the same model and runtime paths, optionally enter a database path, check
the resource-use confirmation, and select **Run Real Baseline**. The real action stays
disabled until both paths and the confirmation are present. Its worker exposes running and
telemetry status, supports cancellation, and reports terminal metrics or classified failure
evidence without mixing in fake values.

## Quality gate

Run every command from the repository root:

```powershell
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
uv run python -m build
```

Use focused pytest paths during red-green development, then run the complete gate before reporting completion.

## JSON Schemas

Domain models are authoritative. Regenerate interchange schemas after an intentional model change:

```powershell
uv run python -m local_ai_autotuner.reporting.schema_export
uv run pytest tests/unit/domain/test_schemas.py
```

Review schema changes as public interface changes. Do not hand-edit a generated schema.

## SQLite migrations

Add migrations under `src/local_ai_autotuner/storage/migrations/` using the form `NNN_description.sql`. Never rewrite an applied migration. The repository applies files in numeric order and records each version in `schema_migrations`.

Keep migration SQL simple enough for the explicit statement loader. Add integration tests for upgrade, reopen, round trip, and recovery behavior.

## Runner adapters

Adapters implement `RunnerAdapter` and return terminal `RunOutcome` values. They receive canonical settings and translate only inside their adapter package. Every runtime invocation must:

- use an argument array;
- avoid `shell=True`;
- isolate the child process;
- bound runtime output;
- use a watchdog;
- validate structured output;
- preserve exit code and stderr evidence;
- preserve bounded argument, PID, duration, stdout, stderr, and watchdog evidence in terminal trials;
- classify failures without hiding exceptions.

Do not add fake values to a production adapter to satisfy the success model. Leave the feature incomplete with an explicit error until real measurement and telemetry evidence exist.

## Fake runner

The fake runner accepts deterministic modes through `FakeRunner(FakeMode.<MODE>)`:

| Mode | Behavior |
| --- | --- |
| `SUCCESS` | Stable baseline metrics. |
| `FASTER` / `SLOWER` | Trade-off fixtures with different throughput and VRAM. |
| `GPU_OOM` / `SYSTEM_OOM` | Classified allocation failures. |
| `MEMORY_SPILL` | Classified shared-memory spill. |
| `CRASH` | Nonzero process exit without structured output. |
| `HANG` / `TIMEOUT` | Watchdog termination with distinct classifications. |
| `MALFORMED` | Invalid JSON output. |
| `HIGH_VARIANCE` | Distinct repetition samples. |

Metrics from these modes must remain inside `adapters.fake` and clearly labeled surfaces.

## Test layout

- `tests/unit`: domain validation, safe parsing, telemetry normalization, process bounds, and logging.
- `tests/integration`: SQLite, child runner, application, CLI, and TUI paths.
- `tests/adapter_conformance`: canonical llama.cpp capability and command translation.
- `tests/factories.py`: deterministic domain snapshots used across suites.

## Scope discipline

The v0.1 milestone excludes the optimizer loop, Optuna, other runtime adapters, automatic downloads, community data, plugins, AMD support, multimodal tuning, desktop GUI frameworks, and any LLM agent in the loop. Record future work in documentation; do not create unused abstraction layers.
