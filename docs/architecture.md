# Architecture

Local AI AutoTuner separates product concepts from runtime flags and presentation frameworks.
The current milestone implements both a deterministic fake diagnostic and one explicit real
llama.cpp Trial 0 baseline. It does not implement configuration search.

## Dependency direction

```text
Typer CLI                         Textual TUI
   |                                  |
   +---- inspection composition ------+
   |                                  |
   +---- real baseline factory --------+
                  |
          ApplicationService
           /       |        \
          /        |         \
SQLite journal  identities   RunnerAdapter
                               /       \
                       isolated fake   llama.cpp
                                         |
                               SubprocessExecutor
                                         |
                          llama-bench JSON + telemetry
```

Dependencies point toward domain and application contracts. Domain modules import no UI,
process, adapter, or storage code. CLI and TUI handlers format inputs and outputs, then call
the same baseline factory and `ApplicationService`. The llama.cpp package alone owns runtime
discovery, command syntax, native JSON parsing, and failure translation.

## Package map

| Package | Responsibility |
| --- | --- |
| `domain` | Immutable identities, workload and preference, canonical configuration, capabilities, telemetry, trial lifecycle, metrics, and failures. |
| `identity` | Exact artifact and executable hashing, bounded GGUF metadata parsing, and physical host detection. |
| `experiments` | Runner protocol, bounded child-process execution, and concurrent low-overhead telemetry capture. |
| `adapters.fake` | Deterministic child process for safe development and the explicitly fake TUI demo. |
| `adapters.llama_cpp` | Explicit standalone-runtime discovery, strict versioned `llama-bench` JSON parsing, supervised native baseline execution, and capability translation. |
| `telemetry` | Provider protocol, NVML bridge, null provider, and Windows composition seam for a future DXGI provider. |
| `storage` | Ordered SQLite migrations and the persistent trial journal. |
| `application` | Doctor, model inspection, exact Trial 0 composition, and journaled diagnostic use cases shared by every UI. |
| `reporting` | Deterministic JSON Schema generation. |
| `cli` / `tui` | Presentation only. |
| `optimization` | Reserved package boundary. v0.1 contains no search loop. |

## Domain contracts

All interchange models derive from a frozen Pydantic base with unknown fields forbidden. This makes accidental schema changes visible. The main snapshots are:

- `ModelArtifactIdentity`: resolved path, size, nanosecond modification time, SHA-256, and parsed GGUF metadata.
- `PhysicalHardware`: CPU, RAM, and zero or more GPU devices.
- `EnvironmentIdentity`: OS, Python, optional driver, exact runtime, and backend build facts.
- `Workload`: required context, representative prompt and generation sizes, concurrency, and cache behavior.
- `UserPreference`: balanced, throughput, lowest latency, or low memory. It does not alter workload requirements.
- `CanonicalConfig`: runtime-independent settings. `None` preserves native automatic/default behavior.
- `CapabilityManifest`: versioned adapter features and structured tunable metadata.
- `TrialRecord`: one immutable attempted configuration with identities, workload, preference, native and canonical configuration, repetitions, measurements, resources, telemetry, bounded process evidence, timestamps, lifecycle state, and classified failure.

The checked-in files under `schemas/` are generated from these models. A drift test compares the files byte-for-data with fresh model schemas.

## Baselines and future optimization

Sequence number 0 is the baseline and must set `is_baseline`. A default `CanonicalConfig` leaves every optional setting at `None`, so the runtime keeps native automatic behavior. AutoTuner must later compare candidates against this Trial 0 and may conclude that AUTO is best, a candidate is better, no meaningful difference exists, or a trade-off changed.

The future search layer must apply hard workload and resource constraints first, exploit known parameter structure, refine with Optuna TPE, and retain a Pareto set. It must not collapse all results into one arbitrary weighted score. None of that search behavior belongs to v0.1.

## Process isolation and untrusted data

`SubprocessExecutor` calls `asyncio.create_subprocess_exec` with an argument tuple. It never uses a shell. It starts a new process group, captures stdout and stderr with byte limits, enforces a deadline, and terminates the process group on timeout or output overflow. Cancellation follows the same cleanup path. Post-exit pipe draining is bounded so a descendant retaining inherited handles cannot hang the watchdog. Model paths stay single arguments even when they contain spaces or shell metacharacters.

The fake adapter invokes `python -m local_ai_autotuner.adapters.fake.process`. Its deterministic modes cover normal, faster, slower, GPU OOM, system OOM, shared-memory spill, crash, hang, timeout, malformed output, and high variance. Fake metrics exist only inside this adapter.

The llama.cpp adapter launches one supervised `llama-bench` JSON command. It keeps the
runtime's native warmup, requests at least three native repetitions, and fixes only the
selected workload's prompt and generation sizes. The strict parser requires one matching
prompt row and one matching generation row, pairs native samples by repetition index, uses
the medians as canonical metrics, and preserves all native rows. Incompatible schemas fail
structurally. TTFT remains unavailable because this benchmark does not measure it.

## Persistence and recovery

SQLite runs with foreign keys, WAL journaling, and a busy timeout. Ordered SQL resources under `storage/migrations/` create the schema, and `schema_migrations` records every applied version. Each migration and its version marker commit atomically; a failed migration rolls back all of its schema changes. Applying migrations twice is safe.

The application writes a complete pending record before it launches a runner, transitions it
to running, then writes a terminal success, failure, or invalidation with bounded child-process
and telemetry evidence. Cancellation terminalizes the journal before propagating to the UI.
The repository prevents terminal updates from rewriting immutable trial history and checks JSON
snapshots against relational identity and status columns. If the host process dies, the record
remains running. On the next startup, `recover_interrupted` marks it `FAILED` with
`PROCESS_CRASH` and recovery evidence. It never silently reruns an interrupted configuration.

## Telemetry

`TelemetryProvider` normalizes samples independently of any optimizer or UI.
`NvmlTelemetryProvider` lazily initializes NVIDIA's NVML API, exposes availability rather than
assuming a device exists, identifies GPU hardware, and records per-device VRAM, utilization,
temperature, power, and optional graphics/memory clocks. Real execution samples concurrently
at a bounded interval and stores peak/summary evidence. `WindowsTelemetryProvider` delegates
to a provider and declares a future DXGI seam; it does not claim DXGI or shared-memory support.

## Real Trial 0 composition

`BaselineConfiguration` requires an exact GGUF path and explicit standalone llama.cpp
directory. Discovery requires `llama-bench`, accepts `llama-server` only as optional probe
evidence, and never searches application-bundled runtimes or downloads files. The composition
hashes the model and benchmark executable, detects CPU/RAM/GPU identity, selects only
`short-chat-baseline-v1`, creates an all-`AUTO` `CanonicalConfig`, records empty AutoTuner
overrides, and fixes sequence number 0.

Typer requires `--execute` before it creates this composition. Textual requires both paths and
an explicit confirmation checkbox, then runs the same composition in a cancellable worker.
Both surfaces label the result `REAL LLAMA.CPP BASELINE`; the original fake runner stays under
`FAKE DIAGNOSTIC` and cannot supply the real panel's values.

## Structured logs

`configure_logging` installs a JSON formatter. Application events include stable fields such as `event`, `trial_id`, and `status`. Expected user errors become explicit CLI or UI messages. Unexpected exceptions reach structured logs with traceback text.

## Current limitations

- A real benchmark still requires user-supplied standalone llama.cpp and GGUF assets. No live
  real-runtime proof exists on this host yet; subprocess fixtures are integration evidence only.
- Current `llama-bench` allocates context per row from prompt, generation, and depth inputs. The
  fixed workload's 4,096-token capacity requirement is persisted but is not an independently
  applied flag in the selected 512-token prefill/128-token decode protocol.
- `llama-server` lifecycle, readiness probing, request generation, TTFT measurement, and cleanup remain future work.
- NVML code is unit-tested through an injected backend; live GPU evidence depends on the host.
- The Windows process watchdog uses `taskkill.exe` for process-tree termination. If an untrusted parent exits before cleanup, tree discovery is best-effort; bounded pipe draining still prevents a retained handle from hanging AutoTuner. The POSIX process-group branch has not been exercised on Linux in this milestone.
- GGUF inspection reads the standard header and selected scalar metadata. It bounds strings, arrays, entry counts, and total metadata scan size; it does not expose every GGUF key.
- The real TUI displays status at trial granularity. It does not yet stream each telemetry sample
  while the benchmark is running; the terminal result includes the captured summary.
