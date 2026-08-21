# Implementation Status

Last updated: 2026-08-21

## Current state

The scoped foundation and opt-in real llama.cpp Trial 0 path are implemented through both the
CLI and Textual TUI. Trial 0 now combines supervised `llama-bench`, supervised loopback
`llama-server` workload/context/streaming validation, request-boundary TTFT, and Windows
DXGI/D3DKMT target-process local/non-local memory evidence in one canonical persisted record. No optimization
search was added. End-to-end live proof remains conditional on user-supplied runtime and model
assets.

## Decisions

| Decision | Rationale |
| --- | --- |
| Pydantic v2 domain models | One typed source for validation, serialization, and JSON Schema. |
| Standard-library SQLite | Explicit migrations and SQL remain sufficient for the v0.1 journal. |
| Typer and Textual | Thin CLI and TUI layers can share the same application service. |
| `asyncio.create_subprocess_exec` | Argument arrays, child isolation, async watchdogs, and no shell expansion. |
| Checked-in generated schemas | External consumers get stable artifacts; drift tests keep them synchronized. |

## Requirement ledger

| Requirement | State | Evidence |
| --- | --- | --- |
| Repository/package scaffold and Apache-2.0 license | Complete | `pyproject.toml`; `README.md`; `LICENSE`; `uv.lock`; `uv sync --all-extras` |
| Core identities, workload, preference, canonical configuration | Complete | `src/local_ai_autotuner/domain/`; `tests/unit/domain/test_models.py` |
| Capability manifest and tunable metadata | Complete | `domain/capabilities.py`; `tests/unit/domain/test_capabilities.py` |
| Trial, result, telemetry, process evidence, status, and failure structures | Complete | `domain/trials.py`; failure-taxonomy, lifecycle hygiene, chronology, and repetition tests |
| Stable JSON Schemas | Complete | Seven files under `schemas/`; schema validity and drift tests |
| SQLite migrations, persistence, journal, and recovery skeleton | Complete | Atomic migration rollback, WAL/foreign-key setup, immutable terminal updates, relational/JSON integrity, reopen, and crash-recovery tests |
| Runner protocol and isolated fake runner | Complete | `experiments/runner.py`; `experiments/subprocess.py`; argument-array, output-bound, cancellation, inherited-pipe, and child-PID tests |
| Fake success and representative failures | Complete | Success, faster, slower, GPU/system OOM, spill, crash, hang, timeout, malformed, and high-variance tests |
| llama.cpp adapter and canonical translation | Complete | `adapters/llama_cpp/adapter.py`; conformance and integration coverage for benchmark, server, and AUTO paths |
| NVIDIA and Windows memory telemetry | Complete | Injected NVML tests; ABI-focused DXGI/D3DKMT tests; live target-PID D3DKMT query of RTX 3080 local/non-local budgets and usage |
| Shared application service | Complete | Journaled success/failure, exception terminalization, doctor, executable, and inspection boundary tests |
| `autotune --help`, `doctor`, and `inspect` | Complete | Four Typer integration tests; installed-command smoke evidence pending final gate |
| Minimal Textual TUI through the application layer | Complete | Textual Pilot test verifies all requested sections and the application-service call |
| Foundational automated tests | Complete | Unit, integration, CLI/TUI, lifecycle, and adapter-conformance suites |
| Architecture and developer documentation | Complete | `README.md`; `docs/architecture.md`; `docs/development.md`; plans and this ledger |
| Final format, lint, type, test, build, CLI, TUI, fake-runner, schema, and persistence gate | Complete | Ruff and mypy clean; 80 tests pass; sdist/wheel build; clean Python 3.11 wheel install; CLI exit 0; live TUI exit 0; focused runtime tests pass |
| Deferred features remain excluded | Complete | Source audit found no Optuna/search loop, alternate runtime, AMD, multimodal, download, community, plugin, or desktop-GUI implementation |
| Exact local GGUF identity and bounded metadata parsing | Complete | `identity/gguf.py`; safe-path, header, single-handle race, and hash tests |
| Current llama-bench structured-output audit | Complete | Official upstream README/source observations in `docs/llama-bench-evidence.md`; JSON selected over JSONL for one atomic native-repetition result |
| Canonical distributions and telemetry clocks | Complete | `MetricDistribution`, `MeasurementStatistics`, schema drift coverage, optional NVML graphics/memory clocks; unsupported clocks remain unavailable |
| Versioned llama-bench JSON parser | Complete | Official b5163 two-row fixture plus 9 parser tests for native repetitions, optional/unknown evidence, malformed/partial output, incompatible shape, ambiguity, repetition mismatch, median/IQR, and instability |
| Explicit standalone llama.cpp discovery/probe | Complete | Directory-only resolver; required bench/server pair; bounded `--help`/advertised `--list-devices` probes; doctor application boundary |
| Real supervised llama-bench execution | Complete | One bounded JSON invocation, native warmup/repetitions, concurrent telemetry, cancellation cleanup, output bounds, and classified failure/invalidation paths; 36 focused tests |
| Real supervised llama-server validation | Complete | Managed lifetime, authenticated loopback measurement, three-attempt bind-collision recovery, `/props` context report, exact `/tokenize` prompt, full-generation streaming, TTFT, bounded shutdown, native timing preservation, failure taxonomy, and zero-orphan cancellation/teardown tests |
| Conservative spill diagnosis | Complete | Raw observed facts stay separate; diagnosis requires local pressure, non-local growth, and server-versus-benchmark slowdown; ambiguity produces no diagnosis |
| Exact Trial 0 identity and fixed workload composition | Complete | Exact GGUF and executable hashes, physical RAM/GPU identity, `short-chat-baseline-v1`, all-AUTO canonical configuration, empty overrides, sequence 0, and native runtime evidence |
| Real Trial 0 application and SQLite path | Complete | Shared application service journals benchmark/server outcomes, statistics, resources, native/external timings, spill evidence, both process records, failures, and cancellation terminalization |
| Explicit opt-in CLI baseline | Complete | `baseline` refuses without `--execute`, warns about resource use, supports explicit inputs, labels both phases/context/TTFT/memory, and emits human or complete JSON output |
| Real baseline Textual workflow | Complete | Separate fake/real headings, inputs, confirmation gate, cancellable worker, phase status, context validation, TTFT, telemetry/warnings, unavailable labels, and classified failures |
| Real llama.cpp live proof | Pending live assets | No standalone llama.cpp runtime or GGUF was configured or found locally; fixtures and wrapper subprocesses do not count as live proof |
| Measurement-gap source and artifact gate | Complete | 87 files formatted; Ruff clean; strict mypy clean across 49 source files; 169 tests pass; lock, sdist/wheel, offline Python 3.11 wheel, CLI safety/doctor, live TUI, target-PID telemetry, asset, and orphan gates pass |

## Real baseline acceptance map

| # | Acceptance criterion | State | Current evidence |
| --- | --- | --- | --- |
| 1 | Inspect current structured output | Complete | Official README/source audit, b5163 official fixture, and explicit no-local-binary observation in `docs/llama-bench-evidence.md` |
| 2 | Explicit runtime discovery/probe | Complete | Directory-only required bench/server resolver plus bounded help/device probes and doctor coverage |
| 3 | Existing process supervisor only | Complete | Benchmark and managed server lifetime both use `SubprocessExecutor`; runtime spawning remains centralized |
| 4 | Native output to canonical types | Complete | Strict `llama-bench-json-v1` parser returns canonical repetitions, medians, and native evidence |
| 5 | At least three repetitions | Complete | Baseline configuration and adapter enforce `>=3`; default is 5; native sample count must match |
| 6 | Individual and aggregate persistence | Complete | Application-to-adapter-to-SQLite round trip retains repetitions and measurement distributions |
| 7 | Concurrent GPU telemetry | Complete | Off-loop benchmark and server-request polling compose NVML with target-child D3DKMT; PID, phase, scope, failure, and ambiguous-correlation behavior are explicit |
| 8 | Distinct Trial 0 native baseline | Complete | Sequence 0, `is_baseline`, all-AUTO canonical config, empty overrides, native rows, and real labels |
| 9 | CLI support | Complete | Doctor probe and deliberate baseline command with phase, context, TTFT, local/non-local memory, warnings, and full JSON output |
| 10 | TUI support | Complete | Inputs, confirmation, worker/phase status, context, TTFT, telemetry/warnings, cancellation, metrics, and failures |
| 11 | Fake/real separation | Complete | Separate compositions, headings, buttons, status widgets, and tests; fake data never populates the real panel |
| 12 | Fixtures and failure tests | Complete | Benchmark and server fixtures cover valid, delayed, malformed, crash, context failure, readiness/request timeout, overflow, and cancellation paths |
| 13 | Required context validation | Complete in code/test; pending real assets | Server command applies per-slot context, `/props` confirms it, `/tokenize` builds the exact prompt, and full returned usage must fit the workload |
| 14 | Request-boundary TTFT | Complete in code/test; pending real assets | External timestamps and post-first-token throughput are preserved separately from native server timings |
| 15 | DXGI/D3DKMT local/non-local telemetry | Complete | ABI tests and live target-PID host query; PID, phase, usage scope, source identity, and correlation warnings are persisted |
| 16 | Conservative spill diagnosis | Complete in code/test; pending real stressed run | Three-signal rule and explicit no-diagnosis branches |
| 17 | Ruff, mypy, pytest, and package build | Complete | Ruff clean; mypy clean across 49 source files; 169 tests pass; current sdist/wheel build and offline Python 3.11 install pass |
| 18 | Preserve prior coverage | Complete | Full suite passes all prior tests plus new target-process telemetry/server regressions |
| 19 | Zero orphan processes | Complete | OS-level cancellation/teardown tests pass; final process inspection found no llama or fixture process |
| 20 | Status, architecture, and evidence docs | Complete | This ledger, architecture, evidence, README, and development runbook reflect the two-phase path and live-proof limit |

## Attempt log

| Time | Action | Result | Next action |
| --- | --- | --- | --- |
| 2026-08-21 | Inspected repository and local tools | Empty Git repository; Python 3.13 and uv available; project test tools absent | Create project configuration and sync dependencies |
| 2026-08-21 | Synced Python project dependencies | uv created `.venv` and installed 38 packages | Define domain behavior with failing tests |
| 2026-08-21 | Ran domain/schema red-green cycles | 15 domain tests pass; mypy clean; focused Ruff clean | Add exact GGUF artifact inspection |
| 2026-08-21 | Ran GGUF inspection red-green cycle | 6 tests pass for metadata, SHA-256, spaces, truncation, magic, version, directory, and missing path | Implement SQLite journal and recovery |
| 2026-08-21 | Implemented SQLite journal and recovery | 6 integration tests pass for WAL, migrations, reopen, lifecycle, recovery, and corrupt payloads | Add isolated fake child runner |
| 2026-08-21 | Implemented subprocess watchdog and fake modes | 12 tests pass for child isolation, bounded output, success/trade-offs/failures, and Windows timeout cleanup | Add llama.cpp and telemetry seams |
| 2026-08-21 | Implemented llama.cpp command skeleton and telemetry providers | 10 tests pass; AUTO omission and no-fabricated-measurement behavior covered | Add shared application service |
| 2026-08-21 | Implemented application, CLI, TUI, and JSON logging | Broad test run reports 59 passed; mypy reports 40 source files clean | Run final clean build and runtime gate |
| 2026-08-21 | Addressed independent code review | Added atomic migrations, immutable journal checks, process cleanup/evidence, single-handle GGUF identity, lifecycle hygiene, independent executable diagnostics, and NVML discovery handling | Rerun the complete gate |
| 2026-08-21 | Ran complete source and artifact verification | Ruff clean; mypy clean across 41 source files; 80 tests pass; lock and schema drift checks pass; sdist/wheel built; required schemas/migration/typing marker packaged | Install and exercise wheel on minimum Python |
| 2026-08-21 | Installed wheel in a clean Python 3.11.15 environment | Package, migration, and shared schema load; `autotune --help`, `doctor --json`, and `inspect` on a 24-byte safe GGUF fixture exit 0 | Launch TUI and record runtime-specific evidence |
| 2026-08-21 | Exercised runtime surfaces | Live Windows doctor found one NVML device; real Textual terminal launch exited 0; Pilot-to-application-to-child-to-SQLite and fake failure/recovery suite reports 12 passed | Foundation gate complete |
| 2026-08-21 | Audited current upstream llama-bench interfaces | Official source documents JSON/JSONL, native warmup, five default repetitions, pp/tg rows, build/backend/native fields, and individual `samples_ns`/`samples_ts`; selected one JSON invocation | Add canonical statistics and strict versioned fixtures |
| 2026-08-21 | Added canonical statistics and optional NVML clocks | 24 focused domain/telemetry/schema tests pass; generated trial schema matches; Ruff and strict mypy pass | Implement strict parser against the official fixture |
| 2026-08-21 | Implemented strict llama-bench JSON ingestion | 9 parser tests pass for two native rows, paired samples, medians, means, IQR, instability, raw evidence, and schema failures | Add explicit runtime discovery and probing |
| 2026-08-21 | Implemented explicit standalone runtime discovery/probing | Bench required, server optional, Windows/POSIX names supported, help/devices use bounded supervisor, doctor can include the probe | Run first-batch regression gate |
| 2026-08-21 | Ran real-baseline first-batch checkpoint | Ruff clean; strict mypy clean across 43 source files; 99 tests pass | Implement supervised real adapter execution and telemetry sampling |
| 2026-08-21 | Connected supervised llama-bench execution and telemetry | Success, nonzero exit, timeout, cancellation, output overflow, partial JSON, OOM, and unstable-result paths retain bounded process and resource evidence; 36 focused tests pass | Compose exact Trial 0 identity and persistence path |
| 2026-08-21 | Composed fixed Trial 0 through the application and SQLite journal | Exact model/runtime/host identity, all-AUTO config, sequence 0, statistics round trip, and cancellation terminalization pass; 38 focused tests pass | Add explicit opt-in CLI command |
| 2026-08-21 | Added the real CLI baseline and operator runbook | Eight CLI tests pass; refusal, warnings, human/JSON success, errors, and resource labels are covered | Run the second-batch regression gate |
| 2026-08-21 | Ran real-baseline second-batch checkpoint | Ruff format and lint clean; strict mypy clean across 45 source files; 117 tests pass | Replace the fake-only TUI workflow with explicit real baseline controls |
| 2026-08-21 | Added the deliberate real Textual workflow | Five Pilot tests cover fake/real separation, disabled launch, running state, telemetry summary, metrics, failure, and cancellation; live terminal launch exits 0 | Run final artifact and acceptance gates |
| 2026-08-21 | Ran real-baseline third-batch checkpoint | Ruff format and lint clean; strict mypy clean across 45 source files; 120 tests pass | Refresh architecture/evidence and run clean package verification |
| 2026-08-21 | Ran final source, schema, lock, and artifact gates | 76 files formatted; Ruff clean; strict mypy clean across 45 files; 120 tests and 3 focused schema tests pass; lock resolves 38 packages; current sdist/wheel build | Install current wheel into minimum Python and smoke installed surfaces |
| 2026-08-21 | Installed and exercised the current wheel on Python 3.11.15 | Version import, help, doctor, baseline refusal exit 2, bundled migration/seven schemas, and headless TUI pass; source live TUI exits 0 | Audit local assets, forbidden scope, and orphan processes |
| 2026-08-21 | Ran final scope, asset, and process audit | No runtime environment variables, PATH commands, workspace GGUF/runtime, forbidden search/download source, or benchmark/fixture processes found | Await explicit standalone llama.cpp directory and GGUF for live Trial 0 proof |
| 2026-08-21 | Added DXGI/WDDM telemetry | Unit tests cover ABI values, availability, provider composition, and ambiguity; live query reports RTX 3080 local/non-local budgets | Add conservative spill diagnosis |
| 2026-08-21 | Added conservative spill diagnosis | Tests require local pressure, non-local growth, and severe server-versus-benchmark slowdown; raw observations remain separate | Add managed server phase |
| 2026-08-21 | Added supervised llama-server validation | Loopback readiness/SSE request, required context, external TTFT, native timings, classified failure, cancellation, and child-tree cleanup tests pass | Integrate persistence and surfaces |
| 2026-08-21 | Integrated canonical persistence, CLI, and TUI | One Trial 0 retains benchmark/server/process/telemetry/context/TTFT/spill evidence; focused CLI/TUI and SQLite tests pass | Run final source, artifact, live, asset, and orphan gates |
| 2026-08-21 | Corrected measurement ownership after independent review | Replaced parent-process DXGI usage with target-PID D3DKMT; added PID/phase/scope filters, `/props` and exact `/tokenize` validation, full-generation enforcement, post-TTFT token accounting, authenticated endpoint checks, off-loop sampling, and cancellation-safe teardown regressions | Run final clean gate and live target-PID proof |
| 2026-08-21 | Passed the corrected measurement-gap gate | 87 files formatted; Ruff clean; mypy clean across 49 files; 165 tests; lock/build/offline Python 3.11 wheel checks; source doctor and live TUI; external GPU-process D3DKMT proof; no local llama/GGUF assets or orphan processes | Supply real llama.cpp and GGUF assets for the final live two-phase Trial 0 |
| 2026-08-21 | Closed final lifecycle and warning review | Added three-attempt bind-collision recovery with complete process evidence, a caller-facing shutdown bound plus finite supervisor waits, and refreshed post-sampling availability so D3DKMT degradation persists in CLI/TUI warnings | Rerun the complete gate |
| 2026-08-21 | Passed the post-review source gate | 87 files formatted; Ruff clean; mypy clean across 49 files; all 169 tests pass, including port-race, shutdown-bound, startup-cancellation, and late-warning regressions | Rebuild and recheck artifact/live evidence |

## Known gaps

- The real adapter is integrated through the CLI and SQLite journal, but this host has no
  configured standalone llama.cpp runtime or GGUF asset. The real-runtime acceptance gate has
  no live benchmark evidence yet.
- The Textual flow has headless Pilot coverage and a prior live terminal launch. The terminal
  result summarizes captured telemetry, but it does not stream individual samples or retain a
  screenshot artifact.
- NVML has injected-backend coverage and prior live availability evidence. The DXGI/D3DKMT bridge
  has live Windows evidence for adapter discovery and an accessible non-AutoTuner target PID.
  Protected target processes can deny the required query handle; that degrades explicitly rather
  than substituting parent or global usage.
- `llama-bench` does not expose TTFT or independently apply the required context for the selected
  rows. Those claims now come only from the separately labeled `llama-server` phase.
- No real stressed run has yet exercised the probable-spill threshold, so only the classifier
  contract—not a spill event on this host—is proven.
- Long-context 16K/32K real validation remains outside the fixed 4,096-token Trial 0 workload.
- The POSIX watchdog path and Linux packaging have no live evidence in this Windows-first milestone.
- On Windows, `taskkill.exe` process-tree discovery is best-effort after a parent has already exited; post-exit pipe draining remains bounded.

## Next action

Supply one standalone llama.cpp directory containing both executables and one local GGUF, then
run the exact command in `docs/llama-bench-evidence.md`. Record the resulting build/model
identities, benchmark samples/aggregates, server context and TTFT evidence, native timings,
DXGI/NVML telemetry, spill observations/diagnosis, both process records, SQLite path, warnings,
and zero-orphan check. Do not begin search until this live two-phase proof passes.
