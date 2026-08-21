# llama-bench Interface Evidence

Last inspected: 2026-08-21

This ledger separates upstream facts, local observations, AutoTuner decisions, and unverified runtime claims. The linked upstream `master` files can change; a supplied binary's own probe and benchmark output remain authoritative for a real trial.

## Upstream source facts

The official [llama-bench README](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) documents five stdout formats: CSV, JSON, JSONL, Markdown, and SQL. It defines prompt processing (`pp`), token generation (`tg`), and combined prompt/generation (`pg`) tests. `-r` controls repetitions; JSON includes individual `samples_ns` and `samples_ts`. The benchmark excludes tokenization and sampling time, so its output cannot support TTFT.

The official [llama-bench source](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/llama-bench.cpp) currently advertises:

- `--output <csv|json|jsonl|md|sql>` and a separate stderr format;
- `--list-devices` for backend/device observations;
- a default native warmup, disabled only by `--no-warmup`;
- five default repetitions;
- native defaults including automatic devices, automatic flash attention and load mode, and `n_gpu_layers=-1`.

The official JSON example identifies build commit `8cf427ff`, build number `5163`, CPU/GPU/backend, model file/type/size/parameter count, batch/thread/offload/cache/load fields, prompt or generation token counts, timestamp, average and standard-deviation timing/throughput, and individual samples. AutoTuner preserves these native rows as debugging evidence.

The current source constructs each benchmark row's context as
`n_prompt + n_gen + n_depth`; its normal test options expose prompt, generation, and depth,
but no independent context-size flag for this protocol. A prompt-only row and a
generation-only row therefore use different native context allocations unless depth is used.

## Local observations

At the start of this milestone:

- `AUTOTUNE_LLAMA_BENCH` and `AUTOTUNE_LLAMA_SERVER` were unset;
- neither `llama-bench` nor `llama-server` was available on `PATH`;
- no large model or runtime was downloaded or modified;
- the existing foundation passed 80 tests, Ruff, and strict mypy before edits.

The final pre-package recheck found the same state: both environment variables remain unset;
`Get-Command` found no `llama-bench` or `llama-server`; the repository contains no GGUF or
llama.cpp executable; and the common standalone locations `C:\llama.cpp`,
`C:\Dev\llama.cpp`, and `C:\Users\drago\llama.cpp` do not exist. No current standalone
binary has therefore been probed on this host. Build identity remains unavailable until a
real benchmark emits `build_commit` and `build_number`.

The measurement-gap implementation has separate live host evidence for the standard-library
DXGI/D3DKMT bridge. It enumerated the NVIDIA GeForce RTX 3080 (LUID
`00000000:00010A25`) with 10,539,237,376 bytes of physical dedicated memory. A target-process
query of accessible Brave PID 37852 returned a 9,733,931,008-byte local budget with
109,064,192 bytes used and a 16,253,683,712-byte non-local budget with 880,640 bytes used.
The same path could query the current Python PID; a protected game PID was explicitly rejected
with access denied. These values prove adapter-LUID and target-process ABI behavior, not a real
Trial 0 or a spill event. A separate CPU-only child returned `STATUS_INVALID_PARAMETER` before
registering GPU state; the bounded sampler records and retries that transient condition so a
later CUDA/WDDM allocation can become observable.

## AutoTuner decisions

AutoTuner requests JSON because one process returns both required rows and all native samples atomically. JSONL remains unnecessary for this fixed two-row baseline. One invocation also avoids per-repetition model reload noise and retains llama-bench's own warmup protocol.

Parser schema `llama-bench-json-v1` requires one prompt-only row and one generation-only row matching the workload. It requires build/model identity, token counts, timing aggregates, and native sample arrays. It preserves unfamiliar optional fields without interpreting them. It rejects malformed JSON, incompatible roots or required-field types, ambiguous rows, identity disagreement, and repetition-count changes.

AutoTuner pairs prompt and generation samples by native repetition index. It persists each pair
as `PerformanceMetrics`, uses medians as the canonical aggregate, records
mean/median/IQR/min/max, and flags relative IQR above 10 percent. It does not estimate TTFT from
`llama-bench`; the complementary server phase measures request-boundary TTFT. On Windows, DXGI
supplies adapter identity/capacity and D3DKMT supplies separately sourced local and non-local
observations for the supervised child PID.

The real adapter requests the fixed `short-chat-baseline-v1` workload with prompt length 512,
generation length 128, required context 4,096, concurrency 1, and at least three repetitions.
It retains native warmup and automatic/default runtime behavior, records no AutoTuner overrides,
and journals sequence 0 before launch. The CLI and TUI both call this same application and
SQLite composition.

The 4,096-token value is not a claim that either native microbenchmark row allocated 4,096
tokens. The persisted native rows expose the actual prompt, generation, and optional depth
inputs. AutoTuner instead starts `llama-server` with the required per-slot context, verifies the
reported value through `/props`, uses `/tokenize` to build the exact prompt count, streams the
full requested generation with `ignore_eos`, validates returned usage, and records that phase
independently. This keeps the upstream benchmark constraint visible without leaving workload
capacity or token counts untested.

## Evidence status

| Claim | Evidence | State |
| --- | --- | --- |
| Current upstream supports structured JSON | Official README and source links above | Confirmed upstream |
| Parser ingests the documented b5163 output | `tests/fixtures/llama_bench/b5163-json.json`; 9 parser tests | Confirmed fixture |
| Explicit directory probing uses the process supervisor | Discovery tests inspect bounded `ProcessRequest` arguments | Confirmed test |
| Real adapter uses the existing supervisor only | Integration wrapper covers success, nonzero exit, OOM, timeout, partial/overflow output, instability, cancellation, and child cleanup | Confirmed test |
| Native repetition and aggregate persistence | Application-to-adapter-to-SQLite round trip retains paired samples, median metrics, distributions, native rows, telemetry, and process evidence | Confirmed test |
| Supervised server context and TTFT phase | Loopback HTTP/SSE tests cover bind-collision retry, authenticated measurement, `/props`, `/tokenize`, exact generation, delayed first content, context success/failure, malformed streams, crash, bounded shutdown, timeout, cancellation including teardown, and child-tree cleanup | Confirmed test |
| DXGI/D3DKMT local/non-local memory telemetry | ABI-focused unit tests plus a live Windows target-PID query of the local RTX 3080 adapter | Confirmed test and live host |
| Spill diagnosis is conservative | Unit tests require same-PID/same-LUID server-phase local pressure, non-local growth from the initial sample, and decode slowdown; missing/ambiguous evidence yields no diagnosis | Confirmed test |
| Fake and real UI paths remain distinct | CLI and Textual Pilot tests cover phase labels, confirmation, running, cancellation, context, TTFT, telemetry, and failures | Confirmed test |
| This host can execute a selected llama.cpp build | No binary configured or on `PATH` | Blocked external proof |
| This host can produce a real Trial 0 | No supplied standalone binary/GGUF pair yet | Blocked external proof |

## Final verification evidence

- Ruff format and lint pass.
- Strict mypy passes across 49 source files.
- All 169 tests pass, including generated-schema drift coverage, and `uv lock --check`
  resolves the locked 38-package environment.
- `uv build` produces `local_ai_autotuner-0.1.0.dev0.tar.gz` and
  `local_ai_autotuner-0.1.0.dev0-py3-none-any.whl`.
- A clean offline Python 3.11.15 environment installs that wheel; version import, the packaged
  migration, and all seven packaged schemas pass. Installed help, source doctor, baseline refusal,
  and headless TUI coverage pass.
- The source TUI launches in a real Windows terminal and exits 0 with `Ctrl+Q`.
- Final process inspection reports zero `llama-bench`, `llama-server`, or Python fixture
  processes. Source audit reports no search implementation, alternate runtime integration,
  download code, or `shell=True` path.

## Exact live-run procedure

Once a standalone runtime and model are supplied, probe first:

```powershell
uv run autotune doctor --llama-dir C:\llama.cpp\build\bin\Release --json
```

Then opt in to one persisted real baseline:

```powershell
uv run autotune baseline C:\models\model.gguf `
  --llama-dir C:\llama.cpp\build\bin\Release `
  --repetitions 5 `
  --database .\baseline.db `
  --execute `
  --json
```

The live evidence record must include both selected executable paths, the benchmark executable
hash and structured build fields, exact GGUF hash, fixed workload, benchmark argument array and
native samples/aggregates, server argument array, applied/validated context, external TTFT
timestamps, native timings, DXGI/NVML samples and sources, spill observations/diagnosis,
warnings, both process records, database path, and a post-run orphan check. Fixture results do
not satisfy this gate.
