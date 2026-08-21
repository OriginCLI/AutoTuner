# Windows Memory and llama-server Measurement Design

## Scope and starting point

This milestone closes the two measurement gaps documented after the real llama.cpp Trial 0
foundation. It adds Windows DXGI/WDDM process memory-budget observations and one supervised
llama-server validation request. It does not add configuration search, optimization, downloads,
or another trial format. The existing application service remains the journal boundary;
`LlamaCppAdapter` remains the runtime owner; `SubprocessExecutor` remains the process-lifecycle
owner; CLI and TUI remain presentation layers.

## Windows telemetry decision

Microsoft documents `IDXGIAdapter3::QueryVideoMemoryInfo` as the calling application's process
view. That is useful as an ABI probe but cannot measure a separately supervised llama child from
the AutoTuner parent. `D3DKMTQueryVideoMemoryInfo` instead accepts a target process handle plus an
adapter handle and returns that process's local or non-local budget, current usage, reservation,
and available reservation. `DXGI_ADAPTER_DESC1` supplies physical capacity, identity, and adapter
LUID for opening the corresponding D3DKMT adapter. Three approaches were considered:

1. **Small stdlib ctypes DXGI plus D3DKMT bridge (selected).** Bind only DXGI adapter
   enumeration/description and calling-process ABI probe methods, then open each adapter LUID
   through `D3DKMTOpenAdapterFromLuid` and query the supervised target PID with
   `D3DKMTQueryVideoMemoryInfo`. The narrow API is injectable behind a protocol, keeps production
   values authoritative, adds no runtime dependency, and remains hardware-independent in tests.
2. **A Python COM package.** This reduces handwritten vtable code but adds a Windows-only package
   and still requires precise interface declarations. The current narrow surface does not justify
   that packaging cost.
3. **A native helper.** This gives compiler-checked Windows headers but creates a second build and
   packaging path. It remains the fallback only if live ctypes validation exposes an ABI problem.

The backend returns one typed reading per hardware adapter, including LUID, vendor/device IDs,
physical capacity, target PID, and both memory-segment structures. The provider converts each
reading to the normalized telemetry model and labels the target-process scope and benchmark or
server-request phase. `WindowsTelemetryProvider` samples NVML and DXGI/D3DKMT independently and
merges only readings with an unambiguous adapter match; mismatches remain explicit and never
silently correlate two devices. NVML remains the authority for NVIDIA utilization, temperature,
power, clocks, and NVIDIA memory. D3DKMT remains the authority for the child process's Windows
local/non-local budgets, usage, and reservations. Blocking driver calls run in worker threads so
they cannot inflate the request loop's TTFT boundary.

## Spill diagnosis

Spill is a derived diagnosis, never a raw metric. A typed result preserves observed facts and an
optional `PROBABLE_SHARED_MEMORY_SPILL` classification. The conservative classifier requires all
three signals within same-PID, same-LUID server-request samples: local usage reaches a documented
fraction of local budget, non-local usage rises from its initial observation by a meaningful
absolute amount, and observed server decode throughput collapses relative to the llama-bench
decode baseline. Benchmark-phase, calling-process, mixed-PID, or missing metrics produce an
explicit insufficient-evidence result. Thresholds and the exact compared values are persisted so
later search work can audit the decision.

## llama-server lifecycle and protocol

The existing executor gains a managed-process context rather than a competing supervisor. It owns
the same shell-free spawn, bounded stdout/stderr drains, timeout/cancellation cleanup, process-tree
termination, and final `ProcessResult`. `LlamaCppAdapter` starts the server on `127.0.0.1` using an
ephemeral port plus a per-run random API key, polls `/health` until ready while also checking child
liveness, retries recognized bind collisions with a fresh port/key, performs one bounded streaming
request, then always closes the managed child. Shutdown exposes a strict caller-facing deadline;
the existing supervisor continues finite tree-kill/reap cleanup if that deadline is exceeded.

The request uses llama-server's OpenAI-compatible completion streaming route. A small asyncio HTTP
client accepts loopback HTTP only, supplies authentication to every request and requires it on the
non-public measurement endpoints, bounds headers/body/event size,
handles fixed or chunked bodies, and parses SSE `data:` events. Before measurement, `/props`
confirms the reported per-slot context and `/tokenize` builds an exact-length representative
prompt. The completion uses `ignore_eos` and requires the requested generated-token count. The
dispatch timestamp is taken immediately before request bytes are sent; TTFT ends at the first event
containing generated text. Post-TTFT wall-clock throughput uses the remaining generated tokens, not
the full generation count. The final usage/timings event supplies native prompt/decode facts when
present and remains separately labeled. Malformed events, HTTP errors, context errors, timeout,
and server exit receive explicit failure classifications.

## Canonical result composition

Trial 0 remains one `TrialRecord`. It gains structured phase evidence: llama-bench measurements,
one server workload validation record, spill diagnosis, and multiple process-evidence entries while
retaining the existing primary process field for compatibility. Server evidence records requested
and applied context, readiness duration, success, request timing boundaries, individual streamed
measurements, native timing, token counts, and failure text. Telemetry samples from both phases are
combined into one `ResourceUsage`; phase labels preserve their origin.

SQLite continues to persist the authoritative Pydantic JSON snapshot, so no competing table or
journal is introduced. Generated JSON Schema is refreshed. CLI JSON naturally exposes the new
typed evidence; human CLI and TUI render the required phase status, context, TTFT, memory, RAM,
temperature, warnings, and explicit unavailable labels.

## Error handling and verification

DXGI/D3DKMT unavailability, target-process access failure, and ambiguous adapter matching degrade
only Windows memory fields; they do not erase valid NVML observations. Server startup, readiness,
request, and shutdown each have distinct bounds. Cancellation always propagates after tree cleanup.
Fixtures exercise the actual SSE parser and real supervisor with a deterministic local child server.

Focused red-green tests precede every production change. The final gate is Ruff formatting/lint,
strict mypy, full pytest, schema drift, package build, CLI/TUI checks, live DXGI sampling, and an
orphan-process audit. A live llama-server result requires user-supplied llama.cpp and GGUF assets;
fixture evidence never substitutes for that gate.

## Primary interface evidence

- [Microsoft QueryVideoMemoryInfo](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo)
- [Microsoft D3DKMTQueryVideoMemoryInfo](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmthk/nf-d3dkmthk-d3dkmtqueryvideomemoryinfo)
- [Microsoft D3DKMT_QUERYVIDEOMEMORYINFO](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmthk/ns-d3dkmthk-_d3dkmt_queryvideomemoryinfo)
- [Microsoft D3DKMTOpenAdapterFromLuid](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmthk/nf-d3dkmthk-d3dkmtopenadapterfromluid)
- [Microsoft DXGI_ADAPTER_DESC1](https://learn.microsoft.com/en-us/windows/win32/api/dxgi/ns-dxgi-dxgi_adapter_desc1)
- [llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
