# Local AI AutoTuner

Local AI AutoTuner is an open-source foundation for workload-aware local LLM inference diagnostics and configuration experiments. It compares tested configurations with a runtime's native automatic behavior for one exact model, machine, runtime, and workload.

> **Project status:** pre-alpha. The CLI and TUI can run one explicit,
> resource-consuming llama.cpp Trial 0 baseline. They do not search for or recommend
> optimized settings.

## Why this project exists

Runtime defaults are often good, and a manual setting that improves throughput may consume more memory or hurt latency. AutoTuner treats native `AUTO` behavior as Trial 0, records failures as evidence, and preserves viable trade-offs for the user instead of forcing every result into one weighted score.

## v0.1 scope

- GGUF-first model inspection and identity
- Windows 11, NVIDIA, and direct llama.cpp architecture
- Runtime-independent canonical configurations
- Isolated child-process runners with watchdog handling
- Persistent SQLite experiment and trial journal
- One fixed short-chat llama.cpp baseline with native automatic settings
- Supervised `llama-bench` plus loopback `llama-server` validation in one Trial 0
- Windows DXGI/D3DKMT target-process local and non-local memory-budget telemetry
- Deterministic fake runner for safe development
- Shared application services for Typer CLI and Textual TUI
- Stable JSON Schema interchange artifacts

See [the architecture](docs/architecture.md) and [current implementation status](docs/implementation-status.md) for exact coverage and limitations.

## Installation for contributors

Local AI AutoTuner requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```powershell
git clone <repository-url>
cd local-ai-autotuner
uv sync
```

Optional NVIDIA telemetry uses NVML:

```powershell
uv sync --extra nvidia
```

## Usage

```powershell
uv run autotune --help
uv run autotune doctor
uv run autotune doctor --llama-dir C:\llama.cpp\build\bin\Release --json
uv run autotune inspect C:\models\model.gguf
uv run python -m local_ai_autotuner.tui.app
```

The inspect command reads a local artifact. AutoTuner never downloads models or runtimes.

The real baseline requires a user-supplied GGUF file, an explicit standalone llama.cpp
directory containing both `llama-bench` and `llama-server`, and the `--execute` opt-in flag:

```powershell
uv run autotune baseline C:\models\model.gguf `
  --llama-dir C:\llama.cpp\build\bin\Release `
  --repetitions 5 `
  --database .\baseline.db `
  --execute
```

This command loads the model twice across two bounded phases and consumes CPU, GPU, and RAM.
`llama-bench` provides native prefill/decode repetitions. A supervised loopback-only
`llama-server` then applies the required context and streams one representative request to
validate workload fit and measure request-boundary TTFT. It reads `/props` to confirm the
reported per-slot context, uses `/tokenize` to construct the exact prompt-token count, and asks
the authenticated ephemeral loopback endpoint for the full generation with EOS suppression. On
Windows, DXGI discovers adapter identity/capacity while D3DKMT queries local and non-local
budgets and usage for the supervised llama child PID; optional NVML adds utilization,
temperature, power, and clocks. The result remains one persisted Trial 0 with llama.cpp's
native automatic settings. It performs no tuning or search. Omit `--execute` to confirm that
the safety refusal is working. Add `--json` to emit the complete persisted trial record.

Shared-memory spill is never inferred from a single counter. AutoTuner emits
`PROBABLE_SHARED_MEMORY_SPILL` only when local-memory pressure, non-local growth, and a severe
server-versus-benchmark decode slowdown all agree. Raw observations remain separate from that
derived diagnosis.

## Development

```powershell
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
uv run python -m build
```

Read [the development guide](docs/development.md) before changing domain models, schemas, adapters, or migrations.

## Roadmap boundaries

The v0.1 foundation excludes community databases, plugin marketplaces, desktop GUI frameworks, model downloads, multimodal tuning, AMD support, other runtime adapters, and an LLM agent in the optimization loop.

## Contributing

Issues and pull requests are welcome once the public repository is published. Keep changes typed, tested, scoped to the documented architecture, and safe for untrusted model paths and runtime output.

## License

Local AI AutoTuner is licensed under the [Apache License 2.0](LICENSE).
