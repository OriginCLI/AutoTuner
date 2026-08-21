from __future__ import annotations

from pathlib import Path

import pytest

from local_ai_autotuner.adapters.llama_cpp.discovery import (
    LlamaCppRuntimeDiscoveryError,
    discover_llama_cpp_binaries,
    probe_llama_cpp_runtime,
)
from local_ai_autotuner.experiments.subprocess import ProcessRequest, ProcessResult


class StubExecutor:
    def __init__(self) -> None:
        self.requests: list[ProcessRequest] = []

    async def run(self, request: ProcessRequest) -> ProcessResult:
        self.requests.append(request)
        if "--help" in request.arguments:
            stdout = (
                "usage: llama-bench [options]\n"
                "-o, --output <csv|json|jsonl|md|sql> output format\n"
                "--list-devices list available devices and exit\n"
            )
        else:
            stdout = "ggml_cuda: 0 = NVIDIA GeForce RTX 4090\n"
        return ProcessResult(
            arguments=request.arguments,
            pid=42,
            exit_code=0,
            stdout=stdout,
            stderr="",
            duration_seconds=0.01,
        )


def _write_runtime(directory: Path, *, platform_name: str = "windows") -> None:
    directory.mkdir(parents=True)
    suffix = ".exe" if platform_name == "windows" else ""
    (directory / f"llama-bench{suffix}").write_bytes(b"bench")
    (directory / f"llama-server{suffix}").write_bytes(b"server")


def test_discovery_resolves_required_bench_and_optional_server_in_explicit_directory(
    tmp_path: Path,
) -> None:
    runtime = tmp_path / "standalone llama cpp"
    _write_runtime(runtime)

    binaries = discover_llama_cpp_binaries(runtime, platform_name="windows")
    (runtime / "llama-server.exe").unlink()
    bench_only = discover_llama_cpp_binaries(runtime, platform_name="windows")

    assert binaries.bench == (runtime / "llama-bench.exe").resolve()
    assert binaries.server == (runtime / "llama-server.exe").resolve()
    assert bench_only.server is None


def test_discovery_supports_posix_binary_names(tmp_path: Path) -> None:
    runtime = tmp_path / "llama.cpp"
    _write_runtime(runtime, platform_name="posix")

    binaries = discover_llama_cpp_binaries(runtime, platform_name="posix")

    assert binaries.bench.name == "llama-bench"
    assert binaries.server is not None
    assert binaries.server.name == "llama-server"


@pytest.mark.parametrize("missing", ["directory", "bench"])
def test_discovery_fails_loudly_when_explicit_runtime_is_unusable(
    tmp_path: Path,
    missing: str,
) -> None:
    runtime = tmp_path / "runtime"
    if missing == "bench":
        runtime.mkdir()

    with pytest.raises(LlamaCppRuntimeDiscoveryError, match=r"llama-bench|directory"):
        discover_llama_cpp_binaries(runtime, platform_name="windows")


@pytest.mark.asyncio
async def test_probe_uses_bounded_supervisor_and_records_formats_and_devices(
    tmp_path: Path,
) -> None:
    runtime = tmp_path / "runtime with spaces"
    _write_runtime(runtime)
    executor = StubExecutor()

    probe = await probe_llama_cpp_runtime(
        runtime,
        executor=executor,
        platform_name="windows",
        timeout_seconds=3,
        max_output_bytes=8_192,
    )

    assert probe.directory == runtime.resolve()
    assert probe.binaries.bench == (runtime / "llama-bench.exe").resolve()
    assert probe.supported_output_formats == ("csv", "json", "jsonl", "md", "sql")
    assert probe.device_probe_attempted
    assert probe.device_exit_code == 0
    assert "RTX 4090" in probe.device_output
    assert probe.build_version is None
    assert "benchmark output" in probe.build_version_note
    assert [request.arguments[1] for request in executor.requests] == ["--help", "--list-devices"]
    assert all(request.timeout_seconds == 3 for request in executor.requests)
    assert all(request.max_output_bytes == 8_192 for request in executor.requests)


@pytest.mark.asyncio
async def test_probe_skips_device_command_when_selected_build_does_not_advertise_it(
    tmp_path: Path,
) -> None:
    class HelpOnlyExecutor(StubExecutor):
        async def run(self, request: ProcessRequest) -> ProcessResult:
            result = await super().run(request)
            return result.model_copy(update={"stdout": "-o, --output <json|jsonl> output format\n"})

    runtime = tmp_path / "runtime"
    _write_runtime(runtime)
    executor = HelpOnlyExecutor()

    probe = await probe_llama_cpp_runtime(
        runtime,
        executor=executor,
        platform_name="windows",
    )

    assert not probe.device_probe_attempted
    assert probe.device_exit_code is None
    assert probe.device_output == ""
    assert len(executor.requests) == 1
