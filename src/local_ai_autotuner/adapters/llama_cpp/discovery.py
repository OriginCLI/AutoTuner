"""Explicit standalone llama.cpp runtime discovery and bounded probing."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal, Protocol

from pydantic import Field

from local_ai_autotuner.adapters.llama_cpp.adapter import LlamaCppBinaries
from local_ai_autotuner.domain.base import DomainModel
from local_ai_autotuner.experiments.subprocess import (
    ProcessRequest,
    ProcessResult,
    SubprocessExecutor,
)

PlatformName = Literal["windows", "posix"]
SUPPORTED_OUTPUT_FORMATS = ("csv", "json", "jsonl", "md", "sql")
OUTPUT_FORMAT_PATTERN = re.compile(r"--output\s+<(?P<formats>[^>]+)>")


class LlamaCppRuntimeDiscoveryError(RuntimeError):
    """An explicit standalone llama.cpp directory cannot be used safely."""


class ProcessExecutor(Protocol):
    """Small injectable boundary for bounded runtime probes."""

    async def run(self, request: ProcessRequest) -> ProcessResult: ...


class LlamaCppRuntimeProbe(DomainModel):
    """Observed capabilities of one explicitly selected llama.cpp runtime."""

    directory: Path
    binaries: LlamaCppBinaries
    help_exit_code: int
    help_text: str
    supported_output_formats: tuple[str, ...]
    device_probe_attempted: bool
    device_exit_code: int | None = None
    device_output: str
    build_version: str | None = None
    build_version_note: str = Field(min_length=1)


def discover_llama_cpp_binaries(
    llama_dir: Path,
    *,
    platform_name: PlatformName | None = None,
) -> LlamaCppBinaries:
    """Resolve required binaries beneath one explicit standalone directory."""

    platform_name = platform_name or ("windows" if os.name == "nt" else "posix")
    try:
        directory = llama_dir.resolve(strict=True)
    except FileNotFoundError as exc:
        raise LlamaCppRuntimeDiscoveryError(
            f"llama.cpp directory does not exist: {llama_dir}"
        ) from exc
    if not directory.is_dir():
        raise LlamaCppRuntimeDiscoveryError(f"llama.cpp directory is not a directory: {directory}")

    suffix = ".exe" if platform_name == "windows" else ""
    bench = directory / f"llama-bench{suffix}"
    server = directory / f"llama-server{suffix}"
    if not _is_runtime_executable(bench, platform_name):
        raise LlamaCppRuntimeDiscoveryError(
            f"required llama-bench executable not found or not executable: {bench}"
        )
    return LlamaCppBinaries(
        bench=bench.resolve(),
        server=server.resolve() if _is_runtime_executable(server, platform_name) else None,
    )


async def probe_llama_cpp_runtime(
    llama_dir: Path,
    *,
    executor: ProcessExecutor | None = None,
    platform_name: PlatformName | None = None,
    timeout_seconds: float = 5,
    max_output_bytes: int = 64 * 1024,
) -> LlamaCppRuntimeProbe:
    """Probe help and advertised devices through the bounded process supervisor."""

    binaries = discover_llama_cpp_binaries(llama_dir, platform_name=platform_name)
    current_executor = executor or SubprocessExecutor()
    help_result = await current_executor.run(
        ProcessRequest(
            arguments=(str(binaries.bench), "--help"),
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_output_bytes,
            cwd=binaries.bench.parent,
        )
    )
    _require_successful_probe(help_result, "--help")
    help_text = _combined_output(help_result)
    formats = _parse_output_formats(help_text)

    device_probe_attempted = "--list-devices" in help_text
    device_exit_code: int | None = None
    device_output = ""
    if device_probe_attempted:
        device_result = await current_executor.run(
            ProcessRequest(
                arguments=(str(binaries.bench), "--list-devices"),
                timeout_seconds=timeout_seconds,
                max_output_bytes=max_output_bytes,
                cwd=binaries.bench.parent,
            )
        )
        device_exit_code = device_result.exit_code
        device_output = _combined_output(device_result)

    return LlamaCppRuntimeProbe(
        directory=binaries.bench.parent,
        binaries=binaries,
        help_exit_code=help_result.exit_code,
        help_text=help_text,
        supported_output_formats=formats,
        device_probe_attempted=device_probe_attempted,
        device_exit_code=device_exit_code,
        device_output=device_output,
        build_version=None,
        build_version_note="llama-bench exposes build identity in benchmark output",
    )


def _is_runtime_executable(path: Path, platform_name: PlatformName) -> bool:
    if not path.is_file():
        return False
    if platform_name == "windows":
        return path.suffix.lower() == ".exe"
    return os.access(path, os.X_OK)


def _require_successful_probe(result: ProcessResult, operation: str) -> None:
    if result.timed_out:
        raise LlamaCppRuntimeDiscoveryError(f"llama-bench {operation} probe timed out")
    if result.output_limited:
        raise LlamaCppRuntimeDiscoveryError(
            f"llama-bench {operation} probe exceeded its output limit"
        )
    if result.exit_code != 0:
        raise LlamaCppRuntimeDiscoveryError(
            f"llama-bench {operation} probe exited with code {result.exit_code}: "
            f"{_combined_output(result)}"
        )


def _combined_output(result: ProcessResult) -> str:
    return "\n".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())


def _parse_output_formats(help_text: str) -> tuple[str, ...]:
    match = OUTPUT_FORMAT_PATTERN.search(help_text)
    if match is None:
        return ()
    advertised = match.group("formats").split("|")
    return tuple(value for value in advertised if value in SUPPORTED_OUTPUT_FORMATS)
