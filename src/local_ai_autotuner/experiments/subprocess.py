"""Bounded, shell-free child-process execution with watchdog handling."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
from contextlib import suppress
from pathlib import Path
from time import perf_counter

from pydantic import Field

from local_ai_autotuner.domain.base import DomainModel

READ_CHUNK_BYTES = 64 * 1024
PIPE_DRAIN_TIMEOUT_SECONDS = 0.5


class ProcessRequest(DomainModel):
    """Safe child-process invocation expressed only as an argument array."""

    arguments: tuple[str, ...] = Field(min_length=1)
    timeout_seconds: float = Field(gt=0)
    max_output_bytes: int = Field(default=1024 * 1024, gt=0)
    cwd: Path | None = None


class ProcessResult(DomainModel):
    """Bounded process evidence returned by the watchdog."""

    arguments: tuple[str, ...]
    pid: int
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float = Field(ge=0)
    timed_out: bool = False
    output_limited: bool = False
    pipe_drain_timed_out: bool = False


class SubprocessExecutor:
    """Run one isolated process without a shell and bound its output and time."""

    async def run(self, request: ProcessRequest) -> ProcessResult:
        started = perf_counter()
        process = await _spawn(request)
        if process.stdout is None or process.stderr is None:
            raise RuntimeError("subprocess pipes were not created")

        output_limit_reached = asyncio.Event()
        stdout_bytes = bytearray()
        stderr_bytes = bytearray()
        stdout_task = asyncio.create_task(
            _read_bounded(
                process.stdout,
                request.max_output_bytes,
                output_limit_reached,
                stdout_bytes,
            )
        )
        stderr_task = asyncio.create_task(
            _read_bounded(
                process.stderr,
                request.max_output_bytes,
                output_limit_reached,
                stderr_bytes,
            )
        )
        wait_task = asyncio.create_task(process.wait())
        limit_task = asyncio.create_task(output_limit_reached.wait())
        timed_out = False
        pipe_drain_timed_out = False
        completed = False
        tasks = (stdout_task, stderr_task, wait_task, limit_task)
        try:
            done, _ = await asyncio.wait(
                {wait_task, limit_task},
                timeout=request.timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done and process.returncode is None:
                timed_out = True
                await _kill_process_tree(process)
            elif limit_task in done and output_limit_reached.is_set() and not wait_task.done():
                await _kill_process_tree(process)

            exit_code = process.returncode
            if exit_code is None:
                exit_code = await wait_task
            try:
                await asyncio.wait_for(
                    asyncio.gather(stdout_task, stderr_task),
                    timeout=PIPE_DRAIN_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                pipe_drain_timed_out = True
                await _kill_process_tree(process, include_exited_parent=True)
                _close_process_transport(process)
            completed = True
            return ProcessResult(
                arguments=request.arguments,
                pid=process.pid,
                exit_code=exit_code,
                stdout=bytes(stdout_bytes).decode("utf-8", errors="replace"),
                stderr=bytes(stderr_bytes).decode("utf-8", errors="replace"),
                duration_seconds=perf_counter() - started,
                timed_out=timed_out,
                output_limited=output_limit_reached.is_set(),
                pipe_drain_timed_out=pipe_drain_timed_out,
            )
        finally:
            try:
                if not completed:
                    await asyncio.shield(_kill_process_tree(process, include_exited_parent=True))
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                if not completed:
                    _close_process_transport(process)


async def _read_bounded(
    stream: asyncio.StreamReader,
    limit: int,
    limit_reached: asyncio.Event,
    kept: bytearray,
) -> None:
    while chunk := await stream.read(READ_CHUNK_BYTES):
        remaining = limit - len(kept)
        if remaining > 0:
            kept.extend(chunk[:remaining])
        if len(chunk) > remaining:
            limit_reached.set()


async def _spawn(request: ProcessRequest) -> asyncio.subprocess.Process:
    if os.name == "nt":
        return await asyncio.create_subprocess_exec(
            *request.arguments,
            cwd=request.cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    return await asyncio.create_subprocess_exec(
        *request.arguments,
        cwd=request.cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )


async def _kill_process_tree(
    process: asyncio.subprocess.Process, *, include_exited_parent: bool = False
) -> None:
    if process.returncode is not None and not include_exited_parent:
        return
    if os.name == "nt":
        try:
            killer = await asyncio.create_subprocess_exec(
                "taskkill.exe",
                "/PID",
                str(process.pid),
                "/T",
                "/F",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
        except OSError:
            pass
        if process.returncode is None:
            process.kill()
    else:
        killpg = getattr(os, "killpg", None)
        sigkill = getattr(signal, "SIGKILL", None)
        if not callable(killpg) or sigkill is None:
            raise RuntimeError("process-group termination is unavailable")
        with suppress(ProcessLookupError):
            killpg(process.pid, sigkill)
    if process.returncode is None:
        await process.wait()


def _close_process_transport(process: asyncio.subprocess.Process) -> None:
    transport = getattr(process, "_transport", None)
    if transport is not None:
        transport.close()
