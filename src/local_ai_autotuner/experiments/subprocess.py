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
PROCESS_TREE_KILL_TIMEOUT_SECONDS = 5.0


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

    async def start(self, request: ProcessRequest) -> ManagedProcess:
        """Start one supervised child whose caller controls the normal stop point."""

        return ManagedProcess(request=request, process=await _spawn(request))

    async def run(self, request: ProcessRequest) -> ProcessResult:
        """Run one supervised child until exit or a configured safety bound."""

        managed = await self.start(request)
        return await managed.wait()


class ManagedProcess:
    """One long-running child owned by the existing subprocess supervisor."""

    def __init__(
        self,
        *,
        request: ProcessRequest,
        process: asyncio.subprocess.Process,
    ) -> None:
        if process.stdout is None or process.stderr is None:
            raise RuntimeError("subprocess pipes were not created")
        self._request = request
        self._process = process
        self._started = perf_counter()
        self._output_limit_reached = asyncio.Event()
        self._stdout_bytes = bytearray()
        self._stderr_bytes = bytearray()
        self._timed_out = False
        self._pipe_drain_timed_out = False
        self._result: ProcessResult | None = None
        self._termination_lock = asyncio.Lock()
        self._finalize_lock = asyncio.Lock()
        self._stdout_task = asyncio.create_task(
            _read_bounded(
                process.stdout,
                request.max_output_bytes,
                self._output_limit_reached,
                self._stdout_bytes,
            )
        )
        self._stderr_task = asyncio.create_task(
            _read_bounded(
                process.stderr,
                request.max_output_bytes,
                self._output_limit_reached,
                self._stderr_bytes,
            )
        )
        self._wait_task = asyncio.create_task(process.wait())
        self._limit_task = asyncio.create_task(self._output_limit_reached.wait())
        self._watch_task = asyncio.create_task(self._watch_lifecycle())

    @property
    def pid(self) -> int:
        return self._process.pid

    @property
    def running(self) -> bool:
        return self._process.returncode is None

    @property
    def returncode(self) -> int | None:
        return self._process.returncode

    async def wait(self) -> ProcessResult:
        """Wait for natural exit or a supervisor safety bound."""

        try:
            await self._watch_task
            return await self._finalize()
        except asyncio.CancelledError:
            await asyncio.shield(self.terminate())
            raise

    async def terminate(self) -> ProcessResult:
        """Stop the complete child tree and return bounded final evidence."""

        cleanup = asyncio.create_task(self._terminate())
        try:
            return await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await asyncio.shield(cleanup)
            raise

    async def _terminate(self) -> ProcessResult:
        await self._stop_process()
        await self._watch_task
        return await self._finalize()

    async def _watch_lifecycle(self) -> None:
        done, _ = await asyncio.wait(
            {self._wait_task, self._limit_task},
            timeout=self._request.timeout_seconds,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not done and self.running:
            self._timed_out = True
            await self._stop_process()
        elif (
            self._limit_task in done
            and self._output_limit_reached.is_set()
            and not self._wait_task.done()
        ):
            await self._stop_process()
        if not self._wait_task.done() and self._process.returncode is None:
            try:
                await asyncio.wait_for(
                    asyncio.shield(self._wait_task),
                    timeout=PROCESS_TREE_KILL_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                self._timed_out = True
                _close_process_transport(self._process)

    async def _stop_process(self) -> None:
        async with self._termination_lock:
            if self.running:
                await _kill_process_tree(self._process, include_exited_parent=True)

    async def _finalize(self) -> ProcessResult:
        async with self._finalize_lock:
            if self._result is not None:
                return self._result
            exit_code = self._process.returncode
            if exit_code is None:
                exit_code = -1
            try:
                await asyncio.wait_for(
                    asyncio.gather(self._stdout_task, self._stderr_task),
                    timeout=PIPE_DRAIN_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                self._pipe_drain_timed_out = True
                await _kill_process_tree(self._process, include_exited_parent=True)
                _close_process_transport(self._process)
            if not self._limit_task.done():
                self._limit_task.cancel()
            if not self._wait_task.done():
                self._wait_task.cancel()
            await asyncio.gather(
                self._wait_task,
                self._limit_task,
                return_exceptions=True,
            )
            self._result = ProcessResult(
                arguments=self._request.arguments,
                pid=self.pid,
                exit_code=exit_code,
                stdout=bytes(self._stdout_bytes).decode("utf-8", errors="replace"),
                stderr=bytes(self._stderr_bytes).decode("utf-8", errors="replace"),
                duration_seconds=perf_counter() - self._started,
                timed_out=self._timed_out,
                output_limited=self._output_limit_reached.is_set(),
                pipe_drain_timed_out=self._pipe_drain_timed_out,
            )
            return self._result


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
            try:
                await asyncio.wait_for(
                    killer.wait(),
                    timeout=PROCESS_TREE_KILL_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                killer.kill()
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
        try:
            await asyncio.wait_for(
                process.wait(),
                timeout=PROCESS_TREE_KILL_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            _close_process_transport(process)


def _close_process_transport(process: asyncio.subprocess.Process) -> None:
    transport = getattr(process, "_transport", None)
    if transport is not None:
        transport.close()
