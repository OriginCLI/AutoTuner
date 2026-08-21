from __future__ import annotations

import asyncio
import ctypes
import os
import signal
import sys
from pathlib import Path

import pytest

from local_ai_autotuner.experiments.subprocess import (
    ProcessRequest,
    SubprocessExecutor,
)


@pytest.mark.asyncio
async def test_executor_uses_argument_arrays_without_shell_expansion() -> None:
    marker = "value with spaces & shell chars"
    request = ProcessRequest(
        arguments=(sys.executable, "-c", "import sys; print(sys.argv[1])", marker),
        timeout_seconds=1,
    )

    result = await SubprocessExecutor().run(request)

    assert result.exit_code == 0
    assert result.stdout.strip() == marker
    assert not result.timed_out


@pytest.mark.asyncio
async def test_executor_limits_untrusted_runtime_output() -> None:
    request = ProcessRequest(
        arguments=(sys.executable, "-c", "print('x' * 100000)"),
        timeout_seconds=1,
        max_output_bytes=1024,
    )

    result = await SubprocessExecutor().run(request)

    assert result.output_limited
    assert len(result.stdout.encode("utf-8")) <= 1024
    assert result.exit_code is not None


def _process_exists(pid: int) -> bool:
    if os.name == "nt":
        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(  # type: ignore[attr-defined]
            process_query_limited_information, False, pid
        )
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)  # type: ignore[attr-defined]
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def _wait_for_file(path: Path) -> None:
    for _ in range(200):
        if await asyncio.to_thread(path.exists):
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"child did not create marker: {path}")


async def _wait_for_exit(pid: int) -> None:
    for _ in range(200):
        if not _process_exists(pid):
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"child process {pid} is still running")


@pytest.mark.asyncio
async def test_cancelling_executor_terminates_spawned_process(tmp_path: Path) -> None:
    marker = tmp_path / "pid.txt"
    request = ProcessRequest(
        arguments=(
            sys.executable,
            "-c",
            "import os,sys,time;"
            "open(sys.argv[1], 'w', encoding='utf-8').write(str(os.getpid()));"
            "time.sleep(60)",
            str(marker),
        ),
        timeout_seconds=30,
    )
    task = asyncio.create_task(SubprocessExecutor().run(request))
    await _wait_for_file(marker)
    pid = int(marker.read_text(encoding="utf-8"))

    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await _wait_for_exit(pid)
    finally:
        if _process_exists(pid):
            os.kill(pid, signal.SIGTERM)


@pytest.mark.asyncio
async def test_inherited_pipes_cannot_block_executor_after_parent_exit(tmp_path: Path) -> None:
    marker = tmp_path / "grandchild-pid.txt"
    parent_code = (
        "import subprocess,sys;"
        "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
        "open(sys.argv[1], 'w', encoding='utf-8').write(str(child.pid))"
    )
    request = ProcessRequest(
        arguments=(sys.executable, "-c", parent_code, str(marker)),
        timeout_seconds=1,
    )

    result = await asyncio.wait_for(SubprocessExecutor().run(request), timeout=3)
    await _wait_for_file(marker)
    grandchild_pid = int(marker.read_text(encoding="utf-8"))
    try:
        assert result.exit_code == 0
        assert result.pipe_drain_timed_out
    finally:
        if _process_exists(grandchild_pid):
            os.kill(grandchild_pid, signal.SIGTERM)


@pytest.mark.asyncio
async def test_managed_process_uses_existing_supervisor_and_terminates_tree(tmp_path: Path) -> None:
    marker = tmp_path / "managed.pid"
    request = ProcessRequest(
        arguments=(
            sys.executable,
            "-c",
            "import os,sys,time;"
            "open(sys.argv[1], 'w', encoding='utf-8').write(str(os.getpid()));"
            "time.sleep(60)",
            str(marker),
        ),
        timeout_seconds=30,
    )

    managed = await SubprocessExecutor().start(request)
    await _wait_for_file(marker)
    pid = int(marker.read_text(encoding="utf-8"))
    assert managed.pid > 0
    assert managed.running

    result = await managed.terminate()
    await _wait_for_exit(pid)

    assert not managed.running
    assert result.pid == managed.pid
    assert result.arguments == request.arguments
    assert not result.timed_out


@pytest.mark.asyncio
async def test_managed_process_enforces_output_limit_without_waiting_for_caller() -> None:
    request = ProcessRequest(
        arguments=(
            sys.executable,
            "-c",
            "import sys,time; print('x' * 100000, flush=True); time.sleep(60)",
        ),
        timeout_seconds=30,
        max_output_bytes=1024,
    )

    managed = await SubprocessExecutor().start(request)
    result = await asyncio.wait_for(managed.wait(), timeout=3)

    assert result.output_limited
    assert len(result.stdout.encode("utf-8")) <= 1024
    assert not managed.running


@pytest.mark.asyncio
async def test_managed_process_enforces_lifetime_timeout() -> None:
    managed = await SubprocessExecutor().start(
        ProcessRequest(
            arguments=(sys.executable, "-c", "import time; time.sleep(60)"),
            timeout_seconds=0.1,
        )
    )

    result = await asyncio.wait_for(managed.wait(), timeout=3)

    assert result.timed_out
    assert not managed.running
