"""Safe standard-library host, hardware, and runtime identity detection."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
from pathlib import Path

from local_ai_autotuner.domain.identity import (
    CpuInfo,
    GpuDevice,
    OperatingSystemIdentity,
    PhysicalHardware,
    RuntimeIdentity,
)

HASH_CHUNK_BYTES = 1024 * 1024


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def detect_operating_system() -> OperatingSystemIdentity:
    """Capture normalized host OS values without external commands."""

    return OperatingSystemIdentity(
        system=platform.system() or "unknown",
        release=platform.release() or "unknown",
        version=platform.version() or "unknown",
        machine=platform.machine() or "unknown",
    )


def detect_python_version() -> str:
    """Return the active interpreter version."""

    return platform.python_version()


def detect_physical_hardware(*, gpus: tuple[GpuDevice, ...] = ()) -> PhysicalHardware:
    """Capture host CPU, total RAM, and already-probed GPU identities."""

    cpu_model = (
        platform.processor()
        or os.environ.get("PROCESSOR_IDENTIFIER")
        or platform.machine()
        or "unknown CPU"
    )
    return PhysicalHardware(
        cpu=CpuInfo(
            model=cpu_model,
            logical_cores=os.cpu_count() or 1,
            physical_cores=None,
        ),
        memory_total_bytes=_total_memory_bytes(),
        gpus=gpus,
    )


def identify_runtime(name: str, executable: Path) -> RuntimeIdentity:
    """Hash one exact runtime executable before launching it."""

    try:
        resolved = executable.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError(f"runtime executable does not exist: {executable}") from exc
    if not resolved.is_file():
        raise ValueError(f"runtime executable is not a regular file: {resolved}")
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return RuntimeIdentity(
        name=name,
        version="unreported until structured benchmark output",
        executable_path=resolved,
        executable_sha256=digest.hexdigest(),
    )


def _total_memory_bytes() -> int:
    if os.name == "nt":
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return int(status.ullTotalPhys)
    sysconf = getattr(os, "sysconf", None)
    if not callable(sysconf):
        raise OSError("host total memory detection is unavailable")
    page_size = sysconf("SC_PAGE_SIZE")
    physical_pages = sysconf("SC_PHYS_PAGES")
    total = int(page_size) * int(physical_pages)
    if total <= 0:
        raise OSError("host total memory could not be determined")
    return total
