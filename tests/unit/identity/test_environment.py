from __future__ import annotations

import hashlib
from pathlib import Path

import local_ai_autotuner.identity.environment as environment_module
from local_ai_autotuner.domain.identity import GpuDevice
from local_ai_autotuner.identity.environment import (
    detect_physical_hardware,
    identify_runtime,
)


def test_detect_physical_hardware_records_cpu_ram_and_supplied_gpu_identity(
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(environment_module.platform, "processor", lambda: "Test CPU")
    monkeypatch.setattr(environment_module.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(environment_module, "_total_memory_bytes", lambda: 32 * 1024**3)
    gpu = GpuDevice(
        index=0,
        name="Test GPU",
        vendor="NVIDIA",
        memory_total_bytes=24 * 1024**3,
        driver_version="999.1",
        pci_bus_id="0000:01:00.0",
    )

    hardware = detect_physical_hardware(gpus=(gpu,))

    assert hardware.cpu.model == "Test CPU"
    assert hardware.cpu.logical_cores == 16
    assert hardware.memory_total_bytes == 32 * 1024**3
    assert hardware.gpus == (gpu,)


def test_identify_runtime_hashes_the_exact_executable(tmp_path: Path) -> None:
    executable = tmp_path / "llama-bench.exe"
    content = b"exact runtime build"
    executable.write_bytes(content)

    identity = identify_runtime("llama.cpp", executable)

    assert identity.name == "llama.cpp"
    assert identity.executable_path == executable.resolve()
    assert identity.executable_sha256 == hashlib.sha256(content).hexdigest()
    assert "benchmark output" in identity.version
