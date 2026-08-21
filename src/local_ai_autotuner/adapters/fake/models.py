"""Shared fake-runner mode names."""

from enum import StrEnum


class FakeMode(StrEnum):
    """Deterministic behaviors exposed by the fake child process."""

    SUCCESS = "success"
    FASTER = "faster"
    SLOWER = "slower"
    GPU_OOM = "gpu_oom"
    SYSTEM_OOM = "system_oom"
    MEMORY_SPILL = "memory_spill"
    CRASH = "crash"
    HANG = "hang"
    TIMEOUT = "timeout"
    MALFORMED = "malformed"
    HIGH_VARIANCE = "high_variance"
