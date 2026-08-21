"""Runtime-independent inference configuration."""

from pydantic import Field

from local_ai_autotuner.domain.base import DomainModel


class CanonicalConfig(DomainModel):
    """Settings understood by AutoTuner rather than a runtime CLI.

    ``None`` means that the runtime should retain its native automatic/default
    behavior for that setting.
    """

    gpu_layers: int | None = Field(default=None, ge=0)
    batch_size: int | None = Field(default=None, gt=0)
    micro_batch_size: int | None = Field(default=None, gt=0)
    flash_attention: bool | None = None
    threads: int | None = Field(default=None, gt=0)
