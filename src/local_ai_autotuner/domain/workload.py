"""Workload requirements and independent user trade-off preferences."""

from enum import StrEnum

from pydantic import Field, model_validator

from local_ai_autotuner.domain.base import DomainModel


class WorkloadKind(StrEnum):
    """Initial workload families."""

    CHAT = "chat"
    CODING = "coding"
    LONG_CONTEXT = "long_context"


class CacheBehavior(StrEnum):
    """Expected prompt-cache behavior during use."""

    DISABLED = "disabled"
    REUSE_PREFIX = "reuse_prefix"
    PERSISTENT = "persistent"


class UserPreference(StrEnum):
    """How a user selects among configurations that meet the workload."""

    BALANCED = "balanced"
    THROUGHPUT = "throughput"
    LOWEST_LATENCY = "lowest_latency"
    LOW_MEMORY = "low_memory"


class Workload(DomainModel):
    """Hard requirements and representative dimensions for an experiment."""

    name: str = Field(min_length=1)
    kind: WorkloadKind
    required_context_tokens: int = Field(gt=0)
    representative_prompt_tokens: tuple[int, ...] = Field(min_length=1)
    generation_tokens: tuple[int, ...] = Field(min_length=1)
    concurrency: int = Field(gt=0)
    cache_behavior: CacheBehavior

    @model_validator(mode="after")
    def validate_context_capacity(self) -> "Workload":
        """Reject representative samples that violate the required context."""

        if any(value <= 0 for value in self.representative_prompt_tokens):
            raise ValueError("representative prompt sizes must be positive")
        if any(value <= 0 for value in self.generation_tokens):
            raise ValueError("generation lengths must be positive")
        largest_sample = max(self.representative_prompt_tokens) + max(self.generation_tokens)
        if largest_sample > self.required_context_tokens:
            raise ValueError("required context must fit every representative prompt and generation")
        return self
