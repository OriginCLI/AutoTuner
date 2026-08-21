"""Shared configuration for domain value objects."""

from pydantic import BaseModel, ConfigDict


class DomainModel(BaseModel):
    """Immutable, closed domain value object."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)
