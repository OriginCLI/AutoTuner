"""Adapter capability and structured tunable declarations."""

from enum import StrEnum

from pydantic import Field, JsonValue, model_validator

from local_ai_autotuner.domain.base import DomainModel


class TunableType(StrEnum):
    """Runtime-independent tunable value kinds."""

    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    CHOICE = "choice"


class TunableScope(StrEnum):
    """When a setting takes effect."""

    MODEL_LOAD = "model_load"
    RUNTIME = "runtime"
    REQUEST = "request"
    BENCHMARK = "benchmark"


class DependencyOperator(StrEnum):
    """Supported dependency predicates for v0.1 manifests."""

    EQUALS = "equals"
    NOT_EQUALS = "not_equals"
    IN = "in"


class TunableDependency(DomainModel):
    """Condition under which a tunable is supported."""

    field: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]*$")
    operator: DependencyOperator
    value: JsonValue


class TunableSpec(DomainModel):
    """Structured metadata for one canonical tunable."""

    name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]*$")
    type: TunableType
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[JsonValue, ...] = ()
    default: JsonValue = None
    dependencies: tuple[TunableDependency, ...] = ()
    scope: TunableScope
    performance_sensitive: bool
    output_quality_sensitive: bool
    platforms: tuple[str, ...] = ()
    minimum_runtime_version: str | None = None

    @model_validator(mode="after")
    def validate_shape(self) -> "TunableSpec":
        """Match range and choice metadata to the declared kind."""

        if self.type is TunableType.CHOICE and not self.choices:
            raise ValueError("choice tunables require choices")
        if self.type is not TunableType.CHOICE and self.choices:
            raise ValueError("choice metadata is only valid for choice tunables")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum cannot exceed maximum")
        if self.type not in {TunableType.INTEGER, TunableType.FLOAT} and (
            self.minimum is not None or self.maximum is not None
        ):
            raise ValueError("range metadata is only valid for numeric tunables")
        if self.type is TunableType.INTEGER:
            self._validate_integer()
        elif self.type is TunableType.FLOAT:
            self._validate_float()
        elif self.type is TunableType.BOOLEAN:
            if self.default is not None and not isinstance(self.default, bool):
                raise ValueError("boolean default must be a boolean")
        elif self.default is not None and self.default not in self.choices:
            raise ValueError("choice default must be one of the declared choices")
        return self

    def _validate_integer(self) -> None:
        if any(
            boundary is not None and not float(boundary).is_integer()
            for boundary in (self.minimum, self.maximum)
        ):
            raise ValueError("integer ranges require whole-number boundaries")
        if self.default is not None and (
            isinstance(self.default, bool) or not isinstance(self.default, int)
        ):
            raise ValueError("integer default must be an integer")
        if isinstance(self.default, int) and not isinstance(self.default, bool):
            self._validate_default_range(self.default)

    def _validate_float(self) -> None:
        if self.default is not None and (
            isinstance(self.default, bool) or not isinstance(self.default, (int, float))
        ):
            raise ValueError("numeric default must be a number")
        if isinstance(self.default, (int, float)) and not isinstance(self.default, bool):
            self._validate_default_range(self.default)

    def _validate_default_range(self, default: int | float) -> None:
        numeric_default = float(default)
        if self.minimum is not None and numeric_default < self.minimum:
            raise ValueError("default cannot be below minimum")
        if self.maximum is not None and numeric_default > self.maximum:
            raise ValueError("default cannot exceed maximum")


class CapabilityManifest(DomainModel):
    """Version-qualified capabilities exposed by a runner adapter."""

    schema_version: int = Field(default=1, ge=1)
    adapter_name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]*$")
    runtime_name: str = Field(min_length=1)
    runtime_version: str = Field(min_length=1)
    commands: tuple[str, ...]
    platforms: tuple[str, ...]
    tunables: tuple[TunableSpec, ...]
