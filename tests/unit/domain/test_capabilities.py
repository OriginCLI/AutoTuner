from __future__ import annotations

import pytest
from pydantic import ValidationError

from local_ai_autotuner.domain.capabilities import (
    CapabilityManifest,
    DependencyOperator,
    TunableDependency,
    TunableScope,
    TunableSpec,
    TunableType,
)


def test_capability_manifest_describes_structured_tunables() -> None:
    manifest = CapabilityManifest(
        adapter_name="llama_cpp",
        runtime_name="llama.cpp",
        runtime_version="b1234",
        commands=("bench", "server"),
        platforms=("windows", "linux"),
        tunables=(
            TunableSpec(
                name="gpu_layers",
                type=TunableType.INTEGER,
                minimum=0,
                maximum=120,
                scope=TunableScope.MODEL_LOAD,
                performance_sensitive=True,
                output_quality_sensitive=False,
                dependencies=(
                    TunableDependency(
                        field="backend",
                        operator=DependencyOperator.EQUALS,
                        value="cuda",
                    ),
                ),
                platforms=("windows", "linux"),
                minimum_runtime_version="b1000",
            ),
        ),
    )

    assert manifest.tunables[0].name == "gpu_layers"
    assert manifest.tunables[0].dependencies[0].value == "cuda"
    assert "--n-gpu-layers" not in manifest.model_dump_json()


def test_choice_tunable_requires_choices() -> None:
    with pytest.raises(ValidationError, match="choices"):
        TunableSpec(
            name="backend",
            type=TunableType.CHOICE,
            scope=TunableScope.MODEL_LOAD,
            performance_sensitive=True,
            output_quality_sensitive=False,
        )


def test_numeric_range_cannot_be_reversed() -> None:
    with pytest.raises(ValidationError, match="minimum"):
        TunableSpec(
            name="batch_size",
            type=TunableType.INTEGER,
            minimum=2048,
            maximum=128,
            scope=TunableScope.RUNTIME,
            performance_sensitive=True,
            output_quality_sensitive=False,
        )


@pytest.mark.parametrize(
    ("kind", "fields", "message"),
    [
        (TunableType.BOOLEAN, {"minimum": 0}, "range"),
        (TunableType.INTEGER, {"minimum": 0.5}, "whole-number"),
        (TunableType.INTEGER, {"default": True}, "integer default"),
        (TunableType.FLOAT, {"default": "fast"}, "numeric default"),
        (TunableType.CHOICE, {"choices": ("cpu", "cuda"), "default": "metal"}, "choice"),
        (TunableType.BOOLEAN, {"choices": (True, False)}, "choice metadata"),
    ],
)
def test_tunable_metadata_matches_declared_type(
    kind: TunableType, fields: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        TunableSpec(
            name="setting",
            type=kind,
            scope=TunableScope.RUNTIME,
            performance_sensitive=True,
            output_quality_sensitive=False,
            **fields,
        )
