"""Generate checked-in JSON Schemas from authoritative domain models."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel

from local_ai_autotuner.domain.capabilities import CapabilityManifest
from local_ai_autotuner.domain.configuration import CanonicalConfig
from local_ai_autotuner.domain.identity import (
    EnvironmentIdentity,
    ModelArtifactIdentity,
    PhysicalHardware,
)
from local_ai_autotuner.domain.trials import TrialRecord
from local_ai_autotuner.domain.workload import Workload

JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_BASE_URI = "https://local-ai-autotuner.org/schemas/"

SCHEMA_MODELS: Mapping[str, type[BaseModel]] = {
    "canonical-config.schema.json": CanonicalConfig,
    "capability-manifest.schema.json": CapabilityManifest,
    "environment-identity.schema.json": EnvironmentIdentity,
    "model-artifact-identity.schema.json": ModelArtifactIdentity,
    "physical-hardware.schema.json": PhysicalHardware,
    "trial-record.schema.json": TrialRecord,
    "workload.schema.json": Workload,
}


def generate_schemas() -> dict[str, dict[str, object]]:
    """Return deterministic JSON Schemas keyed by interchange filename."""

    schemas: dict[str, dict[str, object]] = {}
    for filename, model in SCHEMA_MODELS.items():
        schema = model.model_json_schema(mode="serialization")
        schema["$schema"] = JSON_SCHEMA_DRAFT
        schema["$id"] = f"{SCHEMA_BASE_URI}{filename}"
        schemas[filename] = schema
    return schemas


def export_schemas(target: Path) -> tuple[Path, ...]:
    """Write deterministic schemas and return their paths."""

    target.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, schema in generate_schemas().items():
        path = target / filename
        path.write_text(
            json.dumps(schema, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        written.append(path)
    return tuple(written)


def main() -> None:
    """Export schemas into the repository's conventional schema directory."""

    root = Path(__file__).resolve().parents[3]
    for path in export_schemas(root / "schemas"):
        print(path.relative_to(root))


if __name__ == "__main__":
    main()
