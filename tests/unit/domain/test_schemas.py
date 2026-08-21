from __future__ import annotations

import json
from pathlib import Path

from jsonschema import validate
from jsonschema.validators import validator_for
from tests.factories import make_trial

from local_ai_autotuner.domain.configuration import CanonicalConfig
from local_ai_autotuner.reporting.schema_export import generate_schemas

SCHEMA_ROOT = Path(__file__).parents[3] / "schemas"


def test_checked_in_schemas_match_authoritative_domain_models() -> None:
    generated = generate_schemas()
    checked_in = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(SCHEMA_ROOT.glob("*.schema.json"))
    }

    assert checked_in == generated


def test_every_generated_schema_is_valid_for_its_declared_draft() -> None:
    for schema in generate_schemas().values():
        validator = validator_for(schema)
        validator.check_schema(schema)


def test_representative_records_validate_against_interchange_schemas() -> None:
    schemas = generate_schemas()
    validate(
        instance=json.loads(CanonicalConfig(gpu_layers=20).model_dump_json()),
        schema=schemas["canonical-config.schema.json"],
    )
    validate(
        instance=json.loads(make_trial().model_dump_json()),
        schema=schemas["trial-record.schema.json"],
    )
