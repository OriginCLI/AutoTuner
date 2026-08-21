# Interchange Schemas

These JSON Schema 2020-12 files are generated from the authoritative Pydantic domain models. They define stable local interchange structures for configuration, capabilities, identities, workloads, hardware, environments, and trials.

Regenerate and verify them with:

```powershell
uv run python -m local_ai_autotuner.reporting.schema_export
uv run pytest tests/unit/domain/test_schemas.py
```

Do not edit generated schema files by hand.

