from __future__ import annotations

import sqlite3
from datetime import timedelta
from pathlib import Path
from uuid import UUID

import pytest
from tests.factories import NOW, make_trial

import local_ai_autotuner.storage.sqlite as sqlite_module
from local_ai_autotuner.domain.trials import FailureClassification, TrialRecord, TrialStatus
from local_ai_autotuner.storage.sqlite import (
    RepositoryCorruptionError,
    SQLiteTrialRepository,
    TrialAlreadyExistsError,
    TrialStateConflictError,
)


def test_migrations_are_idempotent_and_configure_sqlite_for_local_journaling(
    tmp_path: Path,
) -> None:
    database = tmp_path / "results.db"

    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        repository.migrate()

        assert repository.schema_version() == 1
        assert repository.journal_mode().lower() == "wal"
        assert repository.foreign_keys_enabled()


def test_failed_migration_rolls_back_every_schema_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "results.db"
    monkeypatch.setattr(
        sqlite_module,
        "_load_migrations",
        lambda: (
            (
                1,
                "001_broken.sql",
                "CREATE TABLE partial_table (id INTEGER);CREATE TABLE partial_table (id INTEGER);",
            ),
        ),
        raising=False,
    )

    with SQLiteTrialRepository(database) as repository:
        with pytest.raises(sqlite3.OperationalError):
            repository.migrate()

        partial = repository._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'partial_table'"
        ).fetchone()
        assert partial is None
        assert repository.schema_version() == 0


def test_pending_trial_round_trips_after_repository_reopen(tmp_path: Path) -> None:
    database = tmp_path / "results.db"
    trial = make_trial()

    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        repository.add(trial)

    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        restored = repository.get(trial.trial_id)

    assert restored == trial


def test_duplicate_trial_id_fails_loudly(tmp_path: Path) -> None:
    database = tmp_path / "results.db"
    trial = make_trial()

    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        repository.add(trial)

        with pytest.raises(TrialAlreadyExistsError, match=str(trial.trial_id)):
            repository.add(trial)


def test_trial_lifecycle_requires_pending_then_running_then_terminal(tmp_path: Path) -> None:
    database = tmp_path / "results.db"
    pending = make_trial()
    succeeded = make_trial(status=TrialStatus.SUCCEEDED)

    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        repository.add(pending)

        with pytest.raises(TrialStateConflictError, match="RUNNING"):
            repository.finish(succeeded)

        running = repository.mark_running(pending.trial_id, NOW)
        finished = repository.finish(succeeded)

    assert running.status is TrialStatus.RUNNING
    assert finished == succeeded


def test_finish_cannot_rewrite_immutable_running_history(tmp_path: Path) -> None:
    database = tmp_path / "results.db"
    pending = make_trial()
    succeeded = make_trial(status=TrialStatus.SUCCEEDED)
    rewritten = TrialRecord.model_validate(
        succeeded.model_dump() | {"experiment_id": UUID("00000000-0000-0000-0000-000000000099")}
    )

    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        repository.add(pending)
        running = repository.mark_running(pending.trial_id, NOW)

        with pytest.raises(TrialStateConflictError, match="immutable"):
            repository.finish(rewritten)

        assert repository.get(pending.trial_id) == running


def test_recovery_classifies_trials_left_running_after_crash(tmp_path: Path) -> None:
    database = tmp_path / "results.db"
    trial = make_trial()
    recovered_at = NOW + timedelta(minutes=5)

    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        repository.add(trial)
        repository.mark_running(trial.trial_id, NOW)

    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        recovered = repository.recover_interrupted(recovered_at)
        restored = repository.get(trial.trial_id)
        repeated = repository.recover_interrupted(recovered_at)

    assert recovered == (trial.trial_id,)
    assert repeated == ()
    assert restored is not None
    assert restored.status is TrialStatus.FAILED
    assert restored.failure is not None
    assert restored.failure.classification is FailureClassification.PROCESS_CRASH
    assert restored.finished_at == recovered_at


def test_corrupt_trial_payload_is_reported_not_swallowed(tmp_path: Path) -> None:
    database = tmp_path / "results.db"
    trial = make_trial()

    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        repository.add(trial)

    connection = sqlite3.connect(database)
    try:
        connection.execute(
            "UPDATE trials SET record_json = ? WHERE trial_id = ?",
            ("not-json", str(trial.trial_id)),
        )
        connection.commit()
    finally:
        connection.close()

    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        with pytest.raises(RepositoryCorruptionError, match=str(trial.trial_id)):
            repository.get(trial.trial_id)


def test_relational_and_json_trial_state_must_agree(tmp_path: Path) -> None:
    database = tmp_path / "results.db"
    trial = make_trial()

    with SQLiteTrialRepository(database) as repository:
        repository.migrate()
        repository.add(trial)
        repository._connection.execute(
            "UPDATE trials SET status = ? WHERE trial_id = ?",
            (TrialStatus.RUNNING.value, str(trial.trial_id)),
        )
        repository._connection.commit()

        with pytest.raises(RepositoryCorruptionError, match="relational"):
            repository.get(trial.trial_id)
