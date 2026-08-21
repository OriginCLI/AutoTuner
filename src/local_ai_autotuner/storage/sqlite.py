"""Versioned SQLite trial journal."""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from types import TracebackType
from uuid import UUID

from pydantic import ValidationError

from local_ai_autotuner.domain.trials import (
    FailureClassification,
    TrialFailure,
    TrialRecord,
    TrialStatus,
)

MIGRATION_PATTERN = re.compile(r"^(?P<version>\d{3})_[a-z0-9_]+\.sql$")
MIGRATION_PACKAGE = "local_ai_autotuner.storage.migrations"
BUSY_TIMEOUT_MS = 5_000
IMMUTABLE_TRIAL_FIELDS = (
    "schema_version",
    "trial_id",
    "experiment_id",
    "sequence_number",
    "is_baseline",
    "canonical_config",
    "repetitions",
    "model",
    "hardware",
    "environment",
    "workload",
    "preference",
    "benchmark_version",
    "created_at",
    "started_at",
)


def _load_migrations() -> tuple[tuple[int, str, str], ...]:
    migration_root = resources.files(MIGRATION_PACKAGE)
    migrations: list[tuple[int, str, str]] = []
    for resource in migration_root.iterdir():
        match = MIGRATION_PATTERN.fullmatch(resource.name)
        if match is None:
            continue
        migrations.append(
            (int(match.group("version")), resource.name, resource.read_text(encoding="utf-8"))
        )
    return tuple(sorted(migrations))


class StorageError(RuntimeError):
    """Base class for explicit persistence failures."""


class TrialAlreadyExistsError(StorageError):
    """A journal entry already uses the requested trial identity."""


class TrialStateConflictError(StorageError):
    """A trial lifecycle transition does not match persisted state."""


class RepositoryCorruptionError(StorageError):
    """Persisted JSON cannot be validated as the expected domain record."""


class SQLiteTrialRepository:
    """SQLite-backed persistent trial journal with explicit lifecycle transitions."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._connection = sqlite3.connect(path, timeout=BUSY_TIMEOUT_MS / 1000)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        self._connection.execute("PRAGMA journal_mode = WAL")

    def __enter__(self) -> SQLiteTrialRepository:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""

        self._connection.close()

    def migrate(self) -> None:
        """Apply every bundled migration once, in ascending version order."""

        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )
            """
        )
        self._connection.commit()
        applied = {
            int(row["version"])
            for row in self._connection.execute("SELECT version FROM schema_migrations")
        }

        for version, name, sql in _load_migrations():
            if version in applied:
                continue
            statements = tuple(
                statement.strip() for statement in sql.split(";") if statement.strip()
            )
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                for statement in statements:
                    self._connection.execute(statement)
                self._connection.execute(
                    "INSERT INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?)",
                    (version, name, datetime.now(UTC).isoformat()),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

    def schema_version(self) -> int:
        """Return the highest applied migration version, or zero."""

        row = self._connection.execute(
            "SELECT COALESCE(MAX(version), 0) AS version FROM schema_migrations"
        ).fetchone()
        return int(row["version"])

    def journal_mode(self) -> str:
        """Return the active SQLite journal mode for diagnostics."""

        row = self._connection.execute("PRAGMA journal_mode").fetchone()
        return str(row[0])

    def foreign_keys_enabled(self) -> bool:
        """Return whether this connection enforces foreign keys."""

        row = self._connection.execute("PRAGMA foreign_keys").fetchone()
        return bool(row[0])

    def add(self, trial: TrialRecord) -> None:
        """Append one pending trial to the durable journal."""

        if trial.status is not TrialStatus.PENDING:
            raise TrialStateConflictError("new journal trials must be PENDING")
        payload = trial.model_dump_json()
        try:
            with self._connection:
                self._connection.execute(
                    "INSERT OR IGNORE INTO experiments(experiment_id, created_at) VALUES (?, ?)",
                    (str(trial.experiment_id), trial.created_at.isoformat()),
                )
                self._connection.execute(
                    """
                    INSERT INTO trials(
                        trial_id, experiment_id, sequence_number, status,
                        created_at, updated_at, record_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(trial.trial_id),
                        str(trial.experiment_id),
                        trial.sequence_number,
                        trial.status.value,
                        trial.created_at.isoformat(),
                        trial.created_at.isoformat(),
                        payload,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise TrialAlreadyExistsError(f"trial already exists: {trial.trial_id}") from exc

    def get(self, trial_id: UUID) -> TrialRecord | None:
        """Load and validate one persisted trial."""

        row = self._connection.execute(
            """
            SELECT trial_id, experiment_id, sequence_number, status, created_at, record_json
            FROM trials WHERE trial_id = ?
            """,
            (str(trial_id),),
        ).fetchone()
        if row is None:
            return None
        try:
            trial = TrialRecord.model_validate_json(str(row["record_json"]))
        except (ValidationError, ValueError) as exc:
            raise RepositoryCorruptionError(f"invalid persisted trial {trial_id}") from exc
        relational_state = (
            str(trial.trial_id),
            str(trial.experiment_id),
            trial.sequence_number,
            trial.status.value,
            trial.created_at.isoformat(),
        )
        stored_state = (
            str(row["trial_id"]),
            str(row["experiment_id"]),
            int(row["sequence_number"]),
            str(row["status"]),
            str(row["created_at"]),
        )
        if relational_state != stored_state:
            raise RepositoryCorruptionError(
                f"relational columns disagree with persisted trial {trial_id}"
            )
        return trial

    def mark_running(self, trial_id: UUID, started_at: datetime) -> TrialRecord:
        """Atomically transition one pending trial to running."""

        current = self._require(trial_id)
        running = TrialRecord.model_validate(
            current.model_dump()
            | {
                "status": TrialStatus.RUNNING,
                "started_at": started_at,
                "finished_at": None,
            }
        )
        self._replace_if_status(running, TrialStatus.PENDING, started_at)
        return running

    def finish(self, trial: TrialRecord) -> TrialRecord:
        """Atomically store one terminal trial after a running state."""

        if trial.status not in {TrialStatus.SUCCEEDED, TrialStatus.FAILED, TrialStatus.INVALIDATED}:
            raise TrialStateConflictError("finished trial must have a terminal status")
        current = self._require(trial.trial_id)
        if current.status is not TrialStatus.RUNNING:
            raise TrialStateConflictError(
                f"trial {trial.trial_id} must be RUNNING before transition"
            )
        changed = [
            field
            for field in IMMUTABLE_TRIAL_FIELDS
            if getattr(current, field) != getattr(trial, field)
        ]
        if changed:
            raise TrialStateConflictError(
                f"finished trial cannot rewrite immutable fields: {', '.join(changed)}"
            )
        terminal = TrialRecord.model_validate(
            current.model_dump()
            | {
                "status": trial.status,
                "native_config": trial.native_config,
                "finished_at": trial.finished_at,
                "metrics": trial.metrics,
                "repetition_metrics": trial.repetition_metrics,
                "statistics": trial.statistics,
                "resources": trial.resources,
                "spill_diagnosis": trial.spill_diagnosis,
                "server_validation": trial.server_validation,
                "failure": trial.failure,
                "process": trial.process,
                "processes": trial.processes,
            }
        )
        self._replace_if_status(
            terminal, TrialStatus.RUNNING, terminal.finished_at or datetime.now(UTC)
        )
        return terminal

    def recover_interrupted(self, recovered_at: datetime) -> tuple[UUID, ...]:
        """Classify trials left running by a previous process as crashes."""

        rows = self._connection.execute(
            "SELECT trial_id FROM trials WHERE status = ? ORDER BY created_at, trial_id",
            (TrialStatus.RUNNING.value,),
        ).fetchall()
        recovered: list[UUID] = []
        for row in rows:
            trial_id = UUID(str(row["trial_id"]))
            current = self._require(trial_id)
            failed = TrialRecord.model_validate(
                current.model_dump()
                | {
                    "status": TrialStatus.FAILED,
                    "finished_at": recovered_at,
                    "metrics": None,
                    "resources": None,
                    "failure": TrialFailure(
                        classification=FailureClassification.PROCESS_CRASH,
                        message="trial was RUNNING when the journal reopened",
                        details={"recovered": True},
                    ),
                }
            )
            self._replace_if_status(failed, TrialStatus.RUNNING, recovered_at)
            recovered.append(trial_id)
        return tuple(recovered)

    def _require(self, trial_id: UUID) -> TrialRecord:
        trial = self.get(trial_id)
        if trial is None:
            raise TrialStateConflictError(f"trial does not exist: {trial_id}")
        return trial

    def _replace_if_status(
        self, trial: TrialRecord, expected: TrialStatus, updated_at: datetime
    ) -> None:
        with self._connection:
            cursor = self._connection.execute(
                """
                UPDATE trials
                SET status = ?, updated_at = ?, record_json = ?
                WHERE trial_id = ? AND status = ?
                """,
                (
                    trial.status.value,
                    updated_at.isoformat(),
                    trial.model_dump_json(),
                    str(trial.trial_id),
                    expected.value,
                ),
            )
            if cursor.rowcount != 1:
                raise TrialStateConflictError(
                    f"trial {trial.trial_id} must be {expected.value} before transition"
                )
