"""Persistence protocols consumed by the application layer."""

from datetime import datetime
from typing import Protocol
from uuid import UUID

from local_ai_autotuner.domain.trials import TrialRecord


class TrialRepository(Protocol):
    """Durable journal operations required by experiment orchestration."""

    def add(self, trial: TrialRecord) -> None: ...

    def get(self, trial_id: UUID) -> TrialRecord | None: ...

    def mark_running(self, trial_id: UUID, started_at: datetime) -> TrialRecord: ...

    def finish(self, trial: TrialRecord) -> TrialRecord: ...

    def recover_interrupted(self, recovered_at: datetime) -> tuple[UUID, ...]: ...

    def close(self) -> None: ...
