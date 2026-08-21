"""Shared Local AI AutoTuner application service."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from local_ai_autotuner import __version__
from local_ai_autotuner.adapters.llama_cpp.discovery import (
    LlamaCppRuntimeProbe,
    probe_llama_cpp_runtime,
)
from local_ai_autotuner.application.models import (
    DiagnosticSpec,
    DoctorReport,
    ExecutableStatus,
    RuntimeExecutables,
)
from local_ai_autotuner.domain.identity import ModelArtifactIdentity
from local_ai_autotuner.domain.trials import (
    FailureClassification,
    ProcessEvidence,
    TrialFailure,
    TrialRecord,
    TrialStatus,
)
from local_ai_autotuner.experiments.runner import RunnerAdapter, RunOutcome, RunRequest
from local_ai_autotuner.identity.environment import (
    detect_operating_system,
    detect_python_version,
)
from local_ai_autotuner.identity.gguf import inspect_gguf
from local_ai_autotuner.storage.repository import TrialRepository
from local_ai_autotuner.telemetry.providers import NullTelemetryProvider, TelemetryProvider

logger = logging.getLogger(__name__)


class ApplicationConfigurationError(RuntimeError):
    """A use case lacks an adapter or repository required to run."""


class ApplicationService:
    """UI-independent use cases for diagnostics, inspection, and trials."""

    def __init__(
        self,
        *,
        repository: TrialRepository | None = None,
        runner: RunnerAdapter | None = None,
        telemetry: TelemetryProvider | None = None,
        executables: RuntimeExecutables | None = None,
        inspect_model: Callable[[Path], ModelArtifactIdentity] = inspect_gguf,
        now: Callable[[], datetime] | None = None,
        new_uuid: Callable[[], UUID] = uuid4,
        probe_runtime: Callable[[Path], Awaitable[LlamaCppRuntimeProbe]] = (
            probe_llama_cpp_runtime
        ),
    ) -> None:
        self._repository = repository
        self._runner = runner
        self._telemetry = telemetry or NullTelemetryProvider("telemetry is not configured")
        self._executables = executables or RuntimeExecutables()
        self._inspect_model = inspect_model
        self._now = now or (lambda: datetime.now(UTC))
        self._new_uuid = new_uuid
        self._probe_runtime = probe_runtime

    def doctor(self) -> DoctorReport:
        """Return a non-destructive, explicit environment report."""

        return DoctorReport(
            application_version=__version__,
            os=detect_operating_system(),
            python_version=detect_python_version(),
            telemetry=self._telemetry.availability(),
            llama_bench=_executable_status(self._executables.llama_bench),
            llama_server=_executable_status(self._executables.llama_server),
        )

    def inspect(self, path: Path) -> ModelArtifactIdentity:
        """Inspect one exact model through the configured identity boundary."""

        return self._inspect_model(path)

    async def doctor_with_runtime(self, llama_dir: Path) -> DoctorReport:
        """Add bounded observations for one explicit standalone llama.cpp directory."""

        probe = await self._probe_runtime(llama_dir)
        return self.doctor().model_copy(update={"llama_cpp_probe": probe})

    def close(self) -> None:
        """Release resources owned by the application composition."""

        self._telemetry.close()
        if self._repository is not None:
            self._repository.close()

    async def run_diagnostic(self, spec: DiagnosticSpec) -> TrialRecord:
        """Journal, execute, and persist one diagnostic trial."""

        if self._repository is None or self._runner is None:
            raise ApplicationConfigurationError(
                "diagnostic execution requires a trial repository and runner adapter"
            )
        created_at = self._now()
        pending = TrialRecord(
            trial_id=self._new_uuid(),
            experiment_id=self._new_uuid(),
            sequence_number=spec.sequence_number,
            is_baseline=spec.sequence_number == 0,
            canonical_config=spec.canonical_config,
            native_config=spec.native_config,
            repetitions=spec.repetitions,
            model=spec.model,
            hardware=spec.hardware,
            environment=spec.environment,
            workload=spec.workload,
            preference=spec.preference,
            benchmark_version=spec.benchmark_version,
            created_at=created_at,
        )
        self._repository.add(pending)
        started_at = self._now()
        running = self._repository.mark_running(pending.trial_id, started_at)
        logger.info(
            "trial started",
            extra={"event": "trial_started", "trial_id": str(running.trial_id)},
        )
        try:
            outcome = await self._runner.run(
                RunRequest(
                    trial_id=running.trial_id,
                    model_path=running.model.path,
                    canonical_config=running.canonical_config,
                    workload=running.workload,
                    repetitions=running.repetitions,
                )
            )
        except asyncio.CancelledError as exc:
            self._terminalize_runner_exception(
                running,
                exc,
                classification=FailureClassification.CANCELLED,
            )
            raise
        except Exception as exc:
            self._terminalize_runner_exception(running, exc)
            raise
        finished_at = self._now()
        try:
            _validate_repetition_match(outcome, running)
            final = TrialRecord.model_validate(
                running.model_dump()
                | {
                    "status": outcome.status,
                    "native_config": outcome.native_config,
                    "finished_at": finished_at,
                    "metrics": outcome.metrics,
                    "repetition_metrics": outcome.repetition_metrics,
                    "statistics": outcome.statistics,
                    "resources": outcome.resources,
                    "spill_diagnosis": outcome.spill_diagnosis,
                    "server_validation": outcome.server_validation,
                    "failure": outcome.failure,
                    "process": ProcessEvidence.model_validate(outcome.process.model_dump()),
                    "processes": tuple(
                        ProcessEvidence.model_validate(process.model_dump())
                        for process in outcome.processes
                    ),
                }
            )
        except Exception as exc:
            self._terminalize_runner_exception(
                running,
                exc,
                classification=FailureClassification.MEASUREMENT_INVALID,
                finished_at=finished_at,
                process=ProcessEvidence.model_validate(outcome.process.model_dump()),
            )
            raise
        self._repository.finish(final)
        logger.info(
            "trial finished",
            extra={
                "event": "trial_finished",
                "trial_id": str(final.trial_id),
                "status": final.status.value,
            },
        )
        return final

    def _terminalize_runner_exception(
        self,
        running: TrialRecord,
        exc: BaseException,
        *,
        classification: FailureClassification = FailureClassification.PROCESS_CRASH,
        finished_at: datetime | None = None,
        process: ProcessEvidence | None = None,
    ) -> None:
        if self._repository is None:
            return
        failed = TrialRecord.model_validate(
            running.model_dump()
            | {
                "status": TrialStatus.FAILED,
                "finished_at": finished_at or self._now(),
                "failure": TrialFailure(
                    classification=classification,
                    message=f"runner raised {type(exc).__name__}: {exc}",
                    details={"exception_type": type(exc).__name__},
                ),
                "process": process,
            }
        )
        try:
            self._repository.finish(failed)
        except Exception:
            logger.exception(
                "could not persist terminal runner failure",
                extra={"event": "trial_persistence_failed", "trial_id": str(running.trial_id)},
            )
        else:
            logger.error(
                "trial execution failed",
                extra={"event": "trial_failed", "trial_id": str(running.trial_id)},
            )


def _executable_status(path: Path | None) -> ExecutableStatus:
    if path is None:
        return ExecutableStatus(
            path=None,
            configured=False,
            exists=False,
            executable=False,
            note="runtime executable is not configured",
        )
    exists = path.is_file()
    executable = _is_executable(path) if exists else False
    if executable:
        note = "runtime executable found"
    elif exists:
        note = "runtime path exists but is not executable"
    else:
        note = "runtime executable not found"
    return ExecutableStatus(
        path=path,
        configured=True,
        exists=exists,
        executable=executable,
        note=note,
    )


def _is_executable(path: Path) -> bool:
    if os.name != "nt":
        return os.access(path, os.X_OK)
    executable_suffixes = {
        suffix.lower() for suffix in os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";")
    }
    return path.suffix.lower() in executable_suffixes


def _validate_repetition_match(outcome: RunOutcome, running: TrialRecord) -> None:
    if outcome.repetitions != running.repetitions:
        raise ValueError("runner outcome repetition count does not match the trial")
