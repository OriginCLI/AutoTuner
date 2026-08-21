"""Adapter for the isolated deterministic fake inference process."""

from __future__ import annotations

import json
import sys

from pydantic import JsonValue, ValidationError

from local_ai_autotuner.adapters.fake.models import FakeMode
from local_ai_autotuner.domain.base import DomainModel
from local_ai_autotuner.domain.capabilities import CapabilityManifest
from local_ai_autotuner.domain.trials import (
    FailureClassification,
    PerformanceMetrics,
    ResourceUsage,
    TrialFailure,
    TrialStatus,
)
from local_ai_autotuner.experiments.runner import RunOutcome, RunRequest
from local_ai_autotuner.experiments.subprocess import (
    ProcessRequest,
    ProcessResult,
    SubprocessExecutor,
)

__all__ = ["FakeMode", "FakeRunner"]


class _FakePayload(DomainModel):
    status: TrialStatus
    native_config: dict[str, JsonValue]
    metrics: PerformanceMetrics | None = None
    repetition_metrics: tuple[PerformanceMetrics, ...] = ()
    resources: ResourceUsage | None = None
    failure: TrialFailure | None = None


class FakeRunner:
    """Run deterministic development scenarios in a separate Python process."""

    def __init__(
        self,
        mode: FakeMode = FakeMode.SUCCESS,
        *,
        timeout_seconds: float = 5,
        executor: SubprocessExecutor | None = None,
    ) -> None:
        self.mode = mode
        self.timeout_seconds = timeout_seconds
        self._executor = executor or SubprocessExecutor()

    @property
    def capabilities(self) -> CapabilityManifest:
        return CapabilityManifest(
            adapter_name="fake",
            runtime_name="local-ai-autotuner-fake-runner",
            runtime_version="1",
            commands=("diagnostic",),
            platforms=("windows", "linux"),
            tunables=(),
        )

    async def run(self, request: RunRequest) -> RunOutcome:
        process = await self._executor.run(
            ProcessRequest(
                arguments=(
                    sys.executable,
                    "-m",
                    "local_ai_autotuner.adapters.fake.process",
                    "--mode",
                    self.mode.value,
                    "--repetitions",
                    str(request.repetitions),
                ),
                timeout_seconds=self.timeout_seconds,
            )
        )
        if process.timed_out:
            classification = (
                FailureClassification.HANG
                if self.mode is FakeMode.HANG
                else FailureClassification.TIMEOUT
            )
            return _failed_outcome(
                process,
                classification,
                "fake runner watchdog expired",
                mode=self.mode,
                repetitions=request.repetitions,
            )
        if process.output_limited:
            return _failed_outcome(
                process,
                FailureClassification.INVALID_OUTPUT,
                "fake runner output exceeded the configured limit",
                mode=self.mode,
                repetitions=request.repetitions,
            )
        if process.pipe_drain_timed_out:
            return _failed_outcome(
                process,
                FailureClassification.INVALID_OUTPUT,
                "fake runner descendants kept process pipes open",
                mode=self.mode,
                repetitions=request.repetitions,
            )
        if process.exit_code != 0 and not process.stdout.strip():
            return _failed_outcome(
                process,
                FailureClassification.PROCESS_CRASH,
                f"fake runner crashed with code {process.exit_code}",
                mode=self.mode,
                repetitions=request.repetitions,
            )

        try:
            payload = _FakePayload.model_validate(json.loads(process.stdout))
        except (json.JSONDecodeError, ValidationError) as exc:
            return _failed_outcome(
                process,
                FailureClassification.INVALID_OUTPUT,
                f"fake runner returned invalid structured output: {type(exc).__name__}",
                mode=self.mode,
                repetitions=request.repetitions,
            )

        if payload.status is TrialStatus.SUCCEEDED and process.exit_code == 0:
            return RunOutcome(
                status=TrialStatus.SUCCEEDED,
                repetitions=request.repetitions,
                native_config=payload.native_config,
                process=process,
                metrics=payload.metrics,
                repetition_metrics=payload.repetition_metrics,
                resources=payload.resources,
            )
        if payload.status is TrialStatus.FAILED and payload.failure is not None:
            return RunOutcome(
                status=TrialStatus.FAILED,
                repetitions=request.repetitions,
                native_config=payload.native_config,
                process=process,
                failure=payload.failure,
            )
        return _failed_outcome(
            process,
            FailureClassification.PROCESS_CRASH,
            f"fake runner exited unexpectedly with code {process.exit_code}",
            mode=self.mode,
            repetitions=request.repetitions,
        )


def _failed_outcome(
    process: ProcessResult,
    classification: FailureClassification,
    message: str,
    *,
    mode: FakeMode,
    repetitions: int,
) -> RunOutcome:
    return RunOutcome(
        status=TrialStatus.FAILED,
        repetitions=repetitions,
        native_config={"runtime_mode": "AUTO", "fake_mode": mode.value},
        process=process,
        failure=TrialFailure(
            classification=classification,
            message=message,
            exit_code=process.exit_code,
            details={
                "timed_out": process.timed_out,
                "output_limited": process.output_limited,
                "pipe_drain_timed_out": process.pipe_drain_timed_out,
                "stderr": process.stderr,
            },
        ),
    )
