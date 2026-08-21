from __future__ import annotations

import os
from pathlib import Path

import pytest
from tests.factories import make_trial

from local_ai_autotuner.adapters.fake.runner import FakeMode, FakeRunner
from local_ai_autotuner.domain.trials import FailureClassification, TrialStatus
from local_ai_autotuner.experiments.runner import RunRequest


def _request(tmp_path: Path, repetitions: int = 3) -> RunRequest:
    trial = make_trial()
    model = tmp_path / "fake model.gguf"
    model.write_bytes(b"not used by the isolated fake")
    return RunRequest(
        trial_id=trial.trial_id,
        model_path=model,
        canonical_config=trial.canonical_config,
        workload=trial.workload,
        repetitions=repetitions,
    )


@pytest.mark.asyncio
async def test_fake_runner_executes_success_in_an_isolated_child(tmp_path: Path) -> None:
    outcome = await FakeRunner(FakeMode.SUCCESS).run(_request(tmp_path))

    assert outcome.status is TrialStatus.SUCCEEDED
    assert outcome.metrics is not None
    assert outcome.metrics.decode_tokens_per_second == 50.0
    assert outcome.resources is not None
    assert outcome.process.pid != os.getpid()
    assert outcome.process.exit_code == 0
    assert not outcome.process.timed_out


@pytest.mark.asyncio
async def test_fake_runner_can_model_faster_and_slower_configurations(tmp_path: Path) -> None:
    faster = await FakeRunner(FakeMode.FASTER).run(_request(tmp_path))
    slower = await FakeRunner(FakeMode.SLOWER).run(_request(tmp_path))

    assert faster.metrics is not None
    assert slower.metrics is not None
    assert faster.metrics.decode_tokens_per_second > slower.metrics.decode_tokens_per_second
    assert faster.resources is not None
    assert slower.resources is not None
    assert faster.resources.peak_vram_bytes > slower.resources.peak_vram_bytes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "classification"),
    [
        (FakeMode.GPU_OOM, FailureClassification.GPU_OOM),
        (FakeMode.SYSTEM_OOM, FailureClassification.SYSTEM_OOM),
        (FakeMode.MEMORY_SPILL, FailureClassification.SHARED_MEMORY_SPILL),
        (FakeMode.CRASH, FailureClassification.PROCESS_CRASH),
        (FakeMode.MALFORMED, FailureClassification.INVALID_OUTPUT),
    ],
)
async def test_fake_runner_classifies_failures(
    tmp_path: Path, mode: FakeMode, classification: FailureClassification
) -> None:
    outcome = await FakeRunner(mode).run(_request(tmp_path))

    assert outcome.status is TrialStatus.FAILED
    assert outcome.failure is not None
    assert outcome.failure.classification is classification


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "classification"),
    [
        (FakeMode.HANG, FailureClassification.HANG),
        (FakeMode.TIMEOUT, FailureClassification.TIMEOUT),
    ],
)
async def test_watchdog_terminates_nonresponsive_fake_process(
    tmp_path: Path, mode: FakeMode, classification: FailureClassification
) -> None:
    outcome = await FakeRunner(mode, timeout_seconds=0.1).run(_request(tmp_path))

    assert outcome.status is TrialStatus.FAILED
    assert outcome.failure is not None
    assert outcome.failure.classification is classification
    assert outcome.process.timed_out
    assert outcome.process.exit_code is not None
    assert outcome.process.duration_seconds < 2


@pytest.mark.asyncio
async def test_high_variance_mode_preserves_each_repetition(tmp_path: Path) -> None:
    outcome = await FakeRunner(FakeMode.HIGH_VARIANCE).run(_request(tmp_path, repetitions=4))

    assert outcome.status is TrialStatus.SUCCEEDED
    assert len(outcome.repetition_metrics) == 4
    speeds = {sample.decode_tokens_per_second for sample in outcome.repetition_metrics}
    assert len(speeds) == 4
