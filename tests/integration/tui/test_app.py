from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import cast

import pytest
from tests.factories import make_real_trial, make_trial
from textual.widgets import Button, Checkbox, Input, Static

from local_ai_autotuner.application.baseline import BaselineConfiguration
from local_ai_autotuner.application.factory import create_demo_service
from local_ai_autotuner.application.models import DiagnosticSpec
from local_ai_autotuner.application.service import ApplicationService
from local_ai_autotuner.domain.trials import TrialRecord, TrialStatus
from local_ai_autotuner.tui.app import AutoTunerApp


class SpyApplicationService:
    def __init__(self) -> None:
        self.calls: list[DiagnosticSpec] = []

    async def run_diagnostic(self, spec: DiagnosticSpec) -> TrialRecord:
        self.calls.append(spec)
        return make_trial(status=TrialStatus.SUCCEEDED)


def _spec() -> DiagnosticSpec:
    trial = make_trial()
    return DiagnosticSpec(
        model=trial.model,
        hardware=trial.hardware,
        environment=trial.environment,
        workload=trial.workload,
        preference=trial.preference,
        canonical_config=trial.canonical_config,
        native_config=trial.native_config,
        repetitions=trial.repetitions,
        benchmark_version=trial.benchmark_version,
    )


@pytest.mark.asyncio
async def test_tui_renders_required_sections_and_calls_application_service() -> None:
    spy = SpyApplicationService()
    app = AutoTunerApp(
        service=cast(ApplicationService, spy),
        diagnostic_spec=_spec(),
        close_service_on_exit=False,
    )

    async with app.run_test(size=(100, 32)) as pilot:
        assert "System" in str(app.query_one("#system", Static).content)
        assert "Model" in str(app.query_one("#model", Static).content)
        assert "Runtime" in str(app.query_one("#runtime", Static).content)
        assert "Workload" in str(app.query_one("#workload", Static).content)
        assert "Preference" in str(app.query_one("#preference", Static).content)

        await pilot.click("#run-diagnostic")
        await pilot.pause()

        assert spy.calls == [_spec()]
        assert "SUCCEEDED" in str(app.query_one("#result", Static).content)


@pytest.mark.asyncio
async def test_tui_requires_real_paths_and_explicit_confirmation() -> None:
    app = AutoTunerApp(
        service=cast(ApplicationService, SpyApplicationService()),
        diagnostic_spec=_spec(),
        baseline_launcher=_successful_baseline,
        close_service_on_exit=False,
    )

    async with app.run_test(size=(110, 45)) as pilot:
        assert "FAKE DIAGNOSTIC" in str(app.query_one("#fake-heading", Static).content)
        assert "REAL LLAMA.CPP BASELINE" in str(app.query_one("#real-heading", Static).content)
        run_button = app.query_one("#run-real", Button)
        assert run_button.disabled

        app.query_one("#model-path", Input).value = r"C:\Models\my model.gguf"
        app.query_one("#llama-dir", Input).value = r"C:\llama cpp\bin"
        await pilot.pause()
        assert run_button.disabled

        app.query_one("#confirm-real", Checkbox).value = True
        await pilot.pause()
        assert not run_button.disabled


@pytest.mark.asyncio
async def test_tui_shows_running_real_metrics_and_unavailable_shared_memory() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    configurations: list[BaselineConfiguration] = []

    async def launch(configuration: BaselineConfiguration) -> TrialRecord:
        configurations.append(configuration)
        started.set()
        await release.wait()
        return _real_success()

    app = AutoTunerApp(
        service=cast(ApplicationService, SpyApplicationService()),
        diagnostic_spec=_spec(),
        baseline_launcher=launch,
        close_service_on_exit=False,
    )

    async with app.run_test(size=(110, 45)) as pilot:
        _configure_real_inputs(app)
        await pilot.pause()
        app.query_one("#run-real", Button).scroll_visible(immediate=True)
        await pilot.pause()
        app.query_one("#run-real", Button).press()
        await pilot.pause()
        await asyncio.wait_for(started.wait(), timeout=1)
        await pilot.pause()

        assert "Running REAL" in str(app.query_one("#real-status", Static).content)
        assert "Telemetry capture: running" in str(app.query_one("#real-telemetry", Static).content)
        assert app.query_one("#run-real", Button).disabled
        assert not app.query_one("#cancel-real", Button).disabled

        release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert configurations == [
            BaselineConfiguration(
                model_path=Path(r"C:\Models\my model.gguf"),
                llama_dir=Path(r"C:\llama cpp\bin"),
            )
        ]
        assert "Trial 0 / Native Baseline" in str(app.query_one("#real-status", Static).content)
        metrics = str(app.query_one("#real-metrics", Static).content)
        assert "Prefill: 920.25 tokens/s" in metrics
        assert "Decode: 55.50 tokens/s" in metrics
        assert "TTFT: 40.00 ms" in metrics
        assert "llama-bench: SUCCEEDED" in str(app.query_one("#real-status", Static).content)
        assert "llama-server: SUCCEEDED" in str(app.query_one("#real-status", Static).content)
        assert "Required context: 8192 tokens" in metrics
        assert "Context validation: succeeded" in metrics
        telemetry = str(app.query_one("#real-telemetry", Static).content)
        assert "NVML" in telemetry
        assert "samples: 1" in telemetry
        assert "Peak VRAM: 8.00 GiB" in telemetry
        assert "GPU utilization: 72.0%" in telemetry
        assert "temperature: 63.0 C" in telemetry
        assert "power: 185.0 W" in telemetry
        assert "graphics clock: 1800 MHz" in telemetry
        assert "memory clock: 9500 MHz" in telemetry
        assert "Local GPU memory: 20.00 GiB / 22.00 GiB" in telemetry
        assert "Shared/non-local GPU memory: 3.00 GiB / 31.00 GiB" in telemetry
        assert "Peak process RAM: 3.00 GiB" in telemetry
        assert "Warnings: none" in str(app.query_one("#real-warnings", Static).content)


@pytest.mark.asyncio
async def test_tui_cancels_real_worker_and_reports_failure() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def hanging_launch(_configuration: BaselineConfiguration) -> TrialRecord:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    app = AutoTunerApp(
        service=cast(ApplicationService, SpyApplicationService()),
        diagnostic_spec=_spec(),
        baseline_launcher=hanging_launch,
        close_service_on_exit=False,
    )

    async with app.run_test(size=(110, 45)) as pilot:
        _configure_real_inputs(app)
        await pilot.pause()
        app.query_one("#run-real", Button).scroll_visible(immediate=True)
        await pilot.pause()
        app.query_one("#run-real", Button).press()
        await pilot.pause()
        await asyncio.wait_for(started.wait(), timeout=1)
        app.query_one("#cancel-real", Button).press()
        await pilot.pause()
        await asyncio.wait_for(cancelled.wait(), timeout=1)
        await pilot.pause()
        assert "CANCELLED" in str(app.query_one("#real-status", Static).content)

    async def failed_launch(_configuration: BaselineConfiguration) -> TrialRecord:
        return make_trial(status=TrialStatus.FAILED)

    failed_app = AutoTunerApp(
        service=cast(ApplicationService, SpyApplicationService()),
        diagnostic_spec=_spec(),
        baseline_launcher=failed_launch,
        close_service_on_exit=False,
    )
    async with failed_app.run_test(size=(110, 45)) as pilot:
        _configure_real_inputs(failed_app)
        await pilot.pause()
        failed_app.query_one("#run-real", Button).scroll_visible(immediate=True)
        await pilot.pause()
        failed_app.query_one("#run-real", Button).press()
        await pilot.pause()
        await failed_app.workers.wait_for_complete()
        await pilot.pause()
        failure = str(failed_app.query_one("#real-failure", Static).content)
        assert "GPU_OOM" in failure
        assert "fake allocation failure" in failure


@pytest.mark.asyncio
async def test_tui_exercises_real_application_fake_runner_and_sqlite(tmp_path: Path) -> None:
    database = tmp_path / "tui-results.db"
    service, spec = create_demo_service(database_path=database)
    app = AutoTunerApp(service=service, diagnostic_spec=spec)

    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.click("#run-diagnostic")
        await pilot.pause(0.5)
        assert "SUCCEEDED" in str(app.query_one("#result", Static).content)

    connection = sqlite3.connect(database)
    try:
        trial_count = connection.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
    finally:
        connection.close()
    assert trial_count == 1


async def _successful_baseline(_configuration: BaselineConfiguration) -> TrialRecord:
    return _real_success()


def _real_success() -> TrialRecord:
    return make_real_trial()


def _configure_real_inputs(app: AutoTunerApp) -> None:
    app.query_one("#model-path", Input).value = r"C:\Models\my model.gguf"
    app.query_one("#llama-dir", Input).value = r"C:\llama cpp\bin"
    app.query_one("#confirm-real", Checkbox).value = True
