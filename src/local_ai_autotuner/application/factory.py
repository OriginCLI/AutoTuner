"""Default local application compositions for CLI and TUI."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

from platformdirs import user_data_path

from local_ai_autotuner.adapters.fake.demo import create_demo_spec
from local_ai_autotuner.adapters.fake.runner import FakeMode, FakeRunner
from local_ai_autotuner.adapters.llama_cpp.adapter import LlamaCppAdapter
from local_ai_autotuner.adapters.llama_cpp.discovery import (
    LlamaCppRuntimeProbe,
    probe_llama_cpp_runtime,
)
from local_ai_autotuner.application.baseline import (
    BaselineConfiguration,
    create_baseline_spec,
)
from local_ai_autotuner.application.models import DiagnosticSpec, RuntimeExecutables
from local_ai_autotuner.application.service import (
    ApplicationConfigurationError,
    ApplicationService,
)
from local_ai_autotuner.domain.trials import TrialRecord
from local_ai_autotuner.experiments.subprocess import SubprocessExecutor
from local_ai_autotuner.experiments.telemetry import ManagedProcessExecutor
from local_ai_autotuner.storage.sqlite import SQLiteTrialRepository
from local_ai_autotuner.telemetry.providers import (
    NvmlTelemetryProvider,
    TelemetryProvider,
    WindowsTelemetryProvider,
)


def create_inspection_service() -> ApplicationService:
    """Compose non-destructive doctor and inspection use cases."""

    return ApplicationService(
        telemetry=_telemetry_provider(),
        executables=_configured_executables(),
    )


def create_demo_service(
    *, database_path: Path | None = None
) -> tuple[ApplicationService, DiagnosticSpec]:
    """Compose the initial TUI with an explicitly fake diagnostic runner."""

    if database_path is None:
        data_directory = user_data_path("LocalAIAutoTuner", appauthor=False)
        data_directory.mkdir(parents=True, exist_ok=True)
        database_path = data_directory / "results.db"
    repository = SQLiteTrialRepository(database_path)
    repository.migrate()
    repository.recover_interrupted(datetime.now(UTC))
    return (
        ApplicationService(
            repository=repository,
            runner=FakeRunner(FakeMode.SUCCESS),
            telemetry=_telemetry_provider(),
            executables=_configured_executables(),
        ),
        create_demo_spec(),
    )


async def create_baseline_service(
    configuration: BaselineConfiguration,
    *,
    executor: ManagedProcessExecutor | None = None,
    telemetry: TelemetryProvider | None = None,
    probe: LlamaCppRuntimeProbe | None = None,
) -> tuple[ApplicationService, DiagnosticSpec, LlamaCppRuntimeProbe]:
    """Compose one real baseline through the shared application and journal path."""

    current_executor = executor or SubprocessExecutor()
    current_telemetry = telemetry or _telemetry_provider()
    current_probe = probe or await probe_llama_cpp_runtime(
        configuration.llama_dir,
        executor=current_executor,
    )
    if "json" not in current_probe.supported_output_formats:
        raise ApplicationConfigurationError(
            "selected llama-bench does not advertise required JSON output"
        )
    if current_probe.binaries.server is None:
        raise ApplicationConfigurationError(
            "selected standalone llama.cpp directory does not provide llama-server"
        )
    database_path = configuration.database_path or _default_database_path()
    repository = SQLiteTrialRepository(database_path)
    repository.migrate()
    repository.recover_interrupted(datetime.now(UTC))
    spec = create_baseline_spec(
        configuration=configuration,
        binaries=current_probe.binaries,
        telemetry=current_telemetry,
    )
    service = ApplicationService(
        repository=repository,
        runner=LlamaCppAdapter(
            binaries=current_probe.binaries,
            runtime_version=current_probe.build_version or "unreported",
            executor=current_executor,
            telemetry=current_telemetry,
            settings=configuration.execution,
        ),
        telemetry=current_telemetry,
        executables=RuntimeExecutables(
            llama_bench=current_probe.binaries.bench,
            llama_server=current_probe.binaries.server,
        ),
    )
    return service, spec, current_probe


async def run_baseline(configuration: BaselineConfiguration) -> TrialRecord:
    """Run one real baseline and close its owned application composition."""

    service, spec, _probe = await create_baseline_service(configuration)
    try:
        return await service.run_diagnostic(spec)
    finally:
        service.close()


def _telemetry_provider() -> TelemetryProvider:
    nvml = NvmlTelemetryProvider()
    if os.name == "nt":
        return WindowsTelemetryProvider(delegate=nvml)
    return nvml


def _default_database_path() -> Path:
    data_directory = user_data_path("LocalAIAutoTuner", appauthor=False)
    data_directory.mkdir(parents=True, exist_ok=True)
    return data_directory / "results.db"


def _configured_executables() -> RuntimeExecutables:
    bench = os.environ.get("AUTOTUNE_LLAMA_BENCH")
    server = os.environ.get("AUTOTUNE_LLAMA_SERVER")
    return RuntimeExecutables(
        llama_bench=Path(bench) if bench is not None else None,
        llama_server=Path(server) if server is not None else None,
    )
