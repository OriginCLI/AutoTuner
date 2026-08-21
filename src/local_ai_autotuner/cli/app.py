"""Installed `autotune` command-line interface."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated

import typer

from local_ai_autotuner.adapters.llama_cpp.discovery import (
    LlamaCppRuntimeDiscoveryError,
    LlamaCppRuntimeProbe,
)
from local_ai_autotuner.application.baseline import BaselineConfiguration
from local_ai_autotuner.application.factory import (
    create_baseline_service,
    create_inspection_service,
)
from local_ai_autotuner.application.models import DiagnosticSpec
from local_ai_autotuner.application.service import (
    ApplicationConfigurationError,
    ApplicationService,
)
from local_ai_autotuner.domain.trials import TrialRecord, TrialStatus
from local_ai_autotuner.identity.gguf import InvalidGgufError
from local_ai_autotuner.logging_config import configure_logging

BaselineFactory = Callable[
    [BaselineConfiguration],
    Awaitable[tuple[ApplicationService, DiagnosticSpec, LlamaCppRuntimeProbe]],
]


def create_cli(  # noqa: PLR0915 - command declarations are intentionally colocated
    service: ApplicationService | None = None,
    *,
    baseline_factory: BaselineFactory = create_baseline_service,
) -> typer.Typer:
    """Create a CLI, optionally bound to an injected application service."""

    cli = typer.Typer(
        name="autotune",
        help="Diagnose and inspect local LLM inference environments.",
        no_args_is_help=True,
        pretty_exceptions_enable=False,
    )

    @cli.command()
    def doctor(
        json_output: Annotated[
            bool, typer.Option("--json", help="Emit the full report as JSON.")
        ] = False,
        llama_dir: Annotated[
            Path | None,
            typer.Option(
                "--llama-dir",
                help="Explicit standalone llama.cpp directory to probe.",
            ),
        ] = None,
    ) -> None:
        """Report local runtime and telemetry availability without stressing hardware."""

        current, owned = _current_service(service)
        try:
            try:
                report = (
                    asyncio.run(current.doctor_with_runtime(llama_dir))
                    if llama_dir is not None
                    else current.doctor()
                )
            except (LlamaCppRuntimeDiscoveryError, OSError, ValueError) as exc:
                typer.echo(f"Error: {exc}", err=True)
                raise typer.Exit(code=2) from exc
            if json_output:
                typer.echo(report.model_dump_json(indent=2))
                return
            typer.echo(f"Local AI AutoTuner {report.application_version}")
            typer.echo(f"OS: {report.os.system} {report.os.release} ({report.os.machine})")
            typer.echo(f"Python: {report.python_version}")
            typer.echo(f"Telemetry: {report.telemetry.provider} - {report.telemetry.reason}")
            typer.echo(f"llama-bench: {report.llama_bench.note}")
            typer.echo(f"llama-server: {report.llama_server.note}")
            if report.llama_cpp_probe is not None:
                probe = report.llama_cpp_probe
                typer.echo(f"Standalone runtime: {probe.directory}")
                typer.echo(
                    "Structured output: "
                    + (", ".join(probe.supported_output_formats) or "unavailable")
                )
                typer.echo(f"Runtime build: {probe.build_version_note}")
                if probe.device_probe_attempted:
                    typer.echo(f"Backend/devices: {probe.device_output or 'unavailable'}")
        finally:
            if owned:
                current.close()

    @cli.command("inspect")
    def inspect_command(
        model: Annotated[Path, typer.Argument(help="Local GGUF model path")],
    ) -> None:
        """Hash and parse bounded metadata from one exact local GGUF artifact."""

        current, owned = _current_service(service)
        try:
            try:
                identity = current.inspect(model)
            except InvalidGgufError as exc:
                typer.echo(f"Error: {exc}", err=True)
                raise typer.Exit(code=2) from exc
            typer.echo(identity.model_dump_json(indent=2))
        finally:
            if owned:
                current.close()

    @cli.command()
    def baseline(  # noqa: PLR0913, PLR0917 - Typer maps the command parameters
        model: Annotated[Path, typer.Argument(help="Exact local GGUF model path")],
        llama_dir: Annotated[
            Path,
            typer.Option("--llama-dir", help="Explicit standalone llama.cpp directory."),
        ],
        execute: Annotated[
            bool,
            typer.Option(
                "--execute",
                help="Deliberately launch the real resource-consuming benchmark.",
            ),
        ] = False,
        json_output: Annotated[
            bool, typer.Option("--json", help="Emit the complete TrialRecord as JSON.")
        ] = False,
        database: Annotated[
            Path | None,
            typer.Option("--database", help="SQLite results database path."),
        ] = None,
        repetitions: Annotated[
            int,
            typer.Option("--repetitions", min=3, help="Measured native repetitions."),
        ] = 5,
    ) -> None:
        """Run one REAL llama.cpp native baseline; never optimize settings."""

        if not execute:
            typer.echo("REAL LLAMA.CPP BASELINE — execution refused.", err=True)
            typer.echo(
                "This launches a real local model and consumes CPU/GPU/RAM; "
                "it is a baseline, not optimization.",
                err=True,
            )
            typer.echo("Repeat the command with --execute to opt in.", err=True)
            raise typer.Exit(code=2)
        configuration = BaselineConfiguration(
            model_path=model,
            llama_dir=llama_dir,
            database_path=database,
            repetitions=repetitions,
        )
        try:
            result = asyncio.run(_run_baseline(configuration, baseline_factory))
        except (
            ApplicationConfigurationError,
            InvalidGgufError,
            LlamaCppRuntimeDiscoveryError,
            OSError,
            ValueError,
        ) as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        if json_output:
            typer.echo(result.model_dump_json(indent=2))
        else:
            _emit_baseline_result(result)
        if result.status is not TrialStatus.SUCCEEDED:
            raise typer.Exit(code=1)

    return cli


async def _run_baseline(
    configuration: BaselineConfiguration,
    factory: BaselineFactory,
) -> TrialRecord:
    service, spec, _probe = await factory(configuration)
    try:
        return await service.run_diagnostic(spec)
    finally:
        service.close()


def _emit_baseline_result(result: TrialRecord) -> None:
    typer.echo("REAL LLAMA.CPP BASELINE")
    typer.echo(f"{result.status.value} — Trial 0 / Native Baseline — {result.trial_id}")
    if result.metrics is not None:
        typer.echo(f"Prefill: {result.metrics.prefill_tokens_per_second:.2f} tokens/s")
        typer.echo(f"Decode: {result.metrics.decode_tokens_per_second:.2f} tokens/s")
        typer.echo(
            "TTFT: unavailable"
            if result.metrics.ttft_ms is None
            else f"TTFT: {result.metrics.ttft_ms:.2f} ms"
        )
    shared_available = bool(
        result.resources is not None and result.resources.shared_gpu_memory_available
    )
    typer.echo(
        "Shared GPU memory telemetry: available"
        if shared_available
        else "Shared GPU memory telemetry: unavailable"
    )
    if result.failure is not None:
        typer.echo(
            f"Failure: {result.failure.classification.value} — {result.failure.message}",
            err=True,
        )


def _current_service(
    configured: ApplicationService | None,
) -> tuple[ApplicationService, bool]:
    if configured is not None:
        return configured, False
    return create_inspection_service(), True


app = create_cli()


def main() -> None:
    """Run the installed CLI with structured logging enabled."""

    configure_logging()
    app()


if __name__ == "__main__":
    main()
