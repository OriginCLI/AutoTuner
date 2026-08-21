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
    bench_status = "SUCCEEDED" if result.metrics is not None else result.status.value
    server_status = (
        result.server_validation.status.value
        if result.server_validation is not None
        else "unavailable"
    )
    typer.echo(f"llama-bench: {bench_status}")
    typer.echo(f"llama-server: {server_status}")
    if result.server_validation is None:
        typer.echo(
            f"Required context: {result.workload.required_context_tokens} tokens — unavailable"
        )
    else:
        context_status = (
            "validated" if result.server_validation.context_validation_succeeded else "failed"
        )
        typer.echo(
            f"Required context: {result.server_validation.requested_context_tokens} "
            f"tokens — {context_status}"
        )
    if result.metrics is not None:
        typer.echo(f"Prefill: {result.metrics.prefill_tokens_per_second:.2f} tokens/s")
        typer.echo(f"Decode: {result.metrics.decode_tokens_per_second:.2f} tokens/s")
        typer.echo(
            "TTFT: unavailable"
            if result.metrics.ttft_ms is None
            else f"TTFT: {result.metrics.ttft_ms:.2f} ms"
        )
    _emit_resource_summary(result)
    typer.echo(_warning_summary(result))
    if result.failure is not None:
        typer.echo(
            f"Failure: {result.failure.classification.value} — {result.failure.message}",
            err=True,
        )


def _emit_resource_summary(result: TrialRecord) -> None:
    resources = result.resources
    if resources is None:
        typer.echo("Local GPU memory: unavailable")
        typer.echo("Shared/non-local GPU memory: unavailable")
        typer.echo("RAM: unavailable")
        typer.echo("Temperature: unavailable")
        return
    typer.echo(
        _memory_pair(
            "Local GPU memory",
            resources.peak_local_gpu_memory_bytes,
            resources.minimum_local_gpu_memory_budget_bytes,
        )
    )
    typer.echo(
        _memory_pair(
            "Shared/non-local GPU memory",
            resources.peak_non_local_gpu_memory_bytes,
            resources.minimum_non_local_gpu_memory_budget_bytes,
        )
    )
    typer.echo(
        "RAM: unavailable"
        if resources.peak_ram_bytes is None
        else f"RAM: {_format_gib(resources.peak_ram_bytes)}"
    )
    temperatures = tuple(
        sample.temperature_c for sample in resources.telemetry if sample.temperature_c is not None
    )
    typer.echo(
        "Temperature: unavailable"
        if not temperatures
        else f"Temperature: {max(temperatures):.1f} C"
    )


def _memory_pair(label: str, usage: int | None, budget: int | None) -> str:
    if usage is None or budget is None:
        return f"{label}: unavailable"
    return f"{label}: {_format_gib(usage)} / {_format_gib(budget)}"


def _format_gib(value: int) -> str:
    return f"{value / 1024**3:.2f} GiB"


def _warning_summary(result: TrialRecord) -> str:
    warnings: list[str] = []
    if result.spill_diagnosis is not None and result.spill_diagnosis.derived is not None:
        warnings.append(result.spill_diagnosis.derived.value)
    if result.server_validation is not None and result.server_validation.error is not None:
        warnings.append(result.server_validation.error)
    if result.resources is not None and (
        not result.resources.telemetry_available
        or _is_degraded_telemetry_note(result.resources.telemetry_note)
    ):
        warnings.append(result.resources.telemetry_note)
    return "Warnings: " + ("; ".join(warnings) if warnings else "none")


def _is_degraded_telemetry_note(note: str) -> bool:
    normalized = note.casefold()
    return any(
        marker in normalized
        for marker in ("failed", "unavailable", "error", "sampling warning", "correlation")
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
