"""Minimal Textual proof of the shared application architecture."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

from textual import on
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Button, Checkbox, Footer, Header, Input, Static
from textual.worker import Worker

from local_ai_autotuner.application.baseline import BaselineConfiguration
from local_ai_autotuner.application.factory import create_demo_service, run_baseline
from local_ai_autotuner.application.models import DiagnosticSpec
from local_ai_autotuner.application.service import ApplicationService
from local_ai_autotuner.domain.trials import ResourceUsage, TrialRecord
from local_ai_autotuner.logging_config import configure_logging

logger = logging.getLogger(__name__)
BaselineLauncher = Callable[[BaselineConfiguration], Awaitable[TrialRecord]]


class AutoTunerApp(App[None]):
    """Thin Textual shell over the shared application service."""

    TITLE = "Local AI AutoTuner"
    SUB_TITLE = "Trial 0 diagnostics — fake and real paths remain separate"
    CSS = """
    Screen { align: center top; }
    #panel { width: 96; height: 100%; border: round $accent; padding: 1 2; }
    .heading { height: 2; margin-top: 1; text-style: bold; color: $accent; }
    .section { height: 2; }
    Input { margin-bottom: 1; }
    #run-diagnostic, #run-real, #cancel-real { width: 100%; margin-top: 1; }
    #result { height: 3; margin-top: 1; color: $text-muted; }
    #real-warning { height: 3; color: $warning; }
    #real-status, #real-metrics, #real-telemetry, #real-failure {
        height: auto; min-height: 2; margin-top: 1;
    }
    #real-failure { color: $error; }
    """

    def __init__(
        self,
        *,
        service: ApplicationService,
        diagnostic_spec: DiagnosticSpec,
        baseline_launcher: BaselineLauncher = run_baseline,
        close_service_on_exit: bool = True,
    ) -> None:
        super().__init__()
        self._service = service
        self._diagnostic_spec = diagnostic_spec
        self._baseline_launcher = baseline_launcher
        self._close_service_on_exit = close_service_on_exit
        self._real_worker: Worker[None] | None = None
        self._real_running = False

    def compose(self) -> ComposeResult:
        spec = self._diagnostic_spec
        yield Header()
        with VerticalScroll(id="panel"):
            yield Static("FAKE DIAGNOSTIC", id="fake-heading", classes="heading")
            yield Static(
                f"System       {spec.environment.os.system}", id="system", classes="section"
            )
            yield Static(f"Model        {spec.model.metadata.name}", id="model", classes="section")
            yield Static("Runtime      Fake runner", id="runtime", classes="section")
            yield Static(f"Workload     {spec.workload.name}", id="workload", classes="section")
            yield Static(
                f"Preference   {spec.preference.value}", id="preference", classes="section"
            )
            yield Button("Run Fake Diagnostic", id="run-diagnostic")
            yield Static("Ready — fake data is clearly labeled.", id="result")
            yield Static("REAL LLAMA.CPP BASELINE", id="real-heading", classes="heading")
            yield Static(
                "Loads a local model and consumes CPU, GPU, and RAM. This runs Trial 0 "
                "with native automatic settings; it does not optimize.",
                id="real-warning",
            )
            yield Input(placeholder="Exact local GGUF model path", id="model-path")
            yield Input(placeholder="Standalone llama.cpp directory", id="llama-dir")
            yield Input(placeholder="Optional SQLite database path", id="database-path")
            yield Checkbox(
                "I understand this launches a real resource-consuming benchmark.",
                id="confirm-real",
            )
            yield Button("Run Real Baseline", id="run-real", variant="primary", disabled=True)
            yield Button("Cancel Real Baseline", id="cancel-real", disabled=True)
            yield Static("Ready — select both paths and confirm execution.", id="real-status")
            yield Static("Metrics unavailable until a real run completes.", id="real-metrics")
            yield Static("Shared GPU memory telemetry: unavailable", id="real-telemetry")
            yield Static("", id="real-failure")
        yield Footer()

    @on(Input.Changed)
    @on(Checkbox.Changed, "#confirm-real")
    def update_real_launch_state(self, _event: Input.Changed | Checkbox.Changed) -> None:
        """Enable real execution only after complete inputs and explicit confirmation."""

        self._sync_real_controls()

    @on(Button.Pressed, "#run-diagnostic")
    async def run_diagnostic(self, event: Button.Pressed) -> None:
        """Delegate the button action to the application layer."""

        button = event.button
        result_widget = self.query_one("#result", Static)
        button.disabled = True
        result_widget.update("Running isolated fake diagnostic…")
        try:
            result = await self._service.run_diagnostic(self._diagnostic_spec)
        except Exception:
            logger.exception("diagnostic failed", extra={"event": "tui_diagnostic_failed"})
            result_widget.update("FAILED — inspect structured logs for details.")
        else:
            result_widget.update(f"{result.status.value} — trial {result.trial_id}")
        finally:
            button.disabled = False

    @on(Button.Pressed, "#run-real")
    def run_real_baseline(self) -> None:
        """Start the explicit real baseline in a cancellable Textual worker."""

        try:
            configuration = self._real_configuration()
        except ValueError as exc:
            self.query_one("#real-status", Static).update(f"REFUSED — {exc}")
            self._sync_real_controls()
            return
        self._real_running = True
        self.query_one("#real-status", Static).update(
            "Running REAL llama.cpp baseline — Trial 0 / Native Baseline…"
        )
        self.query_one("#real-metrics", Static).update("Waiting for native repetitions…")
        self.query_one("#real-telemetry", Static).update(
            "Telemetry capture: running — samples will be persisted with Trial 0.\n"
            "Shared GPU memory telemetry: unavailable unless measured."
        )
        self.query_one("#real-failure", Static).update("")
        self._sync_real_controls()
        self._real_worker = self.run_worker(
            self._execute_real_baseline(configuration),
            name="real-llama-baseline",
            group="real-baseline",
            exclusive=True,
            exit_on_error=False,
        )

    @on(Button.Pressed, "#cancel-real")
    def cancel_real_baseline(self) -> None:
        """Cancel the supervised real baseline worker and its child process tree."""

        if self._real_worker is not None:
            self.query_one("#real-status", Static).update("Cancelling REAL llama.cpp baseline…")
            self._real_worker.cancel()

    async def _execute_real_baseline(self, configuration: BaselineConfiguration) -> None:
        try:
            result = await self._baseline_launcher(configuration)
        except asyncio.CancelledError:
            self.query_one("#real-status", Static).update(
                "CANCELLED — supervised cleanup completed; no optimization ran."
            )
            self.query_one("#real-metrics", Static).update("Metrics unavailable.")
            self.query_one("#real-telemetry", Static).update(
                "Telemetry capture stopped by cancellation.\n"
                "Shared GPU memory telemetry: unavailable."
            )
            raise
        except Exception as exc:
            logger.exception("real baseline failed", extra={"event": "tui_real_baseline_failed"})
            self.query_one("#real-status", Static).update("FAILED — real baseline did not run.")
            self.query_one("#real-metrics", Static).update("Metrics unavailable.")
            self.query_one("#real-telemetry", Static).update(
                "Telemetry capture unavailable.\nShared GPU memory telemetry: unavailable."
            )
            self.query_one("#real-failure", Static).update(f"Failure: {exc}")
        else:
            self._render_real_result(result)
        finally:
            self._real_running = False
            self._real_worker = None
            self._sync_real_controls()

    def _render_real_result(self, result: TrialRecord) -> None:
        self.query_one("#real-status", Static).update(
            f"{result.status.value} — Trial 0 / Native Baseline — {result.trial_id}"
        )
        if result.metrics is None:
            metrics_text = "Metrics unavailable."
        else:
            ttft = (
                "TTFT: unavailable"
                if result.metrics.ttft_ms is None
                else f"TTFT: {result.metrics.ttft_ms:.2f} ms"
            )
            metrics_text = (
                f"Prefill: {result.metrics.prefill_tokens_per_second:.2f} tokens/s | "
                f"Decode: {result.metrics.decode_tokens_per_second:.2f} tokens/s | {ttft}"
            )
        self.query_one("#real-metrics", Static).update(metrics_text)
        self.query_one("#real-telemetry", Static).update(_format_resource_summary(result.resources))
        failure_text = ""
        if result.failure is not None:
            failure_text = (
                f"Failure: {result.failure.classification.value} — {result.failure.message}"
            )
        self.query_one("#real-failure", Static).update(failure_text)

    def _real_configuration(self) -> BaselineConfiguration:
        model_path = self.query_one("#model-path", Input).value.strip()
        llama_dir = self.query_one("#llama-dir", Input).value.strip()
        confirmed = self.query_one("#confirm-real", Checkbox).value
        if not model_path or not llama_dir or not confirmed:
            raise ValueError("model path, runtime directory, and confirmation are required")
        database_value = self.query_one("#database-path", Input).value.strip()
        return BaselineConfiguration(
            model_path=Path(model_path),
            llama_dir=Path(llama_dir),
            database_path=Path(database_value) if database_value else None,
        )

    def _sync_real_controls(self) -> None:
        model_ready = bool(self.query_one("#model-path", Input).value.strip())
        runtime_ready = bool(self.query_one("#llama-dir", Input).value.strip())
        confirmed = self.query_one("#confirm-real", Checkbox).value
        self.query_one("#run-real", Button).disabled = bool(
            self._real_running or not (model_ready and runtime_ready and confirmed)
        )
        self.query_one("#cancel-real", Button).disabled = not self._real_running

    def on_unmount(self) -> None:
        if self._real_worker is not None:
            self._real_worker.cancel()
        if self._close_service_on_exit:
            self._service.close()


def main() -> None:
    """Launch the default fake-runner TUI composition."""

    configure_logging()
    service, spec = create_demo_service()
    AutoTunerApp(service=service, diagnostic_spec=spec).run()


def _format_resource_summary(resources: ResourceUsage | None) -> str:
    if resources is None:
        return "Telemetry: unavailable; samples: 0\nShared GPU memory telemetry: unavailable"
    availability = "available" if resources.telemetry_available else "unavailable"
    lines = [
        f"Telemetry: {resources.telemetry_provider} — {availability}; "
        f"samples: {len(resources.telemetry)}"
    ]
    peaks: list[str] = []
    if resources.peak_vram_bytes is not None:
        peaks.append(f"Peak VRAM: {_format_bytes(resources.peak_vram_bytes)}")
    if resources.peak_ram_bytes is not None:
        peaks.append(f"Peak process RAM: {_format_bytes(resources.peak_ram_bytes)}")
    if peaks:
        lines.append(" | ".join(peaks))

    utilization = tuple(
        sample.gpu_utilization_percent
        for sample in resources.telemetry
        if sample.gpu_utilization_percent is not None
    )
    temperatures = tuple(
        sample.temperature_c for sample in resources.telemetry if sample.temperature_c is not None
    )
    power = tuple(
        sample.power_watts for sample in resources.telemetry if sample.power_watts is not None
    )
    graphics_clocks = tuple(
        sample.graphics_clock_mhz
        for sample in resources.telemetry
        if sample.graphics_clock_mhz is not None
    )
    memory_clocks = tuple(
        sample.memory_clock_mhz
        for sample in resources.telemetry
        if sample.memory_clock_mhz is not None
    )
    observed: list[str] = []
    if utilization:
        observed.append(f"GPU utilization: {max(utilization):.1f}%")
    if temperatures:
        observed.append(f"temperature: {max(temperatures):.1f} C")
    if power:
        observed.append(f"power: {max(power):.1f} W")
    if graphics_clocks:
        observed.append(f"graphics clock: {max(graphics_clocks):.0f} MHz")
    if memory_clocks:
        observed.append(f"memory clock: {max(memory_clocks):.0f} MHz")
    if observed:
        lines.append(" | ".join(observed))
    lines.append(
        "Shared GPU memory telemetry: available"
        if resources.shared_gpu_memory_available
        else "Shared GPU memory telemetry: unavailable"
    )
    return "\n".join(lines)


def _format_bytes(value: int) -> str:
    return f"{value / 1024**3:.2f} GiB"


if __name__ == "__main__":
    main()
