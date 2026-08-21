"""Stable telemetry exceptions shared by platform providers."""


class TelemetryUnavailableError(RuntimeError):
    """The requested telemetry provider cannot collect samples."""
