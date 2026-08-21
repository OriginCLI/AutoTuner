from __future__ import annotations

import json
import logging

from local_ai_autotuner.logging_config import JsonLogFormatter


def test_json_log_formatter_preserves_structured_event_fields() -> None:
    record = logging.LogRecord(
        name="local_ai_autotuner.application",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="trial finished",
        args=(),
        exc_info=None,
    )
    record.event = "trial_finished"
    record.trial_id = "trial-123"
    record.status = "SUCCEEDED"

    payload = json.loads(JsonLogFormatter().format(record))

    assert payload["level"] == "INFO"
    assert payload["message"] == "trial finished"
    assert payload["event"] == "trial_finished"
    assert payload["trial_id"] == "trial-123"
    assert payload["status"] == "SUCCEEDED"
