from __future__ import annotations

from pathlib import Path

import pytest
from tests.factories import make_trial

from local_ai_autotuner.adapters.llama_cpp.adapter import (
    LlamaCppAdapter,
    LlamaCppBinaries,
)
from local_ai_autotuner.domain.configuration import CanonicalConfig
from local_ai_autotuner.experiments.runner import RunnerAdapter, RunRequest


def _request(tmp_path: Path, config: CanonicalConfig) -> RunRequest:
    trial = make_trial()
    model = tmp_path / "model with spaces.gguf"
    model.write_bytes(b"fixture")
    return RunRequest(
        trial_id=trial.trial_id,
        model_path=model,
        canonical_config=config,
        workload=trial.workload,
        repetitions=3,
    )


def _adapter() -> LlamaCppAdapter:
    return LlamaCppAdapter(
        binaries=LlamaCppBinaries(
            bench=Path("C:/llama cpp/llama-bench.exe"),
            server=Path("C:/llama cpp/llama-server.exe"),
        ),
        runtime_version="b1234",
    )


def test_adapter_satisfies_runner_protocol_and_exposes_canonical_capabilities() -> None:
    adapter = _adapter()

    assert isinstance(adapter, RunnerAdapter)
    assert adapter.capabilities.commands == ("bench", "server")
    manifest_json = adapter.capabilities.model_dump_json()
    assert "gpu_layers" in manifest_json
    assert "--n-gpu-layers" not in manifest_json


def test_bench_command_translates_canonical_settings_to_an_argument_array(
    tmp_path: Path,
) -> None:
    request = _request(
        tmp_path,
        CanonicalConfig(
            gpu_layers=34,
            batch_size=1024,
            micro_batch_size=256,
            flash_attention=True,
            threads=8,
        ),
    )

    arguments = _adapter().build_bench_command(request)

    assert arguments[0] == "C:\\llama cpp\\llama-bench.exe"
    assert arguments[arguments.index("--model") + 1] == str(request.model_path.resolve())
    assert arguments[arguments.index("--n-gpu-layers") + 1] == "34"
    assert arguments[arguments.index("--batch-size") + 1] == "1024"
    assert arguments[arguments.index("--ubatch-size") + 1] == "256"
    assert arguments[arguments.index("--flash-attn") + 1] == "on"
    assert arguments[arguments.index("--threads") + 1] == "8"
    assert arguments[arguments.index("--n-prompt") + 1] == "2048"
    assert arguments[arguments.index("--n-gen") + 1] == "512"
    assert arguments[arguments.index("--repetitions") + 1] == "3"
    assert arguments[-2:] == ("--output", "json")


def test_native_auto_omits_optional_runtime_flags(tmp_path: Path) -> None:
    arguments = _adapter().build_bench_command(_request(tmp_path, CanonicalConfig()))

    assert "--n-gpu-layers" not in arguments
    assert "--batch-size" not in arguments
    assert "--ubatch-size" not in arguments
    assert "--flash-attn" not in arguments
    assert "--threads" not in arguments
    assert "context_size" not in CanonicalConfig.model_fields


def test_server_command_derives_total_context_from_workload_concurrency(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path, CanonicalConfig(flash_attention=False))

    arguments = _adapter().build_server_command(request, port=8123)

    assert arguments[0] == "C:\\llama cpp\\llama-server.exe"
    assert arguments[arguments.index("--ctx-size") + 1] == "8192"
    assert arguments[arguments.index("--parallel") + 1] == "1"
    assert arguments[arguments.index("--flash-attn") + 1] == "off"
    assert arguments[arguments.index("--host") + 1] == "127.0.0.1"
    assert arguments[arguments.index("--port") + 1] == "8123"


def test_server_command_rejects_invalid_port(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="port"):
        _adapter().build_server_command(_request(tmp_path, CanonicalConfig()), port=0)


def test_native_bench_command_retains_llama_bench_warmup(tmp_path: Path) -> None:
    arguments = _adapter().build_bench_command(_request(tmp_path, CanonicalConfig()))

    assert "--no-warmup" not in arguments
