from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path

import pytest

from local_ai_autotuner.identity.gguf import (
    InvalidGgufError,
    inspect_gguf,
)


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _metadata_string(key: str, value: str) -> bytes:
    return _gguf_string(key) + struct.pack("<I", 8) + _gguf_string(value)


def _metadata_uint32(key: str, value: int) -> bytes:
    return _gguf_string(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def _valid_gguf(name: str = "Tiny Fixture") -> bytes:
    metadata = b"".join(
        (
            _metadata_string("general.architecture", "llama"),
            _metadata_string("general.name", name),
            _metadata_uint32("general.file_type", 15),
        )
    )
    return struct.pack("<4sIQQ", b"GGUF", 3, 0, 3) + metadata


def test_inspect_gguf_hashes_exact_artifact_and_parses_selected_metadata(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model with spaces.gguf"
    content = _valid_gguf()
    model_path.write_bytes(content)

    identity = inspect_gguf(model_path)

    assert identity.path == model_path.resolve()
    assert identity.size_bytes == len(content)
    assert identity.sha256 == hashlib.sha256(content).hexdigest()
    assert identity.metadata.version == 3
    assert identity.metadata.tensor_count == 0
    assert identity.metadata.metadata_kv_count == 3
    assert identity.metadata.architecture == "llama"
    assert identity.metadata.name == "Tiny Fixture"
    assert identity.metadata.quantization == "file_type:15"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"NOPE" + struct.pack("<IQQ", 3, 0, 0), "magic"),
        (b"GGUF" + struct.pack("<I", 3), "truncated"),
        (struct.pack("<4sIQQ", b"GGUF", 99, 0, 0), "version"),
    ],
)
def test_inspect_gguf_rejects_invalid_headers(tmp_path: Path, content: bytes, message: str) -> None:
    model_path = tmp_path / "invalid.gguf"
    model_path.write_bytes(content)

    with pytest.raises(InvalidGgufError, match=message):
        inspect_gguf(model_path)


def test_inspect_gguf_rejects_directories(tmp_path: Path) -> None:
    with pytest.raises(InvalidGgufError, match="regular file"):
        inspect_gguf(tmp_path)


def test_inspect_gguf_rejects_missing_files(tmp_path: Path) -> None:
    with pytest.raises(InvalidGgufError, match="does not exist"):
        inspect_gguf(tmp_path / "missing.gguf")


def test_inspection_parses_and_hashes_through_one_open_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "model.gguf"
    original_content = _valid_gguf("Artifact One")
    replacement_content = _valid_gguf("Artifact Two")
    assert len(original_content) == len(replacement_content)
    model_path.write_bytes(original_content)
    original_stat = model_path.stat()
    original_open = Path.open
    matching_opens = 0

    def replacing_open(path: Path, *args: object, **kwargs: object):
        nonlocal matching_opens
        if path == model_path.resolve():
            matching_opens += 1
            if matching_opens == 2:
                model_path.write_bytes(replacement_content)
                model_path.touch()
                os.utime(model_path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", replacing_open)

    identity = inspect_gguf(model_path)

    assert matching_opens == 1
    assert identity.metadata.name == "Artifact One"
    assert identity.sha256 == hashlib.sha256(original_content).hexdigest()
