"""Bounded inspection for exact local GGUF artifacts."""

from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path
from typing import BinaryIO, Final

from local_ai_autotuner.domain.identity import ModelArtifactIdentity, ParsedModelMetadata

GGUF_MAGIC: Final = b"GGUF"
SUPPORTED_VERSIONS: Final = frozenset({2, 3})
MAX_METADATA_ENTRIES: Final = 1_000_000
MAX_STRING_BYTES: Final = 64 * 1024 * 1024
MAX_ARRAY_ELEMENTS: Final = 10_000_000
MAX_METADATA_BYTES: Final = 512 * 1024 * 1024
HASH_CHUNK_BYTES: Final = 1024 * 1024

_SCALAR_FORMATS: Final[dict[int, str]] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_STRING_TYPE: Final = 8
_ARRAY_TYPE: Final = 9


class InvalidGgufError(ValueError):
    """The selected artifact is missing, unsafe, or not a supported GGUF file."""


class ArtifactChangedError(InvalidGgufError):
    """The artifact changed while its identity was being computed."""


class _Reader:
    """Little-endian reader with file and metadata-scan bounds."""

    def __init__(self, stream: BinaryIO, size_bytes: int) -> None:
        self._stream = stream
        self._size_bytes = size_bytes
        self._metadata_start = stream.tell()

    def _check_bounds(self, size: int) -> None:
        if size < 0 or self._stream.tell() + size > self._size_bytes:
            raise InvalidGgufError("truncated GGUF metadata")
        if self._stream.tell() + size - self._metadata_start > MAX_METADATA_BYTES:
            raise InvalidGgufError("GGUF metadata exceeds the inspection limit")

    def read_exact(self, size: int) -> bytes:
        self._check_bounds(size)
        data = self._stream.read(size)
        if len(data) != size:
            raise InvalidGgufError("truncated GGUF metadata")
        return data

    def skip_exact(self, size: int) -> None:
        self._check_bounds(size)
        self._stream.seek(size, 1)

    def unpack(self, format_string: str) -> int | float | bool:
        value = struct.unpack(format_string, self.read_exact(struct.calcsize(format_string)))[0]
        if not isinstance(value, (int, float, bool)):
            raise InvalidGgufError("unsupported GGUF scalar value")
        return value

    def read_u32(self) -> int:
        return int(self.unpack("<I"))

    def read_u64(self) -> int:
        return int(self.unpack("<Q"))

    def read_string(self) -> str:
        length = self.read_u64()
        if length > MAX_STRING_BYTES:
            raise InvalidGgufError("GGUF string exceeds the inspection limit")
        try:
            return self.read_exact(length).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InvalidGgufError("GGUF metadata contains invalid UTF-8") from exc

    def skip_string(self) -> None:
        length = self.read_u64()
        if length > MAX_STRING_BYTES:
            raise InvalidGgufError("GGUF string exceeds the inspection limit")
        self.skip_exact(length)

    def read_value(self, value_type: int) -> int | float | bool | str | None:
        if value_type == _STRING_TYPE:
            return self.read_string()
        if value_type == _ARRAY_TYPE:
            self.skip_array()
            return None
        format_string = _SCALAR_FORMATS.get(value_type)
        if format_string is None:
            raise InvalidGgufError(f"unsupported GGUF metadata type {value_type}")
        return self.unpack(format_string)

    def skip_array(self) -> None:
        item_type = self.read_u32()
        count = self.read_u64()
        if count > MAX_ARRAY_ELEMENTS:
            raise InvalidGgufError("GGUF metadata array exceeds the inspection limit")
        if item_type == _ARRAY_TYPE:
            raise InvalidGgufError("nested GGUF metadata arrays are unsupported")
        if item_type == _STRING_TYPE:
            for _ in range(count):
                self.skip_string()
            return
        format_string = _SCALAR_FORMATS.get(item_type)
        if format_string is None:
            raise InvalidGgufError(f"unsupported GGUF array type {item_type}")
        self.skip_exact(struct.calcsize(format_string) * count)


def _parse_metadata(
    stream: BinaryIO, size_bytes: int
) -> tuple[int, int, int, dict[str, int | float | bool | str]]:
    header = stream.read(struct.calcsize("<4sIQQ"))
    if len(header) != struct.calcsize("<4sIQQ"):
        raise InvalidGgufError("truncated GGUF header")
    magic, version, tensor_count, metadata_count = struct.unpack("<4sIQQ", header)
    if magic != GGUF_MAGIC:
        raise InvalidGgufError("invalid GGUF magic")
    if version not in SUPPORTED_VERSIONS:
        raise InvalidGgufError(f"unsupported GGUF version {version}")
    if metadata_count > MAX_METADATA_ENTRIES:
        raise InvalidGgufError("GGUF metadata entry count exceeds the inspection limit")

    reader = _Reader(stream, size_bytes)
    selected: dict[str, int | float | bool | str] = {}
    selected_keys = {"general.architecture", "general.name", "general.file_type"}
    for _ in range(metadata_count):
        key = reader.read_string()
        value_type = reader.read_u32()
        value = reader.read_value(value_type)
        if key in selected_keys and value is not None:
            selected[key] = value
    return version, tensor_count, metadata_count, selected


def _sha256(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    stream.seek(0)
    while chunk := stream.read(HASH_CHUNK_BYTES):
        digest.update(chunk)
    return digest.hexdigest()


def inspect_gguf(path: Path) -> ModelArtifactIdentity:
    """Return the exact identity and bounded parsed metadata for a local GGUF file."""

    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise InvalidGgufError(f"model path does not exist: {path}") from exc
    if not resolved.is_file():
        raise InvalidGgufError(f"model path is not a regular file: {resolved}")

    with resolved.open("rb") as stream:
        before = _file_stat(stream)
        version, tensor_count, metadata_count, selected = _parse_metadata(stream, before.st_size)
        digest = _sha256(stream)
        handle_after = _file_stat(stream)
        path_after = resolved.stat()
    handle_identity = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    if handle_identity != (
        handle_after.st_dev,
        handle_after.st_ino,
        handle_after.st_size,
        handle_after.st_mtime_ns,
    ) or handle_identity != (
        path_after.st_dev,
        path_after.st_ino,
        path_after.st_size,
        path_after.st_mtime_ns,
    ):
        raise ArtifactChangedError("model artifact changed during inspection")

    architecture = selected.get("general.architecture")
    name = selected.get("general.name")
    file_type = selected.get("general.file_type")
    metadata = ParsedModelMetadata(
        format="gguf",
        version=version,
        tensor_count=tensor_count,
        metadata_kv_count=metadata_count,
        architecture=architecture if isinstance(architecture, str) else None,
        name=name if isinstance(name, str) else None,
        quantization=f"file_type:{file_type}" if isinstance(file_type, int) else None,
    )
    return ModelArtifactIdentity(
        path=resolved,
        size_bytes=before.st_size,
        modified_at_ns=before.st_mtime_ns,
        sha256=digest,
        metadata=metadata,
    )


def _file_stat(stream: BinaryIO) -> os.stat_result:
    return os.fstat(stream.fileno())
