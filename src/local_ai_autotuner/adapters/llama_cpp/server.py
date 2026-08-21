"""Bounded loopback HTTP/SSE client for one llama-server validation request."""

from __future__ import annotations

import asyncio
import codecs
import json
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter
from typing import TypeAlias

from pydantic import JsonValue, TypeAdapter

from local_ai_autotuner.domain.trials import NativeServerTiming, ServerStreamMeasurement

DEFAULT_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_HEADER_BYTES = 64 * 1024
READ_BYTES = 64 * 1024
MAX_PORT = 65_535
HTTP_OK = 200
HTTP_SERVICE_UNAVAILABLE = 503
HTTP_SUCCESS_END = 300
MINIMUM_STATUS_PARTS = 2
TIMING_BOUNDARY = "request dispatch to first generated content event"
_JSON_DICT = TypeAdapter(dict[str, JsonValue])
_Headers: TypeAlias = dict[str, str]


class LlamaServerError(RuntimeError):
    """Base error for bounded llama-server protocol operations."""


class LlamaServerReadinessError(LlamaServerError):
    """The server did not become healthy within its readiness bound."""


class LlamaServerProcessExitedError(LlamaServerReadinessError):
    """The supervised server process exited before it became ready."""


class LlamaServerRequestTimeoutError(LlamaServerError):
    """The streaming request exceeded its request bound."""


class LlamaServerProtocolError(LlamaServerError):
    """The server returned malformed or incomplete HTTP/SSE data."""


class LlamaServerHttpError(LlamaServerError):
    """The server returned a non-success HTTP response."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"llama-server HTTP {status_code}: {message}")
        self.status_code = status_code


@dataclass(frozen=True)
class _ResponseHead:
    status_code: int
    headers: _Headers


@dataclass
class _StreamState:
    buffer: str = ""
    first_content_at: datetime | None = None
    first_content_elapsed: float | None = None
    content_events: int = 0
    text_characters: int = 0
    usage: dict[str, JsonValue] | None = None
    timings: dict[str, JsonValue] | None = None
    done: bool = False


class LlamaServerClient:
    """Talk only to one explicit loopback llama-server port."""

    def __init__(
        self,
        *,
        port: int,
        host: str = "127.0.0.1",
        api_key: str | None = None,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        if host not in {"127.0.0.1", "::1"}:
            raise ValueError("llama-server client permits loopback addresses only")
        if not 1 <= port <= MAX_PORT:
            raise ValueError("server port must be between 1 and 65535")
        if max_response_bytes <= 0:
            raise ValueError("maximum response bytes must be positive")
        self._host = host
        self._port = port
        self._api_key = api_key
        self._max_response_bytes = max_response_bytes

    async def wait_until_ready(
        self,
        *,
        timeout_seconds: float,
        poll_interval_seconds: float = 0.05,
        is_process_running: Callable[[], bool] | None = None,
    ) -> float:
        """Poll the documented health endpoint until status is ok."""

        if timeout_seconds <= 0 or poll_interval_seconds <= 0:
            raise ValueError("readiness timeout and poll interval must be positive")
        started = perf_counter()
        deadline = asyncio.get_running_loop().time() + timeout_seconds
        last_error = "server remained unavailable"
        while True:
            if is_process_running is not None and not is_process_running():
                raise LlamaServerProcessExitedError("llama-server process exited before readiness")
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise LlamaServerReadinessError(last_error)
            try:
                ready = await asyncio.wait_for(self._health_ready(), timeout=remaining)
            except (OSError, TimeoutError, LlamaServerProtocolError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                ready = False
            if ready:
                return (perf_counter() - started) * 1000
            if is_process_running is not None and not is_process_running():
                raise LlamaServerProcessExitedError("llama-server process exited before readiness")
            await asyncio.sleep(min(poll_interval_seconds, max(0, remaining)))

    async def stream_completion(
        self,
        *,
        prompt: str | tuple[int, ...],
        max_tokens: int,
        timeout_seconds: float,
    ) -> ServerStreamMeasurement:
        """Perform one bounded streaming completion and retain separate timing sources."""

        if not prompt:
            raise ValueError("streaming validation requires a non-empty prompt")
        if max_tokens <= 0 or timeout_seconds <= 0:
            raise ValueError("max tokens and request timeout must be positive")
        try:
            async with asyncio.timeout(timeout_seconds):
                return await self._stream_completion(prompt=prompt, max_tokens=max_tokens)
        except TimeoutError as exc:
            raise LlamaServerRequestTimeoutError(
                f"streaming request exceeded {timeout_seconds:.3f} seconds"
            ) from exc

    async def reported_context_tokens(self, *, timeout_seconds: float) -> int:
        """Read the per-slot context reported by llama-server itself."""

        payload = await self._bounded_json_request(
            method="GET",
            path="/props",
            timeout_seconds=timeout_seconds,
        )
        settings = payload.get("default_generation_settings")
        if not isinstance(settings, dict):
            raise LlamaServerProtocolError("server properties omit generation settings")
        context = _integer_value(_JSON_DICT.validate_python(settings), "n_ctx")
        if context is None or context <= 0:
            raise LlamaServerProtocolError("server properties omit a positive n_ctx")
        return context

    async def exact_prompt_tokens(
        self,
        *,
        requested_tokens: int,
        timeout_seconds: float,
    ) -> tuple[int, ...]:
        """Tokenize deterministic text and return exactly the requested token count."""

        if requested_tokens <= 0:
            raise ValueError("requested prompt tokens must be positive")
        payload = await self._bounded_json_request(
            method="POST",
            path="/tokenize",
            timeout_seconds=timeout_seconds,
            json_payload={
                "content": "benchmark " * requested_tokens,
                "add_special": False,
                "parse_special": False,
            },
        )
        values = payload.get("tokens")
        if not isinstance(values, list):
            raise LlamaServerProtocolError("tokenize response omits a token array")
        tokens = tuple(
            value
            for value in values
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        )
        if len(tokens) != len(values) or len(tokens) < requested_tokens:
            raise LlamaServerProtocolError(
                "tokenize response cannot supply the requested prompt length"
            )
        return tokens[:requested_tokens]

    async def _bounded_json_request(
        self,
        *,
        method: str,
        path: str,
        timeout_seconds: float,
        json_payload: dict[str, JsonValue] | None = None,
    ) -> dict[str, JsonValue]:
        if timeout_seconds <= 0:
            raise ValueError("request timeout must be positive")
        try:
            async with asyncio.timeout(timeout_seconds):
                return await self._json_request(
                    method=method,
                    path=path,
                    json_payload=json_payload,
                )
        except TimeoutError as exc:
            raise LlamaServerRequestTimeoutError(
                f"{method} {path} exceeded {timeout_seconds:.3f} seconds"
            ) from exc

    async def _json_request(
        self,
        *,
        method: str,
        path: str,
        json_payload: dict[str, JsonValue] | None,
    ) -> dict[str, JsonValue]:
        reader, writer = await asyncio.open_connection(
            self._host,
            self._port,
            limit=MAX_HEADER_BYTES,
        )
        body = (
            json.dumps(json_payload, separators=(",", ":")).encode()
            if json_payload is not None
            else b""
        )
        request = (
            f"{method} {path} HTTP/1.1\r\nHost: {self._host}:{self._port}\r\n".encode()
            + b"Accept: application/json\r\n"
            + self._authorization_header()
            + b"Connection: close\r\n"
        )
        if body:
            request += (
                b"Content-Type: application/json\r\n" + f"Content-Length: {len(body)}\r\n".encode()
            )
        request += b"\r\n" + body
        try:
            writer.write(request)
            await writer.drain()
            head = await _read_response_head(reader)
            response = await _read_body(reader, head.headers, self._max_response_bytes)
            if head.status_code < HTTP_OK or head.status_code >= HTTP_SUCCESS_END:
                raise LlamaServerHttpError(head.status_code, _http_error_message(response))
            return _decode_json_object(response)
        finally:
            await _close_writer(writer)

    async def _health_ready(self) -> bool:
        reader, writer = await asyncio.open_connection(
            self._host,
            self._port,
            limit=MAX_HEADER_BYTES,
        )
        try:
            writer.write(
                b"GET /health HTTP/1.1\r\n"
                + f"Host: {self._host}:{self._port}\r\n".encode()
                + b"Accept: application/json\r\n"
                + self._authorization_header()
                + b"Connection: close\r\n\r\n"
            )
            await writer.drain()
            head = await _read_response_head(reader)
            body = await _read_body(reader, head.headers, self._max_response_bytes)
            if head.status_code == HTTP_SERVICE_UNAVAILABLE:
                return False
            if head.status_code != HTTP_OK:
                raise LlamaServerProtocolError(f"health endpoint returned {head.status_code}")
            payload = _decode_json_object(body)
            return payload.get("status") == "ok"
        finally:
            await _close_writer(writer)

    async def _stream_completion(
        self, *, prompt: str | tuple[int, ...], max_tokens: int
    ) -> ServerStreamMeasurement:
        reader, writer = await asyncio.open_connection(
            self._host,
            self._port,
            limit=MAX_HEADER_BYTES,
        )
        payload = json.dumps(
            {
                "model": "local-model",
                "prompt": prompt,
                "max_tokens": max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
                "ignore_eos": True,
            },
            separators=(",", ":"),
        ).encode()
        request = (
            b"POST /v1/completions HTTP/1.1\r\n"
            + f"Host: {self._host}:{self._port}\r\n".encode()
            + b"Content-Type: application/json\r\nAccept: text/event-stream\r\n"
            + self._authorization_header()
            + f"Content-Length: {len(payload)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + payload
        )
        started_at = datetime.now(UTC)
        started = perf_counter()
        try:
            writer.write(request)
            await writer.drain()
            head = await _read_response_head(reader)
            if head.status_code < HTTP_OK or head.status_code >= HTTP_SUCCESS_END:
                body = await _read_body(reader, head.headers, self._max_response_bytes)
                raise LlamaServerHttpError(head.status_code, _http_error_message(body))
            return await self._consume_stream(
                reader,
                head.headers,
                started_at=started_at,
                started=started,
            )
        finally:
            await _close_writer(writer)

    def _authorization_header(self) -> bytes:
        if self._api_key is None:
            return b""
        return f"Authorization: Bearer {self._api_key}\r\n".encode()

    async def _consume_stream(
        self,
        reader: asyncio.StreamReader,
        headers: _Headers,
        *,
        started_at: datetime,
        started: float,
    ) -> ServerStreamMeasurement:
        state = await _read_sse_stream(reader, headers, self._max_response_bytes)
        if not state.done:
            raise LlamaServerProtocolError("stream ended without a [DONE] event")
        if state.first_content_at is None or state.first_content_elapsed is None:
            raise LlamaServerProtocolError("stream completed without generated content")
        completed_at = datetime.now(UTC)
        completed = perf_counter()
        native = _native_timing(state.timings or {})
        prompt_tokens = _integer_value(state.usage or {}, "prompt_tokens")
        generated_tokens = _integer_value(state.usage or {}, "completion_tokens")
        if prompt_tokens is None and native is not None:
            prompt_tokens = native.prompt_tokens
        if generated_tokens is None and native is not None:
            generated_tokens = native.generated_tokens
        generation_seconds = max(0.0, completed - state.first_content_elapsed)
        wall_clock_decode_tokens = None
        wall_clock_decode = None
        if generated_tokens is not None and generated_tokens > 1 and generation_seconds > 0:
            wall_clock_decode_tokens = generated_tokens - 1
            wall_clock_decode = wall_clock_decode_tokens / generation_seconds
        return ServerStreamMeasurement(
            request_started_at=started_at,
            first_content_at=state.first_content_at,
            completed_at=completed_at,
            ttft_ms=(state.first_content_elapsed - started) * 1000,
            generation_duration_ms=generation_seconds * 1000,
            wall_clock_decode_tokens=wall_clock_decode_tokens,
            wall_clock_decode_tokens_per_second=wall_clock_decode,
            generated_content_events=state.content_events,
            generated_text_characters=state.text_characters,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            native_timing=native,
            timing_boundary=TIMING_BOUNDARY,
        )


async def _read_response_head(reader: asyncio.StreamReader) -> _ResponseHead:
    try:
        raw = await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError) as exc:
        raise LlamaServerProtocolError("malformed or oversized HTTP response headers") from exc
    lines = raw.decode("iso-8859-1").split("\r\n")
    parts = lines[0].split(" ", 2)
    if len(parts) < MINIMUM_STATUS_PARTS or not parts[1].isdigit():
        raise LlamaServerProtocolError("malformed HTTP status line")
    headers: _Headers = {}
    for line in lines[1:]:
        if not line:
            continue
        if ":" not in line:
            raise LlamaServerProtocolError("malformed HTTP header")
        key, value = line.split(":", 1)
        headers[key.casefold()] = value.strip()
    return _ResponseHead(status_code=int(parts[1]), headers=headers)


async def _read_body(reader: asyncio.StreamReader, headers: _Headers, limit: int) -> bytes:
    kept = bytearray()
    async for chunk in _iter_body(reader, headers, limit):
        kept.extend(chunk)
    return bytes(kept)


async def _iter_body(
    reader: asyncio.StreamReader, headers: _Headers, limit: int
) -> AsyncIterator[bytes]:
    if "chunked" in headers.get("transfer-encoding", "").casefold():
        async for chunk in _iter_chunked_body(reader, limit):
            yield chunk
        return
    content_length = headers.get("content-length")
    if content_length is not None:
        async for chunk in _iter_content_length_body(reader, content_length, limit):
            yield chunk
        return
    total = 0
    while chunk := await reader.read(READ_BYTES):
        total += len(chunk)
        if total > limit:
            raise LlamaServerProtocolError("HTTP response exceeded safe bounds")
        yield chunk


async def _iter_chunked_body(reader: asyncio.StreamReader, limit: int) -> AsyncIterator[bytes]:
    total = 0
    while True:
        line = await reader.readline()
        if not line:
            raise LlamaServerProtocolError("truncated chunked HTTP body")
        try:
            size = int(line.split(b";", 1)[0].strip(), 16)
        except ValueError as exc:
            raise LlamaServerProtocolError("invalid HTTP chunk size") from exc
        if size == 0:
            while trailer := await reader.readline():
                if trailer in {b"\r\n", b"\n"}:
                    break
            return
        data = await reader.readexactly(size)
        if await reader.readexactly(2) != b"\r\n":
            raise LlamaServerProtocolError("invalid HTTP chunk terminator")
        total += len(data)
        if total > limit:
            raise LlamaServerProtocolError("HTTP response exceeded safe bounds")
        yield data


async def _iter_content_length_body(
    reader: asyncio.StreamReader, content_length: str, limit: int
) -> AsyncIterator[bytes]:
    try:
        remaining = int(content_length)
    except ValueError as exc:
        raise LlamaServerProtocolError("invalid HTTP content length") from exc
    if remaining < 0 or remaining > limit:
        raise LlamaServerProtocolError("HTTP response exceeded safe bounds")
    while remaining:
        chunk = await reader.readexactly(min(READ_BYTES, remaining))
        remaining -= len(chunk)
        yield chunk


async def _read_sse_stream(
    reader: asyncio.StreamReader, headers: _Headers, limit: int
) -> _StreamState:
    decoder = codecs.getincrementaldecoder("utf-8")()
    state = _StreamState()
    async for chunk in _iter_body(reader, headers, limit):
        state.buffer += decoder.decode(chunk)
        state.buffer = state.buffer.replace("\r\n", "\n")
        while "\n\n" in state.buffer:
            raw_event, state.buffer = state.buffer.split("\n\n", 1)
            data = _sse_data(raw_event)
            if data is not None:
                _apply_sse_data(state, data)
            if state.done:
                return state
    return state


def _apply_sse_data(state: _StreamState, data: str) -> None:
    if data == "[DONE]":
        state.done = True
        return
    event = _decode_json_object(data.encode())
    text = _generated_text(event)
    if text:
        if state.first_content_at is None:
            state.first_content_at = datetime.now(UTC)
            state.first_content_elapsed = perf_counter()
        state.content_events += 1
        state.text_characters += len(text)
    event_usage = event.get("usage")
    if isinstance(event_usage, dict):
        state.usage = _JSON_DICT.validate_python(event_usage)
    event_timings = event.get("timings")
    if isinstance(event_timings, dict):
        state.timings = _JSON_DICT.validate_python(event_timings)


def _decode_json_object(payload: bytes) -> dict[str, JsonValue]:
    try:
        decoded = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LlamaServerProtocolError("response event is not valid JSON") from exc
    if not isinstance(decoded, dict):
        raise LlamaServerProtocolError("response JSON must be an object")
    return _JSON_DICT.validate_python(decoded)


def _sse_data(event: str) -> str | None:
    values = [line[5:].lstrip() for line in event.split("\n") if line.startswith("data:")]
    return "\n".join(values) if values else None


def _generated_text(event: dict[str, JsonValue]) -> str:
    choices = event.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    choice = choices[0]
    text = choice.get("text")
    if isinstance(text, str):
        return text
    delta = choice.get("delta")
    if isinstance(delta, dict):
        content = delta.get("content")
        return content if isinstance(content, str) else ""
    return ""


def _native_timing(values: dict[str, JsonValue]) -> NativeServerTiming | None:
    if not values:
        return None
    return NativeServerTiming(
        cached_prompt_tokens=_integer_value(values, "cache_n"),
        prompt_tokens=_integer_value(values, "prompt_n"),
        prompt_ms=_float_value(values, "prompt_ms"),
        prefill_tokens_per_second=_float_value(values, "prompt_per_second"),
        generated_tokens=_integer_value(values, "predicted_n"),
        generation_ms=_float_value(values, "predicted_ms"),
        decode_tokens_per_second=_float_value(values, "predicted_per_second"),
    )


def _integer_value(values: dict[str, JsonValue], key: str) -> int | None:
    value = values.get(key)
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def _float_value(values: dict[str, JsonValue], key: str) -> float | None:
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _http_error_message(body: bytes) -> str:
    try:
        payload = _decode_json_object(body)
    except LlamaServerProtocolError:
        return body.decode("utf-8", errors="replace") or "empty response"
    error = payload.get("error")
    if isinstance(error, dict):
        message = error.get("message")
        if isinstance(message, str):
            return message
    return json.dumps(payload, separators=(",", ":"))


async def _close_writer(writer: asyncio.StreamWriter) -> None:
    writer.close()
    with suppress(OSError):
        await writer.wait_closed()
