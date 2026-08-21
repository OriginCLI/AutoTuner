from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable

import pytest

from local_ai_autotuner.adapters.llama_cpp.server import (
    LlamaServerClient,
    LlamaServerHttpError,
    LlamaServerProtocolError,
    LlamaServerReadinessError,
    LlamaServerRequestTimeoutError,
)

Handler = Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]


async def _serve(handler: Handler) -> tuple[asyncio.AbstractServer, int]:
    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    socket = server.sockets[0]
    return server, int(socket.getsockname()[1])


async def _read_request(
    reader: asyncio.StreamReader,
) -> tuple[str, dict[str, str], bytes]:
    head = await reader.readuntil(b"\r\n\r\n")
    lines = head.decode("ascii").split("\r\n")
    headers = {
        key.casefold(): value.strip()
        for line in lines[1:]
        if line and (key := line.split(":", 1)[0]) and (value := line.split(":", 1)[1])
    }
    length = int(headers.get("content-length", "0"))
    body = await reader.readexactly(length) if length else b""
    return lines[0], headers, body


async def _send_json(writer: asyncio.StreamWriter, status: int, payload: dict[str, object]) -> None:
    body = json.dumps(payload).encode()
    writer.write(
        f"HTTP/1.1 {status} Test\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
        + body
    )
    await writer.drain()
    writer.close()
    await writer.wait_closed()


async def _send_sse_chunk(writer: asyncio.StreamWriter, data: str) -> None:
    payload = f"data: {data}\n\n".encode()
    writer.write(f"{len(payload):X}\r\n".encode() + payload + b"\r\n")
    await writer.drain()


@pytest.mark.asyncio
async def test_client_waits_for_health_to_become_ready() -> None:
    attempts = 0

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal attempts
        request, _headers, _body = await _read_request(reader)
        assert request.startswith("GET /health ")
        attempts += 1
        if attempts == 1:
            await _send_json(writer, 503, {"status": "loading"})
        else:
            await _send_json(writer, 200, {"status": "ok"})

    server, port = await _serve(handler)
    try:
        readiness_ms = await LlamaServerClient(port=port).wait_until_ready(
            timeout_seconds=1,
            poll_interval_seconds=0.01,
        )
    finally:
        server.close()
        await server.wait_closed()

    assert attempts == 2
    assert readiness_ms > 0


@pytest.mark.asyncio
async def test_client_reads_server_context_and_builds_exact_token_prompt() -> None:
    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        request, _headers, body = await _read_request(reader)
        if request.startswith("GET /props "):
            await _send_json(
                writer,
                200,
                {"default_generation_settings": {"n_ctx": 4096}},
            )
            return
        assert request.startswith("POST /tokenize ")
        payload = json.loads(body)
        assert payload["add_special"] is False
        await _send_json(writer, 200, {"tokens": list(range(600))})

    server, port = await _serve(handler)
    try:
        client = LlamaServerClient(port=port)
        context = await client.reported_context_tokens(timeout_seconds=1)
        tokens = await client.exact_prompt_tokens(
            requested_tokens=512,
            timeout_seconds=1,
        )
    finally:
        server.close()
        await server.wait_closed()

    assert context == 4096
    assert tokens == tuple(range(512))


@pytest.mark.asyncio
async def test_client_times_streaming_ttft_and_preserves_native_timing() -> None:
    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        request, _headers, body = await _read_request(reader)
        assert request.startswith("POST /v1/completions ")
        payload = json.loads(body)
        assert payload["stream"] is True
        assert payload["ignore_eos"] is True
        assert payload["prompt"] == list(range(512))
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
        )
        await writer.drain()
        await _send_sse_chunk(writer, json.dumps({"choices": [{"text": ""}]}))
        await asyncio.sleep(0.03)
        await _send_sse_chunk(writer, json.dumps({"choices": [{"text": "Hello"}]}))
        await asyncio.sleep(0.02)
        await _send_sse_chunk(
            writer,
            json.dumps(
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 512, "completion_tokens": 2},
                    "timings": {
                        "cache_n": 0,
                        "prompt_n": 512,
                        "prompt_ms": 100.0,
                        "prompt_per_second": 5120.0,
                        "predicted_n": 2,
                        "predicted_ms": 20.0,
                        "predicted_per_second": 100.0,
                    },
                }
            ),
        )
        await _send_sse_chunk(writer, "[DONE]")
        writer.write(b"0\r\n\r\n")
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    server, port = await _serve(handler)
    try:
        measurement = await LlamaServerClient(port=port).stream_completion(
            prompt=tuple(range(512)),
            max_tokens=2,
            timeout_seconds=1,
        )
    finally:
        server.close()
        await server.wait_closed()

    assert measurement.ttft_ms >= 20
    assert measurement.generation_duration_ms > 0
    assert measurement.wall_clock_decode_tokens == 1
    assert measurement.wall_clock_decode_tokens_per_second is not None
    assert measurement.wall_clock_decode_tokens_per_second < 75
    assert measurement.generated_content_events == 1
    assert measurement.prompt_tokens == 512
    assert measurement.generated_tokens == 2
    assert measurement.native_timing is not None
    assert measurement.native_timing.decode_tokens_per_second == 100.0
    assert measurement.native_timing.prefill_tokens_per_second == 5120.0
    assert measurement.timing_boundary == "request dispatch to first generated content event"


@pytest.mark.asyncio
async def test_client_rejects_malformed_streaming_event() -> None:
    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await _read_request(reader)
        payload = b"data: {not-json}\n\n"
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
            + payload
        )
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    server, port = await _serve(handler)
    try:
        with pytest.raises(LlamaServerProtocolError, match="JSON"):
            await LlamaServerClient(port=port).stream_completion(
                prompt="test", max_tokens=1, timeout_seconds=1
            )
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_client_reports_context_http_failure() -> None:
    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await _read_request(reader)
        await _send_json(
            writer,
            400,
            {"error": {"message": "request exceeds the available context size"}},
        )

    server, port = await _serve(handler)
    try:
        with pytest.raises(LlamaServerHttpError, match="context") as failure:
            await LlamaServerClient(port=port).stream_completion(
                prompt="test", max_tokens=1, timeout_seconds=1
            )
    finally:
        server.close()
        await server.wait_closed()

    assert failure.value.status_code == 400


@pytest.mark.asyncio
async def test_client_bounds_readiness_and_request_timeouts() -> None:
    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await _read_request(reader)
        await asyncio.sleep(1)
        writer.close()
        await writer.wait_closed()

    server, port = await _serve(handler)
    try:
        client = LlamaServerClient(port=port)
        with pytest.raises(LlamaServerReadinessError):
            await client.wait_until_ready(
                timeout_seconds=0.05,
                poll_interval_seconds=0.01,
            )
        with pytest.raises(LlamaServerRequestTimeoutError):
            await client.stream_completion(
                prompt="test",
                max_tokens=1,
                timeout_seconds=0.05,
            )
    finally:
        server.close()
        await server.wait_closed()
