"""Deterministic loopback llama-server fixture for supervisor integration tests."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--ctx-size", required=True, type=int)
    parser.add_argument("--parallel", required=True, type=int)
    parser.add_argument("--pid-file", type=Path)
    return parser.parse_args()


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    fixture_mode: str
    context_per_slot: int


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, _format: str, *_args: object) -> None:
        return None

    def do_GET(self) -> None:
        if self.path == "/props":
            self._json(
                HTTPStatus.OK,
                {"default_generation_settings": {"n_ctx": self.server.context_per_slot}},
            )
            return
        if self.path != "/health":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if self.server.fixture_mode == "crash":
            os._exit(7)
        if self.server.fixture_mode == "readiness_failure":
            self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"status": "loading"})
            return
        self._json(HTTPStatus.OK, {"status": "ok"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        if self.path == "/tokenize":
            token_count = len(payload["content"].split())
            self._json(HTTPStatus.OK, {"tokens": list(range(token_count))})
            return
        if self.path != "/v1/completions":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if self.server.fixture_mode == "request_timeout":
            time.sleep(60)
            return
        if self.server.fixture_mode == "context_failure":
            self._json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "request exceeds the available context size"}},
            )
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        if self.server.fixture_mode == "malformed":
            self._event("{not-json}")
            return
        self._event(json.dumps({"choices": [{"text": ""}]}))
        if self.server.fixture_mode == "delayed":
            time.sleep(0.08)
        self._event(json.dumps({"choices": [{"text": "fixture"}]}))
        time.sleep(0.03)
        self._event(
            json.dumps(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": len(payload["prompt"]),
                        "completion_tokens": payload["max_tokens"],
                    },
                    "timings": {
                        "cache_n": 0,
                        "prompt_n": 512,
                        "prompt_ms": 100.0,
                        "prompt_per_second": 5120.0,
                        "predicted_n": payload["max_tokens"],
                        "predicted_ms": payload["max_tokens"] * 10.0,
                        "predicted_per_second": 100.0,
                    },
                }
            )
        )
        self._event("[DONE]")

    def _event(self, data: str) -> None:
        self.wfile.write(f"data: {data}\n\n".encode())
        self.wfile.flush()

    def _json(self, status: HTTPStatus, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    args = _arguments()
    if args.pid_file is not None:
        args.pid_file.write_text(str(os.getpid()), encoding="utf-8")
    if args.mode == "bind_failure":
        sys.stderr.write("bind failed: address already in use\n")
        raise SystemExit(98)
    server = _Server(("127.0.0.1", args.port), _Handler)
    server.fixture_mode = args.mode
    server.context_per_slot = args.ctx_size // args.parallel
    server.serve_forever()


if __name__ == "__main__":
    main()
