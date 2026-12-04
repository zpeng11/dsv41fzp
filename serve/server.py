#!/usr/bin/env python3
"""Minimal stdlib OpenAI-compatible HTTP/SSE server and monitor for df_model_run."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import select
import socket
from pathlib import Path
import sys
import threading
from urllib.parse import parse_qs, urlsplit

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import text_codec as codec  # noqa: E402
from serve.anthropic_api import (  # noqa: E402
    AnthropicApiError, AnthropicService, anthropic_error_from_api_error,
)
from serve.metrics import MetricsStore  # noqa: E402
from serve.openai_api import ApiError, ChatService  # noqa: E402
from serve.runner_client import RunnerClient  # noqa: E402

MAX_BODY_BYTES = 16 << 20
SSE_WRITE_TIMEOUT_SECONDS = 5.0


class _DisconnectMonitor:
    """Watch the HTTP peer only; the request thread retains sole runner ownership."""

    def __init__(self, connection):
        self.connection = connection
        self._stop = threading.Event()
        self._thread = None

    def start(self, on_disconnect):
        def watch():
            while not self._stop.wait(0.05):
                try:
                    readable, _, _ = select.select([self.connection], [], [], 0)
                    if not readable:
                        continue
                    data = self.connection.recv(4096, socket.MSG_DONTWAIT)
                    if data:
                        continue
                except BlockingIOError:
                    continue
                except OSError:
                    pass
                on_disconnect()
                return

        self._thread = threading.Thread(target=watch, name="serve-disconnect")
        self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()


class ServingApp:
    """Wires RunnerClient, tokenizer, MetricsStore and ChatService for HTTP."""

    def __init__(self, runner, tokenizer, *, model_name: str = "deepseek-v4.1-flash",
                 default_max_tokens: int = 256, max_queue: int = 4):
        self.runner = runner
        self.metrics = MetricsStore(model_name)
        self._lock = threading.Lock()
        self._chat: ChatService | None = None
        self._anthropic: AnthropicService | None = None
        self._startup: threading.Thread | None = None

        def publish_chat() -> None:
            chat = ChatService(
                runner, tokenizer, self.metrics, model_name=model_name,
                default_max_tokens=default_max_tokens, max_queue=max_queue,
            )
            anthropic = AnthropicService(chat)
            with self._lock:
                self._chat = chat
                self._anthropic = anthropic
                self.metrics.set_ready(runner.ready)

        def load() -> None:
            try:
                runner.wait_ready()
                publish_chat()
            except Exception as error:
                self.metrics.set_unhealthy()
                print(f"serve: runner startup failed: {error}", file=sys.stderr)

        if runner.ready is None:
            self._startup = threading.Thread(target=load, daemon=True)
            self._startup.start()
        else:
            publish_chat()

    def require_chat(self) -> ChatService:
        with self._lock:
            if self._chat is None or not self.runner.is_alive():
                raise ApiError(503, "server_error", "runner_unavailable",
                               "model runner is not ready")
            return self._chat

    def require_anthropic(self) -> AnthropicService:
        with self._lock:
            if self._anthropic is None or not self.runner.is_alive():
                raise AnthropicApiError(503, "overloaded_error",
                                        "model runner is not ready")
            return self._anthropic

    def health(self) -> tuple[int, dict]:
        with self._lock:
            return self.metrics.health(
                runner_alive=self.runner.is_alive(),
                position=self.runner.position,
                capacity=self.runner.capacity,
            )

    def close(self) -> None:
        self.runner.close()
        if self._startup is not None:
            self._startup.join()


def make_handler(app: ServingApp):
    """Build a BaseHTTPRequestHandler bound to a ServingApp instance."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            return

        def _send_bytes(self, status: int, content_type: str, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_json(self, status: int, data: dict) -> None:
            body = (json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", body)

        def _send_error(self, error: ApiError) -> None:
            self._send_json(error.status, error.to_payload())

        def _send_anthropic_error(self, error: AnthropicApiError) -> None:
            self._send_json(error.status, error.to_payload())

        def _read_json_body(self) -> dict:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None or not raw_len.isdigit():
                raise ApiError(400, "invalid_request_error", "invalid_length",
                               "valid Content-Length header is required")
            length = int(raw_len)
            if length > MAX_BODY_BYTES:
                raise ApiError(413, "invalid_request_error", "body_too_large",
                               "request body exceeds 16 MiB")
            raw = self.rfile.read(length)
            try:
                return json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as error:
                raise ApiError(400, "invalid_request_error", "invalid_json",
                               f"invalid JSON body: {error}") from error

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path == "/health":
                status, payload = app.health()
                self._send_json(status, payload)
                return
            if parsed.path == "/metrics":
                query = parse_qs(parsed.query)
                accept = self.headers.get("Accept", "")
                if query.get("format") == ["prometheus"] or "text/plain" in accept:
                    text = app.metrics.prometheus_text(app.runner.peak_rss_kib)
                    self._send_bytes(
                        200, "text/plain; version=0.0.4; charset=utf-8",
                        text.encode("utf-8"),
                    )
                else:
                    self._send_json(200, app.metrics.json_snapshot(app.runner.peak_rss_kib))
                return
            if parsed.path == "/v1/models":
                try:
                    self._send_json(200, app.require_chat().models_payload())
                except ApiError as error:
                    self._send_error(error)
                return
            self._send_error(ApiError(404, "invalid_request_error", "not_found",
                                      f"unknown endpoint {parsed.path}"))

        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path not in ("/v1/chat/completions", "/v1/messages"):
                self._send_error(ApiError(404, "invalid_request_error", "not_found",
                                          f"unknown endpoint {parsed.path}"))
                return

            is_anthropic = parsed.path == "/v1/messages"
            headers_sent = False

            def start_sse() -> None:
                nonlocal headers_sent
                self.connection.settimeout(SSE_WRITE_TIMEOUT_SECONDS)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                headers_sent = True

            def write_chunk(chunk: bytes) -> None:
                self.wfile.write(chunk)
                self.wfile.flush()

            try:
                body = self._read_json_body()
                if is_anthropic:
                    service = app.require_anthropic()
                    spec = service.validate_messages_request(body)
                    if not spec["stream"]:
                        self._send_json(200, service.create_message(spec))
                        return
                    service.stream_message(
                        spec, start_sse, write_chunk,
                        _DisconnectMonitor(self.connection),
                    )
                else:
                    chat = app.require_chat()
                    spec = chat.validate_chat_request(body)
                    if not spec["stream"]:
                        self._send_json(200, chat.complete(spec))
                        return
                    chat.stream(
                        spec, start_sse, write_chunk,
                        _DisconnectMonitor(self.connection),
                    )
            except AnthropicApiError as error:
                if not headers_sent:
                    self._send_anthropic_error(error)
            except ApiError as error:
                if not headers_sent:
                    if is_anthropic:
                        self._send_anthropic_error(anthropic_error_from_api_error(error))
                    else:
                        self._send_error(error)
            except Exception as error:
                if not headers_sent:
                    if is_anthropic:
                        self._send_anthropic_error(
                            AnthropicApiError(500, "api_error", str(error))
                        )
                    else:
                        self._send_error(ApiError(500, "server_error", "internal_error",
                                                  str(error)))

    return Handler


def create_server(app: ServingApp, host: str = "127.0.0.1",
                  port: int = 0) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(app))
    server.daemon_threads = True
    return server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runner", "checkpoint", "engram-tables", "tokenizer"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-name", default="deepseek-v4.1-flash")
    parser.add_argument("--default-max-tokens", type=int, default=256)
    parser.add_argument("--max-queue", type=int, default=4)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.capacity < 1:
        raise SystemExit("--capacity must be >= 1")
    if args.default_max_tokens < 1:
        raise SystemExit("--default-max-tokens must be >= 1")
    if args.max_queue < 0:
        raise SystemExit("--max-queue must be >= 0")

    tokenizer = codec.load_tokenizer(args.tokenizer)
    runner = RunnerClient(
        args.runner, args.checkpoint, args.engram_tables, args.capacity,
        wait_ready=False)
    app = ServingApp(
        runner, tokenizer, model_name=args.model_name,
        default_max_tokens=args.default_max_tokens, max_queue=args.max_queue,
    )
    try:
        with create_server(app, host=args.host, port=args.port) as server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
