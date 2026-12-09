#!/usr/bin/env python3
"""Unit and HTTP/SSE contract tests for serve/ using a lightweight fake runner."""

import argparse
from contextlib import contextmanager, redirect_stderr
import http.client
import io
import json
import os
import socket
import subprocess
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
for _entry in (ROOT, ROOT / "tests" / "artifact"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from tools import text_codec as codec  # noqa: E402
from serve.runner_client import RunnerClient, RunnerError  # noqa: E402
from serve.server import ServingApp, create_server  # noqa: E402

RUNNER_EXE: Path | None = None


def discover_runner() -> Path | None:
    if RUNNER_EXE is not None:
        return RUNNER_EXE
    env_exe = os.environ.get("DF_MODEL_RUNNER_EXEC")
    if env_exe and Path(env_exe).is_file():
        return Path(env_exe).resolve()
    for candidate in (
        Path.cwd() / "artifact" / "df_model_runner_exec",
        ROOT / "build" / "cpu-release" / "tests" / "artifact" / "df_model_runner_exec",
        ROOT / "build" / "cpu-debug" / "tests" / "artifact" / "df_model_runner_exec",
    ):
        if candidate.is_file():
            return candidate.resolve()
    return None


STDIO_FIXTURE = r'''
import json, sys
config = json.loads(sys.argv[1])
def emit(event):
    print(json.dumps(event), flush=True)
emit(config["ready"])
first = True
for line in sys.stdin:
    request = json.loads(line)
    if request["op"] == "shutdown":
        break
    if request["op"] != "generate":
        continue
    req_id = request["id"]
    ids = config["ids"] if first else config["retry_ids"]
    for token in ids:
        emit({"id": req_id, "type": "token", "position": 1,
              "output_token_id": token})
    finish = "stop"
    if first and config["mode"] != "normal":
        cancel = json.loads(sys.stdin.readline())
        if cancel["op"] == "shutdown":
            break
        assert cancel["op"] == "cancel" and cancel["id"] == req_id
        finish = "cancelled"
        if config["mode"] == "broken":
            emit({"id": "stale-id", "type": "done"})
            first = False
            continue
    emit({"id": req_id, "type": "done", "position": 1,
          "finish_reason": finish, "prompt_tokens": len(request["tokens"]),
          "completion_tokens": len(ids), "metrics": {}})
    first = False
'''


class FakeRunner:
    """In-process stub implementing the RunnerClient contract for HTTP tests."""

    def __init__(self, tokenizer, capacity: int = 256):
        self._tokenizer = tokenizer
        self.capacity = capacity
        self.position = 0
        self.session_valid = True
        self.peak_rss_kib = 123456
        self.alive = True
        self.ready = {
            "type": "ready",
            "protocol": "df_model_run.stdio/1",
            "engine_version": "0.1.86",
            "git_sha": "deadbeef",
            "dirty": False,
            "vocabulary": tokenizer.get_vocab_size(),
            "capacity": capacity,
            "load": {"artifact_seconds": 1.0, "lookup_init_seconds": 0.01,
                     "session_init_seconds": 0.5, "load_seconds": 1.51},
            "capabilities": {"sampling": ["greedy", "temperature", "top_p", "top_k", "seed"],
                             "stop_token_ids": True, "session_continue": True,
                             "session_reset": True, "cancel": True,
                             "profile": True, "trace_hooks": []},
        }
        self.next_text = "think</think>hello" + codec.EOS_TOKEN
        self.last_request: dict | None = None
        self.requests: list[dict] = []
        self.cancelled_ids: list[str] = []
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.step_delay = 0.0
        self.drained_ids: list[str] = []
        self.next_error: RunnerError | None = None

    def is_alive(self) -> bool:
        return self.alive

    def cancel(self, req_id: str) -> None:
        self.cancelled_ids.append(req_id)

    def close(self) -> None:
        self.alive = False

    def generate_stream(self, req_id, tokens, max_new_tokens, *, sampling,
                        stop_token_ids, reset=True, capacity=None, profile=False,
                        include_prompt_steps=False, extensions=None):
        req = {
            "id": req_id, "tokens": list(tokens),
            "max_new_tokens": max_new_tokens, "sampling": dict(sampling),
            "stop_token_ids": list(stop_token_ids), "reset": reset,
        }
        self.last_request = req
        self.requests.append(req)
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(timeout=5)
        if self.next_error is not None:
            err = self.next_error
            self.next_error = None
            if err.terminal:
                self.session_valid = False
            raise err
        if reset:
            self.session_valid = True
        base_pos = 0 if reset else self.position
        self.position = base_pos
        out_ids = codec.encode_text(self._tokenizer, self.next_text)
        emitted = 0
        finish = "length"
        stop_tok = None
        for idx, tid in enumerate(out_ids[:max_new_tokens]):
            if req_id in self.cancelled_ids:
                finish = "cancelled"
                break
            if self.step_delay:
                time.sleep(self.step_delay)
            emitted += 1
            self.position = base_pos + len(tokens) + idx
            is_stop = tid in stop_token_ids
            yield {
                "id": req_id, "type": "token", "position": self.position,
                "phase": "prompt" if idx == 0 else "generation",
                "generated_index": idx,
                "input_token_id": tokens[-1] if idx == 0 else out_ids[idx - 1],
                "output_token_id": tid, "greedy_token": tid,
                "sampled": sampling["temperature"] > 0.0, "is_stop": is_stop,
            }
            if is_stop:
                finish = "stop"
                stop_tok = tid
                break
        if req_id in self.cancelled_ids and finish != "stop":
            finish = "cancelled"
        self.drained_ids.append(req_id)
        yield {
            "id": req_id, "type": "done", "finish_reason": finish,
            "stop_token_id": stop_tok, "prompt_tokens": len(tokens),
            "completion_tokens": emitted, "position": self.position,
            "metrics": {
                "reset_seconds": 0.0, "prompt_seconds": 0.01,
                "generation_seconds": 0.02, "lookup_seconds": 0.001,
                "model_seconds": 0.025, "sampling_seconds": 0.001,
                "peak_rss_kib": self.peak_rss_kib,
            },
        }


def make_test_tokenizer(path: Path):
    import tokenizers
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

    assert tokenizers.__version__ == "0.22.1"
    specials = [
        codec.BOS_TOKEN, codec.EOS_TOKEN, codec.SYSTEM_TOKEN,
        codec.USER_TOKEN, codec.ASSISTANT_TOKEN,
        codec.THINKING_START_TOKEN, codec.THINKING_END_TOKEN,
    ]
    alphabet = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
        ",.!?:;-()\n你好世界<>｜/\"'{}[]_$=|`\\#°%"
    )
    vocab = {t: i for i, t in enumerate(specials)}
    vocab.update({ch: len(specials) + i for i, ch in enumerate(alphabet)})
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.add_special_tokens([AddedToken(t, special=True) for t in specials])
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.save(str(path))
    return codec.load_tokenizer(path)


class ServeHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="df-serve-unit-")
        cls.tokenizer = make_test_tokenizer(Path(cls.tmp.name) / "tok.json")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.runner = FakeRunner(self.tokenizer, capacity=2048)
        self.app = ServingApp(
            self.runner, self.tokenizer, model_name="deepseek-v4.1-flash",
            default_max_tokens=512, max_queue=1,
        )
        self.server = create_server(self.app, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def _req(self, method: str, path: str, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            hdrs = dict(headers or {})
            payload = None
            if body is not None:
                payload = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
                hdrs.setdefault("Content-Type", "application/json")
            conn.request(method, path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read()
        finally:
            conn.close()

    def test_models_health_and_metrics(self):
        status, _, raw = self._req("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["data"][0]["id"], "deepseek-v4.1-flash")

        status, _, raw = self._req("GET", "/health")
        self.assertEqual(status, 200)
        health = json.loads(raw)
        self.assertEqual((health["status"], health["engine_version"]), ("ready", "0.1.86"))

        status, _, raw = self._req("GET", "/metrics")
        self.assertEqual(status, 200)
        m = json.loads(raw)
        self.assertEqual(m["schema"], "df_serve.metrics/1")
        self.assertEqual(m["extensions"], {})

        status, _, raw = self._req("GET", "/metrics?format=prometheus")
        self.assertEqual(status, 200)
        self.assertIn("df_serve_requests_active 0", raw.decode("utf-8"))

        self.runner.alive = False
        status, _, raw = self._req("GET", "/health")
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(raw)["status"], "unhealthy")

    def test_startup_health_and_unavailable_endpoints(self):
        class LoadingRunner(FakeRunner):
            def __init__(self, tokenizer, fail):
                super().__init__(tokenizer)
                self._ready = self.ready
                self.ready = None
                self.release_ready = threading.Event()
                self.fail = fail

            def wait_ready(self):
                if not self.release_ready.wait(timeout=10):
                    raise RuntimeError("startup test gate did not open")
                if self.fail:
                    self.alive = False
                    raise RuntimeError("failed to load model")
                self.ready = self._ready
                return self.ready

            def close(self):
                self.release_ready.set()
                super().close()

        model = "deepseek-v4.1-flash"
        for fail, expected in ((False, "ready"), (True, "unhealthy")):
            with self.subTest(fail=fail), redirect_stderr(io.StringIO()) as stderr:
                runner = LoadingRunner(self.tokenizer, fail)
                app = ServingApp(runner, self.tokenizer)
                with create_server(app) as server:
                    thread = threading.Thread(target=server.serve_forever, daemon=True)
                    thread.start()
                    previous_port, self.port = self.port, server.server_address[1]
                    try:
                        status, _, raw = self._req("GET", "/health")
                        self.assertEqual((status, json.loads(raw)["status"]), (503, "loading"))
                        self.assertTrue(json.loads(raw)["runner_alive"])
                        self.assertEqual(self._req("GET", "/metrics")[0], 200)
                        self.assertEqual(self._req("GET", "/v1/models")[0], 503)
                        self.assertEqual(self._req("POST", "/v1/chat/completions", {
                            "messages": [{"role": "user", "content": "hi"}],
                        })[0], 503)
                        runner.release_ready.set()
                        app._startup.join(timeout=3)
                        self.assertFalse(app._startup.is_alive())
                        status, _, raw = self._req("GET", "/health")
                        self.assertEqual((status, json.loads(raw)["status"]),
                                         (503 if fail else 200, expected))
                        status, _, raw = self._req("GET", "/v1/models")
                        self.assertEqual(status, 503 if fail else 200)
                        if fail:
                            self.assertIn("failed to load model", stderr.getvalue())
                        else:
                            self.assertEqual(json.loads(raw)["data"][0]["id"], model)
                    finally:
                        server.shutdown()
                        self.port = previous_port
                        thread.join(timeout=3)
                        app.close()

    def test_non_streaming_chat_defaults_and_dsml_tools(self):
        self.runner.next_text = "plan</think>answer" + codec.EOS_TOKEN
        status, _, raw = self._req("POST", "/v1/chat/completions", {
            "model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(status, 200)
        data = json.loads(raw)
        self.assertEqual(self.runner.last_request["sampling"]["temperature"], 1.0)
        self.assertEqual(self.runner.last_request["sampling"]["top_p"], 0.95)
        self.assertEqual(self.runner.last_request["stop_token_ids"], [1])
        choice = data["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["reasoning_content"], "plan")
        self.assertEqual(choice["message"]["content"], "answer")

        self.runner.next_text = (
            'think</think>prep\n\n<｜DSML｜ calls>\n'
            '<｜DSML｜ invoke name="lookup">\n'
            '<｜DSML｜ parameter name="q" string="true">hi</｜DSML｜ parameter>\n'
            '</｜DSML｜ invoke>\n</｜DSML｜ calls>' + codec.EOS_TOKEN
        )
        status, _, raw = self._req("POST", "/v1/chat/completions", {
            "model": "deepseek-v4.1-flash",
            "temperature": 0,
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
            "messages": [{"role": "user", "content": "find"}],
        })
        self.assertEqual(status, 200)
        choice = json.loads(raw)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["content"], "prep")
        self.assertEqual(choice["message"]["tool_calls"][0]["id"], "call_0")
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "lookup")

        # Truncated DSML closes cleanly with finish_reason="length".
        self.runner.next_text = 'think</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">'
        status, _, raw = self._req("POST", "/v1/chat/completions", {
            "model": "deepseek-v4.1-flash",
            "max_tokens": 30,
            "messages": [{"role": "user", "content": "cut"}],
        })
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["choices"][0]["finish_reason"], "length")

    def test_sse_streaming_stop_and_cancel(self):
        self.runner.next_text = "why</think>hello STOP tail" + codec.EOS_TOKEN
        status, hdrs, raw = self._req("POST", "/v1/chat/completions", {
            "model": "deepseek-v4.1-flash",
            "stream": True,
            "stream_options": {"include_usage": True},
            "stop": ["STOP"],
            "messages": [{"role": "user", "content": "go"}],
        })
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", hdrs.get("Content-Type", ""))
        events = [line[6:] for line in raw.decode("utf-8").splitlines()
                  if line.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(e) for e in events[:-1]]
        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "")
                            for c in chunks if c["choices"])
        content = "".join(c["choices"][0]["delta"].get("content", "")
                          for c in chunks if c["choices"])
        self.assertEqual(reasoning, "why")
        self.assertEqual(content, "hello ")
        self.assertEqual(len(self.runner.cancelled_ids), 1)
        self.assertTrue(any("usage" in c for c in chunks))

    def test_sse_multiple_tools_stop_at_closed_block(self):
        invoke = ('<｜DSML｜ invoke name="lookup">\n'
                  '<｜DSML｜ parameter name="q" string="true">hi</｜DSML｜ parameter>\n'
                  '</｜DSML｜ invoke>')
        self.runner.next_text = ('think</think>prep\n\n<｜DSML｜ calls>\n'
                                 + invoke + '\n' + invoke
                                 + '\n</｜DSML｜ calls>unwanted tail')
        status, _, raw = self._req("POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "find"}], "stream": True,
        })
        self.assertEqual(status, 200)
        chunks = [json.loads(line[6:]) for line in raw.decode().splitlines()
                  if line.startswith("data: {")]
        calls = [call for chunk in chunks for choice in chunk["choices"]
                 for call in choice["delta"].get("tool_calls", [])]
        self.assertEqual([call["id"] for call in calls], ["call_0", "call_1"])
        self.assertEqual([call["index"] for call in calls], [0, 1])
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(len(self.runner.cancelled_ids), 1)
        self.assertNotIn("unwanted tail", raw.decode())

    def test_dsml_close_and_tail_in_one_token(self):
        from tokenizers import AddedToken, Tokenizer
        from serve.stream_parser import StreamParser

        tokenizer = Tokenizer.from_str(self.tokenizer.to_str())
        combined = codec.DSML_CALLS_END + "tail"
        tokenizer.add_tokens([AddedToken(combined, normalized=False)])
        parser = StreamParser(tokenizer, thinking_mode="chat")
        prefix = ('prep\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">\n'
                  '<｜DSML｜ parameter name="q" string="true">hi</｜DSML｜ parameter>\n'
                  '</｜DSML｜ invoke>\n')
        for tid in codec.encode_text(tokenizer, prefix):
            parser.feed(tid)
        deltas, stop = parser.feed(tokenizer.token_to_id(combined))
        self.assertTrue(stop)
        self.assertEqual(deltas[0]["tool_calls"][0]["function"]["name"], "lookup")
        self.assertEqual(parser.finalize("cancelled")[1], "tool_calls")
        self.assertNotIn("tail", json.dumps(deltas))

    def test_queued_sse_header_disconnect_releases_metrics_and_slot(self):
        chat = self.app.require_chat()
        spec = chat.validate_chat_request({
            "messages": [{"role": "user", "content": "hi"}], "stream": True,
        })
        queued = threading.Event()
        on_enqueue = self.app.metrics.on_enqueue

        def notify_enqueue():
            on_enqueue()
            queued.set()

        def disconnected():
            raise BrokenPipeError("client disconnected before SSE headers")

        self.app.metrics.on_enqueue = notify_enqueue
        with chat._infer_lock:
            worker = threading.Thread(target=chat.stream,
                                      args=(spec, disconnected, lambda chunk: None))
            worker.start()
            self.assertTrue(queued.wait(timeout=3))
        worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        metrics = self.app.metrics.json_snapshot()["requests"]
        self.assertEqual((metrics["active"], metrics["queued"], metrics["cancelled"]),
                         (0, 0, 1))
        self.assertEqual(self.app.health()[1]["status"], "ready")
        self.assertIsNone(self.runner.last_request)
        self.assertEqual(self._req("POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "retry"}],
        })[0], 200)

    def test_p0088_parser_failure_cancels_and_drains_over_http(self):
        body = {"messages": [{"role": "user", "content": "hi"}]}
        for stream in (False, True):
            with self.subTest(stream=stream):
                with patch("serve.openai_api.StreamParser.feed",
                           side_effect=ValueError("local parser failure")):
                    self._req("POST", "/v1/chat/completions", dict(body, stream=stream))
                req_id = self.runner.last_request["id"]
                self.assertIn(req_id, self.runner.cancelled_ids)
                self.assertIn(req_id, self.runner.drained_ids)
                metrics = self.app.metrics.json_snapshot()["requests"]
                self.assertEqual((metrics["active"], metrics["queued"]), (0, 0))
                self.assertEqual(self._req("POST", "/v1/chat/completions", body)[0], 200)

    @contextmanager
    def _stdio_http(self, text="", mode="wait"):
        config = {"ready": self.runner.ready, "mode": mode,
                  "ids": codec.encode_text(self.tokenizer, text),
                  "retry_ids": codec.encode_text(self.tokenizer, "ok" + codec.EOS_TOKEN)}
        popen = subprocess.Popen
        with patch("serve.runner_client.subprocess.Popen", side_effect=lambda *a, **kw:
                   popen([sys.executable, "-I", "-u", "-c", STDIO_FIXTURE,
                          json.dumps(config)], **kw)):
            runner = RunnerClient("fixture", "unused", "unused", 2048)
        app = ServingApp(runner, self.tokenizer, max_queue=1)
        server = create_server(app)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        previous_port = self.port
        self.port = server.server_address[1]
        try:
            with patch.object(runner, "cancel", wraps=runner.cancel) as cancel:
                yield runner, app, cancel
        finally:
            self.port = previous_port
            app.close()
            server.shutdown()
            server.server_close()
            thread.join()

    def _open_sse_socket(self):
        peer = socket.socket()
        peer.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        peer.settimeout(3)
        peer.connect(("127.0.0.1", self.port))
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}],
                           "stream": True}).encode()
        peer.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                     + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        raw = b""
        while b'"role": "assistant"' not in raw:
            raw += peer.recv(4096)
        return peer

    def _wait_idle(self, app):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            metrics = app.metrics.json_snapshot()["requests"]
            if metrics["active"] == metrics["queued"] == 0 and metrics["total"]:
                return metrics
            time.sleep(0.01)
        self.fail(f"request did not release metrics/slots: {metrics}")

    def test_p0088_silent_disconnect_drains_real_stdio(self):
        for text in ("", '</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">'):
            with self.subTest(text=text), self._stdio_http(text) as (runner, app, cancel):
                peer = self._open_sse_socket()
                try:
                    time.sleep(0.25)
                    self.assertEqual(cancel.call_count, 0)
                    self.assertEqual(app.metrics.json_snapshot()["requests"]["active"], 1)
                finally:
                    peer.close()
                metrics = self._wait_idle(app)
                self.assertEqual(cancel.call_count, 1)
                self.assertEqual(metrics["cancelled"], 1)
                self.assertEqual(app.metrics.json_snapshot()["tokens"]["completion_total"], len(codec.encode_text(self.tokenizer, text)))
                self.assertEqual(self._req("POST", "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "retry"}],
                })[0], 200)
                self.assertTrue(runner.is_alive())
                self.assertFalse(any(t.name == "serve-disconnect" for t in threading.enumerate()))

    def test_p0088_write_backpressure_releases_slot_real_http(self):
        from serve.openai_api import ChatService
        original_chunk = ChatService._chunk_sse

        def large_chunk(chat, req_id, created, delta, *args, **kwargs):
            if "role" not in delta:
                return b"data: " + b"x" * (16 << 20) + b"\n\n"
            return original_chunk(chat, req_id, created, delta, *args, **kwargs)

        with self._stdio_http("x" * 30) as (runner, app, cancel), \
                patch("serve.server.SSE_WRITE_TIMEOUT_SECONDS", 0.15), \
                patch.object(ChatService, "_chunk_sse", large_chunk):
            peer = self._open_sse_socket()
            try:
                metrics = self._wait_idle(app)
                self.assertEqual(cancel.call_count, 1)
                self.assertEqual(metrics["cancelled"], 1)
                self.assertEqual(app.metrics.json_snapshot()["tokens"]["completion_total"], 30)
                self.assertTrue(runner.is_alive())
                self.assertEqual(self._req("POST", "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "retry"}],
                })[0], 200)
            finally:
                peer.close()

    def test_p0088_parser_failure_real_stdio_recovery_and_unhealthy(self):
        body = {"messages": [{"role": "user", "content": "hi"}]}
        for stream in (False, True):
            for mode in ("wait", "broken"):
                with self.subTest(stream=stream, mode=mode), \
                        self._stdio_http("x", mode) as (runner, app, cancel):
                    with patch("serve.openai_api.StreamParser.feed",
                               side_effect=ValueError("local parser failure")):
                        status, _, _ = self._req("POST", "/v1/chat/completions",
                                                 dict(body, stream=stream))
                    self.assertEqual(status, 200 if stream else (503 if mode == "broken" else 500))
                    metrics = self._wait_idle(app)
                    self.assertEqual(cancel.call_count, 1)
                    self.assertEqual((metrics["active"], metrics["queued"]), (0, 0))
                    self.assertEqual(self._req("POST", "/v1/chat/completions", body)[0],
                                     503 if mode == "broken" else 200)
                    self.assertEqual(app.health()[1]["status"],
                                     "unhealthy" if mode == "broken" else "ready")

    def test_p0088_finalize_failure_after_terminal_keeps_stdio_aligned(self):
        body = {"messages": [{"role": "user", "content": "hi"}]}
        for stream in (False, True):
            with self.subTest(stream=stream), self._stdio_http("x", "normal") as (runner, app, cancel):
                with patch("serve.openai_api.StreamParser.finalize",
                           side_effect=ValueError("finalize failure")):
                    self._req("POST", "/v1/chat/completions", dict(body, stream=stream))
                self._wait_idle(app)
                self.assertEqual(cancel.call_count, 0)
                self.assertEqual(self._req("POST", "/v1/chat/completions", body)[0], 200)

    def test_validation_and_queue_backpressure(self):
        for payload, expected in [
            ({"model": "wrong", "messages": [{"role": "user", "content": "a"}]}, 404),
            ({"messages": [{"role": "user", "content": "a"}], "n": 2}, 400),
            ({"messages": [{"role": "user", "content": "a"}], "logprobs": True}, 400),
            ({"messages": [{"role": "user", "content": "a"}], "temperature": -1}, 400),
            ({"messages": [{"role": "user", "content": "a"}], "temperature": 10 ** 400}, 400),
            ({"messages": [{"role": "user", "content": "a"}], "top_p": 10 ** 400}, 400),
            ({"messages": [{"role": "user", "content": "a"}], "top_p": 0}, 400),
            ({"messages": [{"role": "user", "content": "a"}], "stop": ""}, 400),
            ({"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]}, 400),
        ]:
            status, _, raw = self._req("POST", "/v1/chat/completions", payload)
            self.assertEqual(status, expected, raw)
            self.assertIn("error", json.loads(raw))

        # Block slot 0 + queue slot 1, then verify /health stays responsive and
        # the 3rd request (streaming) gets clean HTTP 429 before SSE headers.
        self.runner.gate = threading.Event()
        results = []

        def call(stream):
            results.append(self._req("POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "wait"}], "stream": stream,
            })[0])

        t1 = threading.Thread(target=call, args=(False,))
        t1.start()
        self.assertTrue(self.runner.entered.wait(timeout=3))
        status, _, raw = self._req("GET", "/health")
        self.assertEqual((status, json.loads(raw)["status"]), (200, "busy"))

        t2 = threading.Thread(target=call, args=(False,))
        t2.start()
        for _ in range(50):
            if json.loads(self._req("GET", "/health")[2])["queued_requests"] == 1:
                break
            time.sleep(0.01)

        status429, _, raw429 = self._req("POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "overflow"}], "stream": True,
        })
        self.assertEqual(status429, 429)
        self.assertEqual(json.loads(raw429)["error"]["code"], "queue_full")

        self.runner.gate.set()
        t1.join(timeout=3)
        t2.join(timeout=3)
        self.assertEqual(results, [200, 200])

    def test_prefix_cache_hit_miss_capacity_error_and_metrics(self):
        # Use thinking_mode="chat" so multi-turn prompt strictly extends prior turn.
        self.runner.next_text = "hi" + codec.EOS_TOKEN
        m1 = {"role": "user", "content": "one"}
        status, _, _ = self._req("POST", "/v1/chat/completions", {
            "thinking_mode": "chat",
            "temperature": 0,
            "messages": [m1],
        })
        self.assertEqual(status, 200)
        self.assertTrue(self.runner.requests[-1]["reset"])
        chat = self.app.require_chat()
        cached_len = len(chat._session_tokens)
        self.assertGreater(cached_len, 0)

        # Turn 2 extends Turn 1: should hit prefix cache and send reset=False with delta only.
        self.runner.next_text = "two" + codec.EOS_TOKEN
        m_a1 = {"role": "assistant", "content": "hi"}
        m2 = {"role": "user", "content": "next"}
        status, _, _ = self._req("POST", "/v1/chat/completions", {
            "thinking_mode": "chat",
            "temperature": 0,
            "messages": [m1, m_a1, m2],
        })
        self.assertEqual(status, 200)
        req2 = self.runner.requests[-1]
        self.assertFalse(req2["reset"])
        full_turn2 = codec.encode_chat(
            self.tokenizer,
            codec.messages_from_json({"messages": [m1, m_a1, m2], "thinking_mode": "chat"})[0],
            thinking_mode="chat",
        )
        self.assertEqual(req2["tokens"], full_turn2[cached_len:])

        # Divergent prompt: prefix cache miss -> reset=True.
        status, _, _ = self._req("POST", "/v1/chat/completions", {
            "thinking_mode": "chat",
            "temperature": 0,
            "messages": [{"role": "user", "content": "other"}],
        })
        self.assertEqual(status, 200)
        self.assertTrue(self.runner.requests[-1]["reset"])

        # Capacity overflow for continuation falls back to reset=True.
        m_other_a = {"role": "assistant", "content": "two"}
        status, _, _ = self._req("POST", "/v1/chat/completions", {
            "thinking_mode": "chat",
            "temperature": 0,
            "max_tokens": self.runner.capacity,
            "messages": [{"role": "user", "content": "other"}, m_other_a, m2],
        })
        self.assertEqual(status, 200)
        self.assertTrue(self.runner.requests[-1]["reset"])

        # Cancellation clears prefix cache.
        self.runner.next_text = "hello STOP tail" + codec.EOS_TOKEN
        status, _, _ = self._req("POST", "/v1/chat/completions", {
            "thinking_mode": "chat",
            "stop": ["STOP"],
            "messages": [{"role": "user", "content": "cancel"}],
        })
        self.assertEqual(status, 200)
        self.assertEqual(chat._session_tokens, [])

        # Error clears prefix cache.
        self.runner.next_text = "ok" + codec.EOS_TOKEN
        self.assertEqual(self._req("POST", "/v1/chat/completions", {
            "thinking_mode": "chat",
            "messages": [m1],
        })[0], 200)
        cached_len2 = len(chat._session_tokens)
        self.assertGreater(cached_len2, 0)
        self.runner.next_error = RunnerError("runtime_error", "boom", terminal=True)
        self.assertEqual(self._req("POST", "/v1/chat/completions", {
            "thinking_mode": "chat",
            "messages": [m1, {"role": "assistant", "content": "ok"}, m2],
        })[0], 502)
        self.assertEqual(chat._session_tokens, [])

        snap = json.loads(self._req("GET", "/metrics")[2])
        self.assertEqual(snap["prefix_cache"]["hits"], 2)
        self.assertEqual(snap["prefix_cache"]["misses"], 5)
        self.assertEqual(snap["prefix_cache"]["tokens_reused"], cached_len + cached_len2)
        prom = self._req("GET", "/metrics?format=prometheus")[2].decode("utf-8")
        self.assertIn("df_serve_prefix_cache_hits_total 2", prom)
        self.assertIn("df_serve_prefix_cache_misses_total 5", prom)
        self.assertIn(f"df_serve_prefix_cache_tokens_reused_total {cached_len + cached_len2}", prom)

        self.assertFalse(self.runner.session_valid)
        self.assertEqual(self._req("POST", "/v1/chat/completions", {
            "thinking_mode": "chat", "temperature": 0, "messages": [m1],
        })[0], 200)
        self.assertTrue(self.runner.requests[-1]["reset"])
        self.assertTrue(self.runner.session_valid)
        self.assertEqual(self._req("POST", "/v1/chat/completions", {
            "thinking_mode": "chat", "temperature": 0,
            "messages": [m1, {"role": "assistant", "content": "ok"}, m2],
        })[0], 200)
        self.assertFalse(self.runner.requests[-1]["reset"])


class RealRunnerPrefixCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner_exe = discover_runner()
        if cls.runner_exe is None:
            raise RuntimeError("df_model_runner_exec not found")
        import model_fixture as fixture
        from test_model_serve_stdio import write_chat_tokenizer

        cls.tmp = tempfile.TemporaryDirectory(prefix="df-serve-pc-real-")
        cls.work = Path(cls.tmp.name)
        cls.built = fixture.prepare(cls.work, fixture.TEST_SHAPE, steps=8)
        cls.tok_path = write_chat_tokenizer(cls.work / "chat_tok.json")
        cls.tokenizer = codec.load_tokenizer(cls.tok_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_real_runner_prefix_continuation_matches_fresh_reset_bit_exact(self):
        client = RunnerClient(
            str(self.runner_exe), str(self.built["checkpoint"]),
            str(self.built["tables"]), capacity=32,
        )
        try:
            app = ServingApp(client, self.tokenizer, model_name="test-model",
                             default_max_tokens=2, max_queue=2)
            server = create_server(app, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def post(body):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
                    try:
                        conn.request("POST", "/v1/chat/completions",
                                     body=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
                        resp = conn.getresponse()
                        return resp.status, json.loads(resp.read())
                    finally:
                        conn.close()

                # Turn 1: fresh reset=True on 1-token BOS prompt.
                s1, _ = post({
                    "model": "test-model", "thinking_mode": "chat",
                    "temperature": 0, "max_tokens": 1, "messages": [],
                })
                self.assertEqual(s1, 200)

                # Turn 2: prompt strictly extends [BOS] -> prefix-cache hit (reset=False).
                turn2_body = {
                    "model": "test-model", "thinking_mode": "chat",
                    "temperature": 0, "max_tokens": 1,
                    "messages": [{"role": "user", "content": ""}],
                }
                s2_cached, r2_cached = post(turn2_body)
                self.assertEqual(s2_cached, 200)

                # Turn 3: identical prompt length (not strictly longer) -> miss (reset=True).
                s3_fresh, r3_fresh = post(turn2_body)
                self.assertEqual(s3_fresh, 200)

                self.assertEqual(
                    r2_cached["choices"][0]["message"]["content"],
                    r3_fresh["choices"][0]["message"]["content"],
                )
                self.assertEqual(
                    r2_cached["choices"][0]["finish_reason"],
                    r3_fresh["choices"][0]["finish_reason"],
                )
                self.assertEqual(r2_cached["usage"], r3_fresh["usage"])

                snap = app.metrics.json_snapshot()
                self.assertEqual(snap["prefix_cache"]["hits"], 1)
                self.assertEqual(snap["prefix_cache"]["misses"], 2)
                self.assertEqual(snap["prefix_cache"]["tokens_reused"], 1)

                # Alternating independent conversations (reset=True) + error recovery.
                conv_b = {
                    "model": "test-model", "thinking_mode": "chat",
                    "temperature": 0, "max_tokens": 1,
                    "messages": [{"role": "user", "content": "B"}],
                }
                s_b1, r_b1 = post(conv_b)
                self.assertEqual(s_b1, 200)
                s_err, _ = post({
                    "model": "test-model", "thinking_mode": "chat",
                    "temperature": 0, "max_tokens": 1,
                    "messages": [{"role": "user", "content": "B" * 40}],
                })
                self.assertEqual(s_err, 400)
                s_a, r_a = post(turn2_body)
                s_b2, r_b2 = post(conv_b)
                self.assertEqual((s_a, s_b2), (200, 200))
                self.assertEqual(
                    r_a["choices"][0]["message"]["content"],
                    r3_fresh["choices"][0]["message"]["content"],
                )
                self.assertEqual(
                    r_b2["choices"][0]["message"]["content"],
                    r_b1["choices"][0]["message"]["content"],
                )
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)
        finally:
            client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--exe", type=Path)
    parsed, remaining = parser.parse_known_args()
    if parsed.exe is not None:
        RUNNER_EXE = parsed.exe.resolve()
    unittest.main(argv=[sys.argv[0]] + remaining)
