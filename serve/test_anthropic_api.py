#!/usr/bin/env python3
"""Unit, HTTP/SSE contract and small-shape runner tests for POST /v1/messages."""

import argparse
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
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
from serve.runner_client import RunnerClient  # noqa: E402
from serve.server import ServingApp, create_server  # noqa: E402
from serve.test_serve import (  # noqa: E402
    FakeRunner, STDIO_FIXTURE, make_test_tokenizer,
)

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


def parse_anthropic_sse(raw: bytes) -> list[tuple[str, dict]]:
    """Parse SSE event/data pairs from a raw Anthropic streaming response."""
    events: list[tuple[str, dict]] = []
    cur_event = None
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("event: "):
            cur_event = line[7:]
        elif line.startswith("data: "):
            events.append((cur_event or "", json.loads(line[6:])))
            cur_event = None
    return events


class AnthropicHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="df-anthropic-unit-")
        cls.tokenizer = make_test_tokenizer(Path(cls.tmp.name) / "tok.json")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.runner = FakeRunner(self.tokenizer, capacity=2048)
        self.app = ServingApp(
            self.runner, self.tokenizer, model_name="deepseek-v4.1-flash",
            default_max_tokens=256, max_queue=1,
        )
        self.server = create_server(self.app, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def _req(self, method: str, path: str, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            hdrs = {}
            payload = None
            if body is not None:
                payload = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
                hdrs["Content-Type"] = "application/json"
            conn.request(method, path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read()
        finally:
            conn.close()

    def test_system_thinking_and_non_streaming_response(self):
        self.runner.next_text = "step1</think>final answer" + codec.EOS_TOKEN
        status, _, raw = self._req("POST", "/v1/messages", {
            "model": "deepseek-v4.1-flash",
            "max_tokens": 64,
            "system": [{"type": "text", "text": "Be concise."}],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "temperature": 0,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "prior"},
                    {"type": "text", "text": "hello"},
                ]},
                {"role": "user", "content": [{"type": "text", "text": "next"}]},
            ],
        })
        self.assertEqual(status, 200, raw)
        data = json.loads(raw)
        self.assertEqual(data["type"], "message")
        self.assertEqual(data["role"], "assistant")
        self.assertEqual(data["stop_reason"], "end_turn")
        self.assertIsNone(data["stop_sequence"])
        self.assertEqual(data["content"], [
            {"type": "thinking", "thinking": "step1"},
            {"type": "text", "text": "final answer"},
        ])
        self.assertGreater(data["usage"]["input_tokens"], 0)
        self.assertGreater(data["usage"]["output_tokens"], 0)

        # Disabled thinking maps to chat mode (no <think> block).
        self.runner.next_text = "direct" + codec.EOS_TOKEN
        status, _, raw = self._req("POST", "/v1/messages", {
            "model": "deepseek-v4.1-flash",
            "max_tokens": 16,
            "system": "plain system",
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(status, 200, raw)
        data = json.loads(raw)
        self.assertEqual(data["content"], [{"type": "text", "text": "direct"}])

    def test_tool_use_and_tool_result_roundtrip_and_stop_sequences(self):
        self.runner.next_text = (
            'plan</think>calling\n\n<｜DSML｜ calls>\n'
            '<｜DSML｜ invoke name="lookup">\n'
            '<｜DSML｜ parameter name="q" string="true">rain</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="limit" string="false">3</｜DSML｜ parameter>\n'
            '</｜DSML｜ invoke>\n</｜DSML｜ calls>' + codec.EOS_TOKEN
        )
        tools = [{
            "name": "lookup",
            "description": "Search weather",
            "input_schema": {
                "type": "object",
                "properties": {"q": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["q"],
            },
        }]
        status, _, raw = self._req("POST", "/v1/messages", {
            "model": "deepseek-v4.1-flash",
            "max_tokens": 512,
            "tools": tools,
            "tool_choice": {"type": "auto"},
            "messages": [{"role": "user", "content": "check rain"}],
        })
        self.assertEqual(status, 200, raw)
        data = json.loads(raw)
        self.assertEqual(data["stop_reason"], "tool_use")
        self.assertEqual(data["content"], [
            {"type": "thinking", "thinking": "plan"},
            {"type": "text", "text": "calling"},
            {"type": "tool_use", "id": "call_0", "name": "lookup",
             "input": {"q": "rain", "limit": 3}},
        ])
        sent_prompt = codec.decode_ids(
            self.tokenizer, self.runner.last_request["tokens"], skip_special_tokens=False,
        )
        self.assertIn("Search weather", sent_prompt)

        # Round-trip assistant tool_use + user tool_result.
        self.runner.next_text = "done</think>It rained 4mm STOP tail" + codec.EOS_TOKEN
        status, _, raw = self._req("POST", "/v1/messages", {
            "model": "deepseek-v4.1-flash",
            "max_tokens": 512,
            "tools": tools,
            "stop_sequences": ["STOP"],
            "messages": [
                {"role": "user", "content": "check rain"},
                {"role": "assistant", "content": data["content"]},
                {"role": "user", "content": [{
                    "type": "tool_result",
                    "tool_use_id": "call_0",
                    "content": [{"type": "text", "text": "4mm"}],
                }]},
            ],
        })
        self.assertEqual(status, 200, raw)
        data2 = json.loads(raw)
        self.assertEqual(data2["stop_reason"], "stop_sequence")
        self.assertEqual(data2["stop_sequence"], "STOP")
        self.assertEqual(data2["content"], [
            {"type": "thinking", "thinking": "done"},
            {"type": "text", "text": "It rained 4mm "},
        ])
        sent_prompt2 = codec.decode_ids(
            self.tokenizer, self.runner.last_request["tokens"], skip_special_tokens=False,
        )
        self.assertIn("<tool_result>4mm</tool_result>", sent_prompt2)
        self.assertIn('<｜DSML｜ invoke name="lookup">', sent_prompt2)

    def test_anthropic_sse_streaming_events(self):
        self.runner.next_text = (
            'why</think>ok\n\n<｜DSML｜ calls>\n'
            '<｜DSML｜ invoke name="lookup">\n'
            '<｜DSML｜ parameter name="q" string="true">hi</｜DSML｜ parameter>\n'
            '</｜DSML｜ invoke>\n</｜DSML｜ calls>'
        )
        status, hdrs, raw = self._req("POST", "/v1/messages", {
            "model": "deepseek-v4.1-flash",
            "max_tokens": 512,
            "stream": True,
            "messages": [{"role": "user", "content": "go"}],
        })
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", hdrs.get("Content-Type", ""))
        events = parse_anthropic_sse(raw)
        names = [name for name, _ in events]
        self.assertEqual(names[0], "message_start")
        self.assertEqual(names[-2:], ["message_delta", "message_stop"])
        self.assertEqual(events[0][1]["message"]["role"], "assistant")

        thinking = "".join(
            payload["delta"]["thinking"]
            for name, payload in events
            if name == "content_block_delta" and payload["delta"]["type"] == "thinking_delta"
        )
        text = "".join(
            payload["delta"]["text"]
            for name, payload in events
            if name == "content_block_delta" and payload["delta"]["type"] == "text_delta"
        )
        tool_starts = [
            payload["content_block"]
            for name, payload in events
            if name == "content_block_start" and payload["content_block"]["type"] == "tool_use"
        ]
        tool_json = "".join(
            payload["delta"]["partial_json"]
            for name, payload in events
            if name == "content_block_delta" and payload["delta"]["type"] == "input_json_delta"
        )
        self.assertEqual(thinking, "why")
        self.assertEqual(text, "ok")
        self.assertEqual(len(tool_starts), 1)
        self.assertEqual(tool_starts[0]["name"], "lookup")
        self.assertEqual(json.loads(tool_json), {"q": "hi"})
        self.assertEqual(events[-2][1]["delta"]["stop_reason"], "tool_use")

    def test_anthropic_error_boundaries(self):
        cases = [
            ({"model": "wrong", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]},
             404, "not_found_error"),
            ({"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": "hi"}]},
             400, "invalid_request_error"),
            ({"model": "deepseek-v4.1-flash", "max_tokens": 0, "messages": [{"role": "user", "content": "hi"}]},
             400, "invalid_request_error"),
            ({"model": "deepseek-v4.1-flash", "max_tokens": 10, "unknown": 1,
              "messages": [{"role": "user", "content": "hi"}]},
             400, "invalid_request_error"),
            ({"model": "deepseek-v4.1-flash", "max_tokens": 10,
              "system": [{"type": "image", "source": {}}],
              "messages": [{"role": "user", "content": "hi"}]},
             400, "invalid_request_error"),
            ({"model": "deepseek-v4.1-flash", "max_tokens": 10,
              "messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]},
             400, "invalid_request_error"),
            ({"model": "deepseek-v4.1-flash", "max_tokens": 10,
              "messages": [
                  {"role": "user", "content": "hi"},
                  {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c0",
                                                "content": [{"type": "image", "source": {}}]}]},
              ]},
             400, "invalid_request_error"),
            ({"model": "deepseek-v4.1-flash", "max_tokens": 10,
              "messages": [{"role": "user", "content": f"look {codec.IMAGE_PLACEHOLDER}"}]},
             400, "invalid_request_error"),
            ({"model": "deepseek-v4.1-flash", "max_tokens": 10, "stop_sequences": [""],
              "messages": [{"role": "user", "content": "hi"}]},
             400, "invalid_request_error"),
            ({"model": "deepseek-v4.1-flash", "max_tokens": 10, "thinking": {"type": "bogus"},
              "messages": [{"role": "user", "content": "hi"}]},
             400, "invalid_request_error"),
        ]
        for payload, exp_status, exp_type in cases:
            with self.subTest(payload=payload):
                status, _, raw = self._req("POST", "/v1/messages", payload)
                self.assertEqual(status, exp_status, raw)
                err = json.loads(raw)
                self.assertEqual(err["type"], "error")
                self.assertEqual(err["error"]["type"], exp_type)

        # Unavailable runner returns 503 overloaded_error JSON.
        self.runner.alive = False
        status, _, raw = self._req("POST", "/v1/messages", {
            "model": "deepseek-v4.1-flash",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(raw)["error"]["type"], "overloaded_error")

    @contextmanager
    def _stdio_http(self, text=""):
        config = {
            "ready": self.runner.ready,
            "mode": "wait",
            "ids": codec.encode_text(self.tokenizer, text),
            "retry_ids": codec.encode_text(self.tokenizer, "ok" + codec.EOS_TOKEN),
        }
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

    def test_sse_disconnect_cancels_and_recovers(self):
        with self._stdio_http("") as (runner, app, cancel):
            peer = socket.socket()
            peer.settimeout(3)
            peer.connect(("127.0.0.1", self.port))
            body = json.dumps({
                "model": "deepseek-v4.1-flash",
                "max_tokens": 16,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            }).encode("utf-8")
            peer.sendall(
                b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
            )
            raw = b""
            while b"message_start" not in raw:
                raw += peer.recv(4096)
            time.sleep(0.15)
            peer.close()

            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                m = app.metrics.json_snapshot()["requests"]
                if m["active"] == m["queued"] == 0 and m["total"]:
                    break
                time.sleep(0.01)
            self.assertEqual(cancel.call_count, 1)
            self.assertEqual(app.metrics.json_snapshot()["requests"]["cancelled"], 1)
            self.assertTrue(runner.is_alive())
            self.assertEqual(self._req("POST", "/v1/messages", {
                "model": "deepseek-v4.1-flash",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "retry"}],
            })[0], 200)


class RealRunnerAnthropicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner_exe = discover_runner()
        if cls.runner_exe is None:
            raise RuntimeError("df_model_runner_exec not found")
        import model_fixture as fixture
        from test_model_serve_stdio import write_chat_tokenizer

        cls.tmp = tempfile.TemporaryDirectory(prefix="df-anthropic-real-")
        cls.work = Path(cls.tmp.name)
        cls.built = fixture.prepare(cls.work, fixture.TEST_SHAPE, steps=8)
        cls.tok_path = write_chat_tokenizer(cls.work / "chat_tok.json")
        cls.tokenizer = codec.load_tokenizer(cls.tok_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_real_runner_non_stream_and_sse(self):
        client = RunnerClient(
            str(self.runner_exe), str(self.built["checkpoint"]),
            str(self.built["tables"]), capacity=16,
        )
        try:
            app = ServingApp(client, self.tokenizer, model_name="test-model",
                             default_max_tokens=2, max_queue=2)
            server = create_server(app, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
                try:
                    conn.request("POST", "/v1/messages",
                                 body=json.dumps({
                                     "model": "test-model",
                                     "max_tokens": 1,
                                     "thinking": {"type": "disabled"},
                                     "temperature": 0,
                                     "messages": [{"role": "user", "content": ""}],
                                 }).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    msg = json.loads(resp.read())
                    self.assertEqual(msg["type"], "message")
                    self.assertEqual(msg["usage"]["output_tokens"], 1)

                    conn.request("POST", "/v1/messages",
                                 body=json.dumps({
                                     "model": "test-model",
                                     "max_tokens": 1,
                                     "thinking": {"type": "disabled"},
                                     "temperature": 0,
                                     "stream": True,
                                     "messages": [{"role": "user", "content": ""}],
                                 }).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
                    resp2 = conn.getresponse()
                    self.assertEqual(resp2.status, 200)
                    events = parse_anthropic_sse(resp2.read())
                    self.assertEqual(events[0][0], "message_start")
                    self.assertEqual(events[-1][0], "message_stop")
                finally:
                    conn.close()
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
