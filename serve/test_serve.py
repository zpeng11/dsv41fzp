#!/usr/bin/env python3
"""Unit and HTTP/SSE contract tests for serve/ using a lightweight fake runner."""

from contextlib import redirect_stderr
import http.client
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import text_codec as codec  # noqa: E402
from serve.server import ServingApp, create_server  # noqa: E402


class FakeRunner:
    """In-process stub implementing the RunnerClient contract for HTTP tests."""

    def __init__(self, tokenizer, capacity: int = 256):
        self._tokenizer = tokenizer
        self.capacity = capacity
        self.position = 0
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
        self.cancelled_ids: list[str] = []
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.step_delay = 0.0

    def is_alive(self) -> bool:
        return self.alive

    def cancel(self, req_id: str) -> None:
        self.cancelled_ids.append(req_id)

    def close(self) -> None:
        self.alive = False

    def generate_stream(self, req_id, tokens, max_new_tokens, *, sampling,
                        stop_token_ids, reset=True, capacity=None, profile=False):
        self.last_request = {
            "id": req_id, "tokens": list(tokens),
            "max_new_tokens": max_new_tokens, "sampling": dict(sampling),
            "stop_token_ids": list(stop_token_ids), "reset": reset,
        }
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(timeout=5)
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
            self.position = len(tokens) + idx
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


if __name__ == "__main__":
    unittest.main()
