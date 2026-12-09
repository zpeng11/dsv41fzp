#!/usr/bin/env python3
"""Reduced-shape C++ acceptance for --serve-stdio, deterministic sampling, EOS stop and serve/."""

import argparse
import http.client
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "artifact"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import model_fixture as fixture  # noqa: E402
from tools import text_codec as codec  # noqa: E402
from serve.runner_client import RunnerClient, RunnerError  # noqa: E402
from serve.server import ServingApp, create_server  # noqa: E402


def ref_sample(logits_bits: list[int], *, temperature: float, top_p: float,
               top_k: int, state: int) -> tuple[int, int]:
    """P0088 independent Python oracle for the D0065 sampling contract."""
    raw = [struct.unpack("<f", struct.pack("<I", b))[0] for b in logits_bits]
    if temperature == 0.0 or top_k == 1:
        return max(range(len(raw)), key=lambda i: (raw[i], -i)), state
    scores = [value / temperature for value in raw]
    scaled_finite = all(math.isfinite(score) for score in scores)
    cand = list(enumerate(scores if scaled_finite else raw))
    cand = [(score, i) for i, score in cand]
    cand.sort(key=lambda item: (-item[0], item[1]))
    count = len(cand) if top_k == 0 or top_k >= len(cand) else top_k
    cand = cand[:count]
    max_score = cand[0][0]
    weights = [math.exp(score - max_score if scaled_finite else
                        (score - max_score) / temperature) for score, _ in cand]
    total = sum(weights)
    if top_p < 1.0:
        kept, prob, cut = 0.0, 0.0, 0
        for i, w in enumerate(weights):
            kept += w
            prob += w / total
            cut = i
            if prob >= top_p:
                break
        cand, weights, total = cand[:cut + 1], weights[:cut + 1], kept

    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z ^= z >> 31
    target = (z >> 11) * (2.0 ** -53) * total
    accum = 0.0
    for (_, tid), w in zip(cand, weights):
        accum += w
        if accum > target:
            return tid, state
    return cand[-1][1], state


def write_chat_tokenizer(path: Path) -> Path:
    """Small vocabulary (<= 32) supporting chat special markers and EOS."""
    import tokenizers
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

    assert tokenizers.__version__ == "0.22.1"
    specials = [
        codec.BOS_TOKEN, codec.EOS_TOKEN, codec.SYSTEM_TOKEN,
        codec.USER_TOKEN, codec.ASSISTANT_TOKEN,
        codec.THINKING_START_TOKEN, codec.THINKING_END_TOKEN,
    ]
    chars = "ABhi0123456789 \n"
    vocab = {t: i for i, t in enumerate(specials)}
    vocab.update({ch: len(specials) + i for i, ch in enumerate(chars)})
    for idx in range(len(vocab), fixture.VOCABULARY):
        vocab[f"X{idx}"] = idx
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.add_special_tokens([AddedToken(t, special=True) for t in specials])
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.save(str(path))
    return path


class ServeStdioBase(unittest.TestCase):
    exe: Path

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="df-serve-stdio-")
        cls.work = Path(cls.tmp.name)
        cls.built = fixture.prepare(cls.work, fixture.TEST_SHAPE, steps=8)
        cls.chat_tok_path = write_chat_tokenizer(cls.work / "chat_tok.json")

        # 2-step one-shot baseline: prompt [3] + 1 feedback step.
        logits_path = cls.work / "oneshot.logits.bin"
        res = subprocess.run([
            str(cls.exe),
            "--checkpoint", str(cls.built["checkpoint"]),
            "--engram-tables", str(cls.built["tables"]),
            "--tokens", "3", "--capacity", "4", "--generate", "1",
            "--logits", str(logits_path),
        ], capture_output=True, text=True, check=True)
        cls.oneshot_steps = [json.loads(line) for line in res.stdout.splitlines()]
        raw = logits_path.read_bytes()
        vocab = fixture.VOCABULARY
        cls.step0_logits = list(struct.unpack(f"<{vocab}I", raw[:vocab * 4]))
        cls.expected_greedy = [s["greedy_token"] for s in cls.oneshot_steps]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


class ProtocolAndE2ETests(ServeStdioBase):
    def _http(self, port: int, method: str, path: str, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        try:
            hdrs = {}
            payload = None
            if body is not None:
                payload = json.dumps(body).encode("utf-8")
                hdrs["Content-Type"] = "application/json"
            conn.request(method, path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def test_persistent_protocol_sampling_stop_and_serve_e2e(self):
        client = RunnerClient(
            str(self.exe), str(self.built["checkpoint"]),
            str(self.built["tables"]), capacity=8,
        )
        try:
            self.assertEqual(client.ready["protocol"], "df_model_run.stdio/1")
            self.assertEqual(client.ready["vocabulary"], fixture.VOCABULARY)
            self.assertEqual(client.ready["capabilities"]["trace_hooks"], ["routing", "engram"])
            self.assertEqual(client.ready["capabilities"]["extensions"], ["trace", "logits"])
            self.assertTrue(client.ready["engine_version"])

            pong = client.ping("p1")
            self.assertEqual((pong["position"], pong["session_valid"]), (0, True))
            self.assertEqual(client.reset("r0")["reset_seconds"], 0.0)

            # 1. Early stop on stop_token_ids + profile capture (1 step).
            g0 = self.expected_greedy[0]
            ev_stop = list(client.generate_stream(
                "g-stop", [3], 2,
                sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
                stop_token_ids=[g0], reset=True, profile=True,
            ))
            self.assertEqual([e["output_token_id"] for e in ev_stop if e["type"] == "token"], [g0])
            self.assertEqual((ev_stop[-1]["finish_reason"], ev_stop[-1]["stop_token_id"]), ("stop", g0))
            self.assertTrue(ev_stop[-1]["metrics"]["steps"][0]["components"])

            # 2. Session continuation (reset=False) reproduces step 2 bit-exact (1 step).
            ev_cont = list(client.generate_stream(
                "g-cont", [g0], 1,
                sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
                stop_token_ids=[], reset=False,
            ))
            cont_toks = [e["output_token_id"] for e in ev_cont if e["type"] == "token"]
            self.assertEqual([g0] + cont_toks, self.expected_greedy)

            # 2b. Alternating independent conversations + error recovery via reset=True.
            list(client.generate_stream(
                "alt-b", [4], 1,
                sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
                stop_token_ids=[], reset=True,
            ))
            alt_logits = self.work / "stdio-alt-a.logits.bin"
            ev_alt_a = list(client.generate_stream(
                "alt-a", [3], 1,
                sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
                stop_token_ids=[], reset=True,
                extensions={"logits": {"path": str(alt_logits)}},
            ))
            self.assertEqual(ev_alt_a[0]["output_token_id"], g0)
            self.assertEqual(
                list(struct.unpack(f"<{fixture.VOCABULARY}I", alt_logits.read_bytes())),
                self.step0_logits,
            )
            with self.assertRaises(RunnerError):
                list(client.generate_stream(
                    "bad-cap", [3] * 16, 1,
                    sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
                    stop_token_ids=[], reset=True,
                ))
            rec_logits = self.work / "stdio-rec-a.logits.bin"
            ev_rec = list(client.generate_stream(
                "rec-a", [3], 1,
                sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
                stop_token_ids=[], reset=True,
                extensions={"logits": {"path": str(rec_logits)}},
            ))
            self.assertEqual(ev_rec[0]["output_token_id"], g0)
            self.assertEqual(
                list(struct.unpack(f"<{fixture.VOCABULARY}I", rec_logits.read_bytes())),
                self.step0_logits,
            )

            # 3. Deterministic sampling parity against Python SplitMix64 reference (1 step).
            expected_sample, _ = ref_sample(
                self.step0_logits, temperature=1.3, top_p=0.9, top_k=8, state=42,
            )
            ev_s = list(client.generate_stream(
                "s1", [3], 1,
                sampling={"temperature": 1.3, "top_p": 0.9, "top_k": 8, "seed": 42},
                stop_token_ids=[], reset=True,
            ))
            self.assertEqual(ev_s[0]["output_token_id"], expected_sample)
            self.assertTrue(ev_s[0]["sampled"])

            expected_tiny, _ = ref_sample(
                self.step0_logits, temperature=1e-310, top_p=0.9, top_k=8, state=42,
            )
            ev_tiny = list(client.generate_stream(
                "s-tiny", [3], 1,
                sampling={"temperature": 1e-310, "top_p": 0.9, "top_k": 8, "seed": 42},
                stop_token_ids=[], reset=True,
            ))
            self.assertEqual(ev_tiny[0]["output_token_id"], expected_tiny)
            self.assertTrue(ev_tiny[0]["sampled"])
            raw_logits = [struct.unpack("<f", struct.pack("<I", b))[0]
                          for b in self.step0_logits]
            self.assertEqual(raw_logits[ev_tiny[0]["output_token_id"]], max(raw_logits))

            # 4. Real serve/ HTTP + SSE end-to-end (1-token BOS prompt -> 1 step each).
            tokenizer = codec.load_tokenizer(self.chat_tok_path)
            app = ServingApp(client, tokenizer, model_name="test-model",
                             default_max_tokens=1, max_queue=2)
            server = create_server(app, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                status, raw = self._http(port, "POST", "/v1/chat/completions", {
                    "model": "test-model", "thinking_mode": "chat",
                    "temperature": 0, "max_tokens": 1, "messages": [],
                })
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(raw)["usage"]["completion_tokens"], 1)

                status, raw = self._http(port, "POST", "/v1/chat/completions", {
                    "model": "test-model", "thinking_mode": "chat",
                    "temperature": 0, "max_tokens": 1, "stream": True, "messages": [],
                })
                self.assertEqual(status, 200)
                self.assertIn("data: [DONE]", raw.decode("utf-8"))

                status, raw = self._http(port, "GET", "/metrics")
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(raw)["requests"]["ok"], 2)

                chat_a = {
                    "model": "test-model", "thinking_mode": "chat",
                    "temperature": 0, "max_tokens": 1,
                    "messages": [{"role": "user", "content": "A"}],
                }
                chat_b = {
                    "model": "test-model", "thinking_mode": "chat",
                    "temperature": 0, "max_tokens": 1,
                    "messages": [{"role": "user", "content": "B"}],
                }
                sa1, ra1 = self._http(port, "POST", "/v1/chat/completions", chat_a)
                sb1, _ = self._http(port, "POST", "/v1/chat/completions", chat_b)
                sa2, ra2 = self._http(port, "POST", "/v1/chat/completions", chat_a)
                self.assertEqual((sa1, sb1, sa2), (200, 200, 200))
                self.assertEqual(
                    json.loads(ra1)["choices"][0]["message"],
                    json.loads(ra2)["choices"][0]["message"],
                )
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)
        finally:
            client.close()


class CancelAndCliTests(ServeStdioBase):
    def test_cancel_error_recovery_and_oneshot_flags(self):
        proc = subprocess.Popen(
            [str(self.exe), "--serve-stdio",
             "--checkpoint", str(self.built["checkpoint"]),
             "--engram-tables", str(self.built["tables"]),
             "--capacity", "6"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1,
        )
        try:
            self.assertEqual(json.loads(proc.stdout.readline())["type"], "ready")
            proc.stdin.write("{broken\n")
            proc.stdin.write(json.dumps({
                "id": "e1", "op": "generate", "tokens": [3],
                "max_new_tokens": 1, "extensions": {"bogus": {}},
            }) + "\n")
            proc.stdin.write(json.dumps({
                "id": "g-can", "op": "generate", "tokens": [3], "max_new_tokens": 5,
            }) + "\n")
            proc.stdin.write(json.dumps({"id": "g-can", "op": "cancel"}) + "\n")
            proc.stdin.write(json.dumps({"id": "p-ok", "op": "ping"}) + "\n")
            proc.stdin.write(json.dumps({"id": "bye", "op": "shutdown"}) + "\n")
            proc.stdin.flush()

            self.assertEqual(json.loads(proc.stdout.readline())["code"], "invalid_json")
            err_ext = json.loads(proc.stdout.readline())
            self.assertEqual((err_ext["id"], err_ext["code"]), ("e1", "unsupported_extension"))

            done = None
            while True:
                ev = json.loads(proc.stdout.readline())
                if ev["id"] == "g-can" and ev["type"] == "done":
                    done = ev
                    break
            self.assertEqual(done["finish_reason"], "cancelled")
            self.assertEqual(done["completion_tokens"], 1)

            pong = json.loads(proc.stdout.readline())
            self.assertEqual((pong["id"], pong["session_valid"]), ("p-ok", True))
            self.assertEqual(json.loads(proc.stdout.readline())["type"], "bye")
            self.assertEqual(proc.wait(timeout=5), 0)
        finally:
            if proc.poll() is None:
                proc.kill()

        expected_sample, _ = ref_sample(
            self.step0_logits, temperature=1.3, top_p=0.9, top_k=8, state=42,
        )
        res = subprocess.run([
            str(self.exe),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokens", "3", "--capacity", "4", "--generate", "2",
            "--temperature", "1.3", "--top-p", "0.9", "--top-k", "8",
            "--seed", "42", "--stop-token-id", str(expected_sample),
        ], capture_output=True, text=True, check=True)
        steps = [json.loads(line) for line in res.stdout.splitlines()]
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["sampled_token"], expected_sample)

        expected_tiny, _ = ref_sample(
            self.step0_logits, temperature=1e-310, top_p=0.9, top_k=8, state=42,
        )
        tiny = subprocess.run([
            str(self.exe),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokens", "3", "--capacity", "4", "--generate", "2",
            "--temperature", "1e-310", "--top-p", "0.9", "--top-k", "8",
            "--seed", "42", "--stop-token-id", str(expected_tiny),
        ], capture_output=True, text=True, check=True)
        tiny_steps = [json.loads(line) for line in tiny.stdout.splitlines()]
        self.assertEqual(len(tiny_steps), 1)
        self.assertEqual(tiny_steps[0]["sampled_token"], expected_tiny)
        raw_logits = [struct.unpack("<f", struct.pack("<I", b))[0]
                      for b in self.step0_logits]
        self.assertEqual(raw_logits[tiny_steps[0]["sampled_token"]], max(raw_logits))

        gen = subprocess.run([
            sys.executable, str(ROOT / "tools" / "text_generate.py"),
            "--runner", str(self.exe),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokenizer", str(self.chat_tok_path),
            "--text", "A", "--capacity", "4", "--generate", "1",
            "--stop-on-eos", "--temperature", "0",
        ], capture_output=True, text=True, check=True)
        out = json.loads(gen.stdout)
        self.assertEqual(len(out["generated_token_ids"]), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", choices=("all", "protocol", "cancel_cli"), default="all")
    args = parser.parse_args()
    ServeStdioBase.exe = args.exe.absolute()
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite()
    if args.suite in ("all", "protocol"):
        suite.addTests(loader.loadTestsFromTestCase(ProtocolAndE2ETests))
    if args.suite in ("all", "cancel_cli"):
        suite.addTests(loader.loadTestsFromTestCase(CancelAndCliTests))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
