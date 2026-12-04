#!/usr/bin/env python3
"""Reduced-shape acceptance for P0091 --trace, --trace-fields, and stdio/1 extensions."""

import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "artifact", ROOT / "tests" / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import model_fixture as fixture  # noqa: E402
import ref_cache  # noqa: E402
from ref import engram_lookup as ref_lookup  # noqa: E402
from ref import moe as ref_moe  # noqa: E402
from ref import router as ref_router  # noqa: E402
from tools import ckpt_lib  # noqa: E402
from tools import gen_engram_tables as table_gen  # noqa: E402
from tools.ckpt_specs import model_runner  # noqa: E402


class ModelTraceTests(unittest.TestCase):
    exe: Path
    tmp: tempfile.TemporaryDirectory
    work: Path
    built: dict
    baseline_logits: bytes
    baseline_steps: list[dict]
    oracle_routing: list[list[tuple[list[int], list[str]]]]
    oracle_engram: list[dict[str, list[int]]]

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="df-model-trace-")
        cls.work = Path(cls.tmp.name)
        cls.built = fixture.prepare(cls.work, fixture.TEST_SHAPE, steps=8)

        # Baseline --trace off run.
        base_logits = cls.work / "baseline.logits.bin"
        res = subprocess.run([
            str(cls.exe),
            "--checkpoint", str(cls.built["checkpoint"]),
            "--engram-tables", str(cls.built["tables"]),
            "--tokens", "3,2", "--capacity", "6", "--generate", "2",
            "--logits", str(base_logits),
        ], capture_output=True, text=True, check=True)
        cls.baseline_steps = [json.loads(line) for line in res.stdout.splitlines()]
        cls.baseline_logits = base_logits.read_bytes()

        # Small-shape Python oracle routing (40 layers) + Engram (layers 1 & 14).
        tables = table_gen.read_tables(cls.built["tables"])
        lookup = ref_lookup.LookupState(tables)
        ctx = ckpt_lib.Context(
            checkpoint=cls.built["checkpoint"],
            tensors=ckpt_lib.bind(cls.built["checkpoint"], fixture.layout()),
            exes=[],
            steps=fixture.STEPS,
            shape=fixture.TEST_SHAPE,
            test_shape=True,
            workdir=cls.work,
        )

        def compute_oracle():
            routing_steps = []
            engram_steps = []
            recorded_layers: list[tuple[list[int], list[str]]] = []
            orig_route = ref_router.route

            def capture_route(*args, **kwargs):
                res_route = orig_route(*args, **kwargs)
                indices, weights_bits = res_route
                recorded_layers.append((
                    [int(i) for i in indices],
                    [f"{int(b):08x}" for b in weights_bits],
                ))
                return res_route

            state, encoder_params, decoder_params = model_runner._prepare(
                ctx, lambda *_a, **_kw: None
            )
            prompt = fixture.PROMPT_TOKENS
            prev_greedy = None
            local_lookup = ref_lookup.LookupState(tables)
            with patch.object(ref_moe, "route", side_effect=capture_route):
                for idx in range(fixture.STEPS):
                    tok = prompt[idx] if idx < len(prompt) else prev_greedy
                    recorded_layers = []
                    rows = local_lookup.step(tok)
                    step_out, state = model_runner._advance(
                        ctx, encoder_params, decoder_params, state,
                        rows, tok, lambda *_a, **_kw: None,
                    )
                    assert len(recorded_layers) == 40
                    routing_steps.append(list(recorded_layers))
                    engram_steps.append({
                        "1": [int(x) for x in rows[0]],
                        "14": [int(x) for x in rows[1]],
                    })
                    prev_greedy = step_out.greedy_token
            return {"routing": routing_steps, "engram": engram_steps}

        cached = ref_cache.reference(
            "model-trace",
            ctx.checkpoint,
            {
                "layout": fixture.layout(),
                "shape": list(fixture.TEST_SHAPE),
                "prompt": list(fixture.PROMPT_TOKENS),
                "steps": fixture.STEPS,
            },
            compute_oracle,
            materials=(cls.built["tables"],),
        )
        cls.oracle_routing = cached["routing"]
        cls.oracle_engram = cached["engram"]
        # Also verify Engram selection live against ref.engram_lookup.
        for idx, step_info in enumerate(cls.baseline_steps):
            rows = lookup.step(step_info["token_id"])
            assert cls.oracle_engram[idx] == {
                "1": [int(x) for x in rows[0]],
                "14": [int(x) for x in rows[1]],
            }

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_cli_trace_bit_exact_and_oracle_parity(self):
        trace_path = self.work / "cli_both.ndjson"
        logits_path = self.work / "cli_both.logits.bin"
        res = subprocess.run([
            str(self.exe),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokens", "3,2", "--capacity", "6", "--generate", "2",
            "--logits", str(logits_path),
            "--trace", str(trace_path),
        ], capture_output=True, text=True, check=True)
        steps = [json.loads(line) for line in res.stdout.splitlines()]
        self.assertEqual(steps, self.baseline_steps)
        self.assertEqual(logits_path.read_bytes(), self.baseline_logits)

        lines = [json.loads(line) for line in trace_path.read_text().splitlines()]
        self.assertEqual(len(lines), 1 + fixture.STEPS)
        header = lines[0]
        self.assertEqual(header["schema"], "df_model_run.trace/1")
        self.assertEqual(header["layers"], 40)
        self.assertEqual(header["topk"], 6)
        self.assertEqual(header["engram_layers"], [1, 14])
        self.assertEqual(header["engram_columns"], 24)
        self.assertIn("version", header)
        self.assertIn("git_sha", header)
        self.assertIsInstance(header["dirty"], bool)

        for idx, step in enumerate(lines[1:]):
            self.assertEqual(step["position"], idx + 1)
            self.assertEqual(step["phase"], "prompt" if idx < 2 else "generation")
            self.assertEqual(step["token_id"], self.baseline_steps[idx]["token_id"])
            self.assertEqual(len(step["routing"]), 40)
            for layer_idx, lr in enumerate(step["routing"]):
                self.assertEqual(lr["layer"], layer_idx)
                exp_ids, exp_hex = self.oracle_routing[idx][layer_idx]
                self.assertEqual(lr["experts"], exp_ids)
                self.assertEqual(lr["weights_hex"], exp_hex)
            self.assertEqual(step["engram"], self.oracle_engram[idx])

    def test_cli_trace_field_subsets_and_rejections(self):
        routing_only = self.work / "cli_routing.ndjson"
        subprocess.run([
            str(self.exe),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokens", "3,2", "--capacity", "4", "--generate", "2",
            "--trace", str(routing_only), "--trace-fields", "routing",
        ], capture_output=True, text=True, check=True)
        r_lines = [json.loads(line) for line in routing_only.read_text().splitlines()]
        for step in r_lines[1:]:
            self.assertIn("routing", step)
            self.assertNotIn("engram", step)

        engram_only = self.work / "cli_engram.ndjson"
        subprocess.run([
            str(self.exe),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokens", "3,2", "--capacity", "4", "--generate", "2",
            "--trace", str(engram_only), "--trace-fields", "engram",
        ], capture_output=True, text=True, check=True)
        e_lines = [json.loads(line) for line in engram_only.read_text().splitlines()]
        for idx, step in enumerate(e_lines[1:]):
            self.assertNotIn("routing", step)
            self.assertEqual(step["engram"], self.oracle_engram[idx])

        # Exclusive create: refuse existing --trace file without overwriting.
        routing_only_before = routing_only.read_bytes()
        dup = subprocess.run([
            str(self.exe),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokens", "3", "--capacity", "2", "--generate", "0",
            "--trace", str(routing_only),
        ], capture_output=True, text=True)
        self.assertNotEqual(dup.returncode, 0)
        self.assertEqual(routing_only.read_bytes(), routing_only_before)

        # Invalid --trace-fields flags.
        base = [str(self.exe), "--checkpoint", str(self.built["checkpoint"]),
                "--engram-tables", str(self.built["tables"]),
                "--tokens", "3", "--capacity", "2", "--generate", "0"]
        for bad_args in (
            ["--trace-fields", "routing"],
            ["--trace", str(self.work / "x1.ndjson"), "--trace-fields", "bogus"],
            ["--trace", str(self.work / "x2.ndjson"), "--trace-fields", "routing,routing"],
            ["--trace", str(self.work / "x3.ndjson"), "--trace-fields", "routing,"],
        ):
            r = subprocess.run(base + bad_args, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0, bad_args)

    def test_stdio_extensions_trace_logits_and_errors(self):
        trace_ext = self.work / "stdio_ext.ndjson"
        logits_ext = self.work / "stdio_ext.logits.bin"
        trace_sub = self.work / "stdio_sub.ndjson"
        existing = self.work / "already_exists.bin"
        existing.write_bytes(b"keep-me")

        proc = subprocess.Popen(
            [str(self.exe), "--serve-stdio",
             "--checkpoint", str(self.built["checkpoint"]),
             "--engram-tables", str(self.built["tables"]),
             "--capacity", "8"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1,
        )
        try:
            ready = json.loads(proc.stdout.readline())
            self.assertEqual(ready["capabilities"]["trace_hooks"], ["routing", "engram"])
            self.assertEqual(ready["capabilities"]["extensions"], ["trace", "logits"])

            # 1. Unknown extension -> unsupported_extension, session stays valid.
            proc.stdin.write(json.dumps({
                "id": "u1", "op": "generate", "tokens": [3], "max_new_tokens": 1,
                "extensions": {"mystery": {}},
            }) + "\n")
            # 2. Existing path rejection -> error, session stays valid, file untouched.
            proc.stdin.write(json.dumps({
                "id": "ex1", "op": "generate", "tokens": [3], "max_new_tokens": 1,
                "extensions": {"logits": {"path": str(existing)}},
            }) + "\n")
            # 3. Valid trace + logits extensions matching 4-step CLI baseline.
            proc.stdin.write(json.dumps({
                "id": "ok1", "op": "generate", "reset": True,
                "tokens": [3, 2], "max_new_tokens": 3,
                "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
                "extensions": {
                    "trace": {"path": str(trace_ext)},
                    "logits": {"path": str(logits_ext)},
                },
            }) + "\n")
            # 4. Subset trace fields on continuation (reset=False).
            proc.stdin.write(json.dumps({
                "id": "ok2", "op": "generate", "reset": False,
                "tokens": [2], "max_new_tokens": 1,
                "extensions": {"trace": {"path": str(trace_sub), "fields": ["engram"]}},
            }) + "\n")
            proc.stdin.write(json.dumps({"id": "bye", "op": "shutdown"}) + "\n")
            proc.stdin.flush()

            err_u = json.loads(proc.stdout.readline())
            self.assertEqual((err_u["id"], err_u["code"], err_u["session_valid"]),
                             ("u1", "unsupported_extension", True))
            err_ex = json.loads(proc.stdout.readline())
            self.assertEqual((err_ex["id"], err_ex["type"], err_ex["session_valid"]),
                             ("ex1", "error", True))
            self.assertEqual(existing.read_bytes(), b"keep-me")

            done1 = None
            while True:
                ev = json.loads(proc.stdout.readline())
                if ev.get("id") == "ok1" and ev.get("type") == "done":
                    done1 = ev
                    break
            ext_summary = done1["metrics"]["extensions"]
            self.assertEqual(ext_summary["trace"]["steps"], 4)
            self.assertEqual(ext_summary["trace"]["fields"], ["routing", "engram"])
            self.assertEqual(ext_summary["logits"]["steps"], 4)
            self.assertEqual(ext_summary["logits"]["bytes"], len(self.baseline_logits))
            self.assertEqual(logits_ext.read_bytes(), self.baseline_logits)

            t_lines = [json.loads(line) for line in trace_ext.read_text().splitlines()]
            self.assertEqual(len(t_lines), 5)
            for idx, step in enumerate(t_lines[1:]):
                self.assertEqual(step["position"], idx + 1)
                self.assertEqual(step["engram"], self.oracle_engram[idx])
                for layer_idx, lr in enumerate(step["routing"]):
                    self.assertEqual(lr["experts"], self.oracle_routing[idx][layer_idx][0])
                    self.assertEqual(lr["weights_hex"], self.oracle_routing[idx][layer_idx][1])

            done2 = None
            while True:
                ev = json.loads(proc.stdout.readline())
                if ev.get("id") == "ok2" and ev.get("type") == "done":
                    done2 = ev
                    break
            self.assertEqual(done2["metrics"]["extensions"]["trace"]["fields"], ["engram"])
            sub_lines = [json.loads(line) for line in trace_sub.read_text().splitlines()]
            self.assertEqual(len(sub_lines), 2)
            self.assertEqual(sub_lines[1]["position"], 5)
            self.assertNotIn("routing", sub_lines[1])
            self.assertIn("engram", sub_lines[1])

            self.assertEqual(json.loads(proc.stdout.readline())["type"], "bye")
            self.assertEqual(proc.wait(timeout=5), 0)
        finally:
            if proc.poll() is None:
                proc.kill()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path)
    args = parser.parse_args()
    ModelTraceTests.exe = args.exe.absolute()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ModelTraceTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
