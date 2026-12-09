#!/usr/bin/env python3
"""P0096 test driver for df_ced_prefill_contract, stdio protocol, and quality_gate."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "artifact", ROOT / "tests" / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import model_fixture as fixture  # noqa: E402
from bench import quality_gate as qg  # noqa: E402
from serve.runner_client import RunnerClient  # noqa: E402
import test_quality_gate as tqg  # noqa: E402

EXE_PATH: Path | None = None
RUNNER_PATH: Path | None = None


class CedPrefillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="df-ced-prefill-")
        cls.work = Path(cls.tmp.name)
        cls.built = fixture.prepare(cls.work, fixture.TEST_SHAPE, steps=4)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _run_case(self, case: str):
        proc = subprocess.run([
            str(EXE_PATH),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--case", case,
        ], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)

    def test_short_suite(self):
        self._run_case("short")

    def test_long_model_suite(self):
        self._run_case("long_model")

    def test_long_decoder_suite(self):
        self._run_case("long_decoder")

    def test_mxcsr_suite(self):
        self._run_case("mxcsr")

    def test_stdio_and_quality_gate(self):
        tok_path = tqg._write_prompt_tokenizer(self.work / "tok.json")
        prompt = [3, 2, 0, 3, 2]
        env_off = os.environ.copy()
        env_off["DF_CED_PREFILL"] = "0"
        env_on = os.environ.copy()
        env_on.update({
            "DF_CED_PREFILL": "1",
            "DF_CED_REPLAY_WINDOW": "2",
            "DF_CED_CHUNK_SIZE": "2",
        })

        logits_off = self.work / "off.logits.bin"
        logits_on = self.work / "on.logits.bin"
        c_off = RunnerClient(str(RUNNER_PATH), str(self.built["checkpoint"]),
                             str(self.built["tables"]), 12, env=env_off)
        c_on = RunnerClient(str(RUNNER_PATH), str(self.built["checkpoint"]),
                            str(self.built["tables"]), 12, env=env_on)
        try:
            done_off = [e for e in c_off.generate_stream(
                "off", prompt, 1,
                sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
                stop_token_ids=[], reset=True, include_prompt_steps=True,
                extensions={"logits": {"path": str(logits_off)}},
            ) if e["type"] == "done"][0]
            done_on = [e for e in c_on.generate_stream(
                "on", prompt, 1,
                sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
                stop_token_ids=[], reset=True, include_prompt_steps=True,
                extensions={"logits": {"path": str(logits_on)}},
            ) if e["type"] == "done"][0]
        finally:
            c_off.close()
            c_on.close()

        self.assertNotIn("ced_prefill", done_off["metrics"])
        ced = done_on["metrics"]["ced_prefill"]
        self.assertEqual((ced["enabled"], ced["replay_window"],
                          ced["skipped_prompt_tokens"],
                          ced["replayed_prompt_tokens"]), (True, 2, 3, 2))
        ext_on = done_on["metrics"]["extensions"]["logits"]
        self.assertEqual(ext_on["start_step"], len(prompt) - 1)
        self.assertEqual(ext_on["steps"], 1)

        # Routing trace must automatically force the full 40-layer path (stdio + CLI).
        trace_stdio = self.work / "stdio_routing.ndjson"
        logits_trace = self.work / "stdio_routing.logits.bin"
        c_tr = RunnerClient(str(RUNNER_PATH), str(self.built["checkpoint"]),
                            str(self.built["tables"]), 12, env=env_on)
        try:
            done_tr = [e for e in c_tr.generate_stream(
                "tr", prompt, 1,
                sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
                stop_token_ids=[], reset=True, include_prompt_steps=True,
                extensions={
                    "trace": {"path": str(trace_stdio), "fields": ["routing"]},
                    "logits": {"path": str(logits_trace)},
                },
            ) if e["type"] == "done"][0]
        finally:
            c_tr.close()
        self.assertNotIn("ced_prefill", done_tr["metrics"])
        self.assertEqual(logits_trace.read_bytes(), logits_off.read_bytes())
        tr_lines = [json.loads(line) for line in trace_stdio.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(tr_lines), 1 + len(prompt))
        for rec in tr_lines[1:]:
            self.assertEqual(len(rec["routing"]), 40)

        trace_cli = self.work / "cli_routing.ndjson"
        logits_cli = self.work / "cli_routing.logits.bin"
        cli_proc = subprocess.run([
            str(RUNNER_PATH),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokens", ",".join(str(t) for t in prompt),
            "--capacity", "12",
            "--generate", "0",
            "--trace", str(trace_cli),
            "--trace-fields", "routing",
            "--logits", str(logits_cli),
        ], env=env_on, capture_output=True, text=True)
        self.assertEqual(cli_proc.returncode, 0, msg=cli_proc.stderr + cli_proc.stdout)
        self.assertEqual(logits_cli.read_bytes(), logits_off.read_bytes())
        cli_lines = [json.loads(line) for line in trace_cli.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(cli_lines), 1 + len(prompt))
        for rec in cli_lines[1:]:
            self.assertEqual(len(rec["routing"]), 40)

        # quality_gate start_step alignment + continuation NLL check:
        # p_short (2 tok <= W=2) -> exact (max_abs=0);
        # p_long (4 tok > W=2) -> CED + 2-token continuation NLL.
        p_short = self.work / "short.txt"
        p_long = self.work / "long.txt"
        p_short.write_text("He", encoding="utf-8")
        p_long.write_text("Helo", encoding="utf-8")
        manifest_path = self.work / "manifest.json"
        entries = []
        for pid, pfile in (("p_short", p_short), ("p_long", p_long)):
            raw = pfile.read_bytes()
            entries.append({
                "id": pid, "category": "short_text", "path": pfile.name,
                "format": "raw_text", "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "codec_options": {}, "expected_checks": {"min_tokens": 1},
            })
        manifest_path.write_text(json.dumps({
            "schema": "df.bench.prompts.manifest/1", "version": 1,
            "prompts": entries,
        }), encoding="utf-8")

        out_dir = self.work / "qg_out"
        rc = qg.main([
            "--runner", str(RUNNER_PATH),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokenizer", str(tok_path),
            "--manifest", str(manifest_path),
            "--max-new-tokens", "1",
            "--continuation-nll-tokens", "2",
            "--baseline-env", '{"DF_CED_PREFILL": "0"}',
            "--candidate-env", '{"DF_CED_PREFILL": "1", "DF_CED_REPLAY_WINDOW": "2", "DF_CED_CHUNK_SIZE": "2"}',
            "--thresholds", '{"min_greedy_agreement": 0.0, "min_top1_agreement": 0.0, "max_abs_error": 100.0, "max_rel_error": 100.0, "min_cosine_similarity": -1.0, "max_nll_delta": 10.0, "max_ppl_rel_delta": 10.0}',
            "--output", str(out_dir),
        ])
        self.assertEqual(rc, 0)
        report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        by_id = {p["id"]: p for p in report["prompts"]}
        self.assertEqual(by_id["p_short"]["logits_start_step"], 0)
        self.assertEqual(by_id["p_short"]["max_abs_error"], 0.0)
        self.assertEqual(by_id["p_long"]["logits_start_step"],
                         by_id["p_long"]["prompt_tokens"] - 1)
        self.assertEqual(by_id["p_long"]["nll_source"], "continuation")
        self.assertEqual(by_id["p_long"]["nll_tokens"], 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--runner", type=Path, required=True)
    ap.add_argument(
        "--suite",
        choices=("short", "long_model", "long_decoder", "mxcsr", "stdio_gate"),
        required=True,
    )
    parsed, _ = ap.parse_known_args()
    EXE_PATH = parsed.exe.resolve()
    RUNNER_PATH = parsed.runner.resolve()
    method_map = {
        "short": "test_short_suite",
        "long_model": "test_long_model_suite",
        "long_decoder": "test_long_decoder_suite",
        "mxcsr": "test_mxcsr_suite",
        "stdio_gate": "test_stdio_and_quality_gate",
    }
    res = unittest.TextTestRunner(verbosity=2).run(
        unittest.TestSuite([CedPrefillTests(method_map[parsed.suite])])
    )
    sys.exit(0 if res.wasSuccessful() else 1)
