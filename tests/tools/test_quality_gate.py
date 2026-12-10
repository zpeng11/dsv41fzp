#!/usr/bin/env python3
"""Tests for bench/quality_gate.py (D0062 Tier B2 automated quality gate)."""

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "artifact"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import model_fixture as fixture  # noqa: E402
from bench import quality_gate as qg  # noqa: E402
from tools import text_codec as codec  # noqa: E402

RUNNER_EXE: Path | None = None


def _discover_runner() -> Path:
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
    raise RuntimeError("df_model_runner_exec not found; pass --exe or build cpu-release/cpu-debug")


def _write_prompt_tokenizer(path: Path) -> Path:
    """Create a small-vocab tokenizer (V=32) with byte fallback via UNK or char mapping."""
    import tokenizers
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

    assert tokenizers.__version__ == "0.22.1"
    specials = [
        codec.BOS_TOKEN, codec.EOS_TOKEN, codec.SYSTEM_TOKEN,
        codec.USER_TOKEN, codec.ASSISTANT_TOKEN,
        codec.THINKING_START_TOKEN, codec.THINKING_END_TOKEN,
    ]
    chars = "Helo wrd!?\n"
    vocab = {t: i for i, t in enumerate(specials)}
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    vocab["[UNK]"] = len(vocab)
    for idx in range(len(vocab), fixture.VOCABULARY):
        vocab[f"X{idx}"] = idx
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.add_special_tokens([AddedToken(t, special=True) for t in specials])
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.save(str(path))
    return path


STDIO_EXT_FIXTURE = r'''#!/usr/bin/env python3
import json, os, struct, sys

args = sys.argv[1:]
if "--serve-stdio" in args:
    vocab = 32
    ready = {
        "type": "ready",
        "protocol": "df_model_run.stdio/1",
        "engine_version": "0.1.89",
        "git_sha": "deadbeef",
        "dirty": False,
        "vocabulary": vocab,
        "capacity": 256,
        "load": {"load_seconds": 0.01},
        "capabilities": {
            "sampling": ["greedy"],
            "stop_token_ids": True,
            "session_continue": True,
            "session_reset": True,
            "cancel": True,
            "profile": False,
            "trace_hooks": [],
            "extensions": ["logits"],
        },
    }
    print(json.dumps(ready), flush=True)
    perturb = float(os.environ.get("QG_TEST_PERTURB", "0"))
    for line in sys.stdin:
        req = json.loads(line)
        op = req["op"]
        if op == "shutdown":
            print(json.dumps({"id": req["id"], "type": "bye"}), flush=True)
            break
        if op == "generate":
            tokens = req["tokens"]
            ext = req.get("extensions", {})
            logits_path = ext.get("logits", {}).get("path")
            all_vecs = []
            # Prompt steps
            for i, tok in enumerate(tokens):
                vec = [float((tok + j) % 7) * 0.25 for j in range(vocab)]
                if perturb != 0.0:
                    vec = [v + perturb * (1.0 if j % 2 == 0 else -1.0) for j, v in enumerate(vec)]
                    vec[10] += perturb * 5.0
                all_vecs.append(vec)
                greedy = max(range(vocab), key=lambda k: (vec[k], -k))
                if req.get("include_prompt_steps") or i + 1 == len(tokens):
                    ev = {
                        "id": req["id"], "type": "token", "position": i + 1,
                        "phase": "prompt", "input_token_id": tok,
                        "output_token_id": greedy, "greedy_token": greedy,
                        "sampled": False, "is_stop": False,
                    }
                    if i + 1 == len(tokens):
                        ev["generated_index"] = 0
                        next_tok = greedy
                    print(json.dumps(ev), flush=True)
            for k in range(1, req["max_new_tokens"]):
                vec = [float((next_tok + j + k) % 7) * 0.25 for j in range(vocab)]
                if perturb != 0.0:
                    vec[11] += perturb * 5.0
                all_vecs.append(vec)
                greedy = max(range(vocab), key=lambda m: (vec[m], -m))
                print(json.dumps({
                    "id": req["id"], "type": "token", "position": len(tokens) + k,
                    "phase": "generation", "generated_index": k,
                    "input_token_id": next_tok, "output_token_id": greedy,
                    "greedy_token": greedy, "sampled": False, "is_stop": False,
                }), flush=True)
                next_tok = greedy
            if logits_path:
                with open(logits_path, "wb") as f:
                    for vec in all_vecs:
                        f.write(struct.pack(f"<{vocab}f", *vec))
            print(json.dumps({
                "id": req["id"], "type": "done", "finish_reason": "length",
                "stop_token_id": None, "prompt_tokens": len(tokens),
                "completion_tokens": req["max_new_tokens"],
                "position": len(tokens) + req["max_new_tokens"] - 1,
                "metrics": {},
            }), flush=True)
'''


class QualityGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = _discover_runner()
        cls.tmp = tempfile.TemporaryDirectory(prefix="df-quality-gate-test-")
        cls.work = Path(cls.tmp.name)
        cls.built = fixture.prepare(cls.work, fixture.TEST_SHAPE, steps=16)
        cls.tok_path = _write_prompt_tokenizer(cls.work / "prompt_tok.json")

        # Wrapper around real df_model_runner_exec that can inject logits perturbation on candidate.
        cls.perturb_wrapper = cls.work / "perturb_runner.py"
        cls.perturb_wrapper.write_text(
            f"""#!/usr/bin/env python3
import json, os, struct, subprocess, sys, threading

RUNNER = {str(cls.runner)!r}

def perturb_file(path):
    raw = bytearray(open(path, "rb").read())
    if len(raw) >= 8:
        v0, v1 = struct.unpack("<ff", raw[:8])
        raw[:8] = struct.pack("<ff", v0 - 10.0, v1 + 25.0)
        open(path, "wb").write(raw)

if "--serve-stdio" in sys.argv[1:]:
    proc = subprocess.Popen(
        [RUNNER] + sys.argv[1:],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, encoding="utf-8", bufsize=1,
    )
    pending = {{}}
    lock = threading.Lock()
    def relay_in():
        try:
            for line in sys.stdin:
                try:
                    req = json.loads(line)
                    if isinstance(req, dict) and req.get("op") == "generate":
                        ext = req.get("extensions") or {{}}
                        lp = (ext.get("logits") or {{}}).get("path") if isinstance(ext, dict) else None
                        if lp:
                            with lock:
                                pending[json.dumps(req.get("id"))] = lp
                except Exception:
                    pass
                proc.stdin.write(line)
                proc.stdin.flush()
        finally:
            proc.stdin.close()
    t = threading.Thread(target=relay_in, daemon=True)
    t.start()
    for line in proc.stdout:
        try:
            ev = json.loads(line)
            if isinstance(ev, dict) and ev.get("type") == "done":
                with lock:
                    lp = pending.pop(json.dumps(ev.get("id")), None)
                if lp and os.environ.get("QG_INJECT_PERTURB") == "1":
                    perturb_file(lp)
        except Exception:
            pass
        sys.stdout.write(line)
        sys.stdout.flush()
    t.join()
    sys.exit(proc.wait())

rc = subprocess.run([RUNNER] + sys.argv[1:]).returncode
if rc != 0:
    sys.exit(rc)
if os.environ.get("QG_INJECT_PERTURB") == "1" and "--logits" in sys.argv:
    idx = sys.argv.index("--logits")
    perturb_file(sys.argv[idx + 1])
""",
            encoding="utf-8",
        )
        cls.perturb_wrapper.chmod(0o755)

        cls.ext_runner = cls.work / "ext_runner.py"
        cls.ext_runner.write_text(STDIO_EXT_FIXTURE, encoding="utf-8")
        cls.ext_runner.chmod(0o755)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_identical_baseline_and_candidate_passes_zero_error(self):
        out_dir = self.work / "out_pass"
        rc = qg.main([
            "--runner", str(self.runner),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokenizer", str(self.tok_path),
            "--prompt-ids", "short_text_hello,chat_multi_turn",
            "--max-prompt-tokens", "3",
            "--max-new-tokens", "1",
            "--baseline-env", '{"DF_EXPERT_PRODUCT_LOOKUP": "0"}',
            "--candidate-env", '{"DF_EXPERT_PRODUCT_LOOKUP": "0"}',
            "--output", str(out_dir),
        ])
        self.assertEqual(rc, 0)
        report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        md = (out_dir / "report.md").read_text(encoding="utf-8")
        self.assertEqual(report["schema"], "df.quality_gate.report/1")
        self.assertTrue(report["version"])
        self.assertTrue(report["git_sha"])
        self.assertIn("cpu_model", report["hardware"])
        self.assertEqual(report["baseline"]["logits_transport"], "stdio_extension")
        self.assertEqual(report["candidate"]["logits_transport"], "stdio_extension")

        s = report["summary"]
        self.assertEqual(s["verdict"], "PASS")
        self.assertEqual(s["failed_checks"], [])
        self.assertEqual(s["prompts_evaluated"], 2)
        self.assertEqual(s["greedy_agreement_rate"], 1.0)
        self.assertEqual(s["top1_agreement_rate"], 1.0)
        self.assertEqual(s["max_abs_error"], 0.0)
        self.assertEqual(s["max_rel_error"], 0.0)
        self.assertEqual(s["min_cosine_similarity"], 1.0)
        self.assertEqual(s["nll_delta"], 0.0)
        self.assertEqual(s["perplexity_delta"], 0.0)
        self.assertIn("PASS", md)

    def test_injected_logits_perturbation_fails(self):
        out_dir = self.work / "out_fail"
        rc = qg.main([
            "--runner", str(self.perturb_wrapper),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokenizer", str(self.tok_path),
            "--prompt-ids", "short_text_hello",
            "--max-prompt-tokens", "2",
            "--max-new-tokens", "1",
            "--baseline-env", "QG_INJECT_PERTURB=0",
            "--candidate-env", "QG_INJECT_PERTURB=1",
            "--output", str(out_dir),
        ])
        self.assertEqual(rc, 1)
        report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        s = report["summary"]
        self.assertEqual(s["verdict"], "FAIL")
        self.assertGreater(s["max_abs_error"], 10.0)
        self.assertTrue(any("max_abs_error" in item for item in s["failed_checks"]))

    def test_stdio_logits_extension_autodetect(self):
        out_pass = self.work / "out_ext_pass"
        rc = qg.main([
            "--runner", str(self.ext_runner),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokenizer", str(self.tok_path),
            "--prompt-ids", "short_text_hello",
            "--max-new-tokens", "2",
            "--baseline-env", '{"QG_TEST_PERTURB": "0"}',
            "--candidate-env", '{"QG_TEST_PERTURB": "0"}',
            "--output", str(out_pass),
        ])
        self.assertEqual(rc, 0)
        report = json.loads((out_pass / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["baseline"]["logits_transport"], "stdio_extension")
        self.assertEqual(report["candidate"]["logits_transport"], "stdio_extension")
        self.assertEqual(report["summary"]["max_abs_error"], 0.0)

        out_fail = self.work / "out_ext_fail"
        rc_fail = qg.main([
            "--runner", str(self.ext_runner),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokenizer", str(self.tok_path),
            "--prompt-ids", "short_text_hello",
            "--max-new-tokens", "2",
            "--baseline-env", '{"QG_TEST_PERTURB": "0"}',
            "--candidate-env", '{"QG_TEST_PERTURB": "2.0"}',
            "--output", str(out_fail),
        ])
        self.assertEqual(rc_fail, 1)

    def test_manifest_integrity_rejects_tampered_prompt(self):
        tampered_dir = self.work / "tampered_prompts"
        shutil.copytree(ROOT / "bench" / "prompts", tampered_dir)
        (tampered_dir / "short_text_hello.txt").write_text("tampered!!!", encoding="utf-8")
        rc = qg.main([
            "--runner", str(self.runner),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokenizer", str(self.tok_path),
            "--manifest", str(tampered_dir / "manifest.json"),
            "--prompt-ids", "short_text_hello",
        ])
        self.assertEqual(rc, 2)

    def test_needle_and_dsml_evaluation_logic(self):
        tokenizer = codec.load_tokenizer(self.tok_path)
        needle_entry = {
            "id": "needle_1",
            "category": "long_context_needle",
            "codec_options": {},
            "expected_checks": {"needle_substring": "Hello"},
        }
        dsml_entry = {
            "id": "dsml_1",
            "category": "dsml_tool_call",
            "codec_options": {"thinking_mode": "thinking"},
            "expected_checks": {"expect_dsml_tools": True},
        }
        cases = [
            qg.PromptCase(needle_entry, "Hello", [7, 8], 2, False),
            qg.PromptCase(dsml_entry, "Hello", [7, 8], 2, False),
        ]
        hello_ids = codec.encode_text(tokenizer, "Hello" + codec.EOS_TOKEN)
        bad_ids = codec.encode_text(tokenizer, "world" + codec.EOS_TOKEN)
        # Mock two identical 2-step logits vectors (vocab=32).
        vec = [0.0] * fixture.VOCABULARY
        vec[hello_ids[0]] = 5.0
        baseline = {
            "vocab": fixture.VOCABULARY,
            "prompts": {
                "needle_1": {"output_token_ids": hello_ids, "logits_path": None, "inline_logits": [vec, vec]},
                "dsml_1": {"output_token_ids": bad_ids, "logits_path": None, "inline_logits": [vec, vec]},
            },
        }
        candidate = {
            "vocab": fixture.VOCABULARY,
            "prompts": {
                "needle_1": {"output_token_ids": bad_ids, "logits_path": None, "inline_logits": [vec, vec]},
                "dsml_1": {"output_token_ids": bad_ids, "logits_path": None, "inline_logits": [vec, vec]},
            },
        }
        evaluated = qg.evaluate_gate(cases, tokenizer, baseline, candidate, dict(qg.DEFAULT_THRESHOLDS))
        self.assertEqual(evaluated["summary"]["baseline_needle_hit_rate"], 1.0)
        self.assertEqual(evaluated["summary"]["candidate_needle_hit_rate"], 0.0)
        self.assertEqual(evaluated["summary"]["verdict"], "FAIL")

    def test_start_step_alignment_and_continuation_nll(self):
        tokenizer = codec.load_tokenizer(self.tok_path)
        entry = {
            "id": "p_ced",
            "category": "short_text",
            "codec_options": {},
            "expected_checks": {"min_tokens": 1},
        }
        # Prompt has 5 tokens; baseline emits steps 0..5 (5 prompt + 1 gen),
        # candidate skips to start_step=4 (emits steps 4..5) + continuation NLL.
        cases = [qg.PromptCase(entry, "Hello", [7, 8, 9, 10, 11], 5, False)]
        v_other = [0.1] * fixture.VOCABULARY
        v_tail = [0.0] * fixture.VOCABULARY
        v_tail[7] = 4.0
        v_gen = [0.0] * fixture.VOCABULARY
        v_gen[8] = 3.0
        baseline = {
            "vocab": fixture.VOCABULARY,
            "prompts": {
                "p_ced": {
                    "output_token_ids": [7, 8],
                    "logits_path": None,
                    "inline_logits": [v_other, v_other, v_other, v_other, v_tail, v_gen],
                    "logits_start_step": 0,
                    "continuation_nll_sum": 1.2,
                    "continuation_nll_count": 2,
                    "continuation_non_finite": 0,
                },
            },
        }
        candidate = {
            "vocab": fixture.VOCABULARY,
            "prompts": {
                "p_ced": {
                    "output_token_ids": [7, 8],
                    "logits_path": None,
                    "inline_logits": [v_tail, v_gen],
                    "logits_start_step": 4,
                    "continuation_nll_sum": 1.22,
                    "continuation_nll_count": 2,
                    "continuation_non_finite": 0,
                },
            },
        }
        evaluated = qg.evaluate_gate(cases, tokenizer, baseline, candidate, dict(qg.DEFAULT_THRESHOLDS))
        self.assertEqual(evaluated["summary"]["verdict"], "PASS")
        pr = evaluated["prompts"][0]
        self.assertEqual(pr["logits_start_step"], 4)
        self.assertEqual(pr["logits_steps_compared"], 2)
        self.assertEqual(pr["max_abs_error"], 0.0)
        self.assertEqual(pr["nll_source"], "continuation")
        self.assertEqual(pr["nll_tokens"], 2)
        self.assertAlmostEqual(evaluated["summary"]["nll_delta"], 0.01, places=6)

        # Continuation NLL count mismatch must raise GateError.
        bad_cand = json.loads(json.dumps(candidate))
        bad_cand["prompts"]["p_ced"]["continuation_nll_count"] = 1
        with self.assertRaises(qg.GateError):
            qg.evaluate_gate(cases, tokenizer, baseline, bad_cand, dict(qg.DEFAULT_THRESHOLDS))

        # End-to-end chunked continuation NLL with k > replay_window (k=3, W=2).
        out_dir = self.work / "out_ced_cont"
        rc = qg.main([
            "--runner", str(self.runner),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokenizer", str(self.tok_path),
            "--prompt-ids", "short_text_hello",
            "--max-prompt-tokens", "5",
            "--max-new-tokens", "1",
            "--continuation-nll-tokens", "3",
            "--baseline-env", '{"DF_CED_PREFILL": "0"}',
            "--candidate-env", '{"DF_CED_PREFILL": "1", "DF_CED_REPLAY_WINDOW": "2", "DF_CED_CHUNK_SIZE": "2"}',
            "--thresholds", '{"min_greedy_agreement": 0.0, "min_top1_agreement": 0.0, "max_abs_error": 100.0, "max_rel_error": 100.0, "min_cosine_similarity": -1.0, "max_nll_delta": 10.0, "max_ppl_rel_delta": 10.0}',
            "--output", str(out_dir),
        ])
        self.assertEqual(rc, 0)
        rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        pr_e2e = rep["prompts"][0]
        self.assertEqual(pr_e2e["logits_start_step"], pr_e2e["prompt_tokens"] - 1)
        self.assertEqual(pr_e2e["nll_source"], "continuation")
        self.assertEqual(pr_e2e["nll_tokens"], 3)

    def test_precomputed_prompt_reuse_matches_fresh(self) -> None:
        from bench import p0096_ced_prefill_bench as b96

        abba_dir = self.work / "abba_reuse"
        abba_work = self.work / "abba_reuse_work"
        old_env = dict(b96.COMMON_ENV)
        try:
            b96.COMMON_ENV.clear()
            report, pre_base, pre_cand = b96._run_abba(
                str(self.runner),
                str(self.built["checkpoint"]),
                str(self.built["tables"]),
                str(self.tok_path),
                "short_text_hello",
                5,
                1,
                2,
                2,
                abba_dir,
                abba_work,
                capture_for_gate=True,
                continuation_nll_tokens=2,
                resume=False,
            )
            self.assertTrue(report["completed"])
            self.assertIn("short_text_hello", pre_base)
            self.assertIn("short_text_hello", pre_cand)

            # Verify --resume reuses all 4 runs cleanly.
            report2, pre_base2, pre_cand2 = b96._run_abba(
                str(self.runner),
                str(self.built["checkpoint"]),
                str(self.built["tables"]),
                str(self.tok_path),
                "short_text_hello",
                5,
                1,
                2,
                2,
                abba_dir,
                abba_work,
                capture_for_gate=True,
                continuation_nll_tokens=2,
                resume=True,
            )
            self.assertEqual(report2["runs"], report["runs"])
            self.assertEqual(pre_base2["short_text_hello"]["continuation_nll_count"], 2)
            self.assertEqual(pre_cand2["short_text_hello"]["continuation_nll_count"], 2)
        finally:
            b96.COMMON_ENV.clear()
            b96.COMMON_ENV.update(old_env)

        common_argv = [
            "--runner", str(self.runner),
            "--checkpoint", str(self.built["checkpoint"]),
            "--engram-tables", str(self.built["tables"]),
            "--tokenizer", str(self.tok_path),
            "--prompt-ids", "short_text_hello",
            "--max-prompt-tokens", "5",
            "--max-new-tokens", "1",
            "--continuation-nll-tokens", "2",
            "--baseline-env", '{"DF_CED_PREFILL": "0"}',
            "--candidate-env", '{"DF_CED_PREFILL": "1", "DF_CED_REPLAY_WINDOW": "2", "DF_CED_CHUNK_SIZE": "2"}',
            "--thresholds", '{"min_greedy_agreement": 0.0, "min_top1_agreement": 0.0, "max_abs_error": 100.0, "max_rel_error": 100.0, "min_cosine_similarity": -1.0, "max_nll_delta": 10.0, "max_ppl_rel_delta": 10.0}',
        ]
        out_fresh = self.work / "out_reuse_fresh"
        out_reused = self.work / "out_reuse_cached"
        self.assertEqual(qg.main(common_argv + ["--output", str(out_fresh)]), 0)
        self.assertEqual(
            qg.main(
                common_argv + ["--output", str(out_reused)],
                precomputed_baseline=pre_base,
                precomputed_candidate=pre_cand,
            ),
            0,
        )
        rep_fresh = json.loads((out_fresh / "report.json").read_text(encoding="utf-8"))
        rep_reused = json.loads((out_reused / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep_reused["config"]["reused_baseline_prompts"], ["short_text_hello"])
        self.assertEqual(rep_reused["config"]["reused_candidate_prompts"], ["short_text_hello"])
        self.assertEqual(rep_reused["summary"], rep_fresh["summary"])
        self.assertEqual(rep_reused["prompts"], rep_fresh["prompts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--exe", type=Path)
    parsed, remaining = parser.parse_known_args()
    if parsed.exe is not None:
        RUNNER_EXE = parsed.exe.resolve()
    unittest.main(argv=[sys.argv[0]] + remaining, verbosity=2)
