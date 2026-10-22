#!/usr/bin/env python3
"""P0042 synthetic thirteen-tensor binding, conversion, and SWA parity.

Run after df_swa_attention_ckpt_exec is built:
  python3 tests/tools/test_ckpt_swa_attention.py --exe <executor>
Missing weights/executor and every protocol, identity, conversion, or gating
fault fail; no case skips.
"""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
import unittest.mock as mock
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tools import ckpt_swa_attention as sa
from test_ckpt_inventory import TINY, build_checkpoint

EXES = []
TOOL = ROOT / "tools" / "ckpt_swa_attention.py"
PREFIX = "layers.0.attn"
SHAPE = (32, 32, 64, 512, 1, 32)
POSITION = 65
CFG = {**TINY, "dim": SHAPE[0], "q_lora_rank": SHAPE[1], "n_heads": SHAPE[2],
       "head_dim": SHAPE[3], "o_groups": SHAPE[4], "o_lora_rank": SHAPE[5],
       "rope_head_dim": 64}
D, R, A, L, G, O = SHAPE
M = G * O
GROUP_K = A * L // G
CODES = (0x00, 0x20, 0x28, 0x30, 0x38, 0x40,
         0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xC0)
SINK_BITS = tuple(0x3F800000 if index % 3 else 0xBF000000 for index in range(A))
SINK_BYTES = b"".join(value.to_bytes(4, "little") for value in SINK_BITS)


def _matrix(name, rows, cols, seed):
    return bytes(CODES[(seed + 5 * row + 3 * col + col // 9) % len(CODES)]
                 for row in range(rows) for col in range(cols))


def _scales(rows, cols, seed):
    return bytes(0x7A + (seed + 3 * band + block) % 4
                 for band in range(rows // 32) for block in range(cols // 32))


def _bf16(length, start):
    anchors = (0x3F80, 0xBF00, 0x3F00, 0xBE80, 0x3FC0, 0x4000)
    return b"".join(anchors[(start + index) % len(anchors)].to_bytes(2, "little")
                    for index in range(length))


def fixture_data(name, dtype, nbytes):
    table = {
        f"{PREFIX}.attn_sink": lambda: SINK_BYTES,
        f"{PREFIX}.wq_a.weight": lambda: _matrix("wq_a", R, D, 1),
        f"{PREFIX}.wq_a.scale": lambda: _scales(R, D, 1),
        f"{PREFIX}.wq_b.weight": lambda: _matrix("wq_b", A * L, R, 2),
        f"{PREFIX}.wq_b.scale": lambda: _scales(A * L, R, 2),
        f"{PREFIX}.wkv.weight": lambda: _matrix("wkv", L, D, 7),
        f"{PREFIX}.wkv.scale": lambda: _scales(L, D, 7),
        f"{PREFIX}.q_norm.weight": lambda: _bf16(R, 2),
        f"{PREFIX}.kv_norm.weight": lambda: _bf16(L, 5),
        f"{PREFIX}.wo_a.weight": lambda: _matrix("wo_a", M, GROUP_K, 3),
        f"{PREFIX}.wo_a.scale": lambda: _scales(M, GROUP_K, 1),
        f"{PREFIX}.wo_b.weight": lambda: _matrix("wo_b", D, M, 4),
        f"{PREFIX}.wo_b.scale": lambda: _scales(D, M, 2),
    }
    data = table[name]() if name in table else bytes(nbytes)
    assert len(data) == nbytes, (name, len(data), nbytes)
    return data


def raw_offsets(checkpoint, name):
    index = json.loads((Path(checkpoint) / sa.inv.INDEX_NAME).read_text())
    path = Path(checkpoint) / index["weight_map"][name]
    blob = path.read_bytes()
    header_length = int.from_bytes(blob[:8], "little")
    entry = json.loads(blob[8:8 + header_length])[name]
    begin, end = entry["data_offsets"]
    return (str(path.absolute()), 8 + header_length + begin, end - begin,
            entry["dtype"], tuple(entry["shape"]))


def suite_exit(result):
    return int(not result.wasSuccessful() or bool(result.skipped))


class SwaAttentionCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def checkpoint(self, name="fixture", data=fixture_data, mutate=None):
        checkpoint, reference = build_checkpoint(
            self.root / name, cfg=CFG, n_shards=4, data=data, mutate=mutate)
        return Path(checkpoint), Path(reference)

    def snapshot(self):
        checkpoint, reference = self.checkpoint()
        return sa.bounded.inspect_checkpoint(checkpoint, reference), checkpoint, reference

    def assert_error(self, code, function, *args, **kwargs):
        with self.assertRaises(sa.ConsumptionError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.code, code, caught.exception.detail)
        self.assertTrue(caught.exception.detail)
        return caught.exception

    def fake_executable(self, name, body):
        path = self.root / name
        path.write_text(body)
        path.chmod(0o755)
        return path

    def run_tool(self, checkpoint, reference, executables=None, **kwargs):
        options = {"shape": SHAPE, "test_shape": True, "stage": "worktree",
                   "position": POSITION}
        options.update(kwargs)
        return sa.run(checkpoint, list(EXES) if executables is None else executables,
                      reference, **options)

    def test_public_contract_is_exactly_thirteen_tensors_with_sink(self):
        expected = (
            f"{PREFIX}.wq_a.weight", f"{PREFIX}.wq_a.scale",
            f"{PREFIX}.wq_b.weight", f"{PREFIX}.wq_b.scale",
            f"{PREFIX}.wkv.weight", f"{PREFIX}.wkv.scale",
            f"{PREFIX}.q_norm.weight", f"{PREFIX}.kv_norm.weight",
            f"{PREFIX}.attn_sink",
            f"{PREFIX}.wo_a.weight", f"{PREFIX}.wo_a.scale",
            f"{PREFIX}.wo_b.weight", f"{PREFIX}.wo_b.scale",
        )
        self.assertEqual(sa.TENSOR_ORDER, expected)
        self.assertEqual(len(sa.TENSOR_ORDER), 13)
        self.assertEqual(sa.MODEL_SHAPE, (5120, 1280, 64, 512, 8, 1024))
        self.assertEqual(sa.TEST_SHAPE, SHAPE)
        layout = sa.expected_layout(SHAPE)
        self.assertEqual(tuple(layout), expected)
        self.assertEqual(layout[f"{PREFIX}.attn_sink"], ("float32", (A,), "F32"))
        self.assertEqual(layout[f"{PREFIX}.wo_a.weight"][2], "F8_E4M3")
        self.assertEqual(layout[f"{PREFIX}.wo_a.weight"][1], (M, GROUP_K))

    def test_binding_reads_independent_raw_headers_including_sink(self):
        snapshot, checkpoint, _ = self.snapshot()
        descriptors = sa.tensor_descriptors(snapshot, SHAPE)
        binding = sa.verify_descriptors(snapshot, descriptors, SHAPE)
        self.assertEqual(len(descriptors), 13)
        self.assertEqual([row["tensor"] for row in binding], list(sa.TENSOR_ORDER))
        for descriptor in descriptors:
            path, offset, length, dtype, shape = raw_offsets(checkpoint, descriptor.name)
            self.assertEqual((descriptor.name, descriptor.path, descriptor.offset,
                              descriptor.length, descriptor.dtype, descriptor.shape),
                             (descriptor.name, path, offset, length, dtype, shape))
        sink = binding[8]
        self.assertEqual(sink["tensor"], f"{PREFIX}.attn_sink")
        self.assertEqual((sink["dtype"], sink["length"]), ("F32", A * 4))
        self.assertTrue(sink["source"].startswith("combined independent raw"))

    def test_missing_sink_and_wrong_dtype_fail_closed(self):
        def drop_sink(tensors):
            return [tensor for tensor in tensors
                    if tensor[0] != f"{PREFIX}.attn_sink"]
        checkpoint, reference = self.checkpoint("missing-sink", mutate=drop_sink)
        self.assert_error("missing", sa.bounded.inspect_checkpoint, checkpoint, reference)

        def retype(tensors):
            for tensor in tensors:
                if tensor[0] == f"{PREFIX}.wq_a.weight":
                    tensor[1] = "BF16"
                    tensor[3] = bytes(len(tensor[3]) * 2)
            return tensors
        checkpoint, reference = self.checkpoint("wrong-dtype", mutate=retype)
        self.assert_error("dtype", sa.bounded.inspect_checkpoint, checkpoint, reference)

    def test_requests_name_all_real_bindings_and_no_raw_wo_a_in_run(self):
        snapshot, _, _ = self.snapshot()
        descriptors = sa.tensor_descriptors(snapshot, SHAPE)
        case = sa.input_case(SHAPE, 1)
        conversion = sa.build_conversion_request(descriptors, self.root / "wo_a.bf16",
                                                 SHAPE, True)
        self.assertTrue(conversion.startswith(
            f"head op=convert rows={M} cols={GROUP_K} test=1"))
        self.assertIn("\nwo_a_weight f8_e4m3 ", conversion)
        self.assertIn("\nwo_a_scale f8_e8m0 ", conversion)
        converted = self.root / "wo_a.bf16"
        converted.write_bytes(bytes(M * GROUP_K * 2))
        run = sa.build_run_request(descriptors, converted, case, SHAPE, True)
        self.assertIn(f"head op=run d={D} r={R} a={A} l={L} g={G} o={O} "
                      f"position=1 trace=1 test=1", run)
        for key in ("wq_a_weight", "wq_a_scale", "wq_b_weight", "wq_b_scale",
                    "wkv_weight", "wkv_scale", "q_norm", "kv_norm", "sink",
                    "wo_a_bf16", "wo_b_weight", "wo_b_scale"):
            self.assertIn(f"\n{key} ", run)
        self.assertNotIn("\nwo_a_scale ", run)
        self.assertIn("\ninput ", run)
        self.assertIn("\nhistory ", run)

    def test_small_shape_conversion_ordinary_trace_and_all_boundaries(self):
        checkpoint, reference = self.checkpoint()
        report = self.run_tool(checkpoint, reference)
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], "P0042")
        self.assertEqual(report["evidence_class"], "stage_worktree_nonformal")
        self.assertEqual(report["tensor_count"], 13)
        self.assertEqual(len(report["binding"]), 13)
        self.assertEqual(report["binding"][8]["tensor"], f"{PREFIX}.attn_sink")
        conversion = report["converted"]["verification"]
        self.assertEqual(conversion["elements"], M * GROUP_K)
        self.assertEqual(conversion["bands"], 1)
        self.assertEqual(report["case"]["position"], POSITION)
        self.assertEqual(report["case"]["history_rows"], POSITION)
        self.assertEqual(report["case"]["rows"], POSITION + 1)
        self.assertEqual(report["oracle"]["source"],
                         "ref/swa_attention.py::_evaluate(observe=True)")
        self.assertEqual(report["oracle"]["calls"], 1)
        self.assertEqual(len(report["executors"]), len(EXES))
        expected_lengths = {
            "hidden_bf16": D, "current_kv_bf16": L,
            "trace_hidden_bf16": D, "trace_current_kv_bf16": L,
            "projected_q_bf16": A * L, "projected_kv_bf16": L,
            "rotated_q_bf16": A * L, "rotated_kv_bf16": L,
            "kv_codes": L, "kv_scales": L // 32,
            "window_bf16": (POSITION + 1) * L, "indices": 128,
            "attention_bf16": A * L, "inverse_bf16": A * L,
        }
        for executor in report["executors"]:
            self.assertTrue(executor["pass"])
            self.assertEqual(set(executor["stages"]), set(expected_lengths) | {
                "hidden_bf16_vs_trace_hidden_bf16",
                "current_kv_bf16_vs_trace_current_kv_bf16"})
            for name, length in expected_lengths.items():
                self.assertEqual(executor["stages"][name]["elements"], length, name)
                self.assertEqual(executor["stages"][name]["expected_sha256"],
                                 executor["stages"][name]["actual_sha256"], name)
            self.assertEqual(executor["stages"]["hidden_bf16"]["actual_sha256"],
                             executor["stages"]["trace_hidden_bf16"]["actual_sha256"])
            self.assertEqual(executor["stages"]["current_kv_bf16"]["actual_sha256"],
                             executor["stages"]["trace_current_kv_bf16"]["actual_sha256"])
            self.assertEqual(executor["process"]["returncode"], 0)
            self.assertEqual(executor["process"]["stderr"], "")
        self.assertTrue(report["evidence_window"]["stable"])
        self.assertEqual(report["evidence_window"]["initial"],
                         report["evidence_window"]["start"])
        self.assertEqual(report["evidence_window"]["start"],
                         report["evidence_window"]["end"])

    def test_expectation_cache_is_strict_and_reused(self):
        checkpoint, reference = self.checkpoint()
        cache = self.root / "expectation.json"
        first = self.run_tool(checkpoint, reference, [EXES[0]],
                              expectation_cache=cache)
        self.assertEqual(first["oracle"]["calls"], 1)
        self.assertTrue(cache.is_file())
        second = self.run_tool(checkpoint, reference, [EXES[0]],
                               expectation_cache=cache)
        self.assertEqual(second["oracle"]["source"], "strict expectation cache")
        self.assertEqual(second["oracle"]["calls"], 0)
        self.assertEqual(first["comparisons"], second["comparisons"])
        bad = self.root / "bad-cache.json"
        bad.write_text(json.dumps({"identity": {"shape": [1]}, "expectation": {}}))
        self.assert_error("cache", self.run_tool, checkpoint, reference,
                          expectation_cache=bad)

    def test_executor_protocol_nonzero_missing_and_conversion_mismatch(self):
        checkpoint, reference = self.checkpoint()
        faults = {
            "exit": ("#!/bin/sh\nprintf 'partial-out'; printf 'full-error' >&2; exit 3\n",
                     "executor"),
            "garbage": ("#!/bin/sh\nprintf 'garbage\\n'; printf 'bad-protocol' >&2\n",
                        "protocol"),
            "two": ("#!/bin/sh\nprintf 'ok\\nok\\n'\n", "protocol"),
            "reject": ("#!/bin/sh\nprintf 'err kind=invalid_argument detail=x\\n'\n",
                       "invalid_argument"),
        }
        for label, (body, code) in faults.items():
            with self.subTest(label=label):
                error = self.assert_error(
                    code, self.run_tool, checkpoint, reference,
                    [self.fake_executable(label, body)])
                self.assertFalse(error.report["pass"])
                self.assertNotIn("skip", error.detail.lower())
                self.assertTrue(error.report["processes"])
                self.assertIn("stdout", error.report["processes"][-1])
                self.assertIn("stderr", error.report["processes"][-1])
        self.assert_error("argument", self.run_tool, checkpoint, reference, [])
        self.assert_error("io", self.run_tool, checkpoint, reference,
                          [self.root / "missing-executor"])

        mismatch = self.fake_executable("zero-conversion", textwrap.dedent(f"""\
            #!{sys.executable}
            import sys
            text = sys.stdin.read()
            rows = cols = 0
            output = None
            for line in text.splitlines():
                fields = line.split()
                if fields and fields[0] == "head":
                    for field in fields[1:]:
                        name, value = field.split("=", 1)
                        if name == "rows":
                            rows = int(value)
                        elif name == "cols":
                            cols = int(value)
                elif fields and fields[0] == "output":
                    output = bytes.fromhex(fields[1]).decode()
            with open(output, "xb") as handle:
                handle.write(bytes(rows * cols * 2))
            print(f"ok ; converted_bytes={{rows * cols * 2}}")
            """))
        error = self.assert_error("conversion_mismatch", self.run_tool, checkpoint,
                                  reference, [mismatch])
        self.assertEqual(error.report["failure"]["stage"], "conversion_compare")

    def test_metadata_drift_after_binding_is_rejected(self):
        checkpoint, reference = self.checkpoint()
        real = sa.verify_descriptors
        fired = [False]

        def verify_then_mutate(snapshot, descriptors, shape=sa.MODEL_SHAPE):
            result = real(snapshot, descriptors, shape)
            if not fired[0]:
                fired[0] = True
                target = checkpoint / sa.inv.INDEX_NAME
                target.write_bytes(target.read_bytes() + b" ")
            return result

        with mock.patch.object(sa, "verify_descriptors", side_effect=verify_then_mutate):
            error = self.assert_error("identity", self.run_tool, checkpoint, reference,
                                      [EXES[0]])
        self.assertEqual(error.report["failure"]["stage"], "identity_start")
        self.assertFalse(error.report["pass"])

    def test_fresh_process_gate_rejects_preloaded_rope_helper(self):
        code = ("import sys; sys.path.insert(0, %r); import ref.rope; "
                "import tools.ckpt_swa_attention") % str(ROOT)
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                              capture_output=True, text=True,
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("fresh process", proc.stderr)

    def test_source_closure_and_module_import_bytes_are_verified(self):
        sources = sa._source_records()
        relatives = {record["relative"] for record in sources}
        for required in ("tools/ckpt_swa_attention.py", "ref/swa_attention.py",
                         "ref/rope.py", "ref/sparse_attention.py",
                         "include/df/attn/swa_attention.h",
                         "src/attn/swa_attention.cpp",
                         "tests/attn/swa_ckpt_support.h"):
            self.assertIn(required, relatives)
        self.assertEqual(sa._verify_module_sources(sources),
                         len(sa.IMPORT_MODULE_IDENTITIES))
        altered = [dict(record) for record in sources]
        target = next(record for record in altered
                      if record["relative"] == "ref/rope.py")
        target["sha256"] = "0" * 64
        self.assert_error("identity", sa._verify_module_sources, altered)
        expert = [dict(record) for record in sources]
        target = next(record for record in expert
                      if record["relative"] == "ref/expert.py")
        target["sha256"] = "1" * 64
        self.assert_error("identity", sa._verify_module_sources, expert)
        case = sa.input_case(SHAPE, 1)
        first = sa._cache_identity([], sources, case, SHAPE, "converted")
        second = sa._cache_identity([], altered, case, SHAPE, "converted")
        self.assertNotEqual(first["source_closure_sha256"],
                            second["source_closure_sha256"])
        for name in ("ref.rope", "ref.sparse_attention", "ref.act_quant",
                     "ref.dequant", "ref.expert", "ref.router",
                     "ref._rope_math", "ref._sparse_attention_math",
                     "tools.ckpt_expert", "tools.ckpt_inventory"):
            self.assertIn(name, first["modules"])
            self.assertFalse(first["modules"][name]["preloaded_before_import"])

    def test_payload_window_rejects_changed_read_or_end_payload(self):
        before = [{"tensor": f"t{index}", "sha256": "1" * 64} for index in range(13)]
        after = [dict(record) for record in before]
        after[4]["sha256"] = "2" * 64
        self.assert_error("identity", sa._require_same_payloads, before, after)
        raw = {"wq_a.weight": {"sha256": "a" * 64}}
        self.assert_error("identity", sa._check_read_identity, raw,
                          {"tensor": "wq_a.weight", "sha256": "b" * 64})

    def test_nan_class_is_hidden_only_and_indices_come_from_reference(self):
        sa.values_equal([0x7FC1], [0x7FC2], 16, "hidden", allow_nan_class=True)
        self.assert_error("mismatch", sa.values_equal, [0x7FC1], [0x7FC2], 16,
                          "current")
        case = sa.input_case(SHAPE, 1)
        good = {"indices": [-1] * (case.slots - case.rows) + list(range(case.rows))}
        self.assertEqual(sa._reference_indices(good, case),
                         tuple(value & 0xFFFFFFFF for value in good["indices"]))
        self.assert_error("mismatch", sa._reference_indices, {"indices": [0, 1]}, case)

    def test_public_cli_keeps_clean_gate_without_dirty_override(self):
        checkpoint, reference = self.checkpoint()
        dirty = {"git_sha": "abc", "version": "0.1.0", "dirty": True}
        with mock.patch.object(sa.bounded, "_source_identity", return_value=dirty):
            self.assert_error("dirty", sa.run, checkpoint, [EXES[0]], reference,
                              shape=SHAPE, test_shape=True, stage="formal",
                              position=POSITION)
            worktree = sa.run(checkpoint, [EXES[0]], reference, shape=SHAPE,
                              test_shape=True, stage="worktree", position=1)
        self.assertEqual(worktree["evidence_class"], "stage_worktree_nonformal")
        self.assertNotEqual(worktree["evidence_class"], "formal_clean")

        help_text = subprocess.run([sys.executable, str(TOOL), "--help"],
                                   capture_output=True, text=True).stdout
        self.assertNotIn("allow-dirty", help_text)
        self.assertIn("committed clean checkout", help_text)

        report_path = self.root / "dirty.json"
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(sa.bounded, "_source_identity", return_value=dirty), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            code = sa.main([str(checkpoint), "--exe", EXES[0],
                            "--reference", str(reference), "--json", str(report_path)])
        self.assertNotEqual(code, 0)
        report = json.loads(report_path.read_text())
        self.assertFalse(report["pass"])
        self.assertEqual(report["failure"]["code"], "dirty")
        self.assertNotIn("skip", (stdout.getvalue() + stderr.getvalue()).lower())


def main(argv=None):
    global EXES
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--exe", required=True, action="append", type=Path,
                        help="checkpoint executor; repeat to share one fixture/oracle")
    args = parser.parse_args(argv)
    EXES = [str(path.absolute()) for path in args.exe]
    missing = [path for path in EXES if not os.path.isfile(path)]
    if missing:
        print(f"missing executor: {missing[0]}", file=sys.stderr)
        return 1
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SwaAttentionCheckpointTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f"P0042_SWA_ATTENTION_CKPT_CASES {result.testsRun} "
          f"EXES {len(EXES)}")
    return suite_exit(result)


if __name__ == "__main__":
    sys.exit(main())
