#!/usr/bin/env python3
"""P0043 synthetic seventeen-tensor binding, conversion, and sublayer parity.

Run after df_swa_sublayer_ckpt_exec is built:
  python3 tests/tools/test_ckpt_swa_sublayer.py --exe <executor>
Missing weights/executor and every protocol, identity, conversion, or gating
fault fail; no case skips.  Numeric cases use the reduced private shape only;
the public CLI and the real-weight route stay fixed to the complete model shape.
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

from tools import ckpt_swa_sublayer as sa
from test_ckpt_inventory import TINY, build_checkpoint

EXES = []
TOOL = ROOT / "tools" / "ckpt_swa_sublayer.py"
PREFIX = "layers.0.attn"
HC = "layers.0.hc_attn"
NORM = "layers.0.attn_norm.weight"
SHAPE = (32, 32, 64, 512, 1, 32)
POSITION = 65
CFG = {**TINY, "dim": SHAPE[0], "q_lora_rank": SHAPE[1], "n_heads": SHAPE[2],
       "head_dim": SHAPE[3], "o_groups": SHAPE[4], "o_lora_rank": SHAPE[5],
       "rope_head_dim": 64, "hc_mult": 4}
D, R, A, L, G, O = SHAPE
M = G * O
GROUP_K = A * L // G
H = 4
MIX = (2 + H) * H
CODES = (0x00, 0x20, 0x28, 0x30, 0x38, 0x40,
         0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xC0)
SINK_BITS = tuple(0x3F800000 if index % 3 else 0xBF000000 for index in range(A))
SINK_BYTES = b"".join(value.to_bytes(4, "little") for value in SINK_BITS)
HC_ANCHORS = (0x3D000000, 0xBE000000, 0x3E800000, 0xBD800000,
              0x3F000000, 0xBE800000)
HC_SCALE = (0x3F000000, 0x3E800000, 0x3D800000)
NORM_ANCHORS = (0x3F80, 0xBF00, 0x3F00, 0xBE80, 0x3FC0, 0x4000)


def _matrix(name, rows, cols, seed):
    return bytes(CODES[(seed + 5 * row + 3 * col + col // 9) % len(CODES)]
                 for row in range(rows) for col in range(cols))


def _scales(rows, cols, seed):
    return bytes(0x7A + (seed + 3 * band + block) % 4
                 for band in range(rows // 32) for block in range(cols // 32))


def _bf16(length, start):
    return b"".join(NORM_ANCHORS[(start + index) % len(NORM_ANCHORS)].to_bytes(2, "little")
                    for index in range(length))


def _f32(length, start):
    return b"".join(HC_ANCHORS[(start + index) % len(HC_ANCHORS)].to_bytes(4, "little")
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
        f"{HC}_fn": lambda: _f32(MIX * H * D, 1),
        f"{HC}_base": lambda: _f32(MIX, 3),
        f"{HC}_scale": lambda: b"".join(value.to_bytes(4, "little") for value in HC_SCALE),
        NORM: lambda: _bf16(D, 1),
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


def retype_hc_to_bf16(tensors):
    """Halve the three mHC payloads to BF16 storage while keeping their values."""
    for tensor in tensors:
        if tensor[0] in (f"{HC}_fn", f"{HC}_base", f"{HC}_scale"):
            raw = tensor[3]
            codes = [int.from_bytes(raw[index:index + 4], "little")
                     for index in range(0, len(raw), 4)]
            tensor[1] = "BF16"
            tensor[3] = b"".join((code >> 16).to_bytes(2, "little") for code in codes)
    return tensors


class SwaSublayerCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def checkpoint(self, name="fixture", data=fixture_data, mutate=None, cfg=CFG):
        checkpoint, reference = build_checkpoint(
            self.root / name, cfg=cfg, n_shards=4, data=data, mutate=mutate)
        return Path(checkpoint), Path(reference)

    def snapshot(self, **kwargs):
        checkpoint, reference = self.checkpoint(**kwargs)
        return sa.base.bounded.inspect_checkpoint(checkpoint, reference), checkpoint, reference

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

    def test_public_contract_is_exactly_seventeen_tensors(self):
        expected = (
            f"{PREFIX}.wq_a.weight", f"{PREFIX}.wq_a.scale",
            f"{PREFIX}.wq_b.weight", f"{PREFIX}.wq_b.scale",
            f"{PREFIX}.wkv.weight", f"{PREFIX}.wkv.scale",
            f"{PREFIX}.q_norm.weight", f"{PREFIX}.kv_norm.weight",
            f"{PREFIX}.attn_sink",
            f"{PREFIX}.wo_a.weight", f"{PREFIX}.wo_a.scale",
            f"{PREFIX}.wo_b.weight", f"{PREFIX}.wo_b.scale",
            f"{HC}_fn", f"{HC}_base", f"{HC}_scale", NORM,
        )
        self.assertEqual(sa.TENSOR_ORDER, expected)
        self.assertEqual(len(sa.TENSOR_ORDER), 17)
        self.assertEqual(sa.MODEL_SHAPE, (5120, 1280, 64, 512, 8, 1024))
        self.assertEqual(sa.TEST_SHAPE, SHAPE)
        layout = sa.expected_layout(SHAPE)
        self.assertEqual(tuple(layout), expected)
        self.assertEqual(layout[f"{PREFIX}.attn_sink"], ("float32", (A,), frozenset({"F32"})))
        self.assertEqual(layout[f"{PREFIX}.wo_a.weight"][2], frozenset({"F8_E4M3"}))
        self.assertEqual(layout[f"{PREFIX}.wo_a.weight"][1], (M, GROUP_K))
        self.assertEqual(layout[f"{HC}_fn"][1], (MIX, H * D))
        self.assertEqual(layout[f"{HC}_fn"][2], frozenset({"F32", "BF16"}))
        self.assertEqual(layout[NORM], ("bfloat16", (D,), frozenset({"BF16"})))

    def test_binding_reads_independent_raw_headers_including_new_materials(self):
        snapshot, checkpoint, _ = self.snapshot()
        descriptors = sa.tensor_descriptors(snapshot, SHAPE)
        binding = sa.verify_descriptors(snapshot, descriptors, SHAPE)
        self.assertEqual(len(descriptors), 17)
        self.assertEqual([row["tensor"] for row in binding], list(sa.TENSOR_ORDER))
        for descriptor in descriptors:
            path, offset, length, dtype, shape = raw_offsets(checkpoint, descriptor.name)
            self.assertEqual((descriptor.name, descriptor.path, descriptor.offset,
                              descriptor.length, descriptor.dtype, descriptor.shape),
                             (descriptor.name, path, offset, length, dtype, shape))
        for row in binding[-4:]:
            self.assertEqual(row["dtype"], "F32" if row["tensor"] != NORM else "BF16")
            for name, item in sa._raw_hc_binding_records(checkpoint).items():
                if name == row["tensor"]:
                    self.assertEqual(row["offset"], item.offset)
                    self.assertEqual(row["length"], item.length)
            self.assertTrue(row["source"].startswith("independent raw"))

    def test_missing_norm_and_wrong_dtype_fail_closed(self):
        def drop_norm(tensors):
            return [tensor for tensor in tensors if tensor[0] != NORM]
        checkpoint, reference = self.checkpoint("missing-norm", mutate=drop_norm)
        self.assert_error("missing", sa.base.bounded.inspect_checkpoint, checkpoint, reference)

        def retype_norm(tensors):
            for tensor in tensors:
                if tensor[0] == NORM:
                    tensor[1] = "F32"
                    tensor[3] = bytes(len(tensor[3]) * 2)
            return tensors
        checkpoint, reference = self.checkpoint("wrong-norm-dtype", mutate=retype_norm)
        self.assert_error("dtype", sa.base.bounded.inspect_checkpoint, checkpoint, reference)

    def test_hc_actual_bf16_storage_is_widened_exactly(self):
        snapshot, _, _ = self.snapshot(name="bf16-hc", mutate=retype_hc_to_bf16)
        descriptors = sa.tensor_descriptors(snapshot, SHAPE)
        self.assertEqual(descriptors[-4].dtype, "BF16")
        hc = sa.read_hc(snapshot, D)
        self.assertEqual(hc.storage[f"{HC}_fn"], "BF16")
        self.assertEqual(hc.storage[f"{HC}_base"], "BF16")
        self.assertEqual(hc.storage[f"{HC}_scale"], "BF16")
        original = _f32(MIX * H * D, 1)
        self.assertEqual(hc.fn, tuple(
            int.from_bytes(original[index:index + 4], "little")
            for index in range(0, MIX * H * D * 4, 4)))
        self.assertEqual(hc.scale, HC_SCALE)
        self.assertEqual(sa._decode_fp32_parameter(bytes([0x80, 0x3F]), "BF16", "x"),
                         (0x3F800000,))
        self.assert_error("matrix", sa._decode_fp32_parameter,
                          bytes(2), "F8_E4M3", "x")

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
                    "wo_a_bf16", "wo_b_weight", "wo_b_scale", "hc_fn", "hc_base",
                    "hc_scale", "norm"):
            self.assertIn(f"\n{key} ", run)
        self.assertNotIn("\nwo_a_scale ", run)
        self.assertIn("\nresidual ", run)
        self.assertIn("\npre ", run)
        self.assertIn("\nhistory ", run)
        self.assertIn(f"\nhc_fn f32 ", run)
        self.assertIn("\nnorm bf16 ", run)

    def test_small_shape_conversion_ordinary_trace_and_all_boundaries(self):
        checkpoint, reference = self.checkpoint()
        report = self.run_tool(checkpoint, reference, list(EXES) + [EXES[0]])
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], "P0043")
        self.assertEqual(report["evidence_class"], "stage_worktree_nonformal")
        self.assertEqual(report["tensor_count"], 17)
        self.assertEqual(len(report["binding"]), 17)
        self.assertEqual(report["binding"][8]["tensor"], f"{PREFIX}.attn_sink")
        self.assertEqual(report["binding"][-1]["tensor"], NORM)
        conversion = report["converted"]["verification"]
        self.assertEqual(conversion["elements"], M * GROUP_K)
        self.assertEqual(conversion["bands"], 1)
        self.assertEqual(report["case"]["position"], POSITION)
        self.assertEqual(report["case"]["history_rows"], POSITION)
        self.assertEqual(report["case"]["rows"], POSITION + 1)
        self.assertEqual(report["case"]["residual"]["elements"], H * D)
        self.assertEqual(report["case"]["incoming_pre"]["elements"], H)
        self.assertEqual(report["oracle"]["source"],
                         "ref/swa_sublayer.py::_evaluate(observe=True)")
        self.assertEqual(report["oracle"]["calls"], 1)
        self.assertEqual(report["oracle"]["invocations"], 1)
        self.assertEqual(len(report["executors"]), len(EXES) + 1)
        expected_lengths = {
            "ordinary_output_bf16": H * D, "ordinary_next_pre": H,
            "ordinary_current_kv_bf16": L,
            "trace_output_bf16": H * D, "trace_next_pre": H,
            "trace_current_kv_bf16": L,
            "trace_post_bits": H, "trace_comb_bits": H * H,
            "trace_collapsed_bf16": D, "trace_normalized_bf16": D,
            "trace_swa_hidden_bf16": D,
        }
        for executor in report["executors"]:
            self.assertTrue(executor["pass"])
            self.assertEqual(set(executor["stages"]), set(expected_lengths) | {
                "ordinary_output_bf16_vs_trace_output_bf16",
                "ordinary_next_pre_vs_trace_next_pre",
                "ordinary_current_kv_bf16_vs_trace_current_kv_bf16"})
            for name, length in expected_lengths.items():
                self.assertEqual(executor["stages"][name]["elements"], length, name)
                self.assertEqual(executor["stages"][name]["expected_sha256"],
                                 executor["stages"][name]["actual_sha256"], name)
            self.assertEqual(executor["stages"]["ordinary_output_bf16"]["actual_sha256"],
                             executor["stages"]["trace_output_bf16"]["actual_sha256"])
            self.assertEqual(executor["stages"]["ordinary_next_pre"]["actual_sha256"],
                             executor["stages"]["trace_next_pre"]["actual_sha256"])
            self.assertEqual(executor["stages"]["ordinary_current_kv_bf16"]["actual_sha256"],
                             executor["stages"]["trace_current_kv_bf16"]["actual_sha256"])
            self.assertEqual(executor["process"]["returncode"], 0)
            self.assertEqual(executor["process"]["stderr"], "")
        self.assertEqual(report["executors"][0]["stages"],
                         report["executors"][-1]["stages"])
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
        self.assertEqual(first["oracle"]["invocations"], 1)
        self.assertEqual(second["oracle"]["invocations"], 0)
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

    def test_fresh_process_gate_rejects_preloaded_modules(self):
        for module in ("ref.rope", "ref.mhc", "ref.swa_sublayer",
                       "tools.ckpt_swa_attention"):
            with self.subTest(module=module):
                code = ("import sys; sys.path.insert(0, %r); import %s; "
                        "import tools.ckpt_swa_sublayer") % (str(ROOT), module)
                proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                      capture_output=True, text=True,
                                      env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("fresh process", proc.stderr)

    def test_source_closure_and_module_import_bytes_are_verified(self):
        sources = sa._source_records()
        relatives = {record["relative"] for record in sources}
        for required in ("tools/ckpt_swa_sublayer.py", "ref/swa_sublayer.py",
                         "ref/swa_attention.py", "ref/mhc.py",
                         "include/df/attn/swa_attention.h",
                         "include/df/attn/swa_sublayer.h",
                         "src/attn/swa_attention.cpp",
                         "src/attn/swa_sublayer.cpp",
                         "src/attn/swa_sublayer_detail.h",
                         "tests/attn/swa_sublayer_ckpt_exec.cpp",
                         "tests/attn/swa_sublayer_ckpt_support.h",
                         "tests/attn/swa_ckpt_support.h"):
            self.assertIn(required, relatives)
        self.assertEqual(sa._verify_module_sources(sources),
                         len(sa.IMPORT_MODULE_IDENTITIES))
        self.assertIn("ref.swa_sublayer", sa.IMPORT_MODULE_IDENTITIES)
        altered = [dict(record) for record in sources]
        target = next(record for record in altered
                      if record["relative"] == "ref/swa_sublayer.py")
        target["sha256"] = "0" * 64
        self.assert_error("identity", sa._verify_module_sources, altered)
        case = sa.input_case(SHAPE, 1)
        hc = sa.HcPayload((1,), (2,), (3,), (4,), (), {"x": "F32"})
        first = sa._cache_identity([], sources, hc, case, SHAPE, "converted")
        second = sa._cache_identity([], altered, hc, case, SHAPE, "converted")
        self.assertNotEqual(first["source_closure_sha256"],
                            second["source_closure_sha256"])
        for name in ("ref.rope", "ref.sparse_attention", "ref.mhc",
                     "ref.swa_attention", "ref.swa_sublayer"):
            self.assertIn(name, first["modules"])

    def test_payload_window_rejects_changed_read_or_end_payload(self):
        before = [{"tensor": f"t{index}", "sha256": "1" * 64} for index in range(17)]
        after = [dict(record) for record in before]
        after[14]["sha256"] = "2" * 64
        self.assert_error("identity", sa.base._require_same_payloads, before, after)
        raw = {f"{HC}_fn": {"sha256": "a" * 64}}
        self.assert_error("identity", sa.base._check_read_identity, raw,
                          {"tensor": f"{HC}_fn", "sha256": "b" * 64})

    def test_domains_keep_inf_but_reject_nan_and_nonfinite_stages(self):
        sa._finite_or_inf_bf16([0x7F80, 0xFF80, 0x0000, 0x8000], "output")
        self.assert_error("mismatch", sa._finite_or_inf_bf16, [0x7FC1], "output")
        for name in ("collapsed", "normalized", "hidden", "current"):
            self.assert_error("mismatch", sa._finite_bf16, [0x7F80], name)
        self.assert_error("mismatch", sa._finite_fp32, [0x7F800000], "pre")
        self.assert_error("mismatch", sa.base.values_equal,
                          [0x7FC1], [0x7FC2], 16, "x")

    def test_formal_rejects_test_shape_and_cache(self):
        checkpoint, reference = self.checkpoint()
        self.assert_error("argument", sa.run, checkpoint, [EXES[0]], reference,
                          stage="formal", test_shape=True, shape=SHAPE,
                          position=POSITION)
        self.assert_error("argument", sa.run, checkpoint, [EXES[0]], reference,
                          stage="formal", shape=sa.MODEL_SHAPE, position=POSITION,
                          expectation_cache=self.root / "cache.json")
        self.assert_error("argument", sa.run, checkpoint, [EXES[0]], reference,
                          stage="formal", shape=sa.MODEL_SHAPE, position=POSITION,
                          test_shape=False, expectation_cache=self.root / "cache.json")

    def test_cache_schema_is_checked_before_execution(self):
        lengths = sa._expected_lengths(SHAPE)
        good = {name: [0] * length for name, length in lengths.items()}
        sa._expectation_from_record(good, SHAPE)
        variants = {
            "short": {**good, "next_pre_bits": [0] * (H - 1)},
            "bool": {**good, "next_pre_bits": [False] + [0] * (H - 1)},
            "width": {**good, "next_pre_bits": [1 << 32] + [0] * (H - 1)},
            "nan-output": {**good, "output_bf16": [0x7FC1] + [0] * (H * D - 1)},
            "inf-pre": {**good, "next_pre_bits": [0x7F800000] + [0] * (H - 1)},
            "nan-post": {**good, "post_bits": [0x7FC00000] + [0] * (H - 1)},
            "nan-comb": {**good, "comb_bits": [0x7FC00000] + [0] * (H * H - 1)},
            "not-array": {**good, "normalized_bf16": None},
            "missing": {name: value for name, value in good.items()
                        if name != "comb_bits"},
        }
        for label, record in variants.items():
            with self.subTest(case=label):
                self.assert_error("cache", sa._expectation_from_record, record, SHAPE)
        target = self.root / "short-cache.json"
        target.write_text(json.dumps({"identity": {"x": 1},
                                      "expectation": variants["short"]}))
        self.assert_error("cache", sa._load_expectation, target, {"x": 1}, SHAPE)
        target.write_text(json.dumps([1, 2, 3]))
        self.assert_error("cache", sa._load_expectation, target, {"x": 1}, SHAPE)
        target.write_text('{"identity": {}, "identity": {}, "expectation": null}')
        self.assert_error("cache", sa._load_expectation, target, {"x": 1}, SHAPE)
        checkpoint, _ = self.checkpoint()
        self.assert_error("argument", sa._validate_cache_path, checkpoint,
                          checkpoint / "cache.json")

    def test_cache_temp_creation_never_removes_foreign_files(self):
        target = self.root / "cache.json"
        temporary = target.with_name(target.name + f".tmp-{os.getpid()}")
        temporary.write_text("foreign")
        self.assert_error("cache", sa._store_expectation, target, {"x": 1}, {})
        self.assertEqual(temporary.read_text(), "foreign")
        self.assertFalse(target.exists())
        temporary.unlink()
        victim = self.root / "victim"
        victim.write_text("victim")
        temporary.symlink_to(victim)
        self.assert_error("cache", sa._store_expectation, target, {"x": 1}, {})
        self.assertTrue(temporary.is_symlink())
        self.assertEqual(victim.read_text(), "victim")
        self.assertFalse(target.exists())

    def test_non_utf8_executor_output_is_protocol_failure_with_evidence(self):
        checkpoint, reference = self.checkpoint()
        script = self.fake_executable("non-utf8", "#!/bin/sh\nprintf '\\377'\n")
        error = self.assert_error("protocol", self.run_tool, checkpoint, reference,
                                  [script])
        process = error.report["processes"][-1]
        self.assertEqual(process["failure"], "encoding")
        self.assertIn("stdout_bytes", process)
        self.assertIn("stderr", process)
        self.assertNotIn("skip", error.detail.lower())

    def test_mixed_hc_storage_runs_the_real_executor_chain(self):
        fn_codes = tuple(HC_ANCHORS[index % len(HC_ANCHORS)] | (1 + (37 * index) % 0xFFF)
                         for index in range(MIX * H * D))
        scale_codes = (0x3F000001, 0x3E800003, 0x3D800007)

        def mixed_data(name, dtype, nbytes):
            if name == f"{HC}_fn":
                return b"".join(code.to_bytes(4, "little") for code in fn_codes)
            if name == f"{HC}_scale":
                return b"".join(code.to_bytes(4, "little") for code in scale_codes)
            return fixture_data(name, dtype, nbytes)

        def base_bf16(tensors):
            for tensor in tensors:
                if tensor[0] == f"{HC}_base":
                    raw = tensor[3]
                    codes = [int.from_bytes(raw[index:index + 4], "little")
                             for index in range(0, len(raw), 4)]
                    tensor[1] = "BF16"
                    tensor[3] = b"".join((code >> 16).to_bytes(2, "little")
                                         for code in codes)
            return tensors
        checkpoint, reference = self.checkpoint("mixed-hc", data=mixed_data,
                                                mutate=base_bf16)
        report = self.run_tool(checkpoint, reference, [EXES[0]], position=1)
        self.assertTrue(report["pass"])
        self.assertEqual(report["hc"]["storage"][f"{HC}_fn"], "F32")
        self.assertEqual(report["hc"]["storage"][f"{HC}_base"], "BF16")
        self.assertEqual(report["hc"]["storage"][f"{HC}_scale"], "F32")
        self.assertEqual(report["hc"]["fn_fp32"]["sha256"],
                         hashlib.sha256(b"".join(code.to_bytes(4, "little")
                                                 for code in fn_codes)).hexdigest())

    def test_real_executor_rejects_partial_duplicate_and_cross_mode_requests(self):
        snapshot, checkpoint, reference = self.snapshot()
        descriptors = sa.tensor_descriptors(snapshot, SHAPE)
        case = sa.input_case(SHAPE, 1)
        converted = self.root / "wo_a.bf16"
        converted.write_bytes(bytes(M * GROUP_K * 2))
        run = sa.build_run_request(descriptors, converted, case, SHAPE, True)
        conversion = sa.build_conversion_request(descriptors, self.root / "out.bf16",
                                                 SHAPE, True)
        lines = run.splitlines()
        descriptor = next(line for line in lines if line.startswith("hc_fn "))
        residual = next(line for line in lines if line.startswith("residual "))
        variants = {
            "missing-pre": "\n".join(line for line in lines
                                     if not line.startswith("pre ")) + "\n",
            "duplicate": run + descriptor + "\n",
            "hex-width": run.replace(residual, residual + "0\n", 1),
            "run-with-raw-wo-a": run + "wo_a_weight f8_e4m3 0 0 1\n",
            "convert-with-run-field": conversion + residual + "\n",
        }
        for label, request in variants.items():
            with self.subTest(case=label):
                proc = subprocess.run([EXES[0]], input=request, capture_output=True,
                                      text=True)
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)

        parsed = "ok ; " + " ; ".join(
            f"{name}=" + ("0000" if width == 4 else "00000000")
            for name, width in sa.RESPONSE_WIDTHS.items())
        sa.parse_response(parsed, "baseline")
        short = "ok ; " + " ; ".join(
            chunk for chunk in parsed[len("ok ; "):].split(" ; ")
            if not chunk.startswith("trace_next_pre="))
        with self.assertRaises(sa.ConsumptionError) as caught:
            sa.parse_response(short, "missing")
        self.assertEqual(caught.exception.code, "protocol")
        with self.assertRaises(sa.ConsumptionError) as caught:
            sa.parse_response(parsed + " ; extra=00", "extra")
        self.assertEqual(caught.exception.code, "protocol")
        with self.assertRaises(sa.ConsumptionError) as caught:
            sa.parse_response(parsed.replace("ordinary_next_pre=00000000",
                                             "ordinary_next_pre=0000000", 1), "width")
        self.assertEqual(caught.exception.code, "protocol")

    def test_report_target_is_exclusive_and_outside_checkpoint(self):
        checkpoint, reference = self.checkpoint()
        existing = self.root / "report.json"
        existing.write_text("{}")
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = sa.main([str(checkpoint), "--exe", EXES[0],
                            "--reference", str(reference), "--json", str(existing)])
        self.assertEqual(code, 2)
        inside = checkpoint / "report.json"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = sa.main([str(checkpoint), "--exe", EXES[0],
                            "--reference", str(reference), "--json", str(inside)])
        self.assertEqual(code, 2)
        self.assertFalse(inside.exists())

    def test_public_cli_keeps_clean_gate_without_dirty_override(self):
        checkpoint, reference = self.checkpoint()
        dirty = {"git_sha": "abc", "version": "0.1.0", "dirty": True}
        with mock.patch.object(sa.base.bounded, "_source_identity", return_value=dirty):
            self.assert_error("dirty", sa.run, checkpoint, [EXES[0]], reference,
                              shape=sa.MODEL_SHAPE, test_shape=False, stage="formal",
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
        with mock.patch.object(sa.base.bounded, "_source_identity", return_value=dirty), \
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
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SwaSublayerCheckpointTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f"P0043_SWA_SUBLAYER_CKPT_CASES {result.testsRun} EXES {len(EXES)}")
    return suite_exit(result)


if __name__ == "__main__":
    sys.exit(main())
