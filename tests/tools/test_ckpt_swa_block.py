#!/usr/bin/env python3
"""P0044 synthetic Block binding, conversion, and composition acceptance.

Run after df_swa_block_ckpt_exec is built:
  python3 tests/tools/test_ckpt_swa_block.py --exe <executor> [--exe <executor>]
Missing weights/executor and every protocol, identity, conversion, or gating
fault fail; no case skips.  Numeric cases use the reduced private shape only;
the public CLI and the real-weight route stay fixed to the complete model shape.
"""

import argparse
import dataclasses
import hashlib
import shutil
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

from tools import ckpt_swa_block as sb
from test_ckpt_inventory import TINY, build_checkpoint
import test_ckpt_ffn as ffn_fixture
import test_ckpt_swa_sublayer as sublayer_fixture

EXES = []
TOOL = ROOT / "tools" / "ckpt_swa_block.py"
SHAPE = sb.TEST_SHAPE
FFN_SHAPE = sb.TEST_FFN_SHAPE
POSITION = 65
D, R, A, L, G, O = SHAPE
I, N = FFN_SHAPE
M = G * O
GROUP_K = A * L // G
H = 4
MIX = (2 + H) * H
CFG = {
    **TINY,
    "dim": D,
    "q_lora_rank": R,
    "n_heads": A,
    "head_dim": L,
    "o_groups": G,
    "o_lora_rank": O,
    "moe_inter_dim": I,
    "n_routed_experts": N,
    "n_activated_experts": 6,
    "hc_mult": H,
    "rope_head_dim": 64,
    "engram_layer_ids": [1, 2],
}
ATTN_NAMES = frozenset(sb.ATTENTION_TENSOR_ORDER)
CODES = getattr(sublayer_fixture, "CODES", None) or (
    0x00, 0x20, 0x28, 0x30, 0x38, 0x40,
    0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xC0)
HC_ANCHORS = (0x3D000000, 0xBE000000, 0x3E800000, 0xBD800000,
              0x3F000000, 0xBE800000)
HC_SCALE = (0x3F000000, 0x3E800000, 0x3D800000)
NORM_ANCHORS = (0x3F80, 0xBF00, 0x3F00, 0xBE80, 0x3FC0, 0x4000)


def _matrix(rows, cols, seed):
    return bytes(CODES[(seed + 5 * row + 3 * col + col // 9) % len(CODES)]
                 for row in range(rows) for col in range(cols))


def _scales(rows, cols, seed):
    return bytes(0x7A + (seed + 3 * band + block) % 4
                 for band in range(rows // 32) for block in range(cols // 32))


def _bf16(length, start):
    return b"".join(
        NORM_ANCHORS[(start + index) % len(NORM_ANCHORS)].to_bytes(2, "little")
        for index in range(length))


def _f32(length, start):
    return b"".join(
        HC_ANCHORS[(start + index) % len(HC_ANCHORS)].to_bytes(4, "little")
        for index in range(length))


def attention_fixture_data(name, nbytes):
    prefix = sb.PREFIX
    sink = b"".join((0x3F800000 if index % 3 else 0xBF000000).to_bytes(
        4, "little") for index in range(A))
    table = {
        f"{prefix}.attn_sink": lambda: sink,
        f"{prefix}.wq_a.weight": lambda: _matrix(R, D, 1),
        f"{prefix}.wq_a.scale": lambda: _scales(R, D, 1),
        f"{prefix}.wq_b.weight": lambda: _matrix(A * L, R, 2),
        f"{prefix}.wq_b.scale": lambda: _scales(A * L, R, 2),
        f"{prefix}.wkv.weight": lambda: _matrix(L, D, 7),
        f"{prefix}.wkv.scale": lambda: _scales(L, D, 7),
        f"{prefix}.q_norm.weight": lambda: _bf16(R, 2),
        f"{prefix}.kv_norm.weight": lambda: _bf16(L, 5),
        f"{prefix}.wo_a.weight": lambda: _matrix(M, GROUP_K, 3),
        f"{prefix}.wo_a.scale": lambda: _scales(M, GROUP_K, 1),
        f"{prefix}.wo_b.weight": lambda: _matrix(D, M, 4),
        f"{prefix}.wo_b.scale": lambda: _scales(D, M, 2),
        f"{sb.HC_ATTN}_fn": lambda: _f32(MIX * H * D, 1),
        f"{sb.HC_ATTN}_base": lambda: _f32(MIX, 3),
        f"{sb.HC_ATTN}_scale": lambda: b"".join(
            value.to_bytes(4, "little") for value in HC_SCALE),
        sb.ATTN_NORM: lambda: _bf16(D, 1),
    }
    data = table[name]() if name in table else bytes(nbytes)
    assert len(data) == nbytes, (name, len(data), nbytes)
    return data


def fixture_data(name, dtype, nbytes):
    if name in ATTN_NAMES:
        return attention_fixture_data(name, nbytes)
    return ffn_fixture.valid_data(name, dtype, nbytes)


def raw_offsets(checkpoint, name):
    index = json.loads((Path(checkpoint) / sb.inv.INDEX_NAME).read_text())
    path = Path(checkpoint) / index["weight_map"][name]
    blob = path.read_bytes()
    header_length = int.from_bytes(blob[:8], "little")
    entry = json.loads(blob[8:8 + header_length])[name]
    begin, end = entry["data_offsets"]
    return (str(path.absolute()), 8 + header_length + begin, end - begin,
            entry["dtype"], tuple(entry["shape"]))


def suite_exit(result):
    return int(not result.wasSuccessful() or bool(result.skipped))


class SwaBlockCheckpointTests(unittest.TestCase):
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
        return (sb.sub.base.bounded.inspect_checkpoint(checkpoint, reference),
                checkpoint, reference)

    def assert_error(self, code, function, *args, **kwargs):
        with self.assertRaises(sb.ConsumptionError) as caught:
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
        options = {"shape": SHAPE, "ffn_shape": FFN_SHAPE, "test_shape": True,
                   "stage": "worktree", "position": POSITION}
        options.update(kwargs)
        return sb.run(checkpoint, list(EXES) if executables is None else executables,
                      reference, **options)

    def test_public_contract_and_layout(self):
        self.assertEqual(sb.MODEL_SHAPE, (5120, 1280, 64, 512, 8, 1024))
        self.assertEqual(sb.MODEL_FFN_SHAPE, (2304, 384))
        self.assertEqual(sb.TEST_SHAPE, (32, 32, 64, 512, 64, 1))
        self.assertEqual(sb.TEST_FFN_SHAPE, (32, 9))
        self.assertEqual(len(sb.ATTENTION_TENSOR_ORDER), 17)
        self.assertEqual(len(sb.FFN_ORDER), 12)
        self.assertEqual(len(sb.tensor_order(N)), 17 + 12 + 6 * N)
        self.assertEqual(sb.tensor_order(N)[:17], sb.ATTENTION_TENSOR_ORDER)
        layout = sb._ffn_layout(D, I, N)
        self.assertEqual(layout[f"{sb.GATE_PREFIX}.weight"],
                         ("bfloat16", (N, D), frozenset({"BF16"})))
        self.assertEqual(layout[f"{sb.GATE_PREFIX}.bias"],
                         ("float32", (N,), frozenset({"F32"})))
        self.assertEqual(layout[f"{sb.HC_FFN}_fn"],
                         ("float32", (MIX, H * D), frozenset({"F32", "BF16"})))
        self.assertEqual(layout[f"{sb.EXPERTS_PREFIX}.0.w2.weight"],
                         ("float4_e2m1fn_x2", (D, I // 2), frozenset({"I8"})))
        self.assertEqual(layout[f"{sb.EXPERTS_PREFIX}.0.w1.scale"],
                         ("float8_e8m0fnu", (I, D // 32), frozenset({"F8_E8M0"})))

    def test_independent_binding_matches_raw_headers(self):
        snapshot, checkpoint, _ = self.snapshot()
        descriptors = sb.tensor_descriptors(snapshot, SHAPE, FFN_SHAPE)
        binding = sb.verify_descriptors(snapshot, descriptors, SHAPE, FFN_SHAPE)
        self.assertEqual(len(descriptors), 17 + 12 + 6 * N)
        self.assertEqual([row["tensor"] for row in binding], list(sb.tensor_order(N)))
        for descriptor in descriptors:
            path, offset, length, dtype, shape = raw_offsets(checkpoint,
                                                             descriptor.name)
            self.assertEqual(
                (descriptor.name, descriptor.path, descriptor.offset,
                 descriptor.length, descriptor.dtype, descriptor.shape),
                (descriptor.name, path, offset, length, dtype, shape))
        for row in binding[17:]:
            self.assertTrue(row["source"].startswith("independent raw"))
        self.assertEqual(binding[16]["tensor"], sb.ATTN_NORM)
        self.assertEqual(binding[17]["tensor"], sb.FFN_FIXED_ORDER[0])
        self.assertEqual(binding[-1]["tensor"],
                         f"{sb.EXPERTS_PREFIX}.{N - 1}.w3.scale")
        last = descriptors[-1]
        path, offset, length, dtype, shape = raw_offsets(checkpoint, last.name)
        self.assertEqual((last.path, last.offset, last.length, last.dtype,
                          last.shape), (path, offset, length, dtype, shape))

    def test_wrong_layer_shape_dtype_and_missing_fail_closed(self):
        def wrong_layer(tensors):
            return [(("layers.1" + tensor[0][len("layers.0"):])
                      if tensor[0] == f"{sb.PREFIX}.wq_a.weight" else tensor[0],
                     tensor[1], tensor[2], tensor[3]) for tensor in tensors]
        checkpoint, reference = self.checkpoint("wrong-layer", mutate=wrong_layer)
        with self.assertRaises(sb.ConsumptionError) as caught:
            sb.sub.base.bounded.inspect_checkpoint(checkpoint, reference)
        self.assertIn(caught.exception.code,
                      {"missing", "duplicate_tensor", "offset_gap", "unexpected"})

        def wrong_shape(tensors):
            for tensor in tensors:
                if tensor[0] == f"{sb.EXPERTS_PREFIX}.0.w1.scale":
                    tensor[2] = (I, D // 32 + 1)
            return tensors
        checkpoint, reference = self.checkpoint("wrong-shape", mutate=wrong_shape)
        with self.assertRaises(sb.ConsumptionError) as caught:
            sb.sub.base.bounded.inspect_checkpoint(checkpoint, reference)
        self.assertIn(caught.exception.code, {"shape", "size_mismatch"})

        def wrong_dtype(tensors):
            for tensor in tensors:
                if tensor[0] == f"{sb.GATE_PREFIX}.weight":
                    tensor[1] = "F32"
                    tensor[3] = bytes(len(tensor[3]) * 2)
            return tensors
        checkpoint, reference = self.checkpoint("wrong-dtype", mutate=wrong_dtype)
        self.assert_error("dtype", sb.sub.base.bounded.inspect_checkpoint,
                          checkpoint, reference)

        def drop_shared(tensors):
            target = f"{sb.SHARED_PREFIX}.w2.scale"
            return [tensor for tensor in tensors if tensor[0] != target]
        checkpoint, reference = self.checkpoint("missing", mutate=drop_shared)
        self.assert_error("missing", sb.sub.base.bounded.inspect_checkpoint,
                          checkpoint, reference)

    def test_descriptor_and_payload_identity_drift_are_rejected(self):
        snapshot, checkpoint, _ = self.snapshot()
        descriptors = sb.tensor_descriptors(snapshot, SHAPE, FFN_SHAPE)
        path, offset, length, dtype, shape = raw_offsets(
            checkpoint, "layers.1.ffn.gate.weight")
        target = f"{sb.GATE_PREFIX}.weight"
        wrong = [item if item.name != target else sb.TensorDescriptor(
            item.name, path, offset, length, dtype, shape) for item in descriptors]
        self.assert_error("descriptor", sb.verify_descriptors, snapshot, wrong,
                          SHAPE, FFN_SHAPE)
        last_name = f"{sb.EXPERTS_PREFIX}.{N - 1}.w3.scale"
        path, offset, length, dtype, shape = raw_offsets(checkpoint, last_name)
        for bad in (
            sb.TensorDescriptor(last_name, path, offset + 1, length - 1, dtype, shape),
            sb.TensorDescriptor(last_name, path, offset, length, dtype,
                                (shape[0] + 1, shape[1])),
        ):
            changed = [item if item.name != last_name else bad
                       for item in descriptors]
            self.assert_error("descriptor", sb.verify_descriptors, snapshot,
                              changed, SHAPE, FFN_SHAPE)
        before = [{"tensor": "x", "sha256": "1" * 64}]
        after = [{"tensor": "x", "sha256": "2" * 64}]
        self.assert_error("identity", sb.sub.base._require_same_payloads,
                          before, after)
        raw = {"layers.0.ffn.gate.weight": {"sha256": "a" * 64}}
        self.assert_error("identity", sb.sub.base._check_read_identity, raw,
                          {"tensor": "layers.0.ffn.gate.weight",
                           "sha256": "b" * 64})
        self.assert_error("identity", sb._verify_module_sources,
                          [{**record, "sha256": "0" * 64}
                           if record["relative"] == "ref/swa_block.py"
                           else record for record in sb._source_records()])
        artifact = self.root / "artifact.bin"
        artifact.write_bytes(b"a")
        first = sb._file_identity(artifact)
        artifact.write_bytes(b"ab")
        self.assertNotEqual(first, sb._file_identity(artifact))
        executable = self.root / "exe"
        executable.write_bytes(b"#!/bin/sh\n")
        first = sb._file_identity(executable)
        executable.write_bytes(b"#!/bin/sh\nexit 0\n")
        self.assertNotEqual(first, sb._file_identity(executable))

    def test_small_shape_conversion_ordinary_trace_all_boundaries(self):
        checkpoint, reference = self.checkpoint()
        executables = list(EXES) + [EXES[0]]
        report = self.run_tool(checkpoint, reference, executables)
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], "P0044")
        self.assertEqual(report["evidence_class"], "stage_worktree_nonformal")
        self.assertEqual(report["tensor_count"], 17 + 12 + 6 * N)
        self.assertEqual(report["attention_tensor_count"], 17)
        self.assertEqual(report["ffn_tensor_count"], 12 + 6 * N)
        self.assertEqual(len(report["binding"]), 17 + 12 + 6 * N)
        conversion = report["converted"]["verification"]
        self.assertEqual(conversion["elements"], M * GROUP_K)
        self.assertEqual(conversion["bands"], M // 32)
        self.assertEqual(report["case"]["position"], POSITION)
        self.assertEqual(report["case"]["history_rows"], min(POSITION, 127))
        self.assertEqual(report["case"]["residual"]["elements"], H * D)
        self.assertEqual(report["case"]["incoming_pre"]["elements"], H)
        self.assertEqual(report["oracle"]["source"],
                         "ref/swa_block.py::_evaluate(observe=True)")
        self.assertEqual(report["oracle"]["calls"], 1)
        self.assertEqual(report["oracle"]["invocations"], 1)
        self.assertEqual(len(report["executors"]), len(executables))
        expected_lengths = {
            "ordinary_output_bf16": H * D,
            "ordinary_next_pre": H,
            "ordinary_current_kv_bf16": L,
            "trace_output_bf16": H * D,
            "trace_next_pre": H,
            "trace_current_kv_bf16": L,
            "trace_attention_residual_bf16": H * D,
            "trace_attention_pre": H,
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

    def test_executor_protocol_faults_and_missing_material(self):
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

        def drop_norm(tensors):
            return [tensor for tensor in tensors if tensor[0] != sb.FFN_NORM]
        checkpoint, reference = self.checkpoint("missing-norm", mutate=drop_norm)
        self.assert_error("missing", self.run_tool, checkpoint, reference, [EXES[0]])
        self.assertNotIn("skip", str(self.root).lower())

    def test_conversion_mismatch_is_rejected(self):
        checkpoint, reference = self.checkpoint()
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

    def test_formal_gate_test_shape_cache_and_worktree_class(self):
        checkpoint, reference = self.checkpoint()
        self.assert_error("argument", sb.run, checkpoint, [EXES[0]], reference,
                          stage="formal", test_shape=True, shape=SHAPE,
                          ffn_shape=FFN_SHAPE, position=POSITION)
        self.assert_error("argument", sb.run, checkpoint, [EXES[0]], reference,
                          stage="formal", shape=sb.MODEL_SHAPE,
                          ffn_shape=FFN_SHAPE, position=POSITION)
        self.assert_error("argument", sb.run, checkpoint, [EXES[0]], reference,
                          stage="formal", shape=SHAPE, ffn_shape=sb.MODEL_FFN_SHAPE,
                          position=POSITION)
        self.assert_error("argument", sb.run, checkpoint, [EXES[0]], reference,
                          stage="formal", shape=sb.MODEL_SHAPE,
                          ffn_shape=sb.MODEL_FFN_SHAPE, position=POSITION,
                          expectation_cache=self.root / "cache.json")
        dirty = {"git_sha": "abc", "version": "0.1.0", "dirty": True}
        with mock.patch.object(sb.sub.base.bounded, "_source_identity",
                               return_value=dirty):
            self.assert_error("dirty", sb.run, checkpoint, [EXES[0]], reference,
                              shape=sb.MODEL_SHAPE, ffn_shape=sb.MODEL_FFN_SHAPE,
                              test_shape=False, stage="formal", position=POSITION)
            worktree = sb.run(checkpoint, [EXES[0]], reference, shape=SHAPE,
                             ffn_shape=FFN_SHAPE, test_shape=True,
                             stage="worktree", position=1)
        self.assertEqual(worktree["evidence_class"], "stage_worktree_nonformal")
        self.assertNotEqual(worktree["evidence_class"], "formal_clean")
        help_text = subprocess.run([sys.executable, str(TOOL), "--help"],
                                   capture_output=True, text=True).stdout
        self.assertNotIn("allow-dirty", help_text)
        self.assertIn("committed clean checkout", help_text)

    def test_report_target_is_exclusive_and_outside_checkpoint(self):
        checkpoint, reference = self.checkpoint()
        existing = self.root / "report.json"
        existing.write_text("{}")
        for target in (existing, checkpoint / "report.json"):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = sb.main([str(checkpoint), "--exe", EXES[0],
                                "--reference", str(reference),
                                "--json", str(target)])
            self.assertEqual(code, 2)
        self.assertEqual(existing.read_text(), "{}")
        self.assertFalse((checkpoint / "report.json").exists())

    def test_non_utf8_executor_output_is_protocol_failure(self):
        checkpoint, reference = self.checkpoint()
        script = self.fake_executable("non-utf8", "#!/bin/sh\nprintf '\\377'\n")
        error = self.assert_error("protocol", self.run_tool, checkpoint,
                                  reference, [script])
        process = error.report["processes"][-1]
        self.assertEqual(process["failure"], "encoding")
        self.assertIn("stdout_bytes", process)
        self.assertIn("stderr", process)
        self.assertNotIn("skip", error.detail.lower())

    def test_source_closure_and_module_identity(self):
        sources = sb._source_records()
        relatives = {record["relative"] for record in sources}
        for required in ("tools/ckpt_swa_block.py", "ref/swa_block.py",
                         "ref/ffn.py", "ref/full_moe.py", "ref/moe.py",
                         "include/df/block/swa_block.h",
                         "src/block/swa_block.cpp",
                         "src/block/swa_block_detail.h",
                         "tests/block/swa_block_ckpt_exec.cpp",
                         "tests/block/swa_block_ckpt_support.h",
                         "tests/block/swa_block_fixture.h",
                         "tests/tools/test_ckpt_swa_block.py"):
            self.assertIn(required, relatives)
        self.assertEqual(sb._verify_module_sources(sources),
                         len(sb.IMPORT_MODULE_IDENTITIES))
        for name in ("ref.swa_block", "ref.ffn", "ref.full_moe", "ref.moe",
                     "ref.router", "ref.expert", "ref.shared_expert"):
            self.assertIn(name, sb.IMPORT_MODULE_IDENTITIES)
        self.assertEqual(sb.IMPORT_MODULE_IDENTITIES["ref.swa_block"]["source_sha256"],
                         sb._BLOCK_PRE_IMPORT_SHA)
        for name in ("ref.ffn", "ref.full_moe", "ref.moe"):
            self.assertEqual(sb.IMPORT_MODULE_IDENTITIES[name]["source_sha256"],
                             sb._PRE_FFN_HASHES[name])
            self.assertEqual(sb.IMPORT_MODULE_IDENTITIES[name]["origin"],
                             str((ROOT / sb._NEW_FFN_SOURCES[name]).resolve()))
        altered = [dict(record) for record in sources]
        target = next(record for record in altered
                      if record["relative"] == "ref/swa_block.py")
        target["sha256"] = "0" * 64
        self.assert_error("identity", sb._verify_module_sources, altered)

    def test_fresh_process_gate_rejects_preloaded_modules(self):
        for module in ("ref.swa_block", "ref.ffn", "tools.ckpt_ffn",
                       "tools.ckpt_swa_sublayer"):
            with self.subTest(module=module):
                code = ("import sys; sys.path.insert(0, %r); import %s; "
                        "import tools.ckpt_swa_block") % (str(ROOT), module)
                proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                      capture_output=True, text=True,
                                      env={**os.environ,
                                           "PYTHONDONTWRITEBYTECODE": "1"})
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("fresh process", proc.stderr)

    def test_requests_name_all_bindings_and_reject_partial_duplicates(self):
        snapshot, checkpoint, _ = self.snapshot()
        descriptors = sb.tensor_descriptors(snapshot, SHAPE, FFN_SHAPE)
        case = sb.input_case(SHAPE, 1)
        converted = self.root / "wo_a.bf16"
        converted.write_bytes(bytes(M * GROUP_K * 2))
        run = sb.build_run_request(descriptors, converted, case, SHAPE,
                                   FFN_SHAPE, True)
        self.assertIn(f"head op=run d={D} r={R} a={A} l={L} g={G} o={O} "
                      f"n={N} i={I} position=1 trace=1 test=1", run)
        for key in ("wq_a_weight", "wq_a_scale", "wq_b_weight", "wq_b_scale",
                    "wkv_weight", "wkv_scale", "q_norm", "kv_norm", "sink",
                    "wo_a_bf16", "wo_b_weight", "wo_b_scale", "hc_attn_fn",
                    "hc_attn_base", "hc_attn_scale", "attn_norm", "gate_weight",
                    "gate_bias", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
                    "ffn_norm", "shared 1 w", "shared 1 s", "shared 2 w",
                    "shared 2 s", "shared 3 w", "shared 3 s",
                    f"expert 0 1 w", f"expert 0 1 s"):
            self.assertIn(f"\n{key} ", run)
        self.assertNotIn("\nwo_a_scale ", run)
        self.assertIn("\nresidual ", run)
        self.assertIn("\npre ", run)
        self.assertIn("\nhistory ", run)
        conversion = sb.build_conversion_request(
            [item for item in descriptors if item.name in ATTN_NAMES],
            self.root / "out.bf16", SHAPE, True)
        self.assertTrue(conversion.startswith(
            f"head op=convert rows={M} cols={GROUP_K} test=1"))
        lines = run.splitlines()
        target = next(line for line in lines if line.startswith("gate_weight "))
        residual = next(line for line in lines if line.startswith("residual "))
        variants = (
            "\n".join(line for line in lines if not line.startswith("pre ")) + "\n",
            run + target + "\n",
            run.replace(residual, residual + "0\n", 1),
            run + "wo_a_weight f8_e4m3 0 0 1\n",
            conversion + residual + "\n",
        )
        for request in variants:
            with self.subTest(request=request[:32]):
                proc = subprocess.run([EXES[0]], input=request,
                                      capture_output=True, text=True)
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)

        parsed = "ok ; " + " ; ".join(
            f"{name}=" + ("0000" if width == 4 else "00000000")
            for name, width in sb.RESPONSE_WIDTHS.items())
        sb.parse_response(parsed, "baseline")
        short = "ok ; " + " ; ".join(
            chunk for chunk in parsed[len("ok ; "):].split(" ; ")
            if not chunk.startswith("trace_attention_pre="))
        with self.assertRaises(sb.ConsumptionError) as caught:
            sb.parse_response(short, "missing")
        self.assertEqual(caught.exception.code, "protocol")
        with self.assertRaises(sb.ConsumptionError) as caught:
            sb.parse_response(parsed + " ; extra=00", "extra")
        self.assertEqual(caught.exception.code, "protocol")

    def test_independent_loaded_payloads_and_mixed_hc_decode(self):
        def mixed_storage(tensors):
            names = {f"{sb.HC_ATTN}_fn", f"{sb.HC_FFN}_base"}
            for tensor in tensors:
                if tensor[0] in names:
                    self.assertEqual(tensor[1], "F32")
                    data = tensor[3]
                    tensor[1] = "BF16"
                    tensor[3] = b"".join(data[index + 2:index + 4]
                                         for index in range(0, len(data), 4))
            return tensors

        snapshot, checkpoint, _ = self.snapshot(mutate=mixed_storage)

        def raw(name):
            path, offset, length, dtype, _shape = raw_offsets(checkpoint, name)
            return Path(path).read_bytes()[offset:offset + length], dtype

        def words(data, width):
            return tuple(int.from_bytes(data[index:index + width], "little")
                         for index in range(0, len(data), width))

        gate = sb.ffn.full.read_gate(snapshot, N, D)
        self.assertEqual(gate.weight, words(raw(f"{sb.GATE_PREFIX}.weight")[0], 2))
        self.assertEqual(gate.bias, words(raw(f"{sb.GATE_PREFIX}.bias")[0], 4))
        experts = sb.ffn.full.read_experts(snapshot, range(N), I, D)
        for index, entry in experts.items():
            for matrix, payload in entry[3].items():
                prefix = f"{sb.EXPERTS_PREFIX}.{index}.{matrix}"
                self.assertEqual(payload["packed"], raw(prefix + ".weight")[0])
                self.assertEqual(payload["scale"], raw(prefix + ".scale")[0])
        shared = sb.ffn.full.shared_payloads(snapshot, I, D)
        for matrix, payload in shared.items():
            prefix = f"{sb.SHARED_PREFIX}.{matrix}"
            self.assertEqual(payload["w_codes"], raw(prefix + ".weight")[0])
            self.assertEqual(payload["scale_b"], raw(prefix + ".scale")[0])
        front = sb.sub._build_payloads(snapshot, SHAPE)
        for payload in front.matrices.values():
            self.assertEqual(payload.w_codes, raw(payload.name + ".weight")[0])
            self.assertEqual(payload.scale_b, raw(payload.name + ".scale")[0])
        self.assertEqual(front.q_norm, words(raw(f"{sb.PREFIX}.q_norm.weight")[0], 2))
        self.assertEqual(front.kv_norm, words(raw(f"{sb.PREFIX}.kv_norm.weight")[0], 2))
        for reader, prefix, norm in ((sb.sub.read_hc, sb.HC_ATTN, sb.ATTN_NORM),
                                     (sb.ffn.read_hc, sb.HC_FFN, sb.FFN_NORM)):
            loaded = reader(snapshot, D)
            for suffix in ("fn", "base", "scale"):
                name = prefix + "_" + suffix
                data, dtype = raw(name)
                expected = words(data, 4) if dtype == "F32" else tuple(
                    value << 16 for value in words(data, 2))
                self.assertEqual(tuple(getattr(loaded, suffix)), expected, name)
            self.assertEqual(loaded.norm, words(raw(norm)[0], 2))
            for record in loaded.reads:
                data, _ = raw(record["tensor"])
                self.assertEqual(record["sha256"], hashlib.sha256(data).hexdigest())

    def test_import_capture_rejects_window_drift_and_wrong_origin(self):
        for name in sb._PRE_FFN_HASHES:
            captured = sb.IMPORT_MODULE_IDENTITIES[name]
            self.assertEqual(captured["origin"],
                             str((ROOT / (name.replace(".", "/") + ".py")).resolve()))
            self.assertEqual(captured["source_sha256"], sb._PRE_FFN_HASHES[name])
        for name in ("ref.router", "ref.expert", "ref.shared_expert"):
            self.assertEqual(sb.IMPORT_MODULE_IDENTITIES[name],
                             sb.sub.IMPORT_MODULE_IDENTITIES[name])
        original = sb.ref_ffn.__file__
        with mock.patch.object(sb.ref_ffn, "__file__", str(ROOT / "ref/moe.py")):
            with self.assertRaisesRegex(RuntimeError, "canonical"):
                sb._module_identities()
        self.assertEqual(sb.ref_ffn.__file__, original)
        code = textwrap.dedent(f"""\
            import builtins, pathlib, sys
            sys.path.insert(0, {str(ROOT)!r})
            original = builtins.__import__
            def intercept(name, globals=None, locals=None, fromlist=(), level=0):
                value = original(name, globals, locals, fromlist, level)
                if name == 'tools' and 'ckpt_ffn' in fromlist:
                    pathlib.Path({str(ROOT / 'ref/ffn.py')!r}).open('a').write('\\n')
                return value
            builtins.__import__ = intercept
            import tools.ckpt_swa_block
            """)
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "repo"
            shutil.copytree(ROOT, copied, ignore=shutil.ignore_patterns(
                ".git", "scratch", "build", "__pycache__"))
            code = code.replace(str(ROOT), str(copied))
            process = subprocess.run([sys.executable, "-c", code], cwd=copied,
                                     text=True, capture_output=True,
                                     env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            self.assertNotEqual(process.returncode, 0)
            self.assertIn("changed during its import window", process.stderr)

    def test_run_rejects_drift_and_success_response_bit_flips(self):
        checkpoint, reference = self.checkpoint()
        cache = self.root / "shared-expectation.json"
        responses = []
        execute = sb._execute

        def capture(executable, request, context):
            result = execute(executable, request, context)
            if context.startswith("run "):
                responses.append(result[0])
            return result

        with mock.patch.object(sb, "_execute", side_effect=capture):
            correct = self.run_tool(checkpoint, reference, [EXES[0]],
                                    expectation_cache=cache)
        self.assertTrue(correct["pass"])
        self.assertEqual(len(responses), 1)
        response = responses[0]
        for field in sb.RESPONSE_WIDTHS:
            with self.subTest(tamper=field):
                chunks = response.split(" ; ")
                for index, chunk in enumerate(chunks):
                    if chunk.startswith(field + "="):
                        name, encoded = chunk.split("=", 1)
                        tokens = encoded.split(" ")
                        tokens[0] = format(int(tokens[0], 16) ^ 1,
                                           f"0{sb.RESPONSE_WIDTHS[field]}x")
                        chunks[index] = name + "=" + " ".join(tokens)
                changed = " ; ".join(chunks)

                def corrupt(executable, request, context):
                    line, process = execute(executable, request, context)
                    return (changed, process) if context.startswith("run ") else (line, process)

                with mock.patch.object(sb, "_execute", side_effect=corrupt):
                    error = self.assert_error("mismatch", self.run_tool,
                                              checkpoint, reference, [EXES[0]],
                                              expectation_cache=cache)
                self.assertFalse(error.report["pass"])
                self.assertTrue(error.report["failure"]["stage"].startswith("run_compare:"))

        for kind in ("raw", "source", "executor", "converted"):
            with self.subTest(drift=kind):
                backup = None
                target = None

                def drift(executable, request, context):
                    nonlocal backup, target
                    result = execute(executable, request, context)
                    if context.startswith("run "):
                        if kind == "raw":
                            path, offset, _length, _dtype, _shape = raw_offsets(
                                checkpoint, f"{sb.EXPERTS_PREFIX}.{N - 1}.w3.scale")
                            target = Path(path)
                            backup = target.read_bytes()
                            changed = bytearray(backup)
                            changed[offset] ^= 1
                            target.write_bytes(changed)
                        elif kind == "source":
                            target = self.root / "source.py"
                            target.write_text("before\n")
                        elif kind == "executor":
                            target = Path(executable)
                            backup = target.read_bytes()
                            target.write_bytes(backup + b"\n")
                        else:
                            descriptor = next(line.split() for line in request.splitlines()
                                              if line.startswith("wo_a_bf16 "))
                            file_index = descriptor[2]
                            line = next(line.split() for line in request.splitlines()
                                        if line.startswith("file " + file_index + " "))
                            target = Path(bytes.fromhex(line[-1]).decode())
                            with target.open("r+b") as stream:
                                value = stream.read(1)
                                stream.seek(0)
                                stream.write(bytes([value[0] ^ 1]))
                    return result

                if kind == "executor":
                    target = self.root / "executor-copy"
                    shutil.copyfile(EXES[0], target)
                    target.chmod(0o755)
                executable = str(target) if kind == "executor" else EXES[0]
                source_records = sb._source_records

                def sources():
                    records = source_records()
                    probe = self.root / "source.py"
                    if not probe.exists():
                        probe.write_text("before\n")
                    return records + [{"relative": "probe.py", **sb._file_identity(probe)}]

                def source_drift(executable, request, context):
                    result = drift(executable, request, context)
                    if context.startswith("run "):
                        (self.root / "source.py").write_text("after\n")
                    return result

                try:
                    with mock.patch.object(sb, "_execute", side_effect=source_drift if kind == "source" else drift):
                        with mock.patch.object(sb, "_source_records", side_effect=sources) if kind == "source" else mock.patch.object(sb, "EXECUTOR_TIMEOUT", sb.EXECUTOR_TIMEOUT):
                            error = self.assert_error("identity", self.run_tool,
                                                      checkpoint, reference, [executable],
                                                      expectation_cache=cache if kind != "source" else None)
                    self.assertFalse(error.report["pass"])
                finally:
                    if backup is not None and target is not None:
                        target.write_bytes(backup)

    def test_domains_keep_final_inf_but_reject_nan_and_nonfinite_seams(self):
        sb.sub._finite_or_inf_bf16([0x7F80, 0xFF80], "output")
        self.assert_error("mismatch", sb.sub._finite_or_inf_bf16, [0x7FC1], "output")
        self.assert_error("mismatch", sb.sub._finite_bf16, [0x7F80],
                          "attention_residual_bf16")
        self.assert_error("mismatch", sb.sub._finite_fp32, [0x7F800000],
                          "attention_pre_bits")


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_no_match_is_nonzero_and_control_error_skip_are_nonzero(self):
        code, output, _ = self.invoke(
            ["--suite", "binding", "--case", "no-such-case", "--exe", EXES[0]])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        for control in ("error", "skip"):
            with self.subTest(control=control):
                code, _, _ = self.invoke(["--control", control, "--exe", EXES[0]])
                self.assertEqual(code, 1)


MARKER = "P0044_SWA_BLOCK_CKPT_CASES"
SUITES = {
    "all": (SwaBlockCheckpointTests, HarnessTests),
    "binding": (SwaBlockCheckpointTests,),
    "harness": (HarnessTests,),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main(argv=None):
    global EXES
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--exe", required=True, action="append", type=Path,
                        help="checkpoint executor; repeat to share one fixture/oracle")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    EXES = [str(path.absolute()) for path in args.exe]
    missing = [path for path in EXES if not os.path.isfile(path)]
    if missing:
        print(f"missing executor: {missing[0]}", file=sys.stderr)
        return 1
    if args.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if args.control == "skip":
                    self.skipTest("P0044 skip control")
                raise RuntimeError("P0044 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        loader = unittest.TestLoader()
        suite = unittest.TestSuite(
            loader.loadTestsFromTestCase(case) for case in SUITES[args.suite])
        if args.case:
            suite = unittest.TestSuite(
                test for test in iter_tests(suite)
                if any(text in test.id() for text in args.case))
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return suite_exit(result)


if __name__ == "__main__":
    sys.exit(main())
