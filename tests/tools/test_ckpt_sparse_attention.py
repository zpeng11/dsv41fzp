#!/usr/bin/env python3
"""P0041 synthetic fixed-sink binding, strict protocol, and sparse-attention parity.

Run after df_sparse_attention_ckpt_exec is built:
  python3 tests/tools/test_ckpt_sparse_attention.py --exe <executor>
Missing weight/executor and every protocol fault fail; no test skips.
"""

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import shutil
import sys
import tempfile
import unittest
import unittest.mock as mock
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tools import ckpt_sparse_attention as sa
from test_ckpt_inventory import TINY, build_checkpoint

EXE = None
TOOL = ROOT / "tools" / "ckpt_sparse_attention.py"
CFG = {**TINY, "n_heads": 2, "head_dim": 32}
SHAPE = (2, 32, 8, 8)
SINK_BITS = (0x3F000000, 0xBF800000)
SINK_BYTES = b"".join(value.to_bytes(4, "little") for value in SINK_BITS)


def fixture_data(name, dtype, nbytes):
    if name == sa.TENSOR:
        assert dtype == "F32" and nbytes == len(SINK_BYTES)
        return SINK_BYTES
    return bytes(nbytes)


def raw_offsets(checkpoint, name=sa.TENSOR):
    root = Path(checkpoint)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    path = root / index["weight_map"][name]
    blob = path.read_bytes()
    header_length = int.from_bytes(blob[:8], "little")
    entry = json.loads(blob[8:8 + header_length])[name]
    begin, end = entry["data_offsets"]
    return (str(path.absolute()), 8 + header_length + begin, end - begin,
            entry["dtype"], tuple(entry["shape"]))


def encoded_response(fields):
    return "ok ; " + " ; ".join(
        name + "=" + " ".join(format(value, f"0{width}x") for value in fields[name])
        for name, width in sa.RESPONSE_WIDTHS.items())


def suite_exit(result):
    return int(not result.wasSuccessful() or bool(result.skipped))


class SparseAttentionCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def checkpoint(self, name="fixture", data=fixture_data, mutate=None):
        checkpoint, reference = build_checkpoint(self.root / name, cfg=CFG, n_shards=4,
                                                 data=data, mutate=mutate)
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
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)
        return path

    def run_tool(self, checkpoint, reference, executables=None):
        return sa.run(checkpoint, [EXE] if executables is None else executables,
                      reference, shape=SHAPE, test_shape=True, require_clean=False)

    def test_public_contract_binds_only_fixed_model_sink(self):
        self.assertEqual(sa.TENSOR, "layers.0.attn.attn_sink")
        self.assertEqual(sa.MODEL_SHAPE, (64, 512, 1_048_576 + 128, 128 + 512))
        self.assertEqual(sa.expected_layout(), {
            sa.TENSOR: ("float32", (64,), "F32", 256)})
        self.assertEqual(tuple(sa.expected_layout()), (sa.TENSOR,))
        self.assertNotIn("wq", " ".join(sa.expected_layout()))
        self.assertNotIn("wo", " ".join(sa.expected_layout()))

    def test_name_dtype_shape_byte_range_and_payload_are_independent(self):
        snapshot, checkpoint, _ = self.snapshot()
        descriptor = sa.tensor_descriptor(snapshot, SHAPE)
        binding = sa.verify_descriptor(snapshot, descriptor, SHAPE)
        path, offset, length, dtype, shape = raw_offsets(checkpoint)
        self.assertEqual((descriptor.name, descriptor.path, descriptor.offset,
                          descriptor.length, descriptor.dtype, descriptor.shape),
                         (sa.TENSOR, path, offset, length, dtype, shape))
        self.assertEqual((dtype, shape, length), ("F32", (2,), 8))
        self.assertTrue(binding["source"].startswith("independent raw index"))
        bits, payload = sa.read_sink(descriptor)
        self.assertEqual(bits, SINK_BITS)
        self.assertEqual(payload["sha256"], hashlib.sha256(SINK_BYTES).hexdigest())
        self.assertEqual((payload["offset"], payload["length"]), (offset, length))

    def test_missing_wrong_dtype_shape_and_payload_length_fail_closed(self):
        def drop(tensors):
            return [tensor for tensor in tensors if tensor[0] != sa.TENSOR]
        checkpoint, reference = self.checkpoint("missing", mutate=drop)
        self.assert_error("missing", sa.bounded.inspect_checkpoint, checkpoint, reference)

        def retype(tensors):
            for tensor in tensors:
                if tensor[0] == sa.TENSOR:
                    tensor[1] = "BF16"
                    tensor[3] = bytes(math.prod(tensor[2]) * 2)
            return tensors
        checkpoint, reference = self.checkpoint("dtype", mutate=retype)
        snapshot = sa.bounded.inspect_checkpoint(checkpoint, reference)
        self.assert_error("matrix", sa.tensor_descriptor, snapshot, SHAPE)

        def reshape(tensors):
            for tensor in tensors:
                if tensor[0] == sa.TENSOR:
                    tensor[2] = (1, 2)
            return tensors
        checkpoint, reference = self.checkpoint("shape", mutate=reshape)
        self.assert_error("shape", sa.bounded.inspect_checkpoint, checkpoint, reference)

    def test_short_read_and_nonfinite_sink_are_hard_failures(self):
        snapshot, _, _ = self.snapshot()
        descriptor = sa.tensor_descriptor(snapshot, SHAPE)
        real = os.pread
        with mock.patch.object(sa.os, "pread", side_effect=lambda fd, count, offset: b""):
            self.assert_error("short_read", sa.read_sink, descriptor)

        def nonfinite(name, dtype, nbytes):
            if name == sa.TENSOR:
                return (0x7F800000).to_bytes(4, "little") + SINK_BYTES[4:]
            return bytes(nbytes)
        checkpoint, reference = self.checkpoint("nonfinite", data=nonfinite)
        snapshot = sa.bounded.inspect_checkpoint(checkpoint, reference)
        self.assert_error("payload", sa.read_sink, sa.tensor_descriptor(snapshot, SHAPE))
        self.assertIs(os.pread, real)

    def test_artificial_q_kv_indices_are_reproducible_finite_and_nontrivial(self):
        first = sa.artificial_case(SHAPE)
        second = sa.artificial_case(SHAPE)
        self.assertEqual(first, second)
        q, kv, rows, indices = first
        self.assertEqual((len(q), len(kv), rows, indices),
                         (SHAPE[0] * SHAPE[1], 3 * SHAPE[1], 3, (0, 1, -1, 2, 1)))
        self.assertTrue(all(value & 0x7F80 != 0x7F80 for value in q + kv))
        self.assertGreater(len(set(q)), 8)
        self.assertGreater(len(set(kv)), 8)

    def test_small_shape_sink_plain_trace_and_every_stage_match_production(self):
        checkpoint, reference = self.checkpoint()
        report = self.run_tool(checkpoint, reference, [EXE, EXE])
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], "P0041")
        self.assertEqual(report["evidence_class"],
                         "dirty_stage_only_not_formal_acceptance")
        self.assertEqual(report["sink"]["sha256"], hashlib.sha256(SINK_BYTES).hexdigest())
        self.assertEqual(report["oracle"]["source"], "repository ref/sparse_attention.py")
        self.assertFalse(report["oracle"]["external_oracle_selectable"])
        self.assertEqual(len(report["executors"]), 2)
        expected_lengths = {
            "output_bf16": 64, "trace_output_bf16": 64,
            "score_bits": 10, "exp_bits": 10, "weight_bf16": 10,
            "max_bits": 2, "rescale_bits": 2, "block_sum_bits": 2,
            "running_sum_bits": 2, "numerator_bits": 64, "normalized_bits": 64,
            "sink_exp_bits": 2, "normalizer_bits": 2,
        }
        for executor in report["executors"]:
            self.assertTrue(executor["pass"])
            self.assertEqual(set(executor["stages"]), set(expected_lengths))
            for name, length in expected_lengths.items():
                self.assertEqual(executor["stages"][name]["elements"], length, name)
                self.assertEqual(executor["stages"][name]["expected_sha256"],
                                 executor["stages"][name]["actual_sha256"])
            self.assertEqual(executor["stages"]["output_bf16"]["actual_sha256"],
                             executor["stages"]["trace_output_bf16"]["actual_sha256"])
            self.assertEqual(executor["process"]["returncode"], 0)
            self.assertEqual(executor["process"]["stderr"], "")
        self.assertTrue(report["evidence_window"]["stable"])
        self.assertEqual(report["evidence_window"]["initial"],
                         report["evidence_window"]["start"])
        self.assertEqual(report["evidence_window"]["start"],
                         report["evidence_window"]["end"])

    def test_request_contains_only_sink_descriptor_and_explicit_inputs(self):
        snapshot, _, _ = self.snapshot()
        descriptor = sa.tensor_descriptor(snapshot, SHAPE)
        q, kv, rows, indices = sa.artificial_case(SHAPE)
        request = sa.build_request(descriptor, q, kv, rows, indices, SHAPE, True)
        self.assertTrue(request.startswith(
            f"head n=3 s=5 trace=1 test=1 a=2 l=32 scale="))
        self.assertIn("\nsink f32 0 ", request)
        self.assertIn("\nq ", request)
        self.assertIn("\nkv ", request)
        self.assertIn("\nindices 0 1 -1 2 1\n", request)
        for forbidden in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
            self.assertNotIn(forbidden, request)

    def test_executor_maps_exact_sink_range_and_rejects_short_or_outside(self):
        snapshot, _, _ = self.snapshot()
        descriptor = sa.tensor_descriptor(snapshot, SHAPE)
        q, kv, rows, indices = sa.artificial_case(SHAPE)

        def execute(item):
            request = sa.build_request(item, q, kv, rows, indices, SHAPE, True)
            return subprocess.run([EXE], input=request, capture_output=True, text=True, timeout=600)

        good = execute(descriptor)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertEqual(set(sa.parse_response(good.stdout.strip(), "good")),
                         set(sa.RESPONSE_WIDTHS))
        short = sa.TensorDescriptor(descriptor.name, descriptor.path, descriptor.offset,
                                    descriptor.length - 1, descriptor.dtype, descriptor.shape)
        proc = execute(short)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assert_error("map", sa.parse_response, proc.stdout.strip(), "short")
        outside = sa.TensorDescriptor(descriptor.name, descriptor.path, 1 << 40,
                                      descriptor.length, descriptor.dtype, descriptor.shape)
        proc = execute(outside)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assert_error("map", sa.parse_response, proc.stdout.strip(), "outside")

    def test_protocol_requires_exact_complete_lowercase_fields(self):
        values = {name: [0] for name in sa.RESPONSE_WIDTHS}
        canonical = encoded_response(values)
        self.assertEqual(set(sa.parse_response(canonical, "ok")), set(sa.RESPONSE_WIDTHS))
        mutations = (
            "garbage", "ok", canonical + " ; extra=00",
            canonical.replace("output_bf16=0000", "output_bf16=000", 1),
            canonical.replace("score_bits=00000000", "score_bits=0000000G", 1),
            canonical.replace("sink_exp_bits=00000000", "sink_exp_bits=0000000A", 1),
            canonical.replace("normalizer_bits=00000000", "", 1),
        )
        for text in mutations:
            with self.subTest(text=text[:40]):
                self.assert_error("protocol", sa.parse_response, text, "bad")
        self.assert_error("invalid_argument", sa.parse_response,
                          "err kind=invalid_argument detail=x", "reject")

    def test_executor_protocol_nonzero_and_missing_executable_never_skip(self):
        checkpoint, reference = self.checkpoint()
        faults = {
            "exit": ("printf 'partial-out'; printf 'full-error' >&2; exit 3\n", "executor"),
            "garbage": ("printf 'garbage\\n'; printf 'bad-protocol\\n' >&2\n", "protocol"),
            "two": ("printf 'ok\\nok\\n'\n", "protocol"),
            "reject": ("printf 'err kind=invalid_argument detail=x\\n'\n", "invalid_argument"),
        }
        for label, (body, code) in faults.items():
            with self.subTest(label=label):
                error = self.assert_error(code, sa.run, checkpoint,
                                          [self.fake_executable(label, body)], reference,
                                          shape=SHAPE, test_shape=True, require_clean=False)
                self.assertFalse(error.report["pass"])
                self.assertNotIn("skip", error.detail.lower())
                self.assertTrue(error.report["processes"])
                self.assertIn("stdout", error.report["processes"][-1])
                self.assertIn("stderr", error.report["processes"][-1])
        self.assert_error("argument", sa.run, checkpoint, [], reference,
                          shape=SHAPE, test_shape=True, require_clean=False)
        self.assert_error("io", sa.run, checkpoint, [self.root / "missing"], reference,
                          shape=SHAPE, test_shape=True, require_clean=False)

    def test_public_run_and_cli_keep_clean_gate_without_allow_dirty(self):
        checkpoint, reference = self.checkpoint()
        dirty = {"git_sha": "abc", "version": "0.1.0", "dirty": True}
        with mock.patch.object(sa.bounded, "_source_identity", return_value=dirty):
            self.assert_error("dirty", sa.run, checkpoint, [EXE], reference,
                              shape=SHAPE, test_shape=True)
        help_text = subprocess.run([sys.executable, str(TOOL), "--help"],
                                   capture_output=True, text=True).stdout
        self.assertNotIn("allow-dirty", help_text)
        self.assertIn("inventory only", help_text)

        report_path = self.root / "dirty.json"
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(sa.bounded, "_source_identity", return_value=dirty), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            code = sa.main([str(checkpoint), "--exe", EXE, "--reference", str(reference),
                            "--json", str(report_path)])
        self.assertNotEqual(code, 0)
        report = json.loads(report_path.read_text())
        self.assertFalse(report["pass"])
        self.assertEqual(report["failure"]["code"], "dirty")
        self.assertNotIn("skip", (stdout.getvalue() + stderr.getvalue()).lower())

    def test_json_target_is_new_external_and_checkpoint_is_read_only(self):
        checkpoint, reference = self.checkpoint()
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in checkpoint.iterdir() if path.is_file()}
        existing = self.root / "existing.json"
        existing.write_text("keep")
        for target in (existing, checkpoint / "report.json"):
            with self.subTest(target=target):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    self.assertNotEqual(sa.main([str(checkpoint), "--exe", EXE,
                                                 "--reference", str(reference),
                                                 "--json", str(target)]), 0)
        self.assertEqual(existing.read_text(), "keep")
        self.assertFalse((checkpoint / "report.json").exists())
        self.assertEqual(before, {path: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in before})

    def test_source_executor_checkpoint_and_input_identities_are_reported(self):
        checkpoint, reference = self.checkpoint()
        report = self.run_tool(checkpoint, reference)
        sources = {record["relative"]: record for record in report["sources"]}
        for required in ("tools/ckpt_sparse_attention.py", "ref/sparse_attention.py",
                         "ref/act_quant.py", "tests/quant/test_act_quant_parity.py",
                         "tests/attn/sparse_attention_ckpt_exec.cpp",
                         "include/df/attn/sparse_attention.h",
                         "src/attn/sparse_attention.cpp", "cmake/DfToolchain.cmake",
                         "src/core/CMakeLists.txt", "src/quant/CMakeLists.txt"):
            self.assertIn(required, sources)
            self.assertEqual(len(sources[required]["sha256"]), 64)
        self.assertGreater(len(sources), 100)
        self.assertEqual(report["binaries"][0]["sha256"], sa.bounded._file_sha256(EXE))
        self.assertEqual(report["binding"]["length"], 8)
        self.assertEqual(report["inputs"]["indices"]["values"], [0, 1, -1, 2, 1])
        self.assertEqual(len(report["inputs"]["q"]["sha256"]), 64)
        self.assertEqual(len(report["inputs"]["kv"]["sha256"]), 64)

    def test_controlled_source_set_detects_previously_omitted_dependency_drift(self):
        relatives = sa._controlled_source_relatives()
        required = ("ref/act_quant.py", "tests/quant/test_act_quant_parity.py",
                    "cmake/DfToolchain.cmake", "src/core/CMakeLists.txt")
        for relative in required:
            self.assertIn(relative, relatives)
        copy_root = self.root / "source-copy"
        for relative in required:
            target = copy_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        before = {row["relative"]: row["sha256"]
                  for row in sa._source_records(copy_root, required)}
        changed = copy_root / required[0]
        changed.write_bytes(changed.read_bytes() + b"\n# controlled drift\n")
        after = {row["relative"]: row["sha256"]
                 for row in sa._source_records(copy_root, required)}
        self.assertNotEqual(before[required[0]], after[required[0]])
        self.assertEqual({name: before[name] for name in required[1:]},
                         {name: after[name] for name in required[1:]})

    def test_metadata_drift_after_verify_before_start_is_rejected(self):
        for kind in ("index", "unselected_header"):
            with self.subTest(kind=kind):
                checkpoint, reference = self.checkpoint("metadata-drift-" + kind)
                real = sa.verify_descriptor
                fired = [False]

                def verify_then_mutate(snapshot, descriptor, shape=sa.MODEL_SHAPE):
                    result = real(snapshot, descriptor, shape)
                    if not fired[0]:
                        fired[0] = True
                        if kind == "index":
                            target = checkpoint / sa.inv.INDEX_NAME
                            target.write_bytes(target.read_bytes() + b" ")
                        else:
                            selected = Path(descriptor.path)
                            target = next(path for path in checkpoint.glob("*.safetensors")
                                          if path != selected)
                            blob = target.read_bytes()
                            header_length = int.from_bytes(blob[:8], "little")
                            target.write_bytes((header_length + 1).to_bytes(8, "little")
                                               + blob[8:8 + header_length] + b" "
                                               + blob[8 + header_length:])
                    return result

                with mock.patch.object(sa, "verify_descriptor", side_effect=verify_then_mutate):
                    error = self.assert_error("identity", sa.run, checkpoint, [EXE], reference,
                                              shape=SHAPE, test_shape=True,
                                              require_clean=False)
                self.assertEqual(error.report["failure"]["stage"], "identity_start")
                self.assertFalse(error.report["pass"])


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--exe", required=True, type=Path)
    args = parser.parse_args(argv)
    EXE = str(args.exe.absolute())
    if not os.path.isfile(EXE):
        print(f"missing executor: {EXE}", file=sys.stderr)
        return 1
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SparseAttentionCheckpointTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return suite_exit(result)


if __name__ == "__main__":
    sys.exit(main())
