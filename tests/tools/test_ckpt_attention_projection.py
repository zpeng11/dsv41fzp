#!/usr/bin/env python3
"""P0038 synthetic attention-projection checkpoint binding, parity and failures.

The fixture is built with an independent byte generator and its safetensors layout
is re-parsed here, so every expected dtype, shape, read interval, payload
fingerprint and BF16 norm is derived in this file, never from the reader under
test.  The full CLI is fixed to the model shape; synthetic tests select the
private same-core `_for_shape` entry through the explicit `test_shape=True`
argument, never through the public command line.

Run after df_attention_projection_ckpt_exec is built:
  python3 tests/tools/test_ckpt_attention_projection.py --exe <executor>
No skip; a missing weight, read, protocol or executor fault is a failure.
"""

import argparse
import hashlib
import io
import json
import math
import os
import struct
import subprocess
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
sys.path.insert(0, str(ROOT / "tests" / "quant"))

from tools import ckpt_attention_projection as ap
from test_ckpt_inventory import TINY, build_checkpoint

EXE = None
TOOL = ROOT / "tools" / "ckpt_attention_projection.py"
CFG = {**TINY, "dim": 64, "q_lora_rank": 32, "n_heads": 2, "head_dim": 32}
SHAPE = (CFG["dim"], CFG["q_lora_rank"], CFG["n_heads"], CFG["head_dim"])
D, R, A, L = SHAPE
Q_ROWS = A * L
PREFIX = "layers.0.attn"
FP8_CODES = (0x00, 0x20, 0x28, 0x30, 0x38, 0x40, 0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xC0)
SEEDS = {"wq_a": 1, "wq_b": 2, "wkv": 7}
WEIGHT_SHAPES = {"wq_a": (R, D), "wq_b": (Q_ROWS, R), "wkv": (L, D)}


def weight_bytes(short):
    """Independent full E4M3FN weight payload with no NaN codes."""
    n, k = WEIGHT_SHAPES[short]
    seed = SEEDS[short]
    return bytes(FP8_CODES[(seed + 5 * row + 3 * column + column // 11) % len(FP8_CODES)]
                 for row in range(n) for column in range(k))


def scale_bytes(short):
    """Independent E8M0 scale grid with one shared row per 32 output rows."""
    n, k = WEIGHT_SHAPES[short]
    seed = SEEDS[short]
    return bytes(0x7A + (seed + 3 * band + block) % 4
                 for band in range(n // 32) for block in range(k // 32))


def norm_bytes(length, seed):
    """Independent finite BF16 norm weights; every exponent is in 120..125."""
    return b"".join(
        ((int((index + seed) % 5 == 0) << 15)
         | ((120 + ((index // 32 + seed) % 6)) << 7)
         | ((29 * index + 17 * seed) % 128)).to_bytes(2, "little")
        for index in range(length))


def attention_data(name, dtype, nbytes):
    """Byte generator shared by the fixture builder and the independent oracle."""
    for short in SEEDS:
        if name == f"{PREFIX}.{short}.weight":
            data = weight_bytes(short)
            assert len(data) == nbytes
            return data
        if name == f"{PREFIX}.{short}.scale":
            data = scale_bytes(short)
            assert len(data) == nbytes
            return data
    for short, length, seed in (("q_norm", R, 2), ("kv_norm", L, 7)):
        if name == f"{PREFIX}.{short}.weight":
            data = norm_bytes(length, seed)
            assert len(data) == nbytes
            return data
    return bytes(nbytes)


def raw_offsets(checkpoint, name):
    """Independent index and shard-header parse: (path, absolute offset, length, dtype, shape)."""
    index = json.loads(
        (Path(checkpoint) / "model.safetensors.index.json").read_text())
    shard = Path(checkpoint) / index["weight_map"][name]
    blob = shard.read_bytes()
    header_length = int.from_bytes(blob[:8], "little")
    entry = json.loads(blob[8:8 + header_length])[name]
    begin, end = entry["data_offsets"]
    return (str(shard.absolute()), 8 + header_length + begin, end - begin,
            entry["dtype"], tuple(entry["shape"]))


def expected_payload(name):
    _, _, length, dtype, _ = raw_offsets_at(name)
    return attention_data(name, dtype, length)


_LAYOUT = {}


def raw_offsets_at(name):
    return raw_offsets(_LAYOUT["checkpoint"], name)


def make_odd_absolute_offset(checkpoint, name):
    """Pad one shard header by one byte and return the new absolute norm offset."""
    path, offset, _, dtype, shape = raw_offsets(checkpoint, name)
    if offset % 2 == 0:
        blob = Path(path).read_bytes()
        header_length = int.from_bytes(blob[:8], "little")
        padded = (struct.pack("<Q", header_length + 1)
                  + blob[8:8 + header_length] + b" " + blob[8 + header_length:])
        Path(path).write_bytes(padded)
    _, offset, _, dtype, shape = raw_offsets(checkpoint, name)
    assert offset % 2 == 1, offset
    return path, offset, dtype, shape


def mutate_header_tensor_name(checkpoint, name):
    """Same-length header edit: rename one tensor key in place."""
    path, _, _, _, _ = raw_offsets(checkpoint, name)
    blob = Path(path).read_bytes()
    header_length = int.from_bytes(blob[:8], "little")
    needle = name.encode()
    assert needle in blob[8:8 + header_length]
    replacement = (name[:-6] + "xeight").encode()
    assert len(replacement) == len(needle)
    header = blob[8:8 + header_length].replace(needle, replacement, 1)
    Path(path).write_bytes(blob[:8] + header + blob[8 + header_length:])


def encode_response(values):
    """Canonical executor response for parser tests; values maps field -> token list."""
    parts = []
    for name, digits in ap.RESPONSE_WIDTHS.items():
        tokens = " ".join(format(value, f"0{digits}x") for value in values[name])
        parts.append(f"{name}={tokens}")
    return "ok ; " + " ; ".join(parts)


def suite_exit(result):
    return int(not result.wasSuccessful() or bool(result.skipped))


class AttentionProjectionCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def checkpoint(self, name="fixture", cfg=CFG, data=attention_data, mutate=None):
        checkpoint, reference = build_checkpoint(self.root / name, cfg=cfg, n_shards=4,
                                                 data=data, mutate=mutate)
        _LAYOUT["checkpoint"] = checkpoint
        _LAYOUT["reference"] = reference
        return Path(checkpoint), Path(reference)

    def snapshot(self):
        checkpoint, reference = self.checkpoint()
        return (ap.bounded.inspect_checkpoint(checkpoint, reference), checkpoint, reference)

    def assert_error(self, code, function, *args, **kwargs):
        with self.assertRaises(ap.ConsumptionError) as caught:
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
        executables = [EXE] * 2 if executables is None else executables
        return ap.run(checkpoint, executables, reference, shape=SHAPE, test_shape=True)

    # ----- fixed public shape and independent binding ----------------------------

    def test_public_shape_constant_and_default_request_are_fixed(self):
        self.assertEqual(ap.MODEL_SHAPE, (5120, 1280, 64, 512))
        self.assertEqual(ap.MODEL_SHAPE[2] * ap.MODEL_SHAPE[3], 32768)
        layout = ap.expected_layout(ap.MODEL_SHAPE)
        self.assertEqual(tuple(layout), ap.TENSOR_ORDER)
        self.assertEqual(layout[f"{PREFIX}.wq_b.weight"][1], (32768, 1280))
        self.assertEqual(layout[f"{PREFIX}.wkv.weight"][1], (512, 5120))

        entries = {name: mock.Mock(dtype=("BF16" if name.endswith("_norm.weight")
                                         else "F8_E4M3" if name.endswith(".weight")
                                         else "F8_E8M0"))
                   for name in ap.TENSOR_ORDER}
        snapshot = mock.Mock(tensors={name: (None, entry) for name, entry in entries.items()})
        descriptors = [ap.Tensor(name, "/tmp/ckpt", 0, 1) for name in ap.TENSOR_ORDER]
        request, _ = ap.build_request(snapshot, (0,) * ap.MODEL_SHAPE[0], descriptors)
        self.assertTrue(request.startswith("head trace=1 test=0\n"))
        self.assertNotIn("head d=", request)
        self.assertEqual(len(ap.input_case(ap.MODEL_SHAPE[0])[ap.INPUT_RECIPE["case"]]),
                         ap.MODEL_SHAPE[0])

    def test_descriptors_dtypes_payloads_reads_and_actual_bf16_norms(self):
        checkpoint, reference = self.checkpoint(name="fixture with spaces")
        snapshot = ap.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = ap.tensor_descriptors(snapshot, SHAPE)
        self.assertEqual(len(descriptors), 8)
        self.assertEqual(ap.verify_descriptors(snapshot, descriptors), 8)
        for tensor in descriptors:
            path, offset, length, dtype, shape = raw_offsets(checkpoint, tensor.name)
            self.assertEqual((tensor.path, tensor.offset, tensor.length),
                             (path, offset, length), tensor.name)
            expected = ap.expected_layout(SHAPE)[tensor.name]
            self.assertEqual(dtype, ap.bounded.inv.STORAGE_OF_RUNTIME[expected[0]])
            self.assertEqual(shape, expected[1])

        payloads = ap.read_payload(snapshot, SHAPE)
        self.assertEqual(len(payloads.reads), 8)
        for read in payloads.reads:
            path, offset, length, dtype, _ = raw_offsets(checkpoint, read["tensor"])
            self.assertEqual((read["shard"], read["offset"], read["length"], read["dtype"]),
                             (path, offset, length, dtype), read["tensor"])
            self.assertEqual(read["sha256"],
                             hashlib.sha256(expected_payload(read["tensor"])).hexdigest())
        for short in SEEDS:
            payload = payloads.matrices[short]
            self.assertEqual((payload.n, payload.k), WEIGHT_SHAPES[short])
            self.assertEqual(payload.w_codes, weight_bytes(short))
            self.assertEqual(payload.scale_b, scale_bytes(short))
            self.assertEqual(payload.reads, tuple(read for read in payloads.reads
                                                  if read["tensor"].startswith(
                                                      f"{PREFIX}.{short}.")))
        self.assertEqual(payloads.q_norm,
                         tuple(int.from_bytes(norm_bytes(R, 2)[index:index + 2], "little")
                               for index in range(0, R * 2, 2)))
        self.assertEqual(payloads.kv_norm,
                         tuple(int.from_bytes(norm_bytes(L, 7)[index:index + 2], "little")
                               for index in range(0, L * 2, 2)))
        self.assertEqual(payloads.storage[f"{PREFIX}.q_norm.weight"], "BF16")
        self.assertEqual(payloads.storage[f"{PREFIX}.kv_norm.weight"], "BF16")
        self.assertEqual(payloads.storage[f"{PREFIX}.wq_a.weight"], "F8_E4M3")
        self.assertEqual(payloads.storage[f"{PREFIX}.wq_a.scale"], "F8_E8M0")

    def test_read_intervals_cover_late_rows_and_independent_hashes(self):
        checkpoint, reference = self.checkpoint()
        snapshot = ap.bounded.inspect_checkpoint(checkpoint, reference)
        payloads = ap.read_payload(snapshot, SHAPE)
        # The full-payload reads must include the final weight row/scale band of each
        # matrix, not just an early prefix.
        for short in SEEDS:
            n, k = WEIGHT_SHAPES[short]
            weight = payloads.matrices[short].w_codes
            self.assertEqual(weight[(n - 1) * k:],
                             weight_bytes(short)[(n - 1) * k:])
            self.assertNotEqual(weight[:k], weight[(n - 1) * k:])
        self.assertEqual(payloads.reads[-1]["tensor"], f"{PREFIX}.kv_norm.weight")

    def test_shape_and_read_failures_are_strict(self):
        snapshot, _, _ = self.snapshot()
        self.assert_error("structure", ap._dimensions, snapshot, (64, 64, A, L))
        self.assert_error("structure", ap.expected_layout, (64, 48, A, L))
        self.assert_error("structure", ap.expected_layout, (64, R, 0, L))
        self.assert_error("structure", ap.expected_layout, (True, R, A, L))

        checkpoint, reference = self.checkpoint()
        snapshot = ap.bounded.inspect_checkpoint(checkpoint, reference)
        target_path, target, _, _, _ = raw_offsets(checkpoint, f"{PREFIX}.kv_norm.weight")
        real = os.pread

        def target_fd(fd):
            return os.readlink(f"/proc/self/fd/{fd}") == target_path

        def short(fd, count, position):
            if target_fd(fd) and position == target:
                return b""
            return real(fd, count, position)

        def failing(fd, count, position):
            if target_fd(fd) and position == target:
                raise OSError("injected read failure")
            return real(fd, count, position)

        with mock.patch.object(ap.os, "pread", side_effect=short):
            error = self.assert_error("short_read", ap.read_payload, snapshot, SHAPE)
        self.assertIn("kv_norm", error.detail)
        with mock.patch.object(ap.os, "pread", side_effect=failing):
            self.assert_error("io", ap.read_payload, snapshot, SHAPE)

    # ----- oracle reuse and production parity -----------------------------------

    def test_one_trace_oracle_reused_by_plain_trace_and_every_executor(self):
        checkpoint, reference = self.checkpoint()
        real = ap.ref_attention._evaluate
        calls = []

        def traced(*args, **kwargs):
            calls.append(kwargs.get("shape"))
            return real(*args, **kwargs)

        with mock.patch.object(ap.ref_attention, "_evaluate", side_effect=traced):
            report = self.run_tool(checkpoint, reference, [EXE, EXE])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], SHAPE)
        self.assertTrue(report["pass"])
        self.assertEqual((report["plan"], report["decision"]), ("P0038", "D0030"))
        self.assertEqual(report["oracle"]["calls"], 1)
        self.assertEqual(len(report["executors"]), 2)
        self.assertGreater(report["comparisons"]["total"], 0)
        expected_stages = {
            "q", "kv", "trace_q", "trace_kv", "q_a_codes", "q_a_scales", "q_a_bf16",
            "qr_bf16", "q_b_codes", "q_b_scales", "kv_codes", "kv_scales",
            "kv_projected_bf16", "q_vs_trace_q", "kv_vs_trace_kv",
        }
        for record in report["executors"]:
            self.assertEqual(len(record["cases"]), 1)
            case = record["cases"][0]
            self.assertTrue(case["pass"])
            self.assertEqual(set(case["stages"]), expected_stages)
            for stage in case["stages"].values():
                self.assertTrue(stage["pass"])
                self.assertGreater(stage["elements"], 0)
                self.assertEqual(len(stage["expected_sha256"]), 64)
                self.assertEqual(len(stage["actual_sha256"]), 64)
            self.assertEqual(case["stages"]["q"]["expected_sha256"],
                             case["stages"]["trace_q"]["expected_sha256"])
            self.assertEqual(case["stages"]["q"]["actual_sha256"],
                             case["stages"]["trace_q"]["actual_sha256"])
            self.assertEqual(case["stages"]["kv"]["actual_sha256"],
                             case["stages"]["trace_kv"]["actual_sha256"])
            lengths = {"q": Q_ROWS, "kv": L, "q_a_codes": D, "q_a_scales": D // 32,
                       "q_a_bf16": R, "qr_bf16": R, "q_b_codes": R,
                       "q_b_scales": R // 32, "kv_codes": D, "kv_scales": D // 32,
                       "kv_projected_bf16": L, "trace_q": Q_ROWS, "trace_kv": L}
            for name, length in lengths.items():
                self.assertEqual(case["stages"][name]["elements"], length, name)
        self.assertEqual(len(report["inputs"]), 1)

    def test_small_shape_switch_is_explicit_and_private(self):
        checkpoint, reference = self.checkpoint()
        snapshot = ap.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = ap.tensor_descriptors(snapshot, SHAPE)
        bits = ap.input_case(D)["mixed"]
        request, _ = ap.build_request(snapshot, bits, descriptors, shape=SHAPE,
                                      test_shape=True)
        self.assertTrue(request.startswith(
            f"head d={D} r={R} a={A} l={L} trace=1 test=1\n"))
        default_request, _ = ap.build_request(snapshot, (0,) * ap.MODEL_SHAPE[0],
                                              descriptors)
        self.assertTrue(default_request.startswith("head trace=1 test=0\n"))
        # The private switch selects the same-core small entry, not the public
        # fixed-shape reference entry.
        with mock.patch.object(ap, "ref_trace_attention_projection",
                               side_effect=AssertionError("public reference selected")):
            report = self.run_tool(checkpoint, reference, [EXE])
        self.assertTrue(report["pass"])

    def test_report_contains_source_executor_input_payload_and_snapshot_identity(self):
        checkpoint, reference = self.checkpoint()
        report = self.run_tool(checkpoint, reference, [EXE])
        self.assertTrue(report["pass"])
        self.assertTrue(report["git_sha"])
        self.assertIn("version", report)
        self.assertIn("dirty", report)
        window = report["evidence_window"]
        self.assertTrue(window["stable"])
        self.assertEqual(window["start"], window["end"])
        self.assertEqual(window["start"]["checkpoint"]["revision"], checkpoint.resolve().name)
        self.assertEqual(window["start"]["checkpoint"]["index"]["sha256"],
                         hashlib.sha256((checkpoint / "model.safetensors.index.json")
                                        .read_bytes()).hexdigest())
        self.assertTrue(window["start"]["checkpoint"]["shards"])
        self.assertTrue(all(shard["header_length"] > 0 and len(shard["header_sha256"]) == 64
                            for shard in window["start"]["checkpoint"]["shards"]))
        self.assertEqual(len(window["start"]["checkpoint"]["reference"]["configs"]), 2)
        self.assertEqual(window["start"]["modules"], ap.IMPORT_MODULE_IDENTITIES)
        self.assertIn("proves", window)
        self.assertIn("does not prove bytecode equivalence", window["proves"])
        source_paths = {source["relative"]: source for source in report["sources"]}
        self.assertEqual(source_paths["tools/ckpt_attention_projection.py"]["sha256"],
                         hashlib.sha256(Path(ap.__file__).read_bytes()).hexdigest())
        for required in ("ref/act_quant.py", "ref/fp8_compute.py", "ref/mhc.py",
                         "ref/formats.py", "ref/expert.py", "ref/router.py",
                         "src/quant/fp8_linear.cpp", "src/quant/fp8_compute.cpp",
                         "src/quant/act_quant.cpp", "include/df/quant/fp8_linear.h",
                         "tools/ckpt_inventory.py", "tools/ckpt_expert.py"):
            self.assertIn(required, source_paths)
        self.assertFalse(any(source.get("role") == "executor"
                             for source in report["sources"]))
        executor = report["executors"][0]
        self.assertEqual(executor["path"], EXE)
        self.assertEqual(executor["sha256"], ap.bounded._file_sha256(EXE))
        self.assertEqual(report["binaries"][0]["sha256"], ap.bounded._file_sha256(EXE))
        self.assertEqual(len(report["inputs"]), 1)
        bits = ap.input_case(D)["mixed"]
        self.assertEqual(report["inputs"][0]["sha256"],
                         hashlib.sha256(ap._codes_bytes(bits, 2)).hexdigest())
        self.assertEqual(report["inputs_recipe"]["case"], "mixed")
        for short in SEEDS:
            self.assertEqual(report["matrices"][short]["payloads"]["w_codes"]["sha256"],
                             hashlib.sha256(weight_bytes(short)).hexdigest())
            self.assertEqual(report["matrices"][short]["payloads"]["scale_b"]["sha256"],
                             hashlib.sha256(scale_bytes(short)).hexdigest())
        self.assertEqual(report["norms"]["q_norm"]["storage"], "BF16")
        self.assertEqual(report["norms"]["kv_norm"]["storage"], "BF16")
        self.assertEqual(report["mapping"]["oracle_pread_bytes"],
                         report["mapping"]["bound_tensor_bytes"])
        self.assertEqual(len(report["mapping"]["read_intervals"]), 8)
        self.assertTrue(all(read["offset"] >= 8 for read in
                            report["mapping"]["read_intervals"]))
        self.assertGreater(len({read["shard"] for read in
                                report["mapping"]["read_intervals"]}), 1)

    # ----- strict dtype/shape/missing and oracle rejection -----------------------

    def test_dtype_shape_missing_and_layout_are_rejected_before_numeric_work(self):
        target = f"{PREFIX}.wq_a.weight"

        def retype(tensors):
            for tensor in tensors:
                if tensor[0] == target:
                    tensor[1] = "F32"
                    tensor[3] = bytes(math.prod(tensor[2]) * 4)
            return tensors

        checkpoint, reference = self.checkpoint(name="dtype", mutate=retype)
        self.assert_error("dtype", ap.bounded.inspect_checkpoint, checkpoint, reference)

        target = f"{PREFIX}.wq_b.weight"

        def reshape(tensors):
            for tensor in tensors:
                if tensor[0] == target:
                    tensor[2] = (R, Q_ROWS)  # same product, wrong axis order
            return tensors

        checkpoint, reference = self.checkpoint(name="shape", mutate=reshape)
        self.assert_error("shape", ap.bounded.inspect_checkpoint, checkpoint, reference)

        def drop(tensors):
            return [tensor for tensor in tensors if tensor[0] != f"{PREFIX}.kv_norm.weight"]

        checkpoint, reference = self.checkpoint(name="missing", mutate=drop)
        self.assert_error("missing", ap.bounded.inspect_checkpoint, checkpoint, reference)

        checkpoint, reference = self.checkpoint(name="layout")
        snapshot = ap.bounded.inspect_checkpoint(checkpoint, reference)
        self.assert_error("structure", ap._dimensions, snapshot, (D, R + 32, A, L))

    def test_nan_weight_and_scale_are_rejected_by_the_oracle(self):
        for label, target, code in (("weight", f"{PREFIX}.wq_a.weight", 0x7F),
                                    ("scale", f"{PREFIX}.wq_b.scale", 0xFF)):
            with self.subTest(target=target):
                def corrupt(name, dtype, nbytes):
                    data = bytearray(attention_data(name, dtype, nbytes))
                    if name == target and data:
                        data[0] = code
                    return bytes(data)

                checkpoint, reference = self.checkpoint(name=f"nan-{label}", data=corrupt)
                snapshot = ap.bounded.inspect_checkpoint(checkpoint, reference)
                payloads = ap.read_payload(snapshot, SHAPE)
                self.assert_error("oracle", ap.oracle_cases, payloads,
                                  ap.input_case(D), shape=SHAPE, test_shape=True)

    def test_comparator_is_bitwise_for_finite_inf_and_signed_zero_and_classifies_nan(self):
        self.assertEqual(ap.values_equal([0x3F80], [0x3F80], 16, "x"), 1)
        self.assertEqual(ap.values_equal([0x7F80], [0x7F80], 16, "x"), 1)
        self.assert_error("mismatch", ap.values_equal, [0x0000], [0x8000], 16, "x")
        self.assertEqual(ap.values_equal([0x7FC0], [0x7FC1], 16, "x"), 1)
        self.assert_error("mismatch", ap.values_equal, [0x7FC0], [0x7F80], 16, "x")
        self.assert_error("mismatch", ap.values_equal, [0x7F], [0x7E], 8, "x")
        self.assert_error("protocol", ap.values_equal, [0], [1 << 16], 16, "x")
        self.assert_error("mismatch", ap.values_equal, [0], [0, 1], 16, "x")

    def test_response_parser_requires_exact_ok_and_all_thirteen_canonical_fields(self):
        self.assertEqual(len(ap.RESPONSE_WIDTHS), 13)
        values = {name: [0x3F80 if digits == 4 else 0x38]
                  for name, digits in ap.RESPONSE_WIDTHS.items()}
        text = encode_response(values)
        parsed = ap.parse_response(text, "canonical")
        self.assertEqual(set(parsed), set(ap.RESPONSE_WIDTHS))
        for name, digits in ap.RESPONSE_WIDTHS.items():
            self.assertLess(max(parsed[name]), 1 << (4 * digits), name)
        more = {name: ([0x3F80, 0x3C00] if digits == 4 else [0x38, 0x00])
                for name, digits in ap.RESPONSE_WIDTHS.items()}
        self.assertEqual(len(ap.parse_response(encode_response(more), "multi")["q"]), 2)

        chunks = text.split(" ; ")
        mutations = (
            ("okay-prefix", "okay" + text[2:]),
            ("no-ok", text[len("ok ; "):]),
            ("ok-only", "ok"),
            ("ok-space", "ok "),
            ("missing-field", " ; ".join(chunks[:-1])),
            ("extra-field", text + " ; extra=00"),
            ("duplicate-field", text + " ; q=3f80"),
            ("missing-equals", text.replace("q=3f80", "q 3f80", 1)),
            ("double-equals", text.replace("q=3f80", "q=3f80=3f80", 1)),
            ("uppercase-hex", text.replace("q=3f80", "q=3F80", 1)),
            ("overwide-bf16", text.replace("q=3f80", "q=003f80", 1)),
            ("overwide-code", text.replace("q_a_codes=38", "q_a_codes=0038", 1)),
            ("undersized-code", text.replace("q_a_codes=38", "q_a_codes=3", 1)),
            ("empty-value", text.replace("q=3f80", "q=", 1)),
            ("double-space", text.replace("q=3f80", "q=3f80  ", 1)),
            ("tab-separator", text.replace("q=3f80", "q=\t3f80", 1)),
            ("unknown-field", text.replace("q=3f80", "bogus=3f80", 1)),
            ("noncanonical-space", text.replace("q=3f80", " q=3f80", 1)),
        )
        for label, mutated in mutations:
            with self.subTest(case=label):
                self.assert_error("protocol", ap.parse_response, mutated, label)

    def test_source_manifest_covers_numeric_and_loader_closure_and_import_identity(self):
        sources = ap._source_files()
        by_relative = {source["relative"]: source for source in sources}
        for required in (
                "ref/act_quant.py", "ref/compute.py", "ref/fp8_compute.py", "ref/mhc.py",
                "ref/formats.py", "ref/expert.py", "ref/router.py",
                "ref/shared_expert.py",
                "src/quant/fp8_linear.cpp", "src/quant/fp8_linear_detail.h",
                "src/quant/fp8_compute.cpp", "src/quant/act_quant.cpp",
                "src/quant/compute.cpp", "src/quant/detail.h", "src/quant/codec.cpp",
                "src/quant/dequant.cpp", "src/core/router_fixed.h",
                "src/core/attention_projection.cpp", "src/core/attention_projection_detail.h",
                "src/core/mhc.cpp", "src/core/mhc_math.cpp",
                "include/df/quant/fp8_linear.h", "include/df/core/attention_projection.h",
                "tools/ckpt_inventory.py", "tools/ckpt_expert.py",
                "tests/core/attention_projection_ckpt_exec.cpp",
                "tests/core/ckpt_exec_support.h", "VERSION"):
            self.assertIn(required, by_relative)
        self.assertEqual(ap._DISK_BEFORE_IMPORT, ap._DISK_AFTER_IMPORT)
        self.assertEqual(ap._PRELOADED_REQUIRED_MODULES, [])
        self.assertEqual(set(ap.IMPORT_SOURCE_FINGERPRINTS), set(
            str((ap.ROOT / relative).resolve()) for relative in ap.SOURCE_CLOSURE))
        compute_identity = ap.IMPORT_MODULE_IDENTITIES["ref.compute"]
        self.assertEqual(compute_identity["origin"],
                         str(Path(ap.ref_compute.__file__).resolve()))
        self.assertEqual(compute_identity["source_sha256"],
                         ap.IMPORT_SOURCE_FINGERPRINTS[compute_identity["origin"]])
        self.assertFalse(compute_identity["preloaded_before_import"])
        self.assertNotIn("loaded_code_objects", compute_identity)
        for source in sources:
            self.assertEqual(len(source["sha256"]), 64)
            self.assertNotIn("role", source)
        with mock.patch.object(ap, "SOURCE_CLOSURE",
                               ap.SOURCE_CLOSURE + ("missing/source.py",)):
            self.assert_error("io", ap._source_files)
        key = str(Path(ap.ref_compute.__file__).resolve())
        with mock.patch.dict(ap.IMPORT_SOURCE_FINGERPRINTS, {key: "0" * 64}):
            self.assert_error("identity", ap._source_files)

    def test_preloaded_required_module_is_rejected_in_a_fresh_process(self):
        for module in ("ref.mhc", "tools.ckpt_inventory"):
            with self.subTest(module=module):
                script = f"import {module}\nimport tools.ckpt_attention_projection\n"
                proc = subprocess.run([sys.executable, "-c", script], cwd=ap.ROOT,
                                      capture_output=True, text=True, timeout=120)
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("fresh process", proc.stderr)
                self.assertIn(module, proc.stderr)

    def test_same_length_header_edit_after_inspect_fails_reinspection(self):
        checkpoint, reference = self.checkpoint()
        real = ap._evidence_identity
        fired = [False]

        def start_with_header_edit(snapshot, descriptors, executables,
                                   reference=ap.inv.DEFAULT_REFERENCE):
            if not fired[0]:
                fired[0] = True
                mutate_header_tensor_name(checkpoint, f"{PREFIX}.q_norm.weight")
            return real(snapshot, descriptors, executables, reference)

        with mock.patch.object(ap, "_evidence_identity",
                               side_effect=start_with_header_edit):
            with self.assertRaises(ap.ConsumptionError) as caught:
                self.run_tool(checkpoint, reference, [EXE])
        self.assertIn(caught.exception.code,
                      ("identity", "missing", "unexpected", "structure", "shape",
                       "index_extra_tensor", "index_missing_tensor", "index_wrong_shard"))

    def test_evidence_window_detects_pre_post_drift_and_bounds_header_fingerprints(self):
        checkpoint, reference = self.checkpoint()
        with mock.patch.object(ap, "_evidence_identity",
                               side_effect=[{"window": "start"}, {"window": "end"}]):
            self.assert_error("identity", self.run_tool, checkpoint, reference, [EXE])

        checkpoint, reference = self.checkpoint(name="header-identity")
        snapshot = ap.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = ap.tensor_descriptors(snapshot, SHAPE)
        first = ap._evidence_identity(snapshot, descriptors, [EXE])
        self.assertEqual(first, ap._evidence_identity(snapshot, descriptors, [EXE]))
        self.assertEqual({Path(shard["path"]) for shard in first["checkpoint"]["shards"]},
                         {Path(tensor.path) for tensor in descriptors})
        self.assertTrue(all(shard["header_length"] <= ap.inv.MAX_HEADER_BYTES
                            for shard in first["checkpoint"]["shards"]))
        path = Path(first["checkpoint"]["shards"][0]["path"])
        blob = path.read_bytes()
        header_length = int.from_bytes(blob[:8], "little")
        path.write_bytes(struct.pack("<Q", header_length + 1) + blob[8:8 + header_length]
                         + b" " + blob[8 + header_length:])
        self.assertNotEqual(first, ap._evidence_identity(snapshot, descriptors, [EXE]))

    def test_odd_absolute_norm_offsets_are_copied_into_aligned_storage(self):
        checkpoint, reference = self.checkpoint(name="odd-norms")
        for name in (f"{PREFIX}.q_norm.weight", f"{PREFIX}.kv_norm.weight"):
            make_odd_absolute_offset(checkpoint, name)
            self.assertEqual(raw_offsets(checkpoint, name)[1] % 2, 1)
        snapshot = ap.bounded.inspect_checkpoint(checkpoint, reference)
        payloads = ap.read_payload(snapshot, SHAPE)
        for name, values in ((f"{PREFIX}.q_norm.weight", payloads.q_norm),
                             (f"{PREFIX}.kv_norm.weight", payloads.kv_norm)):
            raw = expected_payload(name)
            self.assertEqual(values,
                             tuple(int.from_bytes(raw[index:index + 2], "little")
                                   for index in range(0, len(raw), 2)))
        self.assertTrue(self.run_tool(checkpoint, reference, [EXE])["pass"])

    # ----- executor protocol and failure behaviour -------------------------------

    def test_executor_accepts_valid_request_and_classifies_mapping_and_preflight(self):
        checkpoint, reference = self.checkpoint()
        snapshot = ap.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = ap.tensor_descriptors(snapshot, SHAPE)
        bits = ap.input_case(D)["mixed"]

        def run(descriptors):
            request, _ = ap.build_request(snapshot, bits, descriptors, shape=SHAPE,
                                          test_shape=True)
            return subprocess.run([EXE], input=request, capture_output=True, text=True,
                                  timeout=600)

        good = run(descriptors)
        self.assertEqual(good.returncode, 0, good.stderr)
        fields = ap.parse_response(good.stdout.strip(), "good")
        self.assertEqual(len(fields["q"]), Q_ROWS)
        self.assertEqual(len(fields["kv"]), L)

        target = f"{PREFIX}.wq_a.weight"
        short = [ap.Tensor(t.name, t.path, t.offset, t.length - 1)
                 if t.name == target else t for t in descriptors]
        proc = run(short)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assert_error("invalid_argument", ap.parse_response, proc.stdout.strip(), "short")

        outside = [ap.Tensor(t.name, t.path, 1 << 40, t.length)
                   if t.name == target else t for t in descriptors]
        proc = run(outside)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assert_error("map", ap.parse_response, proc.stdout.strip(), "outside")

        missing = [ap.Tensor(t.name, "/no/such/file", t.offset, t.length)
                   if t.name == target else t for t in descriptors]
        proc = run(missing)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assert_error("io", ap.parse_response, proc.stdout.strip(), "missing")

    def test_executor_rejects_fixed_shape_mismatch_and_malformed_requests(self):
        checkpoint, reference = self.checkpoint()
        snapshot = ap.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = ap.tensor_descriptors(snapshot, SHAPE)
        request, _ = ap.build_request(snapshot, ap.input_case(D)["mixed"],
                                      descriptors, shape=SHAPE, test_shape=True)
        bad_shape = request.replace(f"head d={D}", f"head d={D} ").replace(
            f"test=1", "test=0")
        proc = subprocess.run([EXE], input=bad_shape, capture_output=True, text=True,
                              timeout=600)
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("ok", proc.stdout)

        for line in (request.splitlines()[0].replace("head", "bogus head", 1),
                     "head trace=1 test=1\n",
                     request.replace("trace=1", "trace=0", 1)):
            proc = subprocess.run([EXE], input=line + "\n", capture_output=True, text=True,
                                  timeout=600)
            self.assertNotEqual(proc.returncode, 0, proc.stdout)

    def test_executor_requires_single_exact_trace_and_test_flags(self):
        checkpoint, reference = self.checkpoint()
        snapshot = ap.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = ap.tensor_descriptors(snapshot, SHAPE)
        request, _ = ap.build_request(snapshot, ap.input_case(D)["mixed"],
                                      descriptors, shape=SHAPE, test_shape=True)
        lines = request.splitlines()
        head = lines[0]
        variants = (
            head.replace("trace=1", "trace=2"),
            head.replace("test=1", "test=2"),
            head.replace("trace=1", "trace=1 trace=0"),
            head.replace("test=1", "test=1 test=0"),
            head.replace("trace=1", "trace=01"),
            head.replace("test=1", "test=01"),
            head.replace(" trace=1", ""),
            head.replace(" test=1", ""),
        )
        for bad_head in variants:
            with self.subTest(head=bad_head):
                mutated = "\n".join([bad_head] + lines[1:]) + "\n"
                proc = subprocess.run([EXE], input=mutated, capture_output=True,
                                      text=True, timeout=600)
                self.assertNotEqual(proc.returncode, 0, proc.stdout)
                self.assertNotIn("ok", proc.stdout)

    def test_run_and_cli_fail_closed_on_executor_or_weight_faults(self):
        checkpoint, reference = self.checkpoint()
        faults = {
            "exit": ("exit 3\n", "executor"),
            "garbage": ("printf 'garbage\\n'\n", "protocol"),
            "two": ("printf 'ok\\nok\\n'\n", "protocol"),
            "reject": ("printf 'err kind=invalid_argument\\n'\n", "invalid_argument"),
        }
        for label, (body, code) in faults.items():
            with self.subTest(fault=label):
                self.assert_error(code, ap.run, checkpoint,
                                  [self.fake_executable(label, body)], reference,
                                  shape=SHAPE, test_shape=True)
        self.assert_error("io", ap.run, checkpoint, [self.root / "missing"], reference,
                          shape=SHAPE, test_shape=True)

        def drop(tensors):
            return [tensor for tensor in tensors if tensor[0] != f"{PREFIX}.wq_b.scale"]

        missing, reference = self.checkpoint(name="missing-weight", mutate=drop)
        proc = subprocess.run([sys.executable, str(TOOL), str(missing),
                               "--exe", EXE, "--reference", str(reference)],
                              capture_output=True, text=True, timeout=600)
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("RESULT FAIL", proc.stderr)
        self.assertNotIn("skip", (proc.stdout + proc.stderr).lower())

    def test_cli_json_is_exclusive_outside_the_checkpoint(self):
        checkpoint, reference = self.checkpoint()
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in checkpoint.iterdir() if path.is_file()}
        output = self.root / "report.json"
        real_run = ap.run

        def synthetic_run(checkpoint, executables, reference=ap.inv.DEFAULT_REFERENCE, *,
                          shape=None, test_shape=False):
            return real_run(checkpoint, executables, reference, shape=SHAPE,
                            test_shape=True)

        with mock.patch.object(ap, "MODEL_SHAPE", SHAPE), \
                mock.patch.object(ap, "run", side_effect=synthetic_run):
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = ap.main([str(checkpoint), "--exe", EXE, "--reference", str(reference),
                                "--json", str(output)])
        self.assertEqual(code, 0, stderr.getvalue())
        report = json.loads(output.read_text())
        self.assertTrue(report["pass"])
        self.assertEqual(report["command"][-2:], ["--json", str(output)])
        self.assertEqual(before, {path: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in before})
        existing = self.root / "existing.json"
        existing.write_text("keep")
        with mock.patch.object(ap, "MODEL_SHAPE", SHAPE), \
                mock.patch.object(ap, "run", side_effect=synthetic_run):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                for target in (existing, checkpoint / "report.json"):
                    self.assertNotEqual(
                        ap.main([str(checkpoint), "--exe", EXE, "--reference", str(reference),
                                 "--json", str(target)]), 0)
        self.assertEqual(existing.read_text(), "keep")
        self.assertFalse((checkpoint / "report.json").exists())


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--exe", required=True, type=Path)
    args = parser.parse_args(argv)
    EXE = str(args.exe.absolute())
    if not os.path.isfile(EXE):
        print(f"missing executor: {EXE}", file=sys.stderr)
        return 1
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        AttentionProjectionCheckpointTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return suite_exit(result)


if __name__ == "__main__":
    sys.exit(main())
