#!/usr/bin/env python3
"""P0033 synthetic shared-expert checkpoint reads, parity, reports and failures.

The synthetic checkpoint is built with an independent byte generator and its
safetensors layout is re-parsed here, so every expected read interval, byte
fingerprint and matrix pairing is derived in this file, never from the reader
under test. Weights are non-square H-by-D / D-by-H with a 3/2-band E8M0 grid and
codes that exclude the NaN patterns. Artificial finite BF16 inputs drive the
existing production entries; this validates the CPU contract, not model quality.
Run: python3 tests/tools/test_ckpt_shared_expert.py --exe <df_quant_exec>
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
from tools import ckpt_shared_expert as se
from test_ckpt_inventory import TINY, build_checkpoint, write_shard
import test_shared_expert as fixtures

bounded = se.bounded
EXE = None
TOOL = ROOT / "tools/ckpt_shared_expert.py"
PREFIX = "layers.0.ffn.shared_experts"
BLOCK = se.inv.FP8_BLOCK
LAYOUT = {"w1": (96, 64), "w3": (96, 64), "w2": (64, 96)}
SEED = {"w1": 0, "w2": 3, "w3": 6}
FP8_CODES = (0x00, 0x20, 0x28, 0x30, 0x38, 0x40, 0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xC0)


def weight_row(short, index):
    """Independent full E4M3FN weight row, distinct per row index."""
    _, k = LAYOUT[short]
    seed = SEED[short]
    return bytes(FP8_CODES[(seed + 5 * index + 3 * col + col // 11) % len(FP8_CODES)]
                 for col in range(k))


def scale_band(short, band):
    """Independent E8M0 scale row shared by the 32 weight rows of one band."""
    _, k = LAYOUT[short]
    seed = SEED[short]
    return bytes(0x7A + (seed + 3 * band + col) % 4 for col in range(k // BLOCK))


def matrix_bytes(short, part):
    """Concatenated full payload bytes: every weight row (0) or distinct scale band (1)."""
    n, _ = LAYOUT[short]
    if part == 0:
        return b"".join(weight_row(short, index) for index in range(n))
    return b"".join(scale_band(short, band) for band in range(n // BLOCK))


def checkpoint_data(name, dtype, length):
    for short in LAYOUT:
        for part, suffix in enumerate(("weight", "scale")):
            if name == f"{PREFIX}.{short}.{suffix}":
                result = matrix_bytes(short, part)
                assert len(result) == length, (name, len(result), length)
                return result
    return bytes(length)


def raw_offsets(checkpoint, name):
    """Independent 8-byte length + header JSON + index parse: (path, data_start, begin)."""
    index = json.loads((Path(checkpoint) / "model.safetensors.index.json").read_text())
    shard = Path(checkpoint) / index["weight_map"][name]
    blob = shard.read_bytes()
    length = int.from_bytes(blob[:8], "little")
    begin, _ = json.loads(blob[8:8 + length])[name]["data_offsets"]
    return str(shard.absolute()), 8 + length, begin


def raw_bytes(checkpoint, name, offset, length):
    path, _, _ = raw_offsets(checkpoint, name)
    with open(path, "rb") as handle:
        handle.seek(offset)
        return handle.read(length)


def expected_reads(checkpoint, short):
    """Exact absolute (path, length, offset) sequence derived only from the fixture bytes."""
    n, k = LAYOUT[short]
    weight_path, weight_base, weight_begin = raw_offsets(checkpoint, f"{PREFIX}.{short}.weight")
    scale_path, scale_base, scale_begin = raw_offsets(checkpoint, f"{PREFIX}.{short}.scale")
    calls = []
    for index in range(n):
        calls.append((weight_path, k, weight_base + weight_begin + index * k))
        band = index // BLOCK
        calls.append((scale_path, k // BLOCK,
                      scale_base + scale_begin + band * (k // BLOCK)))
    return calls


def suite_exit(result):
    return int(not result.wasSuccessful() or bool(result.skipped))


class SharedExpertCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def checkpoint(self):
        return build_checkpoint(self.root / "fixture", cfg={**TINY, "moe_inter_dim": 96},
                                n_shards=4, data=checkpoint_data)

    def snapshot(self):
        checkpoint, reference = self.checkpoint()
        return bounded.inspect_checkpoint(checkpoint, reference), checkpoint, reference

    def payloads(self):
        snapshot, _, _ = self.snapshot()
        return snapshot, se.read_expert(snapshot)

    def matrix(self, short="w1", snapshot=None):
        if snapshot is None:
            snapshot, _, _ = self.snapshot()
        return snapshot, se.select_matrix(snapshot, short)

    def assert_error(self, code, function, *args):
        with self.assertRaises(bounded.ConsumptionError) as caught:
            function(*args)
        self.assertEqual(caught.exception.code, code, caught.exception.detail)
        self.assertTrue(caught.exception.detail)
        return caught.exception

    def cli(self, *args):
        return subprocess.run([sys.executable, str(TOOL), *map(str, args)],
                              capture_output=True, text=True, timeout=300)

    def test_independent_all_rows_layout_scale_bands_and_exact_intervals(self):
        checkpoint, reference = self.checkpoint()
        snapshot = bounded.inspect_checkpoint(checkpoint, reference)
        real_pread, calls, expected = os.pread, [], []
        for short in se.MATRIX_ORDER:
            expected.extend(expected_reads(checkpoint, short))
        def capture(fd, length, offset):
            calls.append((os.readlink(f"/proc/self/fd/{fd}"), length, offset))
            return real_pread(fd, length, offset)
        with mock.patch.object(se.os, "pread", side_effect=capture):
            payloads = se.read_expert(snapshot)
        self.assertEqual(list(payloads), list(se.MATRIX_ORDER))
        for short in se.MATRIX_ORDER:
            payload = payloads[short]
            n, k = LAYOUT[short]
            self.assertEqual((payload.name, payload.n, payload.k), (f"{PREFIX}.{short}", n, k))
            self.assertNotEqual((payload.n, payload.k), (payload.k, payload.n))
            self.assertEqual(payload.w_codes, matrix_bytes(short, 0))
            self.assertEqual(payload.scale_b, matrix_bytes(short, 1))
            self.assertEqual(len(payload.scale_b), (n // BLOCK) * (k // BLOCK))
            self.assertEqual([row["index"] for row in payload.rows], list(range(n)))
            for row in payload.rows:
                expected_rows = (weight_row(short, row["index"]),
                                 scale_band(short, row["index"] // BLOCK))
                for read, raw in zip(row["reads"], expected_rows):
                    self.assertEqual((read["length"], read["sha256"]),
                                     (len(raw), hashlib.sha256(raw).hexdigest()))
                    self.assertEqual(read["tensor"], f"{PREFIX}.{short}." +
                                     ("weight" if len(raw) == k else "scale"))
            rows = payload.rows
            self.assertEqual(rows[0]["reads"][1]["offset"], rows[BLOCK - 1]["reads"][1]["offset"])
            self.assertNotEqual(rows[0]["reads"][1]["offset"], rows[BLOCK]["reads"][1]["offset"])
            self.assertEqual(rows[BLOCK]["reads"][1]["offset"] - rows[0]["reads"][1]["offset"],
                             k // BLOCK)
            self.assertNotEqual(rows[0]["reads"][0]["offset"], rows[n - 1]["reads"][0]["offset"])
            for index in (0, BLOCK - 1, BLOCK, n - 1):
                weight_at, scale_at = expected_reads(checkpoint, short)[2 * index:2 * index + 2]
                self.assertEqual(raw_bytes(checkpoint, f"{PREFIX}.{short}.weight",
                                           weight_at[2], weight_at[1]),
                                 weight_row(short, index))
                self.assertEqual(raw_bytes(checkpoint, f"{PREFIX}.{short}.scale",
                                           scale_at[2], scale_at[1]),
                                 scale_band(short, index // BLOCK))
        self.assertEqual(calls, expected)
        self.assertEqual(len(calls), 2 * sum(n for n, _ in LAYOUT.values()))
        bases = [raw_offsets(checkpoint, f"{PREFIX}.{short}.weight") for short in LAYOUT]
        self.assertTrue(all(base >= 8 for _, base, _ in bases))
        self.assertTrue(any(begin > 0 for _, _, begin in bases))
        self.assertEqual((payloads["w2"].n, payloads["w2"].k),
                         (payloads["w1"].k, payloads["w1"].n))
        self.assertEqual((payloads["w3"].n, payloads["w3"].k),
                         (payloads["w1"].n, payloads["w1"].k))

    def test_read_matrix_rejects_wrong_descriptor_before_payload_read(self):
        snapshot, matrix = self.matrix()
        with mock.patch.object(se, "read_row") as read:
            for bad in (replace(matrix, n=0), replace(matrix, k=48),
                        replace(matrix, scale=matrix.weight)):
                self.assert_error("row_layout", se.read_matrix, bad)
            self.assert_error("row_layout", se.read_matrix,
                              replace(matrix, name=PREFIX + ".w9"))
            self.assert_error("row_layout", se.read_matrix,
                              replace(matrix, name="layers.0.ffn.experts.0.w1"))
            read.assert_not_called()

    def test_select_matrix_uses_independent_expectation_and_observed_entries(self):
        snapshot, _ = self.matrix()
        self.assert_error("matrix", se.select_matrix, snapshot, "w9")
        weight = snapshot.tensors[f"{PREFIX}.w1.weight"]
        retyped = replace(snapshot, tensors={**snapshot.tensors,
                          f"{PREFIX}.w1.weight": (weight[0], weight[1]._replace(dtype="BF16"))})
        self.assert_error("dtype", se.select_matrix, retyped, "w1")
        expected = snapshot.expected[f"{PREFIX}.w1.weight"]
        mismatched = replace(snapshot, expected={
            **snapshot.expected, f"{PREFIX}.w1.weight": expected._replace(runtime="bfloat16")})
        self.assert_error("matrix", se.select_matrix, mismatched, "w1")

    def test_row_range_rejected_and_index_type_checked(self):
        _, matrix = self.matrix()
        for bad in (matrix.n, -1, True, 1.5):
            self.assert_error("row_range", se.read_row, matrix, bad)

    def test_shape_relation_rejected_after_only_selected_payloads(self):
        snapshot, _, _ = self.snapshot()
        original = se.read_matrix
        def wrong(matrix):
            payload = original(matrix)
            return replace(payload, k=64) if payload.name.endswith(".w2") else payload
        with mock.patch.object(se, "read_matrix", side_effect=wrong):
            self.assert_error("matrix", se.read_expert, snapshot)

    def test_late_short_read_and_io_are_failures(self):
        snapshot, matrix = self.matrix("w2")
        final = se.read_row(matrix, matrix.n - 1)
        final_offset, final_length = final.reads[0]["offset"], final.reads[0]["length"]
        real = os.pread
        for exception in (False, True):
            def fail(fd, length, offset):
                if offset == final_offset:
                    if exception:
                        raise OSError("injected late read")
                    return b"\x7f" * max(0, final_length - 1)
                return real(fd, length, offset)
            with mock.patch.object(se.os, "pread", side_effect=fail):
                error = self.assert_error("io" if exception else "short_read",
                                          se.read_matrix, matrix)
            self.assertIn(f"row={matrix.n - 1}", error.detail)
            self.assertIn(matrix.name + ".weight", error.detail)

    def test_nan_weight_and_scale_encoding_rejected_by_oracle(self):
        for label, target, code in (("weight", f"{PREFIX}.w1.weight", 0x7F),
                                    ("scale", f"{PREFIX}.w1.scale", 0xFF)):
            with self.subTest(target=target):
                def corrupt(name, dtype, length):
                    data = bytearray(checkpoint_data(name, dtype, length))
                    if name == target and data:
                        data[0] = code
                    return bytes(data)
                checkpoint, reference = build_checkpoint(
                    self.root / f"nan-{label}", cfg={**TINY, "moe_inter_dim": 96},
                    n_shards=4, data=corrupt)
                snapshot = bounded.inspect_checkpoint(checkpoint, reference)
                payloads = se.read_expert(snapshot)
                self.assert_error("oracle", se.oracle_cases, payloads,
                                  bounded.input_cases(payloads["w1"].k))

    def test_missing_shared_expert_payload_fails_without_skip(self):
        def drop(tensors):
            return [tensor for tensor in tensors if tensor[0] != f"{PREFIX}.w2.weight"]
        checkpoint, reference = build_checkpoint(
            self.root / "missing", cfg={**TINY, "moe_inter_dim": 96},
            n_shards=4, data=checkpoint_data, mutate=drop)
        proc = self.cli(checkpoint, "--exe", EXE, "--reference", reference)
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn("RESULT PASS", proc.stdout)
        self.assertIn("RESULT FAIL", proc.stderr)

    def test_oracle_reuses_one_trace_per_input_and_matches_independent(self):
        snapshot, payloads = self.payloads()
        inputs = bounded.input_cases(payloads["w1"].k)
        calls = []
        real = se.trace_shared_expert
        def traced(values, w1, w2, w3):
            calls.append(tuple(values))
            return real(values, w1, w2, w3)
        with mock.patch.object(se, "trace_shared_expert", side_effect=traced):
            cases = se.oracle_cases(payloads, inputs)
        self.assertEqual([case.name for case in cases], ["mixed", "group_ramp"])
        self.assertEqual(calls, [tuple(inputs["mixed"]), tuple(inputs["group_ramp"])])
        matrices = {name: se._matrix(payloads[name]) for name in se.MATRIX_ORDER}
        for case in cases:
            independent = fixtures.expected_shared_expert(
                case.input_bf16, matrices["w1"], matrices["w2"], matrices["w3"])
            fixtures.check_trace(self, case.trace, independent, case.name)
            fixtures.check_sequence(self, case.output, independent["output_bf16"],
                                    case.name + ".ordinary")
            self.assertEqual(tuple(case.output), tuple(case.trace.output_bf16))
        for short in se.MATRIX_ORDER:
            self.assertEqual(payloads[short].w_codes, matrix_bytes(short, 0))
            self.assertEqual(payloads[short].scale_b, matrix_bytes(short, 1))

    def test_oracle_error_and_unknown_input_are_rejected(self):
        _, payloads = self.payloads()
        with mock.patch.object(se, "trace_shared_expert", side_effect=ValueError("bad scale")):
            error = self.assert_error("oracle", se.oracle_cases, payloads,
                                      {"mixed": bounded.input_cases(64)["mixed"]})
        self.assertIn("input=mixed", error.detail)
        self.assertIn("stage=shared_expert", error.detail)
        self.assert_error("input", se.oracle_cases, payloads, {"bogus": (0,) * 64})

    def test_adapter_wire_protocol_fixed_shapes_and_payload_order(self):
        _, payloads = self.payloads()
        oracle = se.oracle_cases(payloads, {"mixed": bounded.input_cases(64)["mixed"]})[0]
        case_type, _ = se._load_protocol()
        for traced, op in ((False, "shared_expert_bf16"), (True, "shared_expert_trace")):
            case, expected, labels, kinds = se._construct_case(
                case_type, name="mixed", traced=traced, payloads=payloads, oracle=oracle)
            head, body = case.line().split(" : ")
            self.assertTrue(head.startswith(op + " "), head)
            self.assertIn("shape=96,64,64,96,96,64", head)
            self.assertIn("cap=64", head)
            self.assertIn("work_shape=64,2,96,96,96,96,3", head)
            self.assertNotIn("route=", head)
            self.assertEqual("trace_shape=96,96,96,96,96" in head, traced)
            sections = [[int(token, 16) for token in part.split()]
                        for part in body.split(" ; ")]
            self.assertEqual(len(sections), 7)
            self.assertEqual(sections, [list(oracle.input_bf16), list(payloads["w1"].w_codes),
                                        list(payloads["w1"].scale_b), list(payloads["w2"].w_codes),
                                        list(payloads["w2"].scale_b), list(payloads["w3"].w_codes),
                                        list(payloads["w3"].scale_b)])
            self.assertEqual(expected, se._expected_values(oracle.trace, traced)[0])

    def test_real_executor_ordinary_and_trace_all_stages(self):
        _, payloads = self.payloads()
        import test_shared_expert_parity as parity
        with mock.patch.object(se, "trace_shared_expert", wraps=se.trace_shared_expert) as oracle:
            cases = se.oracle_cases(payloads, bounded.input_cases(64))
            self.assertEqual(oracle.call_count, 2)
            with mock.patch.object(parity, "oracle_stages",
                                   side_effect=AssertionError("fixtures recomputed")):
                records, comparisons = se.verify(payloads, cases, [EXE])
        self.assertEqual(len(records), 1)
        self.assertEqual([case["case"] for case in records[0]["cases"]],
                         ["mixed", "group_ramp"])
        for case in records[0]["cases"]:
            self.assertEqual(set(case["entries"]), {"shared_expert_bf16", "shared_expert_trace"})
            self.assertTrue(all(entry["pass"] for entry in case["entries"].values()))
        ordinary = len(se._expected_values(cases[0].trace, False)[0])
        trace = len(se._expected_values(cases[0].trace, True)[0])
        self.assertGreater(trace, ordinary)
        self.assertEqual(comparisons["ordinary"], len(cases) * ordinary)
        self.assertEqual(comparisons["trace"], len(cases) * trace)
        self.assertEqual(comparisons["total"], comparisons["ordinary"] + comparisons["trace"])

    def test_stage_compare_nan_class_width_and_mismatch_location(self):
        self.assertEqual(se._compare([0x7FC00000, 0x7FC0], [0x7FC12345, 0x7FC1],
                                     ["silu_bits[0]", "output_bf16[0]"],
                                     ["fp32", "bf16"], "ctx"), 2)
        for expected, actual, kind in ((0x7FC0, 0x17FC0, "bf16"),
                                       (0x7F, 0x17F, "raw8"),
                                       (0x7FC00000, 0x17FC00000, "fp32")):
            self.assert_error("protocol", se._compare, [expected], [actual],
                              ["stage[0]"], [kind], "ctx")
        error = self.assert_error("mismatch", se._compare, [0x3F800000], [0x3F800001],
                                  ["gate_bits[17]"], ["fp32"], "input=mixed")
        self.assertIn("stage=gate_bits[17]", error.detail)
        self.assert_error("protocol", se._compare, [1], [], ["x"], ["raw8"], "ctx")

    def test_misalignment_scale_mapping_swap_and_stage_tamper_positive_control(self):
        checkpoint, reference = self.checkpoint()
        snapshot = bounded.inspect_checkpoint(checkpoint, reference)
        payloads = se.read_expert(snapshot)
        for short in se.MATRIX_ORDER:
            self.assertEqual(payloads[short].w_codes, matrix_bytes(short, 0))
            self.assertEqual(payloads[short].scale_b, matrix_bytes(short, 1))
        real_row = se.read_row
        def modulo(matrix, index):
            return real_row(matrix, index % 3)
        with mock.patch.object(se, "read_row", side_effect=modulo):
            misaligned = se.read_matrix(se.select_matrix(snapshot, "w1"))
        self.assertNotEqual(misaligned.w_codes, matrix_bytes("w1", 0))
        self.assertNotEqual(misaligned.scale_b, matrix_bytes("w1", 1))
        def shifted(matrix, index):
            row = real_row(matrix, index)
            band = (index // BLOCK + 1) % (matrix.n // BLOCK)
            scale, read = se._read_interval(matrix.scale, band, matrix.k // BLOCK,
                                            matrix.name + ".scale")
            return replace(row, scale=scale, reads=[row.reads[0], read])
        with mock.patch.object(se, "read_row", side_effect=shifted):
            remapped = se.read_matrix(se.select_matrix(snapshot, "w1"))
        self.assertEqual(remapped.w_codes, matrix_bytes("w1", 0))
        self.assertNotEqual(remapped.scale_b, matrix_bytes("w1", 1))
        real_select = se.select_matrix
        def swap(candidate, short):
            return real_select(candidate, {"w1": "w3", "w3": "w1"}.get(short, short))
        with mock.patch.object(se, "select_matrix", side_effect=swap):
            miswired = se.read_expert(snapshot)
        self.assertEqual(miswired["w3"].w_codes, matrix_bytes("w1", 0))
        self.assertNotEqual(miswired["w3"].w_codes, matrix_bytes("w3", 0))
        inputs = bounded.input_cases(payloads["w1"].k)
        baseline = se.oracle_cases(payloads, inputs)
        tampered = se.oracle_cases(miswired, inputs)
        self.assertNotEqual(tampered[0].trace.gate_bf16, baseline[0].trace.gate_bf16)
        cases = se.oracle_cases(payloads, inputs)
        records, comparisons = se.verify(payloads, cases, [EXE])
        self.assertGreater(comparisons["total"], 0)
        case_type, execute = se._load_protocol()
        def tamper(exe, batch):
            responses = execute(exe, batch)
            values = list(responses[0][1])
            values[0] ^= 1
            return [("ok", values)]
        with mock.patch.object(se, "_load_protocol", return_value=(case_type, tamper)):
            error = self.assert_error("mismatch", se.verify, payloads, cases, [EXE])
        self.assertIn("input_codes[0]", error.detail)

    def fake_executable(self, name, body):
        path = self.root / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)
        return path

    def test_executor_faults_from_real_protocol_executables(self):
        _, payloads = self.payloads()
        cases = se.oracle_cases(payloads, {"mixed": bounded.input_cases(64)["mixed"]})
        self.assert_error("executor", se.verify, payloads, cases, [self.root / "missing"])
        faults = {"exit-nonzero": "exit 3\n",
                  "missing-response": "exit 0\n",
                  "extra-response": "printf '\\n\\n'\n",
                  "unparseable": "printf 'garbage\\n'\n",
                  "rejected": "printf 'err invalid_argument changed=0\\n'\n"}
        for label, body in faults.items():
            with self.subTest(fault=label):
                error = self.assert_error("executor", se.verify, payloads, cases,
                                          [self.fake_executable(label, body)])
                self.assertIn("input=mixed", error.detail)
                self.assertIn("entry=shared_expert_bf16", error.detail)

    def test_protocol_length_violation_fails_closed(self):
        _, payloads = self.payloads()
        cases = se.oracle_cases(payloads, {"mixed": bounded.input_cases(64)["mixed"]})
        case_type, real_execute = se._load_protocol()
        def truncated(exe, batch):
            response = real_execute(exe, batch)[0]
            return [("ok", list(response[1])[:-1])]
        with mock.patch.object(se, "_load_protocol", return_value=(case_type, truncated)):
            self.assert_error("protocol", se.verify, payloads, cases, [EXE])

    def test_cli_executor_fault_is_nonzero(self):
        checkpoint, reference = self.checkpoint()
        proc = self.cli(checkpoint, "--exe", self.fake_executable("fake-exit", "exit 3\n"),
                        "--reference", reference)
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("RESULT FAIL", proc.stderr)
        self.assertNotIn("RESULT PASS", proc.stdout)

    def test_executor_timeout_is_wrapped_with_full_context(self):
        _, payloads = self.payloads()
        cases = se.oracle_cases(payloads, {"mixed": bounded.input_cases(64)["mixed"]})
        case_type, _ = se._load_protocol()
        def timeout(exe, batch, *args, **kwargs):
            raise subprocess.TimeoutExpired(cmd=str(exe), timeout=1)
        with mock.patch.object(se, "_load_protocol", return_value=(case_type, timeout)):
            error = self.assert_error("executor", se.verify, payloads, cases, [EXE])
        self.assertIn(f"exe={EXE}", error.detail)
        self.assertIn("input=mixed", error.detail)
        self.assertIn("entry=shared_expert_bf16", error.detail)

    def test_cli_executor_timeout_reports_failure_without_traceback(self):
        checkpoint, reference = self.checkpoint()
        case_type, _ = se._load_protocol()
        def timeout(exe, batch, *args, **kwargs):
            raise subprocess.TimeoutExpired(cmd=str(exe), timeout=1)
        stderr, stdout = io.StringIO(), io.StringIO()
        with mock.patch.object(se, "_load_protocol", return_value=(case_type, timeout)):
            with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(stdout):
                code = se.main([str(checkpoint), "--exe", str(EXE),
                                "--reference", str(reference)])
        self.assertNotEqual(code, 0)
        self.assertIn("RESULT FAIL", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertNotIn("RESULT PASS", stdout.getvalue())

    def test_full_report_identity_fingerprints_intervals_and_two_executors(self):
        checkpoint, reference = self.checkpoint()
        with mock.patch.object(se, "trace_shared_expert", wraps=se.trace_shared_expert) as oracle:
            report = se.run(checkpoint, [EXE, EXE], reference)
        self.assertEqual(oracle.call_count, 2)
        self.assertEqual((report["plan"], report["decision"], report["pass"]),
                         ("P0033", "D0025", True))
        self.assertEqual(report["payload_order"], list(se.PAYLOAD_ORDER))
        self.assertEqual([m["name"].rsplit(".", 1)[1] for m in report["matrices"]],
                         list(se.MATRIX_ORDER))
        self.assertEqual(len(report["executors"]), 2)
        digest = hashlib.sha256(Path(EXE).read_bytes()).hexdigest()
        self.assertTrue(all(exe["sha256"] == digest for exe in report["executors"]))
        self.assertEqual(report["version"], (ROOT / "VERSION").read_text().strip())
        self.assertEqual(len(report["git_sha"]), 40)
        self.assertIsInstance(report["dirty"], bool)
        for matrix in report["matrices"]:
            short = matrix["name"].rsplit(".", 1)[1]
            for key, part in (("w_codes", 0), ("scale_b", 1)):
                raw = matrix_bytes(short, part)
                self.assertEqual(matrix["payloads"][key],
                                 {"length": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
            self.assertEqual([row["index"] for row in matrix["rows"]], list(range(matrix["n"])))
        self.assertEqual([item["case"] for item in report["inputs"]], ["mixed", "group_ramp"])
        self.assertEqual(report["comparisons"]["total"],
                         sum(report["comparisons"][key] for key in ("ordinary", "trace")))
        json.dumps(report)

    def test_cli_report_is_exclusive_outside_checkpoint_and_checkpoint_unchanged(self):
        checkpoint, reference = self.checkpoint()
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in Path(checkpoint).iterdir() if path.is_file()}
        output = self.root / "report.json"
        proc = self.cli(checkpoint, "--exe", EXE, "--reference", reference, "--json", output)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads(output.read_text())
        self.assertTrue(report["pass"])
        self.assertEqual(report["command"][-2:], ["--json", str(output)])
        self.assertEqual(before, {path: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in before})
        self.assertIn("RESULT PASS", proc.stdout)

    def test_cli_invalid_args_resources_and_report_protection(self):
        checkpoint, reference = self.checkpoint()
        existing = self.root / "existing.json"
        existing.write_text("keep")
        checkpoint_link = self.root / "checkpoint-link"
        checkpoint_link.symlink_to(checkpoint, target_is_directory=True)
        dangling = self.root / "dangling.json"
        dangling.symlink_to(self.root / "missing-target")
        invocations = [(self.root / "missing", "--exe", EXE), (checkpoint,),
                       (checkpoint, "--exe", EXE, "--unknown"),
                       (checkpoint, "--exe", self.root / "missing-exe", "--reference", reference)]
        invocations += [(checkpoint, "--exe", EXE, "--reference", reference, "--json", target)
                        for target in (existing, Path(checkpoint) / "report.json",
                                       checkpoint_link / "report.json", dangling)]
        for args in invocations:
            proc = self.cli(*args)
            self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertNotIn("RESULT PASS", proc.stdout)
        self.assertEqual(existing.read_text(), "keep")
        self.assertFalse((Path(checkpoint) / "report.json").exists())
        self.assertFalse((self.root / "missing-target").exists())

    def test_cli_failures_and_test_skips_never_pass(self):
        for code in ("short_read", "io", "executor", "oracle", "mismatch", "protocol", "argument"):
            with mock.patch.object(se, "run",
                                   side_effect=bounded.ConsumptionError(code, "injected")):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertNotEqual(se.main([str(self.root), "--exe", str(EXE)]), 0)
        for successful, skipped in ((True, []), (True, ["skip"]), (False, [])):
            result = SimpleNamespace(wasSuccessful=lambda: successful, skipped=skipped)
            self.assertEqual(suite_exit(result), int(not successful or bool(skipped)))


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    args = parser.parse_args(argv)
    EXE = args.exe.absolute()
    if not EXE.is_file():
        parser.error(f"executor missing: {EXE}")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SharedExpertCheckpointTests)
    return suite_exit(unittest.TextTestRunner(verbosity=2).run(suite))


if __name__ == "__main__":
    sys.exit(main())
