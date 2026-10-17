#!/usr/bin/env python3
"""P0034 synthetic full-MoE checkpoint reads, wiring, parity and failures.

The synthetic checkpoint is built with an independent byte generator and its
safetensors layout is re-parsed here, so every expected read interval, payload
fingerprint and expert identity is derived in this file, never from the reader
under test.  A test-only file-mapping executor binds the complete real expert table
and drives the production full MoE; artificial finite BF16 inputs validate the CPU
contract, not model quality.  No network, no real weights, no skip.
Run: python3 tests/tools/test_ckpt_full_moe.py --exe <df_full_moe_ckpt_exec>
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
from tools import ckpt_full_moe as fm
from test_ckpt_inventory import TINY, build_checkpoint

EXE = None
TOOL = ROOT / "tools/ckpt_full_moe.py"
CFG = {**TINY, "dim": 64, "moe_inter_dim": 64, "n_routed_experts": 16,
       "n_activated_experts": 6}
N, D, H = CFG["n_routed_experts"], CFG["dim"], CFG["moe_inter_dim"]
FP8_CODES = (0x00, 0x20, 0x28, 0x30, 0x38, 0x40, 0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xC0)


def _stream(name, nbytes):
    """Deterministic per-tensor byte stream, independent of any reader under test."""
    out = bytearray()
    counter = 0
    while len(out) < nbytes:
        out += hashlib.sha256(f"{name}:{counter}".encode()).digest()
        counter += 1
    return bytes(out[:nbytes])


def valid_data(name, dtype, nbytes):
    """Independent per-tensor generator: finite BF16/FP32, non-NaN FP8, distinct experts."""
    raw = _stream(name, nbytes)
    if dtype == "BF16":
        return b"".join((0x3C00 | (int.from_bytes(raw[i:i + 2], "little") & 0x3FF)).to_bytes(2, "little")
                        for i in range(0, nbytes, 2))
    if dtype == "F32":
        return b"".join((0x3E000000 | (int.from_bytes(raw[i:i + 4], "little") & 0x1FFFFF)).to_bytes(4, "little")
                        for i in range(0, nbytes, 4))
    if dtype == "F8_E8M0":
        return bytes(0x70 | (value & 0x0F) for value in raw)
    if dtype == "F8_E4M3":
        return bytes(FP8_CODES[value % len(FP8_CODES)] for value in raw)
    if dtype == "I8":
        return bytes(raw)
    return bytes(nbytes)


def matrix_shape(matrix):
    return (D, H) if matrix == "w2" else (H, D)


def expert_name(expert_id, matrix, part):
    return f"layers.0.ffn.experts.{expert_id}.{matrix}.{part}"


def raw_offsets(checkpoint, name):
    """Independent index + shard-header parse: (path, data_start, begin, length, dtype)."""
    index = json.loads((Path(checkpoint) / "model.safetensors.index.json").read_text())
    shard = Path(checkpoint) / index["weight_map"][name]
    blob = shard.read_bytes()
    header_len = int.from_bytes(blob[:8], "little")
    entry = json.loads(blob[8:8 + header_len])[name]
    begin, end = entry["data_offsets"]
    return str(shard.absolute()), 8 + header_len, begin, end - begin, entry["dtype"]


def expected_payload(name):
    path, data_start, begin, length, dtype = raw_offsets_at(name)
    return valid_data(name, dtype, length)


def expected_interval(name):
    path, data_start, begin, length, dtype = raw_offsets_at(name)
    return path, data_start + begin, length, dtype


_LAYOUT = {}


def raw_offsets_at(name):
    return raw_offsets(_LAYOUT["checkpoint"], name)


class FullMoECheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkpoint_path = None

    def checkpoint(self, name="fixture", cfg=CFG, n_shards=3, data=valid_data, mutate=None):
        checkpoint, reference = build_checkpoint(self.root / name, cfg=cfg, n_shards=n_shards,
                                                 data=data, mutate=mutate)
        _LAYOUT["checkpoint"] = checkpoint
        return Path(checkpoint), Path(reference)

    def assert_error(self, code, function, *args):
        with self.assertRaises(fm.ConsumptionError) as caught:
            function(*args)
        self.assertEqual(caught.exception.code, code, caught.exception.detail)
        self.assertTrue(caught.exception.detail)
        return caught.exception

    def cli(self, *args):
        return subprocess.run([sys.executable, str(TOOL), *map(str, args)],
                              capture_output=True, text=True, timeout=600)

    def fake_executable(self, name, body):
        path = self.root / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)
        return path

    # ----- independent reads and full-table wiring -------------------------------

    def test_independent_reads_full_table_and_distinct_experts(self):
        checkpoint, reference = self.checkpoint()
        report = fm.run(checkpoint, [EXE], reference)
        self.assertTrue(report["pass"])
        self.assertEqual((report["plan"], report["decision"]), ("P0034", "D0026"))
        # Gate reads are whole tensors with independent intervals and fingerprints.
        for read in report["gate"]["reads"]:
            path, offset, length, dtype = expected_interval(read["tensor"])
            self.assertEqual((read["shard"], read["offset"], read["length"]),
                             (path, offset, length))
            self.assertEqual(read["sha256"], hashlib.sha256(expected_payload(read["tensor"])).hexdigest())
        # Every descriptor binds a real payload; the table keeps all N experts.
        self.assertEqual(report["expert_table"]["descriptors"],
                         2 + 6 + N * 6)
        selected = report["expert_table"]["selected"]
        self.assertGreaterEqual(len(selected), 6)
        self.assertLess(len(selected), N)
        # Only selected experts are read; each read interval/fingerprint is independent.
        read_indices = [entry["index"] for entry in report["selected_experts"]]
        self.assertEqual(read_indices, selected)
        fingerprints = {}
        for entry in report["selected_experts"]:
            for read in entry["reads"]:
                path, offset, length, dtype = expected_interval(read["tensor"])
                self.assertEqual((read["shard"], read["offset"], read["length"]),
                                 (path, offset, length))
                self.assertEqual(read["sha256"],
                                 hashlib.sha256(expected_payload(read["tensor"])).hexdigest())
            for matrix in fm.MATRICES:
                name = expert_name(entry["index"], matrix, "weight")
                scale = expert_name(entry["index"], matrix, "scale")
                record = entry["payloads"][matrix]
                self.assertEqual(record["sha256"],
                                 hashlib.sha256(expected_payload(name)).hexdigest())
                self.assertEqual(record["scale"]["sha256"],
                                 hashlib.sha256(expected_payload(scale)).hexdigest())
                fingerprints.setdefault(entry["index"], {})[matrix] = record["sha256"]
        # Distinct experts carry distinct payloads.
        self.assertGreater(len({fingerprints[index]["w1"] for index in selected}), 1)
        # Reads land at nonzero offsets and across shards.
        self.assertTrue(any(read["offset"] > 0 for read in report["gate"]["reads"]))
        shards = {read["shard"] for read in report["gate"]["reads"]}
        for entry in report["selected_experts"]:
            shards.update(read["shard"] for read in entry["reads"])
        self.assertGreater(len(shards), 1)
        # Mapping ranges are separated: whole-file mmap, tensor binding, direct-oracle payload,
        # numeric payload, and cumulative pread bytes; unique payload bytes are exact.
        mapping = report["mapping"]
        self.assertEqual(mapping["bound_tensor_bytes"], report["expert_table"]["bound_tensor_bytes"])
        self.assertGreaterEqual(mapping["file_mmap_bytes"], mapping["bound_tensor_bytes"])
        self.assertGreater(mapping["request_bytes"], 0)
        snapshot = fm.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = {t.name: t.length for t in fm.tensor_descriptors(snapshot, N, D, H)}
        gate_names = [f"{fm.GATE_PREFIX}.weight", f"{fm.GATE_PREFIX}.bias"]
        shared_names = [f"{fm.SHARED_PREFIX}.{m}.{p}" for m in fm.MATRICES for p in ("weight", "scale")]
        expert_names = [f"{fm.EXPERTS_PREFIX}.{i}.{m}.{p}" for i in range(N)
                        for m in fm.MATRICES for p in ("weight", "scale")]
        self.assertEqual(mapping["oracle_payload_bytes"],
                         sum(descriptors[n] for n in expert_names + shared_names + gate_names))
        selected_names = [f"{fm.EXPERTS_PREFIX}.{i}.{m}.{p}" for i in selected
                          for m in fm.MATRICES for p in ("weight", "scale")]
        self.assertEqual(mapping["numeric_payload_bytes"],
                         sum(descriptors[n] for n in selected_names + shared_names + gate_names))
        self.assertLess(mapping["numeric_payload_bytes"], mapping["oracle_payload_bytes"])
        # Shared rows/reads are preserved, not collapsed to a fingerprint.
        for matrix in fm.MATRICES:
            rows = report["shared"][matrix]["rows"]
            self.assertEqual([row["index"] for row in rows], list(range(report["shared"][matrix]["n"])))
            self.assertTrue(all(row["reads"] for row in rows))

    def test_oracle_is_the_direct_reference_entry_over_the_full_table(self):
        """The tool's oracle is ref/full_moe over all N experts, and its route is the full-N router."""
        from ref.expert import FP4Matrix
        from ref.full_moe import trace_moe as ref_trace_moe
        from ref.moe import FP4Expert
        from ref.router import GateMatrix, trace_route
        from ref.shared_expert import FP8Matrix

        checkpoint, reference = self.checkpoint()
        snapshot = fm.bounded.inspect_checkpoint(checkpoint, reference)
        n, d, h = fm._dimensions(snapshot)

        def payload(name):
            path, data_start, begin, length, dtype = raw_offsets_at(name)
            return valid_data(name, dtype, length)

        gate = GateMatrix(n, d, fm._bf16_codes(payload("layers.0.ffn.gate.weight")))
        bias = fm._fp32_codes(payload("layers.0.ffn.gate.bias"))
        experts = tuple(FP4Expert(
            FP4Matrix(h, d, payload(expert_name(i, "w1", "weight")), payload(expert_name(i, "w1", "scale"))),
            FP4Matrix(d, h, payload(expert_name(i, "w2", "weight")), payload(expert_name(i, "w2", "scale"))),
            FP4Matrix(h, d, payload(expert_name(i, "w3", "weight")), payload(expert_name(i, "w3", "scale"))))
            for i in range(n))
        shared = tuple(FP8Matrix(*(D, H) if m == "w2" else (H, D),
                                 payload(f"layers.0.ffn.shared_experts.{m}.weight"),
                                 payload(f"layers.0.ffn.shared_experts.{m}.scale"))
                       for m in fm.MATRICES)
        inputs = fm.bounded.input_cases(d)
        tool_cases = {case.name: case for case in fm.oracle_cases(
            fm.read_gate(snapshot, n, d), fm.read_experts(snapshot, range(n), h, d),
            fm.shared_payloads(snapshot, h, d), inputs)}
        for name, bits in inputs.items():
            dense = ref_trace_moe(tuple(bits), gate, bias, experts, *shared)
            case = tool_cases[name]
            self.assertEqual(case.trace.output_bf16, dense.output_bf16)
            self.assertEqual(case.trace.merged_bits, dense.merged_bits)
            self.assertEqual(case.trace.routed.output_bits, dense.routed.output_bits)
            self.assertEqual(case.trace.routed.partial_sums_bits, dense.routed.partial_sums_bits)
            # The oracle route is the independent full-N router, not the production selection.
            independent = trace_route(tuple(bits), gate, bias)
            self.assertEqual(case.trace.routed.route.indices, independent.indices)
            self.assertEqual(case.trace.routed.route.weights_bits, independent.weights_bits)
            self.assertEqual(case.trace.routed.route.selection_bits, independent.selection_bits)

    def test_response_parse_and_comparator_special_values(self):
        for response in ("ok ; routed_bits=1 ; routed_bits=2", "ok ; =1", "not-ok"):
            self.assert_error("protocol", fm.parse_response, response, "ctx")
        # NaN compared by class, everything else bit-exact including signed zero.
        self.assertEqual(fm.values_equal([0x7FC00000], [0x7FC12345], 32, "x"), 1)
        self.assertEqual(fm.values_equal([0x7FC0], [0x7FC1], 16, "x"), 1)
        self.assertEqual(fm.values_equal([0x3F800000], [0x3F800000], 32, "x"), 1)
        self.assert_error("mismatch", fm.values_equal, [0x3F800000], [0x3F800001], 32, "x")
        self.assert_error("mismatch", fm.values_equal, [0x00000000], [0x80000000], 32, "x")
        self.assert_error("mismatch", fm.values_equal, [0x7FC00000], [0x3F800000], 32, "x")
        self.assert_error("mismatch", fm.values_equal, [1], [1, 2], 32, "x")
        self.assert_error("protocol", fm.values_equal, [0], [1 << 32], 32, "x")
        self.assert_error("protocol", fm.values_equal, [0], [1 << 16], 16, "x")
        self.assert_error("mismatch", fm.values_equal, [1 << 32], [0], 32, "x")

    def test_route_order_permutation_and_extra_elements_are_rejected(self):
        checkpoint, reference = self.checkpoint()
        real = fm._run_executor

        def tamper(mutate):
            def wrapper(executable, request, context):
                fields = real(executable, request, context)
                mutate(fields)
                return fields
            return wrapper

        def swap(fields):
            fields["route_order"][0], fields["route_order"][1] = \
                fields["route_order"][1], fields["route_order"][0]

        def append(fields):
            fields["route_weights"].append(fields["route_weights"][0])

        def drop_trace_out(fields):
            fields.pop("trace_out", None)

        def overflow(fields):
            fields["route_weights"][0] = 1 << 32

        for mutate in (swap, append, drop_trace_out, overflow):
            with mock.patch.object(fm, "_run_executor", side_effect=tamper(mutate)):
                expected = "protocol" if mutate is overflow else "mismatch"
                self.assert_error(expected, fm.run, checkpoint, [EXE], reference)

    def test_executor_head_overflow_is_rejected(self):
        # A complete, otherwise valid request whose N exceeds the executor bound must be
        # rejected for the declared dimension, not by an earlier input or missing-expert error.
        tokens = " ".join(f"{value:04x}" for value in fm.bounded.input_cases(64)["mixed"])
        request = (
            "head n=9223372036854775809 k=64 h=64 trace=1\n"
            "file 0 /nonexistent\n"
            f"input {tokens}\n"
            "gate.weight 0 0 128\ngate.bias 0 0 4\n"
            + "".join(f"expert 0 {m} {p} 0 0 1\n" for m in (1, 2, 3) for p in ("w", "s")))
        proc = subprocess.run([EXE], input=request, capture_output=True, text=True, timeout=600)
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("dimension", proc.stderr)

    def test_route_ids_and_weights_match_the_independent_router(self):
        from ref.router import GateMatrix, trace_route

        checkpoint, reference = self.checkpoint()
        snapshot = fm.bounded.inspect_checkpoint(checkpoint, reference)
        n, d, h = fm._dimensions(snapshot)
        gate = fm.read_gate(snapshot, n, d)
        full = GateMatrix(gate.n, gate.d, gate.weight)
        inputs = fm.bounded.input_cases(d)
        expected = {name: trace_route(tuple(bits), full, tuple(gate.bias))
                    for name, bits in inputs.items()}
        report = fm.run(checkpoint, [EXE], reference)
        for record in report["executors"]:
            for case in record["cases"]:
                route = expected[case["case"]]
                self.assertEqual(case["route_order"], list(route.indices))
                self.assertEqual(case["route_weights"], list(route.weights_bits))
                self.assertEqual(case["route_indices"], sorted(route.indices))

    # ----- ordinary/trace production parity --------------------------------------

    def test_ordinary_and_trace_agree_at_every_boundary(self):
        checkpoint, reference = self.checkpoint()
        report = fm.run(checkpoint, [EXE], reference)
        self.assertGreater(report["comparisons"]["total"], 0)
        for record in report["executors"]:
            for case in record["cases"]:
                self.assertTrue(case["pass"])
                self.assertGreater(case["comparisons"], 0)

    def test_descriptor_table_is_verified_against_the_raw_header_for_all_n(self):
        checkpoint, reference = self.checkpoint()
        snapshot = fm.bounded.inspect_checkpoint(checkpoint, reference)
        n, d, h = fm._dimensions(snapshot)
        descriptors = fm.tensor_descriptors(snapshot, n, d, h)
        self.assertEqual(len(descriptors), 2 + 6 + n * 6)
        for tensor in descriptors:
            path, offset, length, dtype = expected_interval(tensor.name)
            self.assertEqual((tensor.path, tensor.offset, tensor.length), (path, offset, length))
        self.assertEqual(fm.verify_descriptors(snapshot, descriptors), len(descriptors))
        # A descriptor that disagrees with the header is rejected even for an unselected
        # expert whose payload the numeric path never consumes.
        selected = fm.run(checkpoint, [EXE], reference)["expert_table"]["selected"]
        unselected = next(index for index in range(n) if index not in selected)
        target = expert_name(unselected, "w1", "scale")
        aliased = [fm.Tensor(target, t.path, t.offset, t.length) if t.name == target else t
                   for t in descriptors]
        source = next(t for t in descriptors if t.name == expert_name(unselected, "w2", "scale"))
        aliased = [t if t.name != target else fm.Tensor(target, source.path, source.offset, source.length)
                   for t in aliased]
        self.assert_error("descriptor", fm.verify_descriptors, snapshot, aliased)

    def test_descriptor_tamper_is_rejected_before_any_payload(self):
        checkpoint, reference = self.checkpoint()
        baseline = fm.run(checkpoint, [EXE], reference)
        self.assertTrue(baseline["pass"])
        victim = baseline["expert_table"]["selected"][0]
        real = fm.tensor_descriptors
        target = f"{fm.EXPERTS_PREFIX}.{victim}.w1.scale"
        source = f"{fm.EXPERTS_PREFIX}.{victim}.w2.scale"

        def repoint(snapshot, n, d, h):
            descriptors = real(snapshot, n, d, h)
            by_name = {tensor.name: tensor for tensor in descriptors}
            chosen = by_name[source]
            return [t if t.name != target
                    else fm.Tensor(target, chosen.path, chosen.offset, chosen.length)
                    for t in descriptors]

        def truncate(snapshot, n, d, h):
            return [t if t.name != target else fm.Tensor(t.name, t.path, t.offset, t.length - 1)
                    for t in real(snapshot, n, d, h)]

        def missing(snapshot, n, d, h):
            return [t if t.name != target else fm.Tensor(t.name, "/no/such/file", t.offset, t.length)
                    for t in real(snapshot, n, d, h)]

        for mutate in (repoint, truncate, missing):
            with mock.patch.object(fm, "tensor_descriptors", side_effect=mutate):
                self.assert_error("descriptor", fm.run, checkpoint, [EXE], reference)

    def test_executor_mapping_and_preflight_rejections(self):
        checkpoint, reference = self.checkpoint()
        snapshot = fm.bounded.inspect_checkpoint(checkpoint, reference)
        n, d, h = fm._dimensions(snapshot)
        descriptors = fm.tensor_descriptors(snapshot, n, d, h)
        bits = fm.bounded.input_cases(d)["mixed"]
        target = f"{fm.EXPERTS_PREFIX}.0.w1.weight"

        def request_with(mutate):
            return fm.build_request(n, d, h, bits, mutate(descriptors))[0]

        def kind(request):
            proc = subprocess.run([EXE], input=request, capture_output=True, text=True, timeout=600)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return fm.parse_response(proc.stdout.strip(), "direct")

        # Well-formed request still succeeds.
        self.assertEqual(kind(request_with(lambda ds: ds)).get("out") is not None, True)
        # Out-of-range offset is a mapping rejection.
        out_of_range = request_with(lambda ds: [
            fm.Tensor(t.name, t.path, 1 << 40, t.length) if t.name == target else t for t in ds])
        with self.assertRaises(fm.ConsumptionError) as caught:
            kind(out_of_range)
        self.assertEqual(caught.exception.code, "map")
        # Short length passes mapping but is rejected by the production count preflight.
        short = request_with(lambda ds: [
            fm.Tensor(t.name, t.path, t.offset, t.length - 1) if t.name == target else t for t in ds])
        with self.assertRaises(fm.ConsumptionError) as caught:
            kind(short)
        self.assertEqual(caught.exception.code, "invalid_argument")
        # Missing file is an I/O rejection.
        missing = request_with(lambda ds: [
            fm.Tensor(t.name, "/no/such/file", t.offset, t.length) if t.name == target else t for t in ds])
        with self.assertRaises(fm.ConsumptionError) as caught:
            kind(missing)
        self.assertEqual(caught.exception.code, "io")

    def test_unselected_illegal_material_is_rejected_by_the_production_preflight(self):
        checkpoint, reference = self.checkpoint()
        snapshot = fm.bounded.inspect_checkpoint(checkpoint, reference)
        n, d, h = fm._dimensions(snapshot)
        descriptors = fm.tensor_descriptors(snapshot, n, d, h)
        selected = fm.run(checkpoint, [EXE], reference)["expert_table"]["selected"]
        unselected = next(index for index in range(n) if index not in selected)
        target = expert_name(unselected, "w1", "scale")
        length = next(t.length for t in descriptors if t.name == target)
        # A separate file holds a NaN E8M0 scale code for an expert the numeric path never
        # consumes; the production union preflight must still reject it.
        illegal = self.root / "illegal.bin"
        illegal.write_bytes(bytes([0xFF]) * length)
        mutated = [t if t.name != target else fm.Tensor(target, str(illegal), 0, length)
                   for t in descriptors]
        request = fm.build_request(n, d, h, fm.bounded.input_cases(d)["mixed"], mutated)[0]
        proc = subprocess.run([EXE], input=request, capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with self.assertRaises(fm.ConsumptionError) as caught:
            fm.parse_response(proc.stdout.strip(), "illegal")
        self.assertEqual(caught.exception.code, "invalid_argument")

    def test_selected_payload_tamper_is_a_numeric_mismatch_with_baseline(self):
        checkpoint, reference = self.checkpoint()
        fm.run(checkpoint, [EXE], reference)
        real = fm._read_exact
        victim = fm.run(checkpoint, [EXE], reference)["expert_table"]["selected"][0]
        target = expert_name(victim, "w1", "weight")

        def corrupt(pair, context):
            data, read = real(pair, context)
            if read["tensor"] == target:
                data = bytes(len(data))
            return data, read

        with mock.patch.object(fm, "_read_exact", side_effect=corrupt):
            self.assert_error("mismatch", fm.run, checkpoint, [EXE], reference)

    def test_late_short_read_and_io_are_failures(self):
        checkpoint, reference = self.checkpoint()
        snapshot = fm.bounded.inspect_checkpoint(checkpoint, reference)
        pair = snapshot.tensors[f"{fm.GATE_PREFIX}.weight"]
        shard, entry = pair
        length = entry.end - entry.begin
        offset = shard.data_start + entry.begin
        real = os.pread

        def short(fd, count, position):
            if offset < position < offset + length:
                return b""
            if position == offset:
                return real(fd, count, position)[:max(0, count - 1)]
            return real(fd, count, position)

        def failing(fd, count, position):
            if position == offset:
                raise OSError("injected read failure")
            return real(fd, count, position)

        with mock.patch.object(fm.os, "pread", side_effect=short):
            error = self.assert_error("short_read", fm._read_exact, pair, f"{fm.GATE_PREFIX}.weight")
        self.assertIn(f"{fm.GATE_PREFIX}.weight", error.detail)
        with mock.patch.object(fm.os, "pread", side_effect=failing):
            self.assert_error("io", fm._read_exact, pair, f"{fm.GATE_PREFIX}.weight")

    def test_illegal_scale_code_in_an_unselected_expert_is_rejected_by_full_preflight(self):
        checkpoint, reference = self.checkpoint()
        selected = fm.run(checkpoint, [EXE], reference)["expert_table"]["selected"]
        unselected = next(index for index in range(N) if index not in selected)
        target = expert_name(unselected, "w1", "scale")

        def corrupt(name, dtype, length):
            data = bytearray(valid_data(name, dtype, length))
            if name == target and data:
                data[0] = 0xFF
            return bytes(data)

        corrupt_ckpt, corrupt_ref = self.checkpoint(name="illegal", data=corrupt)
        proc = self.cli(corrupt_ckpt, "--exe", EXE, "--reference", corrupt_ref)
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("RESULT FAIL", proc.stderr)
        self.assertNotIn("RESULT PASS", proc.stdout)

    def test_missing_expert_payload_fails_without_skip(self):
        def drop(tensors):
            return [tensor for tensor in tensors if tensor[0] != expert_name(N - 1, "w2", "weight")]

        checkpoint, reference = self.checkpoint(name="missing-table", mutate=drop)
        proc = self.cli(checkpoint, "--exe", EXE, "--reference", reference)
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("RESULT FAIL", proc.stderr)

    # ----- executor protocol and harness faults ----------------------------------

    def test_executor_malformed_request_and_missing_line_fail_closed(self):
        checkpoint, reference = self.checkpoint()
        snapshot = fm.bounded.inspect_checkpoint(checkpoint, reference)
        n, d, h = fm._dimensions(snapshot)
        descriptors = fm.tensor_descriptors(snapshot, n, d, h)
        request, _ = fm.build_request(n, d, h, fm.bounded.input_cases(d)["mixed"], descriptors)
        good = subprocess.run([EXE], input=request, capture_output=True, text=True, timeout=600)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertTrue(good.stdout.startswith("ok"))
        for bad in (request.replace("head n=", "head bogus n=", 1),
                    request.replace("head n=", "", 1),
                    "head n=8 k=64 h=64 trace=1\n"):
            proc = subprocess.run([EXE], input=bad, capture_output=True, text=True, timeout=600)
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
            self.assertNotIn("ok", proc.stdout)

    def test_executor_faults_never_yield_a_verdict(self):
        checkpoint, reference = self.checkpoint()
        faults = {"exit-nonzero": ("exit 3\n", "executor"),
                  "unparseable": ("printf 'garbage\\n'\n", "protocol"),
                  "two-lines": ("printf 'ok\\nok\\n'\n", "protocol"),
                  "rejected": ("printf 'err kind=invalid_argument\\n'\n", "invalid_argument")}
        for label, (body, code) in faults.items():
            with self.subTest(fault=label):
                self.assert_error(code, fm.run, checkpoint,
                                  [self.fake_executable(label, body)], reference)
        self.assert_error("io", fm.run, checkpoint, [self.root / "missing-exec"], reference)

    def test_cli_executor_fault_is_nonzero(self):
        checkpoint, reference = self.checkpoint()
        proc = self.cli(checkpoint, "--exe", self.fake_executable("fake", "exit 3\n"),
                        "--reference", reference)
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("RESULT FAIL", proc.stderr)

    # ----- reports and exit codes ------------------------------------------------

    def test_report_exclusive_outside_checkpoint_and_checkpoint_unchanged(self):
        checkpoint, reference = self.checkpoint()
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in Path(checkpoint).iterdir() if path.is_file()}
        output = self.root / "report.json"
        proc = self.cli(checkpoint, "--exe", EXE, "--exe", EXE, "--reference", reference,
                        "--json", output)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads(output.read_text())
        self.assertTrue(report["pass"])
        self.assertEqual(len(report["executors"]), 2)
        self.assertEqual(report["command"][-2:], ["--json", str(output)])
        self.assertEqual(before, {path: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in before})
        self.assertIn("RESULT PASS", proc.stdout)
        json.dumps(report)
        # Exclusive and outside-checkpoint target protection.
        existing = self.root / "existing.json"
        existing.write_text("keep")
        for target in (existing, Path(checkpoint) / "report.json"):
            self.assertNotEqual(self.cli(checkpoint, "--exe", EXE, "--reference", reference,
                                         "--json", target).returncode, 0)
        self.assertEqual(existing.read_text(), "keep")
        self.assertFalse((Path(checkpoint) / "report.json").exists())

    def test_failures_and_skips_never_pass(self):
        import contextlib
        import io
        for code in ("short_read", "io", "executor", "oracle", "mismatch", "protocol",
                     "argument", "map", "invalid_argument"):
            with mock.patch.object(fm, "run", side_effect=fm.ConsumptionError(code, "injected")):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertNotEqual(fm.main([str(self.root), "--exe", str(EXE)]), 0)


def suite_exit(result):
    return int(not result.wasSuccessful() or bool(result.skipped))


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--exe", required=True, type=Path)
    args = parser.parse_args(argv)
    EXE = str(args.exe.absolute())
    if not os.path.isfile(EXE):
        print(f"missing executor: {EXE}", file=sys.stderr)
        return 1
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(FullMoECheckpointTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return suite_exit(result)


if __name__ == "__main__":
    sys.exit(main())
