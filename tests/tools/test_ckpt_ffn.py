#!/usr/bin/env python3
"""P0037 synthetic fixed-layer FFN checkpoint binding and fault acceptance.

Run only after df_ffn_ckpt_exec is built:
  python3 tests/tools/test_ckpt_ffn.py --exe <df_ffn_ckpt_exec>
The fixture is local and synthetic; no real checkpoint payload is accessed.
"""

import argparse
import hashlib
import json
import math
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

from tools import ckpt_ffn as ff
from test_ckpt_inventory import TINY, build_checkpoint

EXE = None
TOOL = ROOT / "tools" / "ckpt_ffn.py"
CFG = {**TINY, "dim": 64, "moe_inter_dim": 64, "n_routed_experts": 16,
       "n_activated_experts": 6, "hc_mult": 4, "engram_layer_ids": [0, 2]}
N, D, I = CFG["n_routed_experts"], CFG["dim"], CFG["moe_inter_dim"]
FP8_CODES = (0x00, 0x20, 0x28, 0x30, 0x38, 0x40, 0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xC0)


def _stream(name, nbytes):
    out = bytearray()
    counter = 0
    while len(out) < nbytes:
        out += hashlib.sha256(f"{name}:{counter}".encode()).digest()
        counter += 1
    return bytes(out[:nbytes])


def valid_data(name, dtype, nbytes):
    raw = _stream(name, nbytes)
    if dtype == "BF16":
        return b"".join((0x3C00 | (int.from_bytes(raw[index:index + 2], "little") & 0x3FF))
                        .to_bytes(2, "little") for index in range(0, nbytes, 2))
    if dtype == "F32":
        return b"".join((0x3E000000 | (int.from_bytes(raw[index:index + 4], "little") & 0x1FFFFF))
                        .to_bytes(4, "little") for index in range(0, nbytes, 4))
    if dtype == "F8_E8M0":
        return bytes(0x70 | (value & 0x0F) for value in raw)
    if dtype == "F8_E4M3":
        return bytes(FP8_CODES[value % len(FP8_CODES)] for value in raw)
    if dtype == "I8":
        return bytes(raw)
    return bytes(nbytes)


def raw_offsets(checkpoint, name):
    index = json.loads((Path(checkpoint) / "model.safetensors.index.json").read_text())
    shard = Path(checkpoint) / index["weight_map"][name]
    blob = shard.read_bytes()
    header_length = int.from_bytes(blob[:8], "little")
    entry = json.loads(blob[8:8 + header_length])[name]
    begin, end = entry["data_offsets"]
    return str(shard.absolute()), 8 + header_length + begin, end - begin, entry["dtype"], tuple(entry["shape"])


def expected_payload(checkpoint, name):
    _, _, length, dtype, _ = raw_offsets(checkpoint, name)
    return valid_data(name, dtype, length)


def bound_payload(checkpoint, name):
    path, offset, length, _, _ = raw_offsets(checkpoint, name)
    with open(path, "rb") as source:
        source.seek(offset)
        payload = source.read(length)
    if len(payload) != length:
        raise AssertionError(f"short fixture payload for {name}: {len(payload)} != {length}")
    return payload


class FfnCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def checkpoint(self, name="fixture", cfg=CFG, data=valid_data, mutate=None):
        checkpoint, reference = build_checkpoint(self.root / name, cfg=cfg, n_shards=3,
                                                 data=data, mutate=mutate)
        return Path(checkpoint), Path(reference)

    def assert_error(self, code, function, *args):
        with self.assertRaises(ff.ConsumptionError) as caught:
            function(*args)
        self.assertEqual(caught.exception.code, code, caught.exception.detail)
        return caught.exception

    def cli(self, *args):
        return subprocess.run([sys.executable, str(TOOL), *map(str, args)],
                              capture_output=True, text=True, timeout=600)

    def fake_executable(self, name, body):
        path = self.root / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)
        return path

    def test_schema_descriptors_and_independent_binding(self):
        checkpoint, reference = self.checkpoint(name="fixture with spaces")
        snapshot = ff.full.bounded.inspect_checkpoint(checkpoint, reference)
        n, d, inter = ff._dimensions(snapshot)
        descriptors = ff.tensor_descriptors(snapshot, n, d, inter)
        self.assertEqual((n, d, inter), (N, D, I))
        self.assertEqual(len(descriptors), 2 + 6 + N * 6 + 4)
        self.assertEqual(ff.verify_descriptors(snapshot, descriptors), len(descriptors))
        for tensor in descriptors:
            path, offset, length, _, _ = raw_offsets(checkpoint, tensor.name)
            self.assertEqual((tensor.path, tensor.offset, tensor.length), (path, offset, length))
        hc = ff.read_hc(snapshot, d)
        self.assertEqual(set(hc.storage), {f"{ff.HC_PREFIX}_{part}" for part in ("fn", "base", "scale")} |
                         {ff.NORM_NAME})
        for read in hc.reads:
            path, offset, length, dtype, _ = raw_offsets(checkpoint, read["tensor"])
            self.assertEqual((read["shard"], read["offset"], read["length"], read["dtype"]),
                             (path, offset, length, dtype))
            self.assertEqual(read["sha256"],
                             hashlib.sha256(expected_payload(checkpoint, read["tensor"])).hexdigest())
        residual, pre = next(iter(ff.input_case(d).values()))
        request, files = ff.build_request(snapshot, n, d, inter, residual, pre, descriptors)
        self.assertTrue(any(" " in path for path in files))
        file_lines = [line for line in request.splitlines() if line.startswith("file ")]
        self.assertTrue(file_lines)
        self.assertTrue(all(len(line.split()) == 3 for line in file_lines))
        good = subprocess.run([EXE], input=request, capture_output=True, text=True, timeout=600)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertIn("ordinary_out", ff.parse_response(good.stdout.strip(), "space-path"))
        by_name = {tensor.name: tensor for tensor in descriptors}
        self.assertNotEqual((by_name[f"{ff.HC_PREFIX}_fn"].path,
                             by_name[f"{ff.HC_PREFIX}_fn"].offset),
                            (by_name[f"{ff.HC_PREFIX}_base"].path,
                             by_name[f"{ff.HC_PREFIX}_base"].offset))

    def test_hc_actual_f32_and_bf16_storage_are_widened(self):
        targets = tuple(f"{ff.HC_PREFIX}_{part}" for part in ("fn", "base", "scale"))

        def literal_codes(payload, width):
            self.assertEqual(len(payload) % width, 0)
            return tuple(int.from_bytes(payload[index:index + width], "little")
                         for index in range(0, len(payload), width))

        checkpoint, reference = self.checkpoint(name="f32")
        snapshot = ff.full.bounded.inspect_checkpoint(checkpoint, reference)
        hc = ff.read_hc(snapshot, D)
        f32_values = dict(zip(targets, (hc.fn, hc.base, hc.scale)))
        for name in targets:
            self.assertEqual(f32_values[name],
                             literal_codes(bound_payload(checkpoint, name), 4), name)

        def checkpoint_with_storage(name, bf16_targets):
            bf16_targets = frozenset(bf16_targets)

            def retype(tensors):
                for tensor in tensors:
                    if tensor[0] in bf16_targets:
                        tensor[1] = "BF16"
                return tensors

            def storage_data(tensor_name, dtype, nbytes):
                if tensor_name not in targets:
                    return valid_data(tensor_name, dtype, nbytes)
                bf16 = valid_data(tensor_name, "BF16", nbytes // 2)
                if tensor_name in bf16_targets:
                    return bf16
                return b"".join((code << 16).to_bytes(4, "little")
                                for code in literal_codes(bf16, 2))

            return self.checkpoint(name=name, data=storage_data, mutate=retype)

        bf16_checkpoint, bf16_reference = checkpoint_with_storage("bf16", targets)
        bf16_snapshot = ff.full.bounded.inspect_checkpoint(bf16_checkpoint, bf16_reference)
        bf16_hc = ff.read_hc(bf16_snapshot, D)
        bf16_values = dict(zip(targets, (bf16_hc.fn, bf16_hc.base, bf16_hc.scale)))
        for name in targets:
            expected = tuple(code << 16 for code in
                             literal_codes(bound_payload(bf16_checkpoint, name), 2))
            self.assertEqual(bf16_hc.storage[name], "BF16")
            self.assertEqual(bf16_values[name], expected, name)

        mixed_bf16 = {targets[0], targets[2]}
        mixed_checkpoint, mixed_reference = checkpoint_with_storage("mixed", mixed_bf16)
        mixed_snapshot = ff.full.bounded.inspect_checkpoint(mixed_checkpoint, mixed_reference)
        mixed_hc = ff.read_hc(mixed_snapshot, D)
        mixed_values = dict(zip(targets, (mixed_hc.fn, mixed_hc.base, mixed_hc.scale)))
        for name in targets:
            width = 2 if name in mixed_bf16 else 4
            source = literal_codes(bound_payload(mixed_checkpoint, name), width)
            expected = tuple(code << 16 for code in source) if width == 2 else source
            self.assertEqual(mixed_hc.storage[name], "BF16" if width == 2 else "F32")
            self.assertEqual(mixed_values[name], expected, name)
            self.assertEqual(mixed_values[name], bf16_values[name], name)

        n, d, inter = ff._dimensions(bf16_snapshot)
        bf16_descriptors = ff.tensor_descriptors(bf16_snapshot, n, d, inter)
        mixed_descriptors = ff.tensor_descriptors(mixed_snapshot, n, d, inter)
        with mock.patch.object(ff, "ref_trace_ffn", wraps=ff.ref_trace_ffn) as oracle:
            _, expectations = ff._fresh_evidence(
                bf16_snapshot, n, d, inter, bf16_descriptors)
            bf16_records, _ = ff.verify(
                bf16_snapshot, n, d, inter, expectations, bf16_descriptors, [EXE])
            mixed_records, _ = ff.verify(
                mixed_snapshot, n, d, inter, expectations, mixed_descriptors, [EXE])
        self.assertEqual(oracle.call_count, 1)
        self.assertTrue(bf16_records[0]["cases"][0]["pass"])
        self.assertTrue(mixed_records[0]["cases"][0]["pass"])

    def test_dtype_shape_missing_and_misaligned_descriptors_fail(self):
        bad_hc_cfg = {**CFG, "hc_mult": 2}
        checkpoint, reference = self.checkpoint(name="hc-shape", cfg=bad_hc_cfg)
        snapshot = ff.full.bounded.inspect_checkpoint(checkpoint, reference)
        self.assert_error("structure", ff._dimensions, snapshot)

        def mutate_dtype(tensors):
            for tensor in tensors:
                if tensor[0] == ff.NORM_NAME:
                    tensor[1] = "F32"
                    tensor[3] = bytes(math.prod(tensor[2]) * 4)
            return tensors

        checkpoint, reference = self.checkpoint(name="dtype", mutate=mutate_dtype)
        self.assert_error("dtype", ff.full.bounded.inspect_checkpoint, checkpoint, reference)

        def mutate_shape(tensors):
            for tensor in tensors:
                if tensor[0] == f"{ff.HC_PREFIX}_base":
                    tensor[2] = (4, 6)
            return tensors

        checkpoint, reference = self.checkpoint(name="shape", mutate=mutate_shape)
        self.assert_error("shape", ff.full.bounded.inspect_checkpoint, checkpoint, reference)

        for target in (f"{ff.HC_PREFIX}_fn", ff.NORM_NAME):
            with self.subTest(missing=target):
                def drop(tensors, target=target):
                    return [tensor for tensor in tensors if tensor[0] != target]
                checkpoint, reference = self.checkpoint(
                    name="missing-" + target.rsplit(".", 1)[-1], mutate=drop)
                self.assert_error("missing", ff.full.bounded.inspect_checkpoint,
                                  checkpoint, reference)

        checkpoint, reference = self.checkpoint(name="descriptor")
        snapshot = ff.full.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = ff.tensor_descriptors(snapshot, N, D, I)
        target = f"{ff.HC_PREFIX}_fn"
        wrong = [item if item.name != target else ff.full.Tensor(item.name, item.path,
                                                                  item.offset + 1, item.length)
                 for item in descriptors]
        self.assert_error("descriptor", ff.verify_descriptors, snapshot, wrong)
        norm = next(item for item in descriptors if item.name == ff.NORM_NAME)
        unaligned = [item if item.name != ff.NORM_NAME else
                     ff.full.Tensor(item.name, item.path, item.offset, item.length - 1)
                     for item in descriptors]
        residual, pre = next(iter(ff.input_case(D).values()))
        request, _ = ff.build_request(snapshot, N, D, I, residual, pre, unaligned)
        proc = subprocess.run([EXE], input=request, capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assert_error("map", ff.parse_response, proc.stdout.strip(), "misaligned")
        self.assertGreater(norm.length, 1)

    def test_oracle_once_and_executor_closure(self):
        checkpoint, reference = self.checkpoint()
        with mock.patch.object(ff, "ref_trace_ffn", wraps=ff.ref_trace_ffn) as oracle:
            report = ff.run(checkpoint, [EXE, EXE], reference)
        self.assertEqual(oracle.call_count, 1)
        self.assertEqual(report["oracle"]["calls"], 1)
        self.assertEqual(len(report["executors"]), 2)
        self.assertEqual(report["expert_table"]["descriptors"], 2 + 6 + N * 6 + 4)
        self.assertGreater(report["comparisons"]["total"], 0)
        expected_stages = {
            "ordinary_out", "ordinary_next_pre", "ordinary_collapsed",
            "ordinary_normalized", "ordinary_moe", "trace_out", "trace_next_pre",
            "trace_post", "trace_comb", "trace_collapsed", "trace_normalized",
            "trace_moe", "ordinary_out_vs_trace_out",
            "ordinary_next_pre_vs_trace_next_pre",
            "ordinary_collapsed_vs_trace_collapsed",
            "ordinary_normalized_vs_trace_normalized", "ordinary_moe_vs_trace_moe",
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
            self.assertEqual(case["stages"]["ordinary_out"]["expected_sha256"],
                             case["stages"]["trace_out"]["expected_sha256"])
            self.assertEqual(case["stages"]["ordinary_out"]["actual_sha256"],
                             case["stages"]["trace_out"]["actual_sha256"])
        self.assertEqual(len(report["inputs"]), 1)
        self.assertNotEqual(report["inputs_recipe"]["incoming_pre_fp32_bits"],
                            [0x3F800000, 0, 0, 0])
        self.assertTrue(report["sources"])
        self.assertIn("git_sha", report)
        self.assertIn("version", report)
        self.assertIn("dirty", report)
        self.assertGreater(len(report["mapping"]["read_intervals"]), 4)

    def test_synchronized_ordinary_trace_tamper_still_fails_oracle_comparison(self):
        checkpoint, reference = self.checkpoint(name="tampered-ok")
        snapshot = ff.full.bounded.inspect_checkpoint(checkpoint, reference)
        n, d, inter = ff._dimensions(snapshot)
        descriptors = ff.tensor_descriptors(snapshot, n, d, inter)
        with mock.patch.object(ff, "ref_trace_ffn", wraps=ff.ref_trace_ffn) as oracle:
            _, expectations = ff._fresh_evidence(snapshot, n, d, inter, descriptors)
        self.assertEqual(oracle.call_count, 1)
        expectation = expectations[0]
        fields = {
            "ordinary_out": list(expectation["out"]),
            "ordinary_next_pre": list(expectation["next_pre"]),
            "ordinary_collapsed": list(expectation["collapsed"]),
            "ordinary_normalized": list(expectation["normalized"]),
            "ordinary_moe": list(expectation["moe"]),
            "trace_out": list(expectation["out"]),
            "trace_next_pre": list(expectation["next_pre"]),
            "trace_post": list(expectation["post"]),
            "trace_comb": list(expectation["comb"]),
            "trace_collapsed": list(expectation["collapsed"]),
            "trace_normalized": list(expectation["normalized"]),
            "trace_moe": list(expectation["moe"]),
        }
        tampered = fields["ordinary_out"][0] ^ 1
        fields["ordinary_out"][0] = tampered
        fields["trace_out"][0] = tampered
        response = "ok" + "".join(
            f" ; {name}=" + " ".join(f"{value:x}" for value in values)
            for name, values in fields.items()) + "\n"
        completed = subprocess.CompletedProcess([EXE], 0, response, "")
        with mock.patch.object(ff.subprocess, "run", return_value=completed):
            self.assert_error("mismatch", ff.verify, snapshot, n, d, inter,
                              expectations, descriptors, [EXE])

    def test_normalized_input_decides_route_not_old_full_moe_input(self):
        checkpoint, reference = self.checkpoint()
        snapshot = ff.full.bounded.inspect_checkpoint(checkpoint, reference)
        n, d, inter = ff._dimensions(snapshot)
        gate = ff.full.read_gate(snapshot, n, d)
        hc = ff.read_hc(snapshot, d)
        experts = ff.full.read_experts(snapshot, range(n), inter, d)
        shared = ff.full.shared_payloads(snapshot, inter, d)
        case = ff.oracle_cases(gate, experts, shared, hc, ff.input_case(d))[0]
        gate_matrix = ff.GateMatrix(n, d, gate.weight)
        collapsed_like_old = tuple(case.residual[:d])
        normalized_route = ff.trace_route(case.trace.normalized_bf16, gate_matrix,
                                          tuple(gate.bias))
        old_route = ff.trace_route(collapsed_like_old, gate_matrix, tuple(gate.bias))
        self.assertEqual((case.route.indices, case.route.weights_bits),
                         (normalized_route.indices, normalized_route.weights_bits))
        self.assertNotEqual(case.trace.normalized_bf16, collapsed_like_old)
        self.assertNotEqual((old_route.indices, old_route.weights_bits),
                            (normalized_route.indices, normalized_route.weights_bits))

        routed = tuple(ff.full._expert(experts[index][3]) for index in range(n))
        shared_matrices = tuple(ff.full._shared_matrix(shared[matrix])
                                for matrix in ff.full.MATRICES)
        wrong_moe = ff.full.ref_trace_moe(collapsed_like_old, gate_matrix, tuple(gate.bias),
                                          routed, *shared_matrices).output_bf16
        expectation = ff._expectation(case)
        fields = {
            "ordinary_out": list(expectation["out"]),
            "ordinary_next_pre": list(expectation["next_pre"]),
            "ordinary_collapsed": list(expectation["collapsed"]),
            "ordinary_normalized": list(collapsed_like_old),
            "ordinary_moe": list(wrong_moe),
            "trace_out": list(expectation["out"]),
            "trace_next_pre": list(expectation["next_pre"]),
            "trace_post": list(expectation["post"]),
            "trace_comb": list(expectation["comb"]),
            "trace_collapsed": list(expectation["collapsed"]),
            "trace_normalized": list(collapsed_like_old),
            "trace_moe": list(wrong_moe),
        }
        response = "ok" + "".join(
            f" ; {name}=" + " ".join(f"{value:x}" for value in values)
            for name, values in fields.items()) + "\n"
        completed = subprocess.CompletedProcess([EXE], 0, response, "")
        descriptors = ff.tensor_descriptors(snapshot, n, d, inter)
        with mock.patch.object(ff.subprocess, "run", return_value=completed):
            self.assert_error("mismatch", ff.verify, snapshot, n, d, inter,
                              [expectation], descriptors, [EXE])

    def test_payload_binding_and_production_faults_fail_closed(self):
        checkpoint, reference = self.checkpoint()
        snapshot = ff.full.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = ff.tensor_descriptors(snapshot, N, D, I)
        residual, pre = next(iter(ff.input_case(D).values()))
        request, _ = ff.build_request(snapshot, N, D, I, residual, pre, descriptors)
        good = subprocess.run([EXE], input=request, capture_output=True, text=True, timeout=600)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertIn("ordinary_out", ff.parse_response(good.stdout.strip(), "good"))

        target = f"{ff.HC_PREFIX}_fn"
        truncated = [item if item.name != target else ff.full.Tensor(item.name, item.path,
                                                                      item.offset, item.length - 4)
                     for item in descriptors]
        request, _ = ff.build_request(snapshot, N, D, I, residual, pre, truncated)
        proc = subprocess.run([EXE], input=request, capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assert_error("invalid_argument", ff.parse_response, proc.stdout.strip(), "short-hc")

        outside = [item if item.name != target else ff.full.Tensor(item.name, item.path,
                                                                    1 << 40, item.length)
                   for item in descriptors]
        request, _ = ff.build_request(snapshot, N, D, I, residual, pre, outside)
        proc = subprocess.run([EXE], input=request, capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assert_error("map", ff.parse_response, proc.stdout.strip(), "outside")

        malformed = request.replace("hc.fn f32", "hc.fn u8", 1)
        proc = subprocess.run([EXE], input=malformed, capture_output=True, text=True, timeout=600)
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("ok", proc.stdout)

    def test_missing_weight_and_executor_faults_are_nonzero_without_skip(self):
        def drop(tensors):
            return [tensor for tensor in tensors if tensor[0] != ff.NORM_NAME]

        checkpoint, reference = self.checkpoint(name="missing", mutate=drop)
        proc = self.cli(checkpoint, "--exe", EXE, "--reference", reference)
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("RESULT FAIL", proc.stderr)
        self.assertNotIn("skip", (proc.stdout + proc.stderr).lower())

        checkpoint, reference = self.checkpoint(name="fault")
        faults = {
            "exit": ("exit 3\n", "executor"),
            "garbage": ("printf 'garbage\\n'\n", "protocol"),
            "two": ("printf 'ok\\nok\\n'\n", "protocol"),
            "reject": ("printf 'err kind=invalid_argument\\n'\n", "invalid_argument"),
        }
        for name, (body, code) in faults.items():
            self.assert_error(code, ff.run, checkpoint, [self.fake_executable(name, body)], reference)
        self.assert_error("io", ff.run, checkpoint, [self.root / "missing-exe"], reference)

    def test_report_is_exclusive_outside_checkpoint_and_checkpoint_unchanged(self):
        checkpoint, reference = self.checkpoint()
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in checkpoint.iterdir() if path.is_file()}
        output = self.root / "report.json"
        proc = self.cli(checkpoint, "--exe", EXE, "--reference", reference, "--json", output)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads(output.read_text())
        self.assertTrue(report["pass"])
        self.assertEqual(before, {path: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in checkpoint.iterdir() if path.is_file()})
        existing = self.root / "existing.json"
        existing.write_text("keep")
        for target in (existing, checkpoint / "report.json"):
            rejected = self.cli(checkpoint, "--exe", EXE, "--reference", reference,
                                "--json", target)
            self.assertNotEqual(rejected.returncode, 0)
        self.assertEqual(existing.read_text(), "keep")
        self.assertFalse((checkpoint / "report.json").exists())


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
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FfnCheckpointTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return suite_exit(result)


if __name__ == "__main__":
    sys.exit(main())
