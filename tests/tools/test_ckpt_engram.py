#!/usr/bin/env python3
"""P0045 synthetic Engram binding, protocol and same-core parity.

Run after df_engram_ckpt_exec is built:
  python3 tests/tools/test_ckpt_engram.py --exe <executor> [--exe <executor>]
Optional sanitizer driver:
  --asan-exe <executor> --asan-preload <libasan.so>
The ASan preload is applied only to that child process, never globally.
Missing weights/executor and every protocol/identity fault fail; no case skips.
All compute here uses the reduced private shape and is reported as non-formal.
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tests" / "attn"))

from tools import ckpt_engram as engram
from test_ckpt_inventory import TINY

EXES = []
EXECUTOR_ENV = {}
TOOL = ROOT / "tools" / "ckpt_engram.py"
TABLE_ROWS = engram.TABLE_ROWS
CFG = {
    **TINY,
    "dim": 64,
    "hc_mult": 4,
    "engram_layer_ids": [1],
    "engram_num_embeddings": [TABLE_ROWS],
    "engram_max_ngram_size": 3,
    "engram_n_heads": 2,
    "engram_head_dim": 32,
}
SHAPE = (64, 4, 32)
D, C, J = SHAPE
N, K = (engram.COPIES + 1) * D, C * J
VALID_E4M3 = tuple(code for code in range(256) if code not in (0x7F, 0xFF))
VALID_BF16 = (0x3F80, 0xBF80, 0x3F00, 0xBF00, 0x4000, 0xC000,
              0x3E80, 0xBE80, 0x4040, 0xC040)
HASH_IDS = engram._hash_id_list(C)


def _scales(rows, cols):
    return bytes(0x7A + (row * 3 + col) % 4
                 for row in range(rows) for col in range(cols))


def _bf16(length, seed):
    return b"".join(VALID_BF16[(seed + 5 * index) % len(VALID_BF16)].to_bytes(2, "little")
                    for index in range(length))


def _matrix(rows, cols, seed):
    return bytes(VALID_E4M3[(seed + 5 * row + 3 * col + col // 7) % len(VALID_E4M3)]
                 for row in range(rows) for col in range(cols))


def _row_weight(row):
    return bytes(VALID_E4M3[(0x11 + 9 * row + 5 * index) % len(VALID_E4M3)]
                 for index in range(J))


def _row_scale(row):
    return bytes(0x7A + (row + index) % 4 for index in range(J // 32))


FIXTURES = {
    engram.EMBED_WEIGHT: {},  # selected rows only
    engram.EMBED_SCALE: {},
    engram.WKV_WEIGHT: _matrix(N, K, 1),
    engram.WKV_SCALE: _scales(N // 32, K // 32),
    engram.Q_WEIGHT: _bf16(engram.COPIES * D, 1),
    engram.K_WEIGHT: _bf16(engram.COPIES * D, 4),
}
for _row in set(HASH_IDS):
    FIXTURES[engram.EMBED_WEIGHT][_row] = _row_weight(_row)
    FIXTURES[engram.EMBED_SCALE][_row] = _row_scale(_row)


def build_sparse_checkpoint(root):
    reference = root / "reference"
    checkpoint = root / "ckpt"
    for path in (reference, checkpoint):
        (path / "inference").mkdir(parents=True)
        (path / "config.json").write_text(json.dumps({"tiny": True}))
        (path / "inference" / "config.json").write_text(json.dumps(CFG))
    expected = engram.bounded.inv.expected_tensors(CFG)
    names = sorted(expected)
    entries, offset = {}, 0
    for name in names:
        item = expected[name]
        dtype = item.storage[0]
        nbytes = 1
        for extent in item.shape:
            nbytes *= extent
        nbytes *= engram.inv.DTYPE_BITS[dtype] // 8
        entries[name] = {"dtype": dtype, "shape": list(item.shape),
                         "data_offsets": [offset, offset + nbytes], "nbytes": nbytes}
        offset += nbytes
    header = {name: {"dtype": entry["dtype"], "shape": entry["shape"],
                     "data_offsets": entry["data_offsets"]}
              for name, entry in entries.items()}
    raw = json.dumps(header).encode()
    path = checkpoint / "model-00001-of-00001.safetensors"
    with path.open("wb") as output:
        output.write(len(raw).to_bytes(8, "little"))
        output.write(raw)
        output.truncate(8 + len(raw) + offset)
    data_start = 8 + len(raw)
    with path.open("r+b") as output:
        for name, data in FIXTURES.items():
            if isinstance(data, dict):
                for row, payload in data.items():
                    begin = entries[name]["data_offsets"][0] + row * len(payload)
                    output.seek(data_start + begin)
                    output.write(payload)
            else:
                output.seek(data_start + entries[name]["data_offsets"][0])
                output.write(data)
    shard = path.name
    (checkpoint / engram.inv.INDEX_NAME).write_text(json.dumps({
        "metadata": {"total_size": offset},
        "weight_map": {name: shard for name in names}}))
    return checkpoint, reference


def expected_chain():
    import engram_expected as independent
    codes = b"".join(FIXTURES[engram.EMBED_WEIGHT][row] for row in HASH_IDS)
    scales = b"".join(FIXTURES[engram.EMBED_SCALE][row] for row in HASH_IDS)

    class Matrix:
        n, k = N, K
        w_codes = FIXTURES[engram.WKV_WEIGHT]
        scale_b = FIXTURES[engram.WKV_SCALE]
    case = engram.input_case(SHAPE, HASH_IDS)
    q = tuple(int.from_bytes(FIXTURES[engram.Q_WEIGHT][index:index + 2], "little")
              for index in range(0, len(FIXTURES[engram.Q_WEIGHT]), 2))
    k = tuple(int.from_bytes(FIXTURES[engram.K_WEIGHT][index:index + 2], "little")
              for index in range(0, len(FIXTURES[engram.K_WEIGHT]), 2))
    return independent.expected_chain(
        case.residual_bf16, HASH_IDS, codes, scales, Matrix(), q, k,
        shape=independent.Shape(engram.COPIES, D, C, J, TABLE_ROWS))


class EngramCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkpoint, self.reference = build_sparse_checkpoint(self.root)

    def assert_error(self, code, function, *args, **kwargs):
        with self.assertRaises(engram.ConsumptionError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.code, code, caught.exception.detail)
        return caught.exception

    def test_synthetic_chain_matches_independent_expectation(self):
        wanted = expected_chain()
        report = engram.run(self.checkpoint, EXES, self.reference, shape=SHAPE,
                            test_shape=True, stage="worktree",
                            hash_ids=HASH_IDS, executor_env=EXECUTOR_ENV)
        self.assertTrue(report["pass"])
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")
        self.assertEqual(report["shape"], {"d": D, "c": C, "j": J})
        self.assertEqual(report["hash_ids"]["values"], list(HASH_IDS))
        self.assertEqual(report["hash_ids"]["source"], "caller supplied")
        self.assertTrue(report["evidence_window"]["stable"])
        lengths = engram._expected_lengths(SHAPE)
        fingerprints = {}
        for name, values in wanted.items():
            self.assertEqual(len(values), lengths[name], name)
            width = 4 if name.endswith("_bits") else 2
            fingerprints[name] = hashlib.sha256(b"".join(
                int(value).to_bytes(width, "little") for value in values)).hexdigest()
            self.assertEqual(report["oracle"]["fields"][name]["sha256"],
                             fingerprints[name], name)
        for executable in report["executors"]:
            self.assertTrue(executable["pass"])
            stages = executable["stages"]
            for name, stage in stages.items():
                self.assertTrue(stage["pass"], name)
                self.assertEqual(stage["expected_sha256"], stage["actual_sha256"], name)
            self.assertEqual(stages["ordinary_output_bf16"]["expected_sha256"],
                             fingerprints["output_bf16"])
            self.assertEqual(stages["trace_output_bf16"]["expected_sha256"],
                             fingerprints["output_bf16"])
            for name in engram.TRACE_FIELDS:
                self.assertEqual(stages["trace_" + name]["expected_sha256"],
                                 fingerprints[name], name)
            self.assertEqual(executable["process"]["returncode"], 0)
            self.assertEqual(executable["process"]["stderr"], "")
            self.assertTrue(stages["ordinary_output_bf16_vs_trace"]["pass"])
        self.assertEqual(report["oracle"]["calls"], 1)
        self.assertEqual(report["fixed"], {"copies": 4, "table_rows": TABLE_ROWS})

    def test_rows_are_exact_same_row_bytes_with_tail_boundary_repeats(self):
        snapshot = engram.bounded.inspect_checkpoint(self.checkpoint, self.reference)
        descriptors = engram.tensor_descriptors(snapshot, SHAPE)
        ids = (TABLE_ROWS - 1, 0, TABLE_ROWS - 1, 5)
        rows = engram.read_rows(snapshot, descriptors, SHAPE, ids)
        self.assertEqual([read["hash_id"] for read in rows.reads], list(ids))
        for column, row in enumerate(ids):
            weight = FIXTURES[engram.EMBED_WEIGHT][row]
            scale = FIXTURES[engram.EMBED_SCALE][row]
            self.assertEqual(rows.w_codes[column * J:(column + 1) * J], weight)
            self.assertEqual(rows.scales[column * (J // 32):(column + 1) * (J // 32)], scale)
            read = rows.reads[column]
            self.assertEqual(read["weight"]["length"], J)
            self.assertEqual(read["scale"]["length"], J // 32)
            self.assertEqual(read["weight"]["sha256"], hashlib.sha256(weight).hexdigest())
        self.assertEqual(rows.w_codes[0:J], rows.w_codes[2 * J:3 * J])
        self.assert_error("input", engram.read_rows, snapshot, descriptors, SHAPE,
                          (TABLE_ROWS,))
        self.assert_error("input", engram.read_rows, snapshot, descriptors, SHAPE,
                          (-1, 0, 1, 2))

    def test_descriptors_are_independent_and_dtype_bound(self):
        snapshot = engram.bounded.inspect_checkpoint(self.checkpoint, self.reference)
        descriptors = engram.tensor_descriptors(snapshot, SHAPE)
        self.assertEqual(tuple(item.name for item in descriptors), engram.TENSOR_ORDER)
        binding = engram.verify_descriptors(snapshot, descriptors, SHAPE)
        self.assertEqual(len(binding), 6)
        by_name = {item["tensor"]: item for item in binding}
        self.assertEqual(by_name[engram.EMBED_WEIGHT]["shape"], [TABLE_ROWS, J])
        self.assertEqual(by_name[engram.EMBED_SCALE]["shape"], [TABLE_ROWS, J // 32])
        self.assertEqual(by_name[engram.WKV_WEIGHT]["length"], N * K)
        self.assertEqual(by_name[engram.WKV_SCALE]["length"], (N // 32) * (K // 32))
        tampered = list(descriptors)
        item = tampered[0]
        tampered[0] = engram.TensorDescriptor(item.name, item.path, item.offset + 1,
                                              item.length, item.dtype, item.shape)
        self.assert_error("descriptor", engram.verify_descriptors, snapshot,
                          tuple(tampered), SHAPE)

    def test_executor_rejects_file_index_and_out_of_file_interval(self):
        snapshot = engram.bounded.inspect_checkpoint(self.checkpoint, self.reference)
        descriptors = engram.tensor_descriptors(snapshot, SHAPE)
        rows = engram.read_rows(snapshot, descriptors, SHAPE, HASH_IDS)
        case = engram.input_case(SHAPE, HASH_IDS)
        request, _ = engram.build_run_request(descriptors, rows, case, SHAPE, True)
        lines = request.splitlines()
        index = next(i for i, line in enumerate(lines) if line.startswith("q_weight "))
        fields = lines[index].split()
        fields[2] = "99"
        bad_index = "\n".join(lines[:index] + [" ".join(fields)] + lines[index + 1:]) + "\n"
        index = next(i for i, line in enumerate(lines) if line.startswith("wkv_weight "))
        fields = lines[index].split()
        fields[3] = str(1 << 40)
        bad_offset = "\n".join(lines[:index] + [" ".join(fields)] + lines[index + 1:]) + "\n"
        for label, text in (("index", bad_index), ("offset", bad_offset)):
            with self.subTest(label=label):
                proc = subprocess.run([EXES[0]], input=text, capture_output=True,
                                      text=True, timeout=120)
                self.assertIn(proc.returncode, (0, 2))
                self.assertGreaterEqual(proc.returncode, 0)
                if proc.returncode == 0:
                    self.assertIn("err kind=", proc.stdout)

    def test_header_identity_is_bounded_before_read(self):
        oversized = self.root / "oversized.safetensors"
        oversized.write_bytes((engram.inv.MAX_HEADER_BYTES + 1).to_bytes(8, "little"))
        self.assert_error("identity", engram._header_identity, oversized)
        truncated = self.root / "truncated.safetensors"
        truncated.write_bytes((100).to_bytes(8, "little") + b"{}")
        self.assert_error("identity", engram._header_identity, truncated)

    def test_protocol_rejects_missing_extra_and_bad_hex(self):
        values = {name: [0] for name in engram.RESPONSE_WIDTHS}
        canonical = "ok ; " + " ; ".join(
            name + "=" + " ".join(format(value, f"0{width}x") for value in values[name])
            for name, width in engram.RESPONSE_WIDTHS.items())
        self.assertEqual(set(engram.parse_response(canonical, "ok")),
                         set(engram.RESPONSE_WIDTHS))
        for text in (canonical.replace("trace_gate_bits=00000000", ""),
                     canonical + " ; extra=00",
                     canonical.replace("trace_sqrt_bits=00000000",
                                       "trace_sqrt_bits=0000000G")):
            self.assert_error("protocol", engram.parse_response, text, "bad")
        self.assert_error("invalid_argument", engram.parse_response,
                          "err kind=invalid_argument detail=x", "err")

    def test_explicit_hash_ids_cli_parser_and_default_report_source(self):
        parsed = engram._parse_hash_ids(",".join(str(value) for value in HASH_IDS), C)
        self.assertEqual(parsed, HASH_IDS)
        target = self.root / "ids.json"
        target.write_text(json.dumps(list(reversed(HASH_IDS))))
        self.assertEqual(engram._parse_hash_ids(str(target), C), tuple(reversed(HASH_IDS)))
        self.assert_error("input", engram._parse_hash_ids, "1,2,3", C)
        large = [(TABLE_ROWS - 1 - index) for index in range(engram.MODEL_SHAPE[1])]
        text = json.dumps(large)
        self.assertGreater(len(text), 255)
        self.assertEqual(engram._parse_hash_ids(text, engram.MODEL_SHAPE[1]),
                         tuple(large))
        report = engram.run(self.checkpoint, EXES, self.reference, shape=SHAPE,
                            test_shape=True, stage="worktree",
                            executor_env=EXECUTOR_ENV)
        self.assertEqual(report["hash_ids"]["source"], "tool default explicit recipe")
        self.assertEqual(report["hash_ids"]["values"],
                         list(engram._hash_id_list(C)))

    def test_worktree_synthetic_and_formal_flags_are_not_faked(self):
        self.assert_error("argument", engram.run, self.checkpoint, EXES,
                          self.reference, stage="formal", test_shape=True, shape=SHAPE)
        report = engram.run(self.checkpoint, EXES, self.reference, shape=SHAPE,
                            test_shape=True, stage="worktree",
                            executor_env=EXECUTOR_ENV)
        self.assertNotEqual(report["evidence_class"], "formal_clean")
        self.assertTrue(report["test_shape"])

    def test_executor_exit_garbage_and_missing_never_skip(self):
        faults = {
            "exit": ("printf 'partial'; exit 3\n", "executor"),
            "garbage": ("printf 'garbage\\n'\n", "protocol"),
            "two": ("printf 'ok\\nok\\n'\n", "protocol"),
        }
        for label, (body, code) in faults.items():
            path = self.root / label
            path.write_text("#!/bin/sh\n" + body)
            path.chmod(0o755)
            with self.subTest(label=label):
                with self.assertRaises(engram.ConsumptionError) as caught:
                    engram.run(self.checkpoint, [path], self.reference, shape=SHAPE,
                               test_shape=True, stage="worktree")
                self.assertEqual(caught.exception.code, code)
                self.assertNotIn("skip", str(caught.exception).lower())
        self.assert_error("io", engram.run, self.checkpoint, [self.root / "missing"],
                          self.reference, shape=SHAPE, test_shape=True,
                          stage="worktree")

    def test_asan_env_is_scoped_to_the_selected_child(self):
        marker = self.root / "asan-marker"
        path = self.root / "asan"
        path.write_text("#!/bin/sh\nprintf '%s' \"$LD_PRELOAD\" > \"$MARKER\"\nexit 3\n")
        path.chmod(0o755)
        with self.assertRaises(engram.ConsumptionError):
            engram.run(self.checkpoint, [path], self.reference, shape=SHAPE,
                       test_shape=True, stage="worktree",
                       executor_env={str(path): {"LD_PRELOAD": "/tmp/libasan.so",
                                                 "MARKER": str(marker)}})
        self.assertEqual(marker.read_text(), "/tmp/libasan.so")
        self.assertNotIn("LD_PRELOAD", os.environ)

    def test_executor_fingerprint_drift_is_detected_after_execution(self):
        real = EXES[0]
        script = self.root / "drifting"
        script.write_text(
            "#!/bin/sh\n"
            "tmp=$(mktemp)\n"
            "out=$(mktemp)\n"
            "trap 'rm -f \"$tmp\" \"$out\"' EXIT\n"
            "cat > \"$tmp\"\n"
            f"\"{real}\" < \"$tmp\" > \"$out\"\n"
            "printf '\\n# drift\\n' >> \"$0\"\n"
            "cat \"$out\"\n")
        script.chmod(0o755)
        with self.assertRaises(engram.ConsumptionError) as caught:
            engram.run(self.checkpoint, [script], self.reference, shape=SHAPE,
                       test_shape=True, stage="worktree")
        self.assertEqual(caught.exception.code, "identity")


def suite_exit(result):
    return int(not result.wasSuccessful() or bool(result.skipped))


def main(argv=None):
    global EXES
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--exe", action="append", default=[], type=Path, required=True)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", default=None)
    args = parser.parse_args(argv)
    if args.asan_exe and not args.asan_preload:
        print("--asan-exe requires --asan-preload", file=sys.stderr)
        return 2
    for executable in args.exe + args.asan_exe:
        if not executable.is_file():
            print(f"missing executor: {executable}", file=sys.stderr)
            return 1
    EXES = [str(path.absolute()) for path in args.exe]
    for path in args.asan_exe:
        EXES.append(str(path.absolute()))
        EXECUTOR_ENV[str(path.absolute())] = {"LD_PRELOAD": args.asan_preload}
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EngramCheckpointTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return suite_exit(result)


if __name__ == "__main__":
    sys.exit(main())
