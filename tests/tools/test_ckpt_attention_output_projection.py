#!/usr/bin/env python3
"""P0039 synthetic checkpoint conversion, binding, parity and failure tests.

Run only after df_attention_output_projection_ckpt_exec is built:
  python3 tests/tools/test_ckpt_attention_output_projection.py --exe <executor>
Missing executors and every protocol/identity fault fail; no case skips.
"""

import argparse
import hashlib
import io
import json
import math
import os
import struct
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

from tools import ckpt_attention_output_projection as op
from test_ckpt_inventory import TINY, build_checkpoint

EXE = None
TOOL = ROOT / "tools" / "ckpt_attention_output_projection.py"
CFG = {**TINY, "dim": 64, "n_heads": 4, "head_dim": 32,
       "o_groups": 2, "o_lora_rank": 32}
SHAPE = (CFG["dim"], CFG["o_groups"], CFG["o_lora_rank"],
         CFG["n_heads"] * CFG["head_dim"] // CFG["o_groups"])
D, G, N, K = SHAPE
M = G * N
PREFIX = "layers.0.attn"
CODES = (0x00, 0x20, 0x28, 0x30, 0x38, 0x40,
         0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xC0)


def weight_bytes(short):
    rows, cols = ((M, K) if short == "wo_a" else (D, M))
    seed = 3 if short == "wo_a" else 7
    return bytes(CODES[(seed + 5 * row + 3 * col + col // 9) % len(CODES)]
                 for row in range(rows) for col in range(cols))


def scale_bytes(short):
    rows, cols = ((M, K) if short == "wo_a" else (D, M))
    seed = 1 if short == "wo_a" else 2
    return bytes(0x7A + (seed + 3 * band + block) % 4
                 for band in range(rows // 32) for block in range(cols // 32))


def fixture_data(name, dtype, nbytes):
    for short in ("wo_a", "wo_b"):
        if name == f"{PREFIX}.{short}.weight":
            data = weight_bytes(short)
            assert len(data) == nbytes
            return data
        if name == f"{PREFIX}.{short}.scale":
            data = scale_bytes(short)
            assert len(data) == nbytes
            return data
    return bytes(nbytes)


def raw_offsets(checkpoint, name):
    index = json.loads((Path(checkpoint) / "model.safetensors.index.json").read_text())
    path = Path(checkpoint) / index["weight_map"][name]
    blob = path.read_bytes()
    header_length = int.from_bytes(blob[:8], "little")
    entry = json.loads(blob[8:8 + header_length])[name]
    begin, end = entry["data_offsets"]
    return (str(path.absolute()), 8 + header_length + begin, end - begin,
            entry["dtype"], tuple(entry["shape"]))


def encoded_response(fields):
    chunks = []
    for name, width in op.RESPONSE_WIDTHS.items():
        chunks.append(name + "=" + " ".join(format(value, f"0{width}x")
                                               for value in fields[name]))
    return "ok ; " + " ; ".join(chunks)


def suite_exit(result):
    return int(not result.wasSuccessful() or bool(result.skipped))


class CheckpointOutputProjectionTests(unittest.TestCase):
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
        return op.base.bounded.inspect_checkpoint(checkpoint, reference), checkpoint, reference

    def assert_error(self, code, function, *args, **kwargs):
        with self.assertRaises(op.ConsumptionError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.code, code, caught.exception.detail)
        return caught.exception

    def copy_executable(self, name="executor"):
        target = self.root / name
        target.write_bytes(Path(EXE).read_bytes())
        target.chmod(0o755)
        return target

    def run_tool(self, checkpoint, reference, executables=None):
        executables = [EXE, EXE] if executables is None else executables
        return op.run(checkpoint, executables, reference, shape=SHAPE, test_shape=True)

    def fake_executable(self, name, body):
        path = self.root / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)
        return path

    def delegated_executable(self, name, action):
        path = self.root / name
        path.write_text(
            "#!/usr/bin/env python3\n"
            "import os, pathlib, subprocess, sys\n"
            f"REAL={EXE!r}\nACTION={action!r}\n"
            "request=sys.stdin.read()\n"
            "proc=subprocess.run([REAL], input=request, capture_output=True, text=True)\n"
            "stdout=proc.stdout\n"
            "if request.startswith('head op=run') and proc.returncode == 0:\n"
            "    if ACTION == 'mismatch':\n"
            "        marker='output_bf16='\n"
            "        at=stdout.find(marker)+len(marker)\n"
            "        stdout=stdout[:at]+('0000' if stdout[at:at+4] != '0000' else '0001')+stdout[at+4:]\n"
            "    elif ACTION == 'converted':\n"
            "        lines=request.splitlines(); files={}\n"
            "        for line in lines:\n"
            "            fields=line.split()\n"
            "            if fields and fields[0] == 'file': files[int(fields[1])]=bytes.fromhex(fields[2]).decode()\n"
            "        target=pathlib.Path(files[0]); data=bytearray(target.read_bytes()); data[0]^=1; target.write_bytes(data)\n"
            "    elif ACTION == 'self':\n"
            "        with open(sys.argv[0], 'ab') as source: source.write(b'\\n# drift')\n"
            "    elif ACTION == 'checkpoint':\n"
            "        lines=request.splitlines(); files={}\n"
            "        for line in lines:\n"
            "            fields=line.split()\n"
            "            if fields and fields[0] == 'file': files[int(fields[1])]=bytes.fromhex(fields[2]).decode()\n"
            "            if fields and fields[0] == 'wo_b_scale': descriptor=fields\n"
            "        target=pathlib.Path(files[int(descriptor[2])]); data=bytearray(target.read_bytes()); data[int(descriptor[3])]^=1; target.write_bytes(data)\n"
            "    elif ACTION == 'missing_end':\n"
            "        lines=request.splitlines(); file0=next(line.split()[2] for line in lines if line.startswith('file 0 ')); pathlib.Path(bytes.fromhex(file0).decode()).unlink()\n"
            "sys.stdout.write(stdout); sys.stderr.write(proc.stderr); sys.exit(proc.returncode)\n")
        path.chmod(0o755)
        return path

    # Binding, inventory runtime/storage distinction, and independent offsets.
    def test_fixed_contract_and_runtime_storage_are_exact(self):
        self.assertEqual(op.MODEL_SHAPE, (5120, 8, 1024, 4096))
        layout = op.expected_layout()
        self.assertEqual(tuple(layout), op.TENSOR_ORDER)
        self.assertEqual(layout[f"{PREFIX}.wo_a.weight"],
                         ("bfloat16", (8192, 4096), "F8_E4M3"))
        self.assertEqual(layout[f"{PREFIX}.wo_a.scale"],
                         (None, (256, 128), "F8_E8M0"))
        self.assertEqual(layout[f"{PREFIX}.wo_b.weight"],
                         ("float8_e4m3fn", (5120, 8192), "F8_E4M3"))
        self.assertEqual(layout[f"{PREFIX}.wo_b.scale"],
                         ("float8_e8m0fnu", (160, 256), "F8_E8M0"))
        self.assertEqual(op.BLOCK, 32)

    def test_descriptors_independently_match_name_dtype_shape_offset_and_bytes(self):
        snapshot, checkpoint, _ = self.snapshot()
        descriptors = op.tensor_descriptors(snapshot, SHAPE)
        binding = op.verify_descriptors(snapshot, descriptors, SHAPE)
        self.assertEqual(len(binding), 4)
        self.assertTrue(all(record["pass"] and record["source"].startswith("independent")
                            for record in binding))
        for descriptor in descriptors:
            path, offset, length, dtype, shape = raw_offsets(checkpoint, descriptor.name)
            self.assertEqual((descriptor.path, descriptor.offset, descriptor.length,
                              descriptor.dtype, descriptor.shape),
                             (path, offset, length, dtype, shape))
            identity = op.descriptor_identity(descriptor)
            expected = fixture_data(descriptor.name, dtype, length)
            self.assertEqual(identity["sha256"], hashlib.sha256(expected).hexdigest())
        wo_a = {d.name: d for d in descriptors}[f"{PREFIX}.wo_a.weight"]
        self.assertEqual(snapshot.expected[wo_a.name].runtime, "bfloat16")
        self.assertEqual(wo_a.dtype, "F8_E4M3")
        self.assertIsNone(snapshot.expected[f"{PREFIX}.wo_a.scale"].runtime)

    def test_wrong_binding_dtype_shape_and_offset_are_rejected(self):
        snapshot, _, _ = self.snapshot()
        descriptors = list(op.tensor_descriptors(snapshot, SHAPE))
        target = descriptors[0]
        variants = (
            op.TensorDescriptor(target.name + "x", target.path, target.offset,
                                target.length, target.dtype, target.shape),
            op.TensorDescriptor(target.name, target.path, target.offset + 1,
                                target.length, target.dtype, target.shape),
            op.TensorDescriptor(target.name, target.path, target.offset,
                                target.length, "BF16", target.shape),
            op.TensorDescriptor(target.name, target.path, target.offset,
                                target.length, target.dtype, (32, 128)),
        )
        for replacement in variants:
            with self.subTest(replacement=replacement):
                changed = [replacement if item.name == target.name else item
                           for item in descriptors]
                self.assert_error("descriptor", op.verify_descriptors,
                                  snapshot, changed, SHAPE)

        def reshape(tensors):
            for tensor in tensors:
                if tensor[0] == f"{PREFIX}.wo_a.weight":
                    tensor[2] = (32, 128)
            return tensors
        checkpoint, reference = self.checkpoint("shape", mutate=reshape)
        self.assert_error("shape", op.base.bounded.inspect_checkpoint,
                          checkpoint, reference)

        def retype(tensors):
            for tensor in tensors:
                if tensor[0] == f"{PREFIX}.wo_a.weight":
                    tensor[1] = "BF16"
                    tensor[3] = bytes(math.prod(tensor[2]) * 2)
            return tensors
        checkpoint, reference = self.checkpoint("dtype", mutate=retype)
        self.assert_error("dtype", op.base.bounded.inspect_checkpoint,
                          checkpoint, reference)

    # Conversion is production-created, then independently verified in full.
    def test_conversion_request_uses_raw_wo_a_and_exclusive_external_output(self):
        snapshot, checkpoint, _ = self.snapshot()
        descriptors = op.tensor_descriptors(snapshot, SHAPE)
        output = self.root / "converted.bf16"
        request = op.conversion_request(descriptors, output, SHAPE, True)
        self.assertIn(f"head op=convert rows={M} cols={K} test=1", request)
        self.assertIn("wo_a_weight f8_e4m3", request)
        self.assertIn("wo_a_scale f8_e8m0", request)
        self.assertIn(f"output {os.fsencode(output.absolute()).hex()}", request)
        self.assertNotIn("wo_b_weight", request)
        self.assertFalse(output.exists())
        self.assertFalse(output.resolve().is_relative_to(checkpoint.resolve()))

    def test_full_conversion_matches_ref_and_detects_layout_or_content_fault(self):
        snapshot, _, _ = self.snapshot()
        descriptors = op.tensor_descriptors(snapshot, SHAPE)
        output = self.root / "converted.bf16"
        response, _ = op._execute(EXE, op.conversion_request(
            descriptors, output, SHAPE, True), "convert")
        self.assertEqual(op.parse_conversion_response(response, "convert"), M * K * 2)
        verified = op.verify_conversion(descriptors, output, SHAPE)
        self.assertEqual(verified["elements"], M * K)
        self.assertEqual(verified["bands"], M // 32)
        self.assertEqual(verified["block"], 32)

        blob = bytearray(output.read_bytes())
        blob[-2] ^= 1
        bad = self.root / "bad.bf16"
        bad.write_bytes(blob)
        self.assert_error("conversion_mismatch", op.verify_conversion,
                          descriptors, bad, SHAPE)

        by_name = {item.name: item for item in descriptors}
        scale = by_name[f"{PREFIX}.wo_a.scale"]
        shifted = op.TensorDescriptor(scale.name, scale.path, scale.offset + 1,
                                      scale.length, scale.dtype, scale.shape)
        wrong = tuple(shifted if item.name == scale.name else item
                      for item in descriptors)
        self.assert_error("conversion_mismatch", op.verify_conversion,
                          wrong, output, SHAPE)

    def test_executor_conversion_refuses_existing_output_and_bad_layout(self):
        snapshot, _, _ = self.snapshot()
        descriptors = list(op.tensor_descriptors(snapshot, SHAPE))
        output = self.root / "existing.bf16"
        output.write_bytes(b"keep")
        proc = subprocess.run([EXE], input=op.conversion_request(
            descriptors, output, SHAPE, True), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assert_error("io", op.parse_conversion_response, proc.stdout.strip(), "existing")
        self.assertEqual(output.read_bytes(), b"keep")

        scale_name = f"{PREFIX}.wo_a.scale"
        malformed = [op.TensorDescriptor(item.name, item.path, item.offset,
                                         item.length - 1, item.dtype, item.shape)
                     if item.name == scale_name else item for item in descriptors]
        fresh = self.root / "fresh.bf16"
        proc = subprocess.run([EXE], input=op.conversion_request(
            malformed, fresh, SHAPE, True), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assert_error("invalid_argument", op.parse_conversion_response,
                          proc.stdout.strip(), "short scale")
        self.assertFalse(fresh.exists())

    # Same verified payload drives ordinary, trace, and every executor.
    def test_small_shape_real_conversion_ordinary_trace_and_all_stage_parity(self):
        checkpoint, reference = self.checkpoint()
        report = self.run_tool(checkpoint, reference)
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], "P0039")
        self.assertEqual(report["shape"], {"d": D, "g": G, "n": N, "k": K})
        self.assertEqual(report["converted"]["start"], report["converted"]["end"])
        self.assertEqual(report["converted"]["verification"]["elements"], M * K)
        self.assertEqual(len(report["binding"]), 4)
        self.assertTrue(all(record["source"].startswith("independent")
                            for record in report["binding"]))
        self.assertEqual(report["oracle"]["calls"], 1)
        self.assertEqual(len(report["executors"]), 2)
        self.assertGreater(report["comparisons"]["total"], 0)
        expected_lengths = {"output_bf16": D, "trace_output_bf16": D,
                            "wo_a_accumulator_bits": M, "wo_a_bf16": M,
                            "wo_b_codes": M, "wo_b_scales": M // 32}
        for executor in report["executors"]:
            self.assertTrue(executor["pass"])
            self.assertEqual(set(executor["stages"]), set(expected_lengths))
            for field, count in expected_lengths.items():
                self.assertEqual(executor["stages"][field]["elements"], count)
            self.assertEqual(executor["stages"]["output_bf16"]["actual_sha256"],
                             executor["stages"]["trace_output_bf16"]["actual_sha256"])
            self.assertEqual(executor["process"]["returncode"], 0)
            self.assertIn("ok ; ", executor["process"]["stdout"])
            self.assertEqual(executor["process"]["stderr"], "")
        self.assertEqual(report["conversion_process"]["returncode"], 0)
        self.assertEqual(report["storage"][f"{PREFIX}.wo_a.weight"]["runtime"],
                         "bfloat16")
        self.assertEqual(report["storage"][f"{PREFIX}.wo_a.weight"]["storage"],
                         "F8_E4M3")
        self.assertIsNone(report["storage"][f"{PREFIX}.wo_a.scale"]["runtime"])

    def test_run_request_uses_only_verified_converted_wo_a_and_raw_wo_b(self):
        snapshot, _, _ = self.snapshot()
        descriptors = op.tensor_descriptors(snapshot, SHAPE)
        output = self.root / "converted.bf16"
        response, _ = op._execute(EXE, op.conversion_request(
            descriptors, output, SHAPE, True), "convert")
        op.parse_conversion_response(response, "convert")
        op.verify_conversion(descriptors, output, SHAPE)
        request = op.run_request(descriptors, output, op.input_case(SHAPE), SHAPE, True)
        self.assertIn(f"head op=run d={D} g={G} n={N} k={K} trace=1 test=1", request)
        self.assertIn("wo_a_bf16 bf16 0 0", request)
        self.assertIn("wo_b_weight f8_e4m3", request)
        self.assertIn("wo_b_scale f8_e8m0", request)
        self.assertNotIn("wo_a_weight", request)
        self.assertNotIn("wo_a_scale", request)

    # Protocol, process evidence, identity drift, no-exe and clean gate.
    def test_response_protocol_is_exact_and_classifies_failures(self):
        values = {name: [0] for name in op.RESPONSE_WIDTHS}
        canonical = encoded_response(values)
        self.assertEqual(set(op.parse_response(canonical, "ok")),
                         set(op.RESPONSE_WIDTHS))
        mutations = ("garbage", "ok", canonical + " ; extra=00",
                     canonical.replace("output_bf16=0000", "output_bf16=000", 1),
                     canonical.replace("wo_b_codes=00", "wo_b_codes=GG", 1),
                     canonical.replace("wo_a_bf16=0000", "", 1))
        for text in mutations:
            with self.subTest(text=text[:30]):
                self.assert_error("protocol", op.parse_response, text, "bad")
        self.assert_error("invalid_argument", op.parse_response,
                          "err kind=invalid_argument detail=x", "reject")
        self.assertEqual(op.parse_conversion_response(
            f"ok ; converted_bytes={M * K * 2}", "convert"), M * K * 2)
        for text in ("ok", "ok ; converted_bytes=0", "ok ; converted_bytes=01",
                     "ok ; converted_bytes=2 ; extra=1"):
            self.assert_error("protocol", op.parse_conversion_response, text, "bad")

    def test_timeout_output_is_json_safe_and_preserves_raw_bytes(self):
        timeout = subprocess.TimeoutExpired(
            ["executor"], 1, output=b"partial-stdout-\xff", stderr=b"partial-stderr-\xfe")
        with mock.patch.object(op.subprocess, "run", side_effect=timeout):
            error = self.assert_error("executor", op._execute, "/tmp/exe", "request", "timeout")
        process = error.report["process"]
        self.assertIsInstance(process["stdout"], str)
        self.assertIsInstance(process["stderr"], str)
        self.assertEqual(process["stdout_bytes"]["encoding"], "base64")
        self.assertEqual(process["stderr_bytes"]["encoding"], "base64")
        encoded = json.dumps(error.report)
        self.assertIn("partial-stdout", encoded)

    def test_executor_failure_stdout_stderr_and_no_silent_skip(self):
        checkpoint, reference = self.checkpoint()
        long_stdout = "O" * 900
        long_stderr = "E" * 1100
        faults = {
            "exit": (f"printf '{long_stdout}'; printf '{long_stderr}' >&2; exit 3\n", "executor"),
            "garbage": ("printf 'garbage\\n'; printf 'bad-protocol\\n' >&2\n", "protocol"),
            "two": ("printf 'ok\\nok\\n'\n", "protocol"),
            "reject": ("printf 'err kind=invalid_argument detail=x\\n'\n", "invalid_argument"),
        }
        for label, (body, code) in faults.items():
            with self.subTest(label=label):
                error = self.assert_error(code, op.run, checkpoint,
                                          [self.fake_executable(label, body)], reference,
                                          shape=SHAPE, test_shape=True)
                self.assertIsInstance(error, op.EvidenceError)
                self.assertFalse(error.report["pass"])
                process = error.report["processes"][-1]
                self.assertIn("returncode", process)
                self.assertNotIn("skip", error.detail.lower())
                if label == "exit":
                    self.assertEqual(process["stdout"], long_stdout)
                    self.assertEqual(process["stderr"], long_stderr)
                    self.assertEqual(process["returncode"], 3)
        self.assert_error("argument", op.run, checkpoint, [], reference,
                          shape=SHAPE, test_shape=True)
        self.assert_error("io", op.run, checkpoint, [self.root / "missing"], reference,
                          shape=SHAPE, test_shape=True)

    def test_missing_converted_after_ok_and_at_end_preserves_process_evidence(self):
        checkpoint, reference = self.checkpoint("missing-converted-after-ok")
        missing = self.fake_executable(
            "missing-output", f"printf 'ok ; converted_bytes={M * K * 2}\\n'; printf 'convert-stderr\\n' >&2\n")
        error = self.assert_error(
            "io", op.run, checkpoint, [missing], reference,
            shape=SHAPE, test_shape=True)
        self.assertEqual(error.report["failure"]["stage"], "conversion_protocol")
        self.assertEqual(len(error.report["processes"]), 1)
        self.assertEqual(error.report["processes"][0]["stdout"],
                         f"ok ; converted_bytes={M * K * 2}\n")
        self.assertEqual(error.report["processes"][0]["stderr"], "convert-stderr\n")
        self.assertEqual(error.report["processes"][0]["returncode"], 0)

        checkpoint, reference = self.checkpoint("missing-converted-end")
        disappear = self.delegated_executable("missing-end", "missing_end")
        error = self.assert_error(
            "io", op.run, checkpoint, [disappear], reference,
            shape=SHAPE, test_shape=True)
        self.assertEqual(error.report["failure"]["stage"],
                         f"run_compare:{disappear}")
        self.assertEqual(len(error.report["processes"]), 2)
        self.assertTrue(error.report["processes"][0]["stdout"].startswith(
            "ok ; converted_bytes="))
        self.assertTrue(error.report["processes"][1]["stdout"].startswith("ok ; "))
        self.assertEqual(error.report["processes"][1]["returncode"], 0)

    def test_run_detects_compare_converted_and_executable_drift_with_real_files(self):
        for action, code in (("mismatch", "mismatch"),
                             ("converted", "identity"),
                             ("self", "identity"),
                             ("checkpoint", "identity")):
            with self.subTest(action=action):
                checkpoint, reference = self.checkpoint("run-drift-" + action)
                executable = self.delegated_executable(action, action)
                error = self.assert_error(
                    code, op.run, checkpoint, [executable], reference,
                    shape=SHAPE, test_shape=True)
                self.assertFalse(error.report["pass"])
                self.assertGreaterEqual(len(error.report["processes"]), 2)
                self.assertTrue(all("stdout" in process and "stderr" in process
                                    and "returncode" in process
                                    for process in error.report["processes"]))

    def test_real_source_executable_checkpoint_and_converted_drift_detection(self):
        checkpoint, reference = self.checkpoint()
        sources = {record["relative"]: record for record in op._source_records()}
        for required in ("tools/ckpt_attention_output_projection.py",
                         "tests/core/attention_output_projection_ckpt_exec.cpp",
                         "ref/attention_output_projection.py", "ref/dequant.py",
                         "src/quant/dequant.cpp"):
            self.assertIn(required, sources)
            self.assertEqual(sources[required]["sha256"],
                             sources[required]["loaded_sha256"])

        # A controlled source closure copy detects disk bytes diverging from its
        # captured import fingerprint without touching the live repository.
        copy_root = self.root / "source-copy"
        fingerprints = {}
        for relative in tuple(dict.fromkeys(
                op.base.SOURCE_CLOSURE + op._EXTRA_SOURCE_RELATIVES)):
            source = ROOT / relative
            target = copy_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
            fingerprints[str(target.resolve())] = hashlib.sha256(target.read_bytes()).hexdigest()
        changed = copy_root / "ref" / "dequant.py"
        changed.write_bytes(changed.read_bytes() + b"\n# controlled drift\n")
        self.assert_error("identity", op._source_records, copy_root, fingerprints)

        snapshot = op.base.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = op.tensor_descriptors(snapshot, SHAPE)
        executable = self.copy_executable()
        first = op._identity(snapshot, descriptors, [executable], reference)
        executable.write_bytes(executable.read_bytes() + b"x")
        second = op._identity(snapshot, descriptors, [executable], reference)
        self.assertNotEqual(first["binaries"], second["binaries"])

        checkpoint_copy = self.root / "checkpoint-copy"
        shutil.copytree(checkpoint, checkpoint_copy)
        copied = op.base.bounded.inspect_checkpoint(checkpoint_copy, reference)
        copied_descriptors = op.tensor_descriptors(copied, SHAPE)
        before_payload = op._identity(copied, copied_descriptors, [executable], reference)
        payload = Path(copied_descriptors[-1].path)
        blob = bytearray(payload.read_bytes())
        blob[copied_descriptors[-1].offset] ^= 1
        payload.write_bytes(blob)
        after_payload = op._identity(copied, copied_descriptors, [executable], reference)
        self.assertNotEqual(before_payload["checkpoint"], after_payload["checkpoint"])

        output = self.root / "converted.bf16"
        response, _ = op._execute(EXE, op.conversion_request(
            descriptors, output, SHAPE, True), "convert")
        op.parse_conversion_response(response, "convert")
        converted_start = op._file_identity(output)
        blob = bytearray(output.read_bytes())
        blob[0] ^= 1
        output.write_bytes(blob)
        self.assertNotEqual(converted_start, op._file_identity(output))

    def test_public_run_requires_clean_at_initial_start_and_end(self):
        checkpoint, reference = self.checkpoint()
        clean = {"git_sha": "abc", "version": "0.1.0", "dirty": False}
        dirty = {**clean, "dirty": True}
        with mock.patch.object(op.base.bounded, "_source_identity",
                               return_value=dirty):
            self.assert_error("dirty", op.run, checkpoint, [EXE], reference)
        self.assert_error("identity", op._check_git_window,
                          clean, dirty, "start", True)
        self.assert_error("dirty", op._check_git_window,
                          clean, dirty, "end", True)

        report = self.run_tool(checkpoint, reference, [EXE])
        actual = op.base.bounded._source_identity()
        self.assertEqual({key: report[key] for key in actual},
                         report["evidence_window"]["start"]["git"])

    def test_cli_requires_exe_and_new_external_json_without_writing_snapshot(self):
        checkpoint, reference = self.checkpoint()
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in checkpoint.iterdir() if path.is_file()}
        failure_output = self.root / "failure-report.json"
        proc = subprocess.run([sys.executable, str(TOOL), str(checkpoint),
                               "--reference", str(reference),
                               "--json", str(failure_output)],
                              capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("skip", (proc.stdout + proc.stderr).lower())
        failure = json.loads(failure_output.read_text())
        self.assertFalse(failure["pass"])
        self.assertEqual(failure["failure"]["code"], "argument")
        self.assertEqual(failure["failure"]["stage"], "arguments")

        output = self.root / "report.json"
        real_run = op.run
        def synthetic_run(checkpoint, executables, reference=op.base.inv.DEFAULT_REFERENCE,
                          **_kwargs):
            return real_run(checkpoint, executables, reference,
                            shape=SHAPE, test_shape=True)
        with mock.patch.object(op, "run", side_effect=synthetic_run):
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = op.main([str(checkpoint), "--exe", EXE,
                                "--reference", str(reference), "--json", str(output)])
        self.assertEqual(code, 0, stderr.getvalue())
        report = json.loads(output.read_text())
        self.assertTrue(report["pass"])
        self.assertEqual(before, {path: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in before})
        existing = self.root / "existing.json"
        existing.write_text("keep")
        for target in (existing, checkpoint / "report.json"):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertNotEqual(op.main([str(checkpoint), "--exe", EXE,
                                             "--reference", str(reference),
                                             "--json", str(target)]), 0)
        self.assertEqual(existing.read_text(), "keep")
        self.assertFalse((checkpoint / "report.json").exists())

    def test_cli_failure_report_keeps_conversion_and_run_process_evidence(self):
        checkpoint, reference = self.checkpoint()
        report_path = self.root / "protocol-failure.json"
        real_run = op.run
        failing = self.fake_executable(
            "second", "printf 'garbage\\n'; printf 'full-stderr-evidence\\n' >&2\n")

        def synthetic_run(checkpoint, executables, reference=op.base.inv.DEFAULT_REFERENCE,
                          **_kwargs):
            return real_run(checkpoint, executables, reference,
                            shape=SHAPE, test_shape=True)
        with mock.patch.object(op, "run", side_effect=synthetic_run):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = op.main([str(checkpoint), "--exe", EXE, "--exe", str(failing),
                                "--reference", str(reference),
                                "--json", str(report_path)])
        self.assertNotEqual(code, 0)
        report = json.loads(report_path.read_text())
        self.assertFalse(report["pass"])
        self.assertEqual(report["failure"]["code"], "protocol")
        self.assertEqual(len(report["processes"]), 3)  # convert, first run, failed run
        self.assertTrue(report["processes"][0]["stdout"].startswith("ok ; converted_bytes="))
        self.assertTrue(report["processes"][1]["stdout"].startswith("ok ; "))
        self.assertEqual(report["processes"][2]["stdout"], "garbage\n")
        self.assertEqual(report["processes"][2]["stderr"], "full-stderr-evidence\n")
        self.assertEqual(report["processes"][2]["returncode"], 0)

    def test_short_reads_are_failures_not_partial_payloads(self):
        snapshot, _, _ = self.snapshot()
        descriptor = op.tensor_descriptors(snapshot, SHAPE)[-1]
        real = os.pread
        def short(fd, count, offset):
            if offset == descriptor.offset:
                return b""
            return real(fd, count, offset)
        with mock.patch.object(op.os, "pread", side_effect=short):
            self.assert_error("short_read", op.descriptor_identity, descriptor)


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
        CheckpointOutputProjectionTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return suite_exit(result)


if __name__ == "__main__":
    sys.exit(main())
