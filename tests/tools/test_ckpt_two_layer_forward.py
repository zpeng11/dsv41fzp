#!/usr/bin/env python3
"""P0047 synthetic two-layer checkpoint binding, protocol, and composition acceptance.

Run after df_two_layer_forward_ckpt_exec is built:
  python3 tests/tools/test_ckpt_two_layer_forward.py --exe <executor> [--exe <executor>]
Optional sanitizer driver:
  --asan-exe <executor> --asan-preload <libasan.so>
The ASan preload applies only to the selected child process.  Missing weights,
executor, material, or every protocol/identity/short-read fault fails; no case
skips.  Numeric cases use the reduced private shape and are non-formal; the
production tiny shape keeps the fixed heads/head_dim of the accepted layers.
"""

import argparse
import hashlib
import io
import json
import math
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

from tools import ckpt_two_layer_forward as tool
from tools.ckpt_inventory import DTYPE_BITS
import test_ckpt_layer1_block as layer1_fixture
import test_ckpt_swa_block as block_fixture

EXES = []
EXECUTOR_ENV = {}
TOOL = ROOT / "tools" / "ckpt_two_layer_forward.py"
SHAPE = tool.TEST_SHAPE
FFN_SHAPE = tool.TEST_FFN_SHAPE
ENGRAM_SHAPE = tool.TEST_ENGRAM_SHAPE
POSITION = 65
D, R, A, L, G, O = SHAPE
I, N = FFN_SHAPE
_, C, J = ENGRAM_SHAPE
H = 4
M = G * O
GROUP_K = A * L // G
TABLE_ROWS = tool.TABLE_ROWS
# Repeats preserved and the last selected row is the zero row.
HASH_IDS = (TABLE_ROWS - 1, TABLE_ROWS - 1, 0)
# C=3 keeps the accepted tiny width while remaining distinct from layer.0.
CFG = {**layer1_fixture.CFG,
       "engram_max_ngram_size": 2, "engram_n_heads": 3}
ENGRAM_FIXTURES = {
    layer1_fixture.tool.EMBED_WEIGHT: {},
    layer1_fixture.tool.EMBED_SCALE: {},
}
for _row in set(HASH_IDS):
    ENGRAM_FIXTURES[layer1_fixture.tool.EMBED_WEIGHT][_row] = \
        layer1_fixture._engram_row_weight(_row)
    ENGRAM_FIXTURES[layer1_fixture.tool.EMBED_SCALE][_row] = \
        layer1_fixture._engram_row_scale(_row)
ENGRAM_FIXTURES[layer1_fixture.tool.WKV_WEIGHT] = \
    layer1_fixture._engram_matrix((H + 1) * D, C * J, 1)
ENGRAM_FIXTURES[layer1_fixture.tool.WKV_SCALE] = \
    layer1_fixture._engram_scales((H + 1) * D // 32, C * J // 32, 2)
ENGRAM_FIXTURES[layer1_fixture.tool.Q_WEIGHT] = b"".join(
    layer1_fixture.VALID_BF16[(1 + 5 * index)
                              % len(layer1_fixture.VALID_BF16)].to_bytes(
                                  2, "little")
    for index in range(H * D))
ENGRAM_FIXTURES[layer1_fixture.tool.K_WEIGHT] = b"".join(
    layer1_fixture.VALID_BF16[(4 + 3 * index)
                              % len(layer1_fixture.VALID_BF16)].to_bytes(
                                  2, "little")
    for index in range(H * D))
RESPONSE_SCHEMA = {
    "ordinary_output_bf16": 4,
    "ordinary_next_pre": 8,
    "ordinary_layer0_current_kv_bf16": 4,
    "ordinary_layer1_current_kv_bf16": 4,
    "trace_output_bf16": 4,
    "trace_next_pre": 8,
    "trace_layer0_current_kv_bf16": 4,
    "trace_layer1_current_kv_bf16": 4,
    "trace_layer0_residual_bf16": 4,
    "trace_layer0_next_pre": 8,
}
EXPECTATION_LENGTHS = {
    "output_bf16": H * D,
    "next_pre_bits": H,
    "layer0_current_kv_bf16": L,
    "layer1_current_kv_bf16": L,
    "layer0_residual_bf16": H * D,
    "layer0_next_pre_bits": H,
}
RESPONSE_MAP = {
    "ordinary_output_bf16": "output_bf16",
    "ordinary_next_pre": "next_pre_bits",
    "ordinary_layer0_current_kv_bf16": "layer0_current_kv_bf16",
    "ordinary_layer1_current_kv_bf16": "layer1_current_kv_bf16",
    "trace_output_bf16": "output_bf16",
    "trace_next_pre": "next_pre_bits",
    "trace_layer0_current_kv_bf16": "layer0_current_kv_bf16",
    "trace_layer1_current_kv_bf16": "layer1_current_kv_bf16",
    "trace_layer0_residual_bf16": "layer0_residual_bf16",
    "trace_layer0_next_pre": "layer0_next_pre_bits",
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _width(dtype):
    return {"F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}.get(
        dtype, 2 if dtype == "BF16" else 4)


def _element_reverse(data, width):
    count = len(data) // width
    return b"".join(data[index * width:(index + 1) * width]
                    for index in range(count - 1, -1, -1))


def _install_selected_rows():
    weight = ENGRAM_FIXTURES[layer1_fixture.tool.EMBED_WEIGHT]
    scale = ENGRAM_FIXTURES[layer1_fixture.tool.EMBED_SCALE]
    for row in set(HASH_IDS):
        weight.setdefault(row, layer1_fixture._engram_row_weight(row))
        scale.setdefault(row, layer1_fixture._engram_row_scale(row))


def _with_fixture_cfg(function, *args):
    """Build with the C=3 config and its row fixtures, then restore the module."""
    saved_cfg = layer1_fixture.CFG
    saved_fixtures = layer1_fixture.ENGRAM_FIXTURES
    layer1_fixture.CFG = CFG
    layer1_fixture.ENGRAM_FIXTURES = ENGRAM_FIXTURES
    try:
        return function(*args)
    finally:
        layer1_fixture.CFG = saved_cfg
        layer1_fixture.ENGRAM_FIXTURES = saved_fixtures


def _write_entry(checkpoint, entries, data_start, name, data):
    entry = entries[name]
    assert len(data) == entry["nbytes"], (name, len(data), entry["nbytes"])
    shard = checkpoint / "model-00001-of-00001.safetensors"
    with shard.open("r+b") as output:
        output.seek(data_start + entry["data_offsets"][0])
        output.write(data)


def build_two_layer_checkpoint(root):
    """One snapshot with real layers.0 Block and real layer.1 Engram+Block."""
    _install_selected_rows()
    checkpoint, reference, entries, data_start = _with_fixture_cfg(
        layer1_fixture.build_checkpoint, root)
    for name in block_fixture.sb.tensor_order(N):
        assert name.startswith("layers.0."), name
        entry = entries[name]
        data = block_fixture.fixture_data(
            name, entry["dtype"], entry["nbytes"])
        _write_entry(checkpoint, entries, data_start, name,
                     _element_reverse(data, _width(entry["dtype"])))
    return checkpoint, reference, entries, data_start


def _header_start(path):
    with path.open("rb") as source:
        size = int.from_bytes(source.read(8), "little")
    return 8 + size


def _raw_offsets(checkpoint, name):
    """Bounded header-only descriptor lookup; never reads the shard payload."""
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    path = (checkpoint / index["weight_map"][name]).absolute()
    with path.open("rb") as source:
        length = int.from_bytes(source.read(8), "little")
        header = json.loads(source.read(length))
    begin, end = header[name]["data_offsets"]
    return (str(path), _header_start(path) + begin, end - begin,
            header[name]["dtype"], tuple(header[name]["shape"]))


def build_multi_shard_two_layer_checkpoint(root):
    """Two-shard snapshot with the Engram table alone in its own shard."""
    _install_selected_rows()
    checkpoint, reference, offsets = _with_fixture_cfg(
        layer1_fixture.build_multi_shard_checkpoint, root)
    for name in block_fixture.sb.tensor_order(N):
        entry = offsets[name]
        path = checkpoint / entry["path"]
        data = block_fixture.fixture_data(
            name, entry["dtype"], entry["data_offsets"][1]
            - entry["data_offsets"][0])
        with path.open("r+b") as output:
            output.seek(_header_start(path) + entry["data_offsets"][0])
            output.write(_element_reverse(data, _width(entry["dtype"])))
    return checkpoint, reference, offsets


def rewrite_header_name(checkpoint, old, new):
    """Rename one header and index key in place; both keep the encoded length."""
    assert len(old) == len(new)
    index_path = checkpoint / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    path = checkpoint / index["weight_map"].pop(old)
    index["weight_map"][new] = path.name
    path = checkpoint / path.name
    with path.open("r+b") as stream:
        length = int.from_bytes(stream.read(8), "little")
        header = stream.read(length)
        assert header.count(old.encode()) == 1
        stream.seek(8)
        stream.write(header.replace(old.encode(), new.encode()))
    index_path.write_text(json.dumps(index))


def write_named_payload(checkpoint, entries, data_start, name, data):
    _write_entry(checkpoint, entries, data_start, name, data)


def response_for(expectation):
    chunks = []
    for name, width in tool.RESPONSE_WIDTHS.items():
        values = expectation[RESPONSE_MAP[name]]
        chunks.append(name + "=" + " ".join(
            format(value, f"0{width}x") for value in values))
    return "ok ; " + " ; ".join(chunks)


class FakeExecutor:
    """Patch the oracle/executor so binding, protocol, and identity stay cheap."""

    def __init__(self, expectation, response=None):
        self.expectation = expectation
        self.response = response or response_for(expectation)
        self.calls = []
        self.requests = []

    def __call__(self, executable, request, context, env=None):
        self.calls.append((context, str(executable), env))
        self.requests.append((context, request))
        if context.startswith("convert"):
            rows = cols = 0
            output = None
            for line in request.splitlines():
                fields = line.split()
                if fields and fields[0] == "head":
                    for field in fields[1:]:
                        key, value = field.split("=", 1)
                        if key == "rows":
                            rows = int(value)
                        elif key == "cols":
                            cols = int(value)
                elif fields and fields[0] == "output":
                    output = Path(bytes.fromhex(fields[1]).decode())
            layer = 0 if "layer0" in context else 1
            output.write_bytes(bytes([layer]) + bytes(rows * cols * 2 - 1))
            return f"ok ; converted_bytes={rows * cols * 2}", {
                "context": context, "path": str(executable), "returncode": 0,
                "stdout": "", "stderr": "", "completed": True}
        return self.response, {
            "context": context, "path": str(executable), "returncode": 0,
            "stdout": self.response + "\n", "stderr": "", "completed": True}

    def run_requests(self):
        return [request for context, request in self.requests
                if context.startswith("run")]

    def convert_requests(self):
        return [request for context, request in self.requests
                if context.startswith("convert")]


def sample_expectation():
    values = {}
    for name, length in EXPECTATION_LENGTHS.items():
        values[name] = tuple(0 for _ in range(length))
    values["next_pre_bits"] = (0x3F000000,) * H
    values["layer0_next_pre_bits"] = (0x3F000000,) * H
    return values


def layer_records(report, layer):
    prefix = "layers.0." if layer == 0 else "layers.1."
    return [record for record in report["binding"]
            if record["tensor"].startswith(prefix)]


def relative_sources(report):
    return {record["relative"]: record for record in report["sources"]}


class TwoLayerCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.checkpoint, self.reference, self.entries,
         self.data_start) = build_two_layer_checkpoint(self.root / "base")

    def assert_error(self, code, function, *args, **kwargs):
        with self.assertRaises(tool.ConsumptionError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.code, code, caught.exception.detail)
        self.assertTrue(caught.exception.detail)
        return caught.exception

    def fake_run(self, checkpoint=None, reference=None, executables=None,
                 expectation=None, **options):
        expectation = expectation or sample_expectation()
        fake = FakeExecutor(expectation)
        values = {"shape": SHAPE, "ffn_shape": FFN_SHAPE,
                  "engram_shape": ENGRAM_SHAPE, "test_shape": True,
                  "stage": "worktree", "position": POSITION,
                  "hash_ids": HASH_IDS}
        values.update(options)
        with mock.patch.object(tool, "_execute", side_effect=fake), \
                mock.patch.object(tool, "_oracle", return_value=expectation), \
                mock.patch.object(
                    block_fixture.sb.sub.base.back, "verify_conversion",
                    side_effect=lambda descriptors, converted, shape: {
                        "elements": 1, "bytes": os.path.getsize(converted),
                        "sha256": _sha(Path(converted).read_bytes()),
                        "pass": True, "reference": "synthetic"}):
            target = [EXES[0]] if executables is None else executables
            report = tool.run(
                self.checkpoint if checkpoint is None else checkpoint, target,
                self.reference if reference is None else reference, **values)
        return report, fake

    def test_public_contract_and_layer_namespaces(self):
        self.assertEqual(tool.PROTOCOL, "two-layer-forward-v1")
        self.assertEqual(tool.MODEL_SHAPE, (5120, 1280, 64, 512, 8, 1024))
        self.assertEqual(tool.MODEL_FFN_SHAPE, (2304, 384))
        self.assertEqual(tool.MODEL_ENGRAM_SHAPE, (5120, 24, 256))
        self.assertEqual(SHAPE, (32, 32, 64, 512, 64, 1))
        self.assertEqual(FFN_SHAPE, (32, 9))
        self.assertEqual(ENGRAM_SHAPE, (32, 3, 32))
        self.assertEqual(tool.RESPONSE_WIDTHS, RESPONSE_SCHEMA)
        self.assertEqual(TABLE_ROWS, 384006168)
        report, _ = self.fake_run()
        layer0 = report["layers"]["layer0"]["tensors"]
        layer1 = (report["layers"]["layer1"]["engram"]
                  + report["layers"]["layer1"]["block"])
        self.assertEqual(len(layer0), 17 + 12 + 6 * N)
        self.assertEqual(len(layer1), 6 + 17 + 12 + 6 * N)
        self.assertTrue(all(item.startswith("layers.0.") for item in layer0))
        self.assertTrue(all(item.startswith("layers.1.") for item in layer1))
        self.assertFalse(set(layer0) & set(layer1))
        self.assertEqual(report["tensor_count"], len(layer0) + len(layer1))
        self.assertEqual(report["layer0_tensor_count"], len(layer0))
        self.assertEqual(report["layer1_engram_tensor_count"], 6)
        self.assertEqual(report["layer1_block_tensor_count"], len(layer1) - 6)
        names = set(layer1)
        for expert in range(N):
            for matrix in ("w1", "w2", "w3"):
                for part in ("weight", "scale"):
                    self.assertIn(
                        f"layers.1.ffn.experts.{expert}.{matrix}.{part}", names)

    def test_descriptor_fields_match_raw_headers_and_full_tables(self):
        report, _ = self.fake_run()
        layer0, layer1 = layer_records(report, 0), layer_records(report, 1)
        for record in (*layer0, *layer1):
            path, offset, length, dtype, shape = _raw_offsets(
                self.checkpoint, record["tensor"])
            self.assertEqual(
                (record["path"], record["offset"], record["length"],
                 record["dtype"], tuple(record["shape"])),
                (path, offset, length, dtype, shape), record["tensor"])
            self.assertEqual(record["length"], math.prod(record["shape"])
                             * DTYPE_BITS[record["dtype"]] // 8,
                             record["tensor"])
        for layer, prefix in ((layer0, "layers.0."), (layer1, "layers.1.")):
            last = layer[-1]["tensor"]
            self.assertEqual(last, prefix + f"ffn.experts.{N - 1}.w3.scale")
            experts = {name for name in (item["tensor"] for item in layer)
                       if ".ffn.experts." in name}
            self.assertEqual(len(experts), 6 * N)
        self.assertTrue(all(record["source"].startswith("real layers.0")
                            for record in layer0))
        self.assertTrue(all(record["source"].startswith("real layers.1")
                            for record in layer1))

        snapshot = block_fixture.sb.sub.base.bounded.inspect_checkpoint(
            self.checkpoint, self.reference)
        descriptors0, descriptors1 = tool.tensor_descriptors(
            snapshot, SHAPE, FFN_SHAPE, ENGRAM_SHAPE)
        last = descriptors1[-1]
        self.assertEqual(last.name, f"layers.1.ffn.experts.{N - 1}.w3.scale")
        for bad in (
                tool.TensorDescriptor(last.name, last.path, last.offset + 1,
                                      last.length - 1, last.dtype, last.shape),
                tool.TensorDescriptor(last.name, last.path, last.offset,
                                      last.length, last.dtype,
                                      (last.shape[0] + 1, last.shape[1]))):
            with self.subTest(late=bad):
                with self.assertRaises(tool.ConsumptionError) as caught:
                    tool.verify_descriptors(
                        snapshot, descriptors0,
                        tuple(descriptors1[:-1]) + (bad,), SHAPE,
                        FFN_SHAPE, ENGRAM_SHAPE)
                self.assertIn(caught.exception.code,
                              {"descriptor", "structure", "matrix"})

    def test_engram_ordered_repeats_last_zero_and_bounded_scales(self):
        report, _ = self.fake_run()
        rows = report["rows"]
        self.assertEqual(report["hash_ids"]["values"], list(HASH_IDS))
        self.assertEqual([row["column"] for row in rows], list(range(C)))
        self.assertEqual([row["hash_id"] for row in rows], list(HASH_IDS))
        self.assertEqual(rows[-1]["hash_id"], 0)
        self.assertEqual(rows[0]["hash_id"], rows[1]["hash_id"])
        table = ENGRAM_FIXTURES[layer1_fixture.tool.EMBED_WEIGHT]
        scales = ENGRAM_FIXTURES[layer1_fixture.tool.EMBED_SCALE]
        for row in rows:
            hash_id = row["hash_id"]
            self.assertEqual(row["weight"]["length"], J)
            self.assertEqual(row["scale"]["length"], J // 32)
            self.assertEqual(row["weight"]["sha256"], _sha(table[hash_id]))
            self.assertEqual(row["scale"]["sha256"], _sha(scales[hash_id]))
            base = self.entries[
                layer1_fixture.tool.EMBED_WEIGHT]["data_offsets"][0]
            self.assertEqual(row["weight"]["offset"],
                             self.data_start + base + hash_id * J)
            scale_base = self.entries[
                layer1_fixture.tool.EMBED_SCALE]["data_offsets"][0]
            self.assertEqual(row["scale"]["offset"],
                             self.data_start + scale_base
                             + hash_id * (J // 32))

    def test_layer_decoy_and_cross_layer_isolation(self):
        first, _ = self.fake_run()
        decoy_name = next(name for name in sorted(self.entries)
                          if name.startswith("layers.2.")
                          and "wq_a.weight" in name)
        begin, end = self.entries[decoy_name]["data_offsets"]
        shard = self.checkpoint / "model-00001-of-00001.safetensors"
        with shard.open("r+b") as output:
            output.seek(self.data_start + begin)
            output.write(b"\xFF" * (end - begin))
        second, _ = self.fake_run()
        for key in ("layers", "binding", "raw_payloads", "rows", "hash_ids",
                    "tensor_count"):
            self.assertEqual(first[key], second[key], key)

        layer0_change = "layers.0.attn.wo_b.weight"
        data = bytearray(block_fixture.fixture_data(
            layer0_change, self.entries[layer0_change]["dtype"],
            self.entries[layer0_change]["nbytes"]))
        data[0] ^= 1
        write_named_payload(self.checkpoint, self.entries, self.data_start,
                            layer0_change, bytes(data))
        third, _ = self.fake_run()
        before0 = {item["tensor"]: item["sha256"]
                   for item in first["raw_payloads"]
                   if item["tensor"].startswith("layers.0.")}
        after0 = {item["tensor"]: item["sha256"]
                  for item in third["raw_payloads"]
                  if item["tensor"].startswith("layers.0.")}
        before1 = {item["tensor"]: item["sha256"]
                   for item in first["raw_payloads"]
                   if item["tensor"].startswith("layers.1.")}
        after1 = {item["tensor"]: item["sha256"]
                  for item in third["raw_payloads"]
                  if item["tensor"].startswith("layers.1.")}
        self.assertNotEqual(before0[layer0_change], after0[layer0_change])
        self.assertEqual(before1, after1)

    def test_cross_layer_remapping_cannot_borrow_the_other_layer(self):
        rewrite_header_name(self.checkpoint,
                            "layers.1.engram.q_weight",
                            "layers.0.engram.q_weight")
        with self.assertRaises(tool.ConsumptionError) as caught:
            self.fake_run()
        self.assertIn(caught.exception.code,
                      {"missing", "matrix", "structure", "descriptor"})

    def test_short_read_and_missing_material_fail_closed(self):
        report, _ = self.fake_run()
        layer1 = layer_records(report, 1)
        record = next(item for item in layer1
                      if item["tensor"] == "layers.1.engram.q_weight")
        shard = Path(record["path"])
        bad = tool.TensorDescriptor(
            record["tensor"], record["path"], shard.stat().st_size - 1, 4,
            record["dtype"], tuple(record["shape"]))
        self.assert_error("short_read", tool.lb._read_descriptor, bad)

        other = self.root / "missing"
        checkpoint, reference, _entries, _start = \
            build_two_layer_checkpoint(other)
        rewrite_header_name(checkpoint, "layers.1.engram.q_weight",
                            "layers.1.engram.q_weighX")
        with self.assertRaises(tool.ConsumptionError) as caught:
            tool.run(checkpoint, [EXES[0]], reference, shape=SHAPE,
                     ffn_shape=FFN_SHAPE, engram_shape=ENGRAM_SHAPE,
                     test_shape=True, stage="worktree", position=POSITION,
                     hash_ids=HASH_IDS)
        self.assertIn(caught.exception.code, {"missing", "unexpected"})

    def test_wo_a_original_and_converted_identity_per_layer(self):
        report, fake = self.fake_run()
        converts = fake.convert_requests()
        self.assertEqual(len(converts), 2)
        self.assertEqual({context for context, _ in fake.requests
                          if context.startswith("convert")},
                         {"convert layer0", "convert layer1"})
        for request in converts:
            self.assertIn("head op=convert protocol=two-layer-forward-v1", request)
            self.assertIn("\nwo_a_weight ", request)
            self.assertIn("\nwo_a_scale ", request)
        converted = report["converted"]
        self.assertEqual(set(converted), {"layer0", "layer1"})
        originals = {item["tensor"]: item for item in report["raw_payloads"]}
        outputs = set()
        for layer, request in zip(("layer0", "layer1"), converts):
            record = converted[layer]
            self.assertEqual(record["start"], record["end"])
            self.assertEqual(record["start"]["sha256"],
                             record["verification"]["sha256"])
            self.assertEqual(record["start"]["size"], M * GROUP_K * 2)
            files = {}
            for line in request.splitlines():
                fields = line.split()
                if fields[0] == "file":
                    files[fields[1]] = bytes.fromhex(fields[2]).decode()
                elif fields[0] == "output":
                    outputs.add(bytes.fromhex(fields[1]).decode())
            for key, suffix in (("wo_a_weight", ".weight"),
                                ("wo_a_scale", ".scale")):
                name = (f"layers.{0 if layer == 'layer0' else 1}"
                        f".attn.wo_a{suffix}")
                original = originals[name]
                fields = next(line.split() for line in request.splitlines()
                              if line.startswith(key + " "))
                self.assertEqual(files[fields[2]], original["path"], name)
                self.assertEqual((int(fields[3]), int(fields[4])),
                                 (original["offset"], original["length"]), name)
        self.assertEqual(len(outputs), 2)
        self.assertNotEqual(converted["layer0"]["start"]["sha256"],
                            converted["layer1"]["start"]["sha256"])

    def test_mapped_intervals_are_bounded_on_every_shard(self):
        checkpoint, reference, _offsets = \
            build_multi_shard_two_layer_checkpoint(self.root / "multi")
        report, _ = self.fake_run(checkpoint=checkpoint, reference=reference)
        records = [record for record in
                   (*layer_records(report, 0), *layer_records(report, 1))
                   if not record["tensor"].endswith(".engram.embed.weight")
                   and not record["tensor"].endswith(".engram.embed.scale")]
        rows = []
        for row in report["rows"]:
            for part in ("weight", "scale"):
                item = row[part]
                rows.append(tool.TensorDescriptor(
                    item["tensor"], item["path"], item["offset"],
                    item["length"], item["dtype"], tuple(item["shape"])))
        self.assertEqual(len({record["path"] for record in records}
                             | {item.path for item in rows}), 2)
        for descriptor in [*rows, *(tool.TensorDescriptor(
                record["tensor"], record["path"], record["offset"],
                record["length"], record["dtype"], tuple(record["shape"]))
                for record in records)]:
            owner = tool.lb._MappedInterval(descriptor)
            try:
                self.assertEqual(owner.view.nbytes, descriptor.length)
                self.assertEqual(owner.offset, descriptor.offset)
                self.assertLess(descriptor.length,
                                Path(descriptor.path).stat().st_size)
                self.assertLessEqual(owner.map_length, descriptor.length
                                     + os.sysconf("SC_PAGE_SIZE"))
            finally:
                owner.close()

    def test_asan_environment_is_scoped_to_the_selected_child(self):
        fake = FakeExecutor(sample_expectation())
        path = self.root / "asan-exec"
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
        values = {"shape": SHAPE, "ffn_shape": FFN_SHAPE,
                  "engram_shape": ENGRAM_SHAPE, "test_shape": True,
                  "stage": "worktree", "position": POSITION,
                  "hash_ids": HASH_IDS,
                  "executor_env": {str(path.absolute()):
                                   {"LD_PRELOAD": "/tmp/libasan.so"}}}
        with mock.patch.object(tool, "_execute", side_effect=fake), \
                mock.patch.object(tool, "_oracle",
                                  return_value=sample_expectation()), \
                mock.patch.object(
                    block_fixture.sb.sub.base.back, "verify_conversion",
                    side_effect=lambda descriptors, converted, shape: {
                        "elements": 1, "bytes": os.path.getsize(converted),
                        "sha256": _sha(Path(converted).read_bytes()),
                        "pass": True, "reference": "synthetic"}):
            tool.run(self.checkpoint, [path], self.reference, **values)
        self.assertTrue(any(env and env.get("LD_PRELOAD") == "/tmp/libasan.so"
                            for context, _path, env in fake.calls
                            if context.startswith("run")))
        self.assertTrue(all(not env for context, _path, env in fake.calls
                            if context.startswith("convert")))
        self.assertNotIn("LD_PRELOAD", os.environ)

    def test_real_executor_small_shape_one_fresh_reference(self):
        report = tool.run(self.checkpoint, EXES, self.reference,
                          shape=SHAPE, ffn_shape=FFN_SHAPE,
                          engram_shape=ENGRAM_SHAPE, test_shape=True,
                          stage="worktree", position=POSITION,
                          hash_ids=HASH_IDS, executor_env=EXECUTOR_ENV)
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], "P0047")
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")
        self.assertEqual(report["tensor_count"], 83 + 89)
        self.assertEqual(report["layer0_tensor_count"], 83)
        self.assertEqual(report["layer1_engram_tensor_count"], 6)
        self.assertEqual(report["layer1_block_tensor_count"], 83)
        self.assertEqual(report["hash_ids"]["values"], list(HASH_IDS))
        self.assertEqual(report["oracle"]["calls"], 1)
        self.assertEqual(report["oracle"]["source"],
                         "ref/two_layer_forward.py::_evaluate(observe=True)")
        self.assertEqual(report["evidence_window"]["stable"], True)
        self.assertEqual(report["evidence_window"]["initial"],
                         report["evidence_window"]["start"])
        self.assertEqual(report["evidence_window"]["start"],
                         report["evidence_window"]["end"])
        case = report["case"]
        self.assertEqual(case["position"], POSITION)
        self.assertEqual(case["history_rows"], min(POSITION, 127))
        self.assertEqual(case["residual"]["elements"], H * D)
        self.assertEqual(case["incoming_pre"]["elements"], H)
        self.assertEqual(case["layer0_history"]["elements"],
                         case["history_rows"] * L)
        self.assertEqual(case["layer1_history"]["elements"],
                         case["history_rows"] * L)
        self.assertNotEqual(case["layer0_history"]["sha256"],
                            case["layer1_history"]["sha256"])
        expected_lengths = {
            "ordinary_output_bf16": H * D,
            "ordinary_next_pre": H,
            "ordinary_layer0_current_kv_bf16": L,
            "ordinary_layer1_current_kv_bf16": L,
            "trace_output_bf16": H * D,
            "trace_next_pre": H,
            "trace_layer0_current_kv_bf16": L,
            "trace_layer1_current_kv_bf16": L,
            "trace_layer0_residual_bf16": H * D,
            "trace_layer0_next_pre": H,
        }
        for executor in report["executors"]:
            self.assertTrue(executor["pass"])
            self.assertEqual(executor["process"]["returncode"], 0)
            self.assertEqual(executor["process"]["stderr"], "")
            for name, length in expected_lengths.items():
                stage = executor["stages"][name]
                self.assertTrue(stage["pass"], name)
                self.assertEqual(stage["elements"], length, name)
                self.assertEqual(stage["expected_sha256"],
                                 stage["actual_sha256"], name)
        if len(report["executors"]) > 1:
            self.assertEqual(report["executors"][0]["stages"],
                             report["executors"][-1]["stages"])
        source_records = relative_sources(report)
        for required in ("tools/ckpt_two_layer_forward.py",
                         "ref/two_layer_forward.py",
                         "ref/swa_block.py", "ref/layer1_block.py",
                         "ref/engram.py",
                         "include/df/block/two_layer_forward.h",
                         "src/block/two_layer_forward.cpp",
                         "tests/block/two_layer_forward_ckpt_exec.cpp",
                         "tests/block/two_layer_forward_ckpt_support.h",
                         "tests/tools/test_ckpt_two_layer_forward.py"):
            self.assertIn(required, source_records)
        modules = report["modules"]
        for name in ("ref.two_layer_forward", "ref.swa_block",
                     "ref.layer1_block", "ref.engram",
                     "tools.ckpt_layer1_block", "tools.ckpt_swa_block",
                     "tools.ckpt_two_layer_forward"):
            self.assertIn(name, modules)
            self.assertEqual(
                _sha(Path(modules[name]["origin"]).read_bytes()),
                modules[name]["source_sha256"])
        window = report["evidence_window"]
        self.assertEqual(window["start"]["modules"], window["end"]["modules"])
        self.assertEqual(window["start"]["sources"], window["end"]["sources"])
        self.assertEqual(window["start"]["binaries"], window["end"]["binaries"])
        self.assertEqual(window["initial"], window["start"])
        self.assertEqual(len(report["binaries"]), len(EXES))
        before = {item["tensor"]: item["sha256"]
                  for item in report["raw_payloads"]
                  if item["tensor"].startswith("layers.0.")}
        after = {item["tensor"].replace("layers.1", "layers.0", 1):
                 item["sha256"]
                 for item in report["raw_payloads"]
                 if item["tensor"].startswith("layers.1.")}
        sentinels = ("layers.0.attn.wq_a.weight",
                     "layers.0.ffn.experts.0.w1.weight")
        for name in sentinels:
            self.assertNotEqual(before[name], after[name], name)
        self.assertNotEqual(report["converted"]["layer0"]["start"]["sha256"],
                            report["converted"]["layer1"]["start"]["sha256"])


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.checkpoint, self.reference, self.entries,
         self.data_start) = build_two_layer_checkpoint(self.root / "base")

    def assert_error(self, code, function, *args, **kwargs):
        with self.assertRaises(tool.ConsumptionError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.code, code, caught.exception.detail)
        self.assertTrue(caught.exception.detail)
        return caught.exception

    def fake_run(self, executables=None, expectation=None, **options):
        expectation = expectation or sample_expectation()
        fake = FakeExecutor(expectation)
        values = {"shape": SHAPE, "ffn_shape": FFN_SHAPE,
                  "engram_shape": ENGRAM_SHAPE, "test_shape": True,
                  "stage": "worktree", "position": POSITION,
                  "hash_ids": HASH_IDS}
        values.update(options)
        with mock.patch.object(tool, "_execute", side_effect=fake), \
                mock.patch.object(tool, "_oracle", return_value=expectation), \
                mock.patch.object(
                    block_fixture.sb.sub.base.back, "verify_conversion",
                    side_effect=lambda descriptors, converted, shape: {
                        "elements": 1, "bytes": os.path.getsize(converted),
                        "sha256": _sha(Path(converted).read_bytes()),
                        "pass": True, "reference": "synthetic"}):
            target = [EXES[0]] if executables is None else executables
            report = tool.run(self.checkpoint, target, self.reference, **values)
        return report, fake

    def test_protocol_field_tampering_is_detected_per_field(self):
        expectation = sample_expectation()
        canonical = response_for(expectation)
        for field, width in tool.RESPONSE_WIDTHS.items():
            with self.subTest(field=field):
                chunks = canonical.split(" ; ")
                for index, chunk in enumerate(chunks):
                    if chunk.startswith(field + "="):
                        name, encoded = chunk.split("=", 1)
                        tokens = encoded.split(" ")
                        tokens[0] = format(int(tokens[0], 16) ^ 1,
                                           f"0{width}x")
                        chunks[index] = name + "=" + " ".join(tokens)
                fake = FakeExecutor(expectation, " ; ".join(chunks))
                values = {"shape": SHAPE, "ffn_shape": FFN_SHAPE,
                          "engram_shape": ENGRAM_SHAPE, "test_shape": True,
                          "stage": "worktree", "position": POSITION,
                          "hash_ids": HASH_IDS}
                with mock.patch.object(tool, "_execute", side_effect=fake), \
                        mock.patch.object(tool, "_oracle",
                                          return_value=expectation), \
                        mock.patch.object(
                            block_fixture.sb.sub.base.back,
                            "verify_conversion",
                            side_effect=lambda d, c, s: {
                                "elements": 1, "bytes": os.path.getsize(c),
                                "sha256": _sha(Path(c).read_bytes()),
                                "pass": True, "reference": "synthetic"}):
                    error = self.assert_error(
                        "mismatch", tool.run, self.checkpoint, [EXES[0]],
                        self.reference, **values)
                self.assertTrue(error.report["failure"]["stage"].startswith(
                    "run_compare:"))

    def test_response_schema_is_fixed_and_negative_controls(self):
        expectation = sample_expectation()
        canonical = response_for(expectation)
        chunks = canonical.split(" ; ")
        missing = " ; ".join([chunks[0], *chunks[2:]])
        duplicate = canonical + " ; " + chunks[1]
        extra = canonical + " ; extra=00"
        token = format(expectation["output_bf16"][0], "04x")
        width = canonical.replace(
            "ordinary_output_bf16=" + token,
            "ordinary_output_bf16=0", 1)
        self.assert_error("protocol", tool.parse_response, missing, "missing")
        self.assert_error("protocol", tool.parse_response, duplicate,
                          "duplicate")
        self.assert_error("protocol", tool.parse_response, extra, "extra")
        self.assert_error("protocol", tool.parse_response, width, "width")

    def test_executor_faults_missing_material_and_no_skip(self):
        expectation = sample_expectation()
        faults = {
            "exit": ("#!/bin/sh\nprintf 'partial'; "
                     "printf 'full-error' >&2; exit 3\n", "executor"),
            "garbage": ("#!/bin/sh\nprintf 'garbage\\n'; "
                        "printf 'bad' >&2\n", "protocol"),
            "two": ("#!/bin/sh\nprintf 'ok\\nok\\n'\n", "protocol"),
            "reject": ("#!/bin/sh\nprintf "
                       "'err kind=invalid_argument detail=x\\n'\n",
                       "invalid_argument"),
        }
        real_execute = tool._execute
        fake_convert = FakeExecutor(expectation)

        def dispatch(executable, request, context, env=None):
            if context.startswith("convert"):
                return fake_convert(executable, request, context, env)
            return real_execute(executable, request, context, env)

        for label, (body, code) in faults.items():
            with self.subTest(label=label):
                path = self.root / label
                path.write_text(body)
                path.chmod(0o755)
                values = {"shape": SHAPE, "ffn_shape": FFN_SHAPE,
                          "engram_shape": ENGRAM_SHAPE, "test_shape": True,
                          "stage": "worktree", "position": POSITION,
                          "hash_ids": HASH_IDS}
                with mock.patch.object(tool, "_execute", side_effect=dispatch), \
                        mock.patch.object(tool, "_oracle",
                                          return_value=expectation), \
                        mock.patch.object(
                            block_fixture.sb.sub.base.back,
                            "verify_conversion",
                            side_effect=lambda d, c, s: {
                                "elements": 1, "bytes": os.path.getsize(c),
                                "sha256": _sha(Path(c).read_bytes()),
                                "pass": True, "reference": "synthetic"}):
                    error = self.assert_error(
                        code, tool.run, self.checkpoint, [path],
                        self.reference, **values)
                self.assertFalse(error.report["pass"])
                self.assertNotIn("skip", error.detail.lower())
        self.assert_error("argument", self.fake_run, [])
        self.assert_error("io", self.fake_run, [self.root / "missing-exe"])

    def test_short_read_and_shard_offset_tampering_fail(self):
        report, fake = self.fake_run()
        record = next(item for item in report["raw_payloads"]
                      if item["tensor"] == "layers.1.attn.wo_b.weight")
        shard = Path(record["path"])
        bad = tool.TensorDescriptor(
            record["tensor"], record["path"], shard.stat().st_size - 1, 4,
            record["dtype"], tuple(record["shape"]))
        self.assert_error("short_read", tool.lb._read_descriptor, bad)

        request = fake.run_requests()[0]
        lines = request.splitlines()
        index = next(index for index, line in enumerate(lines)
                     if line.startswith("layer1 "))
        fields = lines[index].split()
        fields[4] = str(10 ** 18)
        bad_offset = "\n".join(
            lines[:index] + [" ".join(fields)] + lines[index + 1:]) + "\n"
        file_index = next(index for index, line in enumerate(lines)
                          if line.startswith("file "))
        fields = lines[file_index].split()
        fields[2] = "zz"
        bad_hex = "\n".join(
            lines[:file_index] + [" ".join(fields)]
            + lines[file_index + 1:]) + "\n"
        head_index = next(index for index, line in enumerate(lines)
                          if line.startswith("head "))
        fields = [field if not field.startswith("n=") else "n=100000000"
                  for field in lines[head_index].split()]
        huge = "\n".join(
            lines[:head_index] + [" ".join(fields)]
            + lines[head_index + 1:]) + "\n"
        for label, text in (("offset", bad_offset), ("hex", bad_hex),
                            ("n", huge)):
            with self.subTest(label=label):
                process = subprocess.run([EXES[0]], input=text,
                                         capture_output=True, text=True,
                                         timeout=120)
                self.assertTrue(
                    process.returncode != 0
                    or process.stdout.startswith("err "),
                    process.stdout + process.stderr)
                self.assertTrue(process.stdout or process.stderr)

    def test_fresh_process_gate_rejects_preloaded_modules(self):
        for module in ("tools.ckpt_layer1_block", "ref.two_layer_forward"):
            with self.subTest(module=module):
                code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
                        f"import {module}; import tools.ckpt_two_layer_forward")
                process = subprocess.run(
                    [sys.executable, "-c", code], cwd=ROOT,
                    capture_output=True, text=True,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
                self.assertNotEqual(process.returncode, 0)
                self.assertIn("loaded before this tool", process.stderr)
        code = textwrap.dedent(f"""\
            import sys, types
            sys.path.insert(0, {str(ROOT)!r})
            fake = types.ModuleType("ref.two_layer_forward")
            fake.__file__ = {str((ROOT / "ref/two_layer_forward.py").resolve())!r}
            sys.modules["ref.two_layer_forward"] = fake
            import tools.ckpt_two_layer_forward
            """)
        process = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                 capture_output=True, text=True,
                                 env={**os.environ,
                                      "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("loaded before this tool", process.stderr)

    def test_live_module_identity_rejects_swaps(self):
        import types
        fake = types.ModuleType("ref.two_layer_forward")
        fake.__file__ = tool.ref_two.__file__
        with mock.patch.dict(sys.modules,
                             {"ref.two_layer_forward": fake}):
            self.assert_error("identity", tool._identity, self.checkpoint,
                              [EXES[0]], self.reference)
        with mock.patch.object(tool.ref_two, "__file__",
                               str(ROOT / "ref/ffn.py")):
            self.assert_error("identity", tool._identity, self.checkpoint,
                              [EXES[0]], self.reference)
        with mock.patch.object(tool.ref_two, "__loader__", object()):
            self.assert_error("identity", tool._identity, self.checkpoint,
                              [EXES[0]], self.reference)
        altered = {name: dict(item) for name, item
                   in tool.IMPORT_MODULE_IDENTITIES.items()}
        altered["ref.two_layer_forward"]["source_sha256"] = "0" * 64
        with mock.patch.object(tool, "IMPORT_MODULE_IDENTITIES", altered):
            self.assert_error("identity", tool._identity, self.checkpoint,
                              [EXES[0]], self.reference)

    def test_formal_gate_dirty_class_and_json_exclusivity(self):
        self.assert_error(
            "argument", tool.run, self.checkpoint, [EXES[0]], self.reference,
            stage="formal", test_shape=True, shape=SHAPE, ffn_shape=FFN_SHAPE,
            engram_shape=ENGRAM_SHAPE, position=POSITION)
        dirty = {"git_sha": "abc", "version": "0.1.0", "dirty": True}
        with mock.patch.object(block_fixture.sb.sub.base.bounded,
                               "_source_identity", return_value=dirty):
            self.assert_error(
                "dirty", tool.run, self.checkpoint, [EXES[0]],
                self.reference, stage="formal", shape=tool.MODEL_SHAPE,
                ffn_shape=tool.MODEL_FFN_SHAPE,
                engram_shape=tool.MODEL_ENGRAM_SHAPE, position=POSITION)
            report, _ = self.fake_run()
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")
        self.assertNotEqual(report["evidence_class"], "formal_clean")
        help_text = subprocess.run([sys.executable, str(TOOL), "--help"],
                                   capture_output=True, text=True).stdout
        self.assertNotIn("allow-dirty", help_text)
        self.assertIn("committed clean checkout", help_text)
        existing = self.root / "report.json"
        existing.write_text("{}")
        for target in (existing, self.checkpoint / "report.json"):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = tool.main([str(self.checkpoint), "--exe", EXES[0],
                                  "--reference", str(self.reference),
                                  "--json", str(target)])
            self.assertEqual(code, 2)
        self.assertEqual(existing.read_text(), "{}")
        self.assertFalse((self.checkpoint / "report.json").exists())

    def test_request_names_both_layers_and_two_histories(self):
        _report, fake = self.fake_run()
        runs = fake.run_requests()
        self.assertEqual(len(runs), 1)
        request = runs[0]
        self.assertTrue(request.startswith(
            f"head op=run protocol=two-layer-forward-v1 d={D} r={R} a={A} "
            f"l={L} g={G} o={O} n={N} i={I} c={C} j={J} "
            f"position={POSITION} trace=1 test=1"))
        self.assertEqual(request.count("\nhistory0 "), 1)
        self.assertEqual(request.count("\nhistory1 "), 1)
        self.assertIn("\nrow 0 ", request)
        self.assertEqual(request.count("\nrow "), C)
        for key in ("layer0 wq_a_weight", "layer0 wo_a_bf16",
                    "layer0 wo_b_weight", "layer1 wq_a_weight",
                    "layer1 wo_a_bf16", "layer1 wo_b_weight",
                    "layer1 engram_q_weight", "layer1 engram_wkv_weight",
                    "layer1 gate_weight", "layer1 expert 0 1 w",
                    "layer1 shared 1 w"):
            self.assertIn(f"\n{key} ", request)
        file_lines = [line for line in request.splitlines()
                      if line.startswith("file ")]
        self.assertTrue(file_lines)
        converted_paths = set()
        for line in file_lines:
            path = bytes.fromhex(line.split()[2]).decode()
            if Path(path).name.endswith("_wo_a.bf16"):
                converted_paths.add(Path(path).name)
                continue
            self.assertTrue(Path(path).is_file(), path)
        self.assertEqual(converted_paths,
                         {"layer0_wo_a.bf16", "layer1_wo_a.bf16"})


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_no_match_and_control_error_skip_are_nonzero(self):
        code, output, _ = self.invoke(
            ["--suite", "binding", "--case", "no-such-case",
             "--exe", EXES[0]])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        for control in ("error", "skip"):
            with self.subTest(control=control):
                code, _, _ = self.invoke(["--control", control,
                                          "--exe", EXES[0]])
                self.assertEqual(code, 1)

    def test_repeated_cases_are_a_union(self):
        code, output, _ = self.invoke(
            ["--suite", "binding", "--case", "test_public_contract",
             "--case", "test_engram_ordered", "--exe", EXES[0]])
        self.assertEqual(code, 0, output)
        self.assertIn(f"{MARKER} 2", output)

    def test_asan_requires_preload_and_rejects_duplicates(self):
        code, _, _ = self.invoke(["--exe", EXES[0], "--asan-exe", EXES[0]])
        self.assertEqual(code, 2)
        code, _, _ = self.invoke(["--exe", EXES[0], "--asan-exe", EXES[0],
                                  "--asan-preload", "/tmp/libasan.so"])
        self.assertEqual(code, 2)

    def test_repeated_exe_shares_one_fixture(self):
        code, output, _ = self.invoke(
            ["--suite", "harness", "--case", "test_no_match",
             "--exe", EXES[0], "--exe", str(TOOL)])
        self.assertEqual(code, 0, output)
        self.assertIn(f"{MARKER} 1", output)


MARKER = "P0047_TWO_LAYER_FORWARD_CKPT_CASES"
SUITES = {
    "all": (TwoLayerCheckpointTests, ProtocolTests, HarnessTests),
    "binding": (TwoLayerCheckpointTests,),
    "protocol": (ProtocolTests,),
    "harness": (HarnessTests,),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main(argv=None):
    global EXES, EXECUTOR_ENV
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--exe", required=True, action="append", type=Path,
                        help="checkpoint executor; repeat to share one fixture/oracle")
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", default=None)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.asan_exe and not args.asan_preload:
        print("--asan-exe requires --asan-preload", file=sys.stderr)
        return 2
    plain = [str(path.absolute()) for path in args.exe]
    sanitized = [str(path.absolute()) for path in args.asan_exe]
    if len(set(plain)) != len(plain) or len(set(sanitized)) != len(sanitized) \
            or set(plain) & set(sanitized):
        print("executor paths must be unique across --exe and --asan-exe",
              file=sys.stderr)
        return 2
    missing = [path for path in plain + sanitized if not os.path.isfile(path)]
    if missing:
        print(f"missing executor: {missing[0]}", file=sys.stderr)
        return 1
    EXES = plain + sanitized
    for path in sanitized:
        EXECUTOR_ENV[path] = {"LD_PRELOAD": args.asan_preload}
    if args.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if args.control == "skip":
                    self.skipTest("P0047 skip control")
                raise RuntimeError("P0047 error control")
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


def suite_exit(result):
    return int(not result.wasSuccessful() or bool(result.skipped))


if __name__ == "__main__":
    sys.exit(main())
