#!/usr/bin/env python3
"""P0046 synthetic layer.1 complete-layer checkpoint acceptance.

Run after df_layer1_block_ckpt_exec is built:
  python3 tests/tools/test_ckpt_layer1_block.py --exe <executor> [--exe <executor>]
Optional sanitizer driver:
  --asan-exe <executor> --asan-preload <libasan.so>
The ASan preload applies only to the selected child process.  Missing weights,
executor, material, or every protocol/identity/short-read fault fails; no case
skips.  Numeric cases use the reduced private shape and are non-formal.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import marshal
import math
import os
import shutil
import struct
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

from tools import ckpt_layer1_block as tool
from tools.ckpt_inventory import DTYPE_BITS, expected_tensors
from test_ckpt_inventory import TINY
import test_ckpt_swa_block as block_fixture

EXES = []
EXECUTOR_ENV = {}
TOOL = ROOT / "tools" / "ckpt_layer1_block.py"
SHAPE = tool.TEST_SHAPE
FFN_SHAPE = tool.TEST_FFN_SHAPE
ENGRAM_SHAPE = tool.TEST_ENGRAM_SHAPE
POSITION = 65
D, R, A, L, G, O = SHAPE
I, N = FFN_SHAPE
_, C, J = ENGRAM_SHAPE
TABLE_ROWS = tool.TABLE_ROWS
H = 4
M = G * O
GROUP_K = A * L // G
HASH_IDS = tool._default_hash_ids(C)
RESPONSE_SCHEMA = {
    "ordinary_output_bf16": 4,
    "ordinary_next_pre": 8,
    "ordinary_current_kv_bf16": 4,
    "trace_output_bf16": 4,
    "trace_next_pre": 8,
    "trace_current_kv_bf16": 4,
    "trace_engram_residual_bf16": 4,
    "trace_attention_residual_bf16": 4,
    "trace_attention_pre": 8,
}
RESPONSE_LENGTHS = {
    "ordinary_output_bf16": H * D,
    "ordinary_next_pre": H,
    "ordinary_current_kv_bf16": L,
    "trace_output_bf16": H * D,
    "trace_next_pre": H,
    "trace_current_kv_bf16": L,
    "trace_engram_residual_bf16": H * D,
    "trace_attention_residual_bf16": H * D,
    "trace_attention_pre": H,
}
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
    "engram_layer_ids": [1],
    "engram_num_embeddings": [TABLE_ROWS],
    "engram_max_ngram_size": 3,
    "engram_n_heads": 12,
    "engram_head_dim": J,
    "kv_source_layers": [3],
    "index_source_layers": [2, 3],
}
VALID_E4M3 = tuple(code for code in range(256) if code not in (0x7F, 0xFF))
VALID_BF16 = (0x3F80, 0xBF80, 0x3F00, 0xBF00, 0x4000, 0xC000,
              0x3E80, 0xBE80, 0x4040, 0xC040)
ENGRAM_FIXTURES = {
    tool.EMBED_WEIGHT: {},
    tool.EMBED_SCALE: {},
}


def _stream(name, nbytes):
    out = bytearray()
    counter = 0
    while len(out) < nbytes:
        out += hashlib.sha256(f"{name}:{counter}".encode()).digest()
        counter += 1
    return bytes(out[:nbytes])


def _engram_matrix(rows, cols, seed):
    raw = _stream(f"engram:{rows}:{cols}:{seed}", rows * cols)
    return bytes(VALID_E4M3[(seed + value) % len(VALID_E4M3)] for value in raw)


def _engram_scales(rows, cols, seed):
    raw = _stream(f"engram-scale:{rows}:{cols}:{seed}", rows * cols)
    return bytes(0x70 | (0x0F & (value + seed)) for value in raw)


def _engram_row_weight(row):
    return bytes(VALID_E4M3[(0x11 + 9 * row + 5 * index) % len(VALID_E4M3)]
                 for index in range(J))


def _engram_row_scale(row):
    return bytes(0x70 | ((row + index) & 0x0F) for index in range(J // 32))


for _row in set(HASH_IDS):
    ENGRAM_FIXTURES[tool.EMBED_WEIGHT][_row] = _engram_row_weight(_row)
    ENGRAM_FIXTURES[tool.EMBED_SCALE][_row] = _engram_row_scale(_row)

ENGRAM_FIXTURES[tool.WKV_WEIGHT] = _engram_matrix(
    (H + 1) * D, C * J, 1)
ENGRAM_FIXTURES[tool.WKV_SCALE] = _engram_scales((H + 1) * D // 32, C * J // 32, 2)
ENGRAM_FIXTURES[tool.Q_WEIGHT] = b"".join(
    VALID_BF16[(1 + 5 * index) % len(VALID_BF16)].to_bytes(2, "little")
    for index in range(H * D))
ENGRAM_FIXTURES[tool.K_WEIGHT] = b"".join(
    VALID_BF16[(4 + 3 * index) % len(VALID_BF16)].to_bytes(2, "little")
    for index in range(H * D))


def _layer0_name(name):
    return "layers.0" + name[len("layers.1"):]


def payload_bytes(name, dtype, nbytes):
    """Synthetic real-layer material; layer.0 tensors are deliberate decoys."""
    if name.startswith("layers.1.engram."):
        data = ENGRAM_FIXTURES[name]
        if isinstance(data, dict):
            raise AssertionError("table payload is written per selected row")
        assert len(data) == nbytes, (name, len(data), nbytes)
        return data
    if name.startswith("layers.1."):
        return block_fixture.fixture_data(_layer0_name(name), dtype, nbytes)
    if name.startswith("layers.0.") or name.startswith("layers.2.") \
            or name.startswith("layers.3.") or name.startswith("mtp."):
        return bytes((0x11 if index % 2 else 0x22) for index in range(nbytes))
    return bytes(nbytes)


def build_checkpoint(root):
    reference = root / "reference"
    checkpoint = root / "ckpt"
    for path in (reference, checkpoint):
        (path / "inference").mkdir(parents=True)
        (path / "config.json").write_text(json.dumps({"tiny": True}))
        (path / "inference" / "config.json").write_text(json.dumps(CFG))
    expected = expected_tensors(CFG)
    names = sorted(expected)
    entries, offset = {}, 0
    for name in names:
        item = expected[name]
        dtype = item.storage[0]
        nbytes = math.prod(item.shape) * DTYPE_BITS[dtype] // 8
        entries[name] = {"dtype": dtype, "shape": list(item.shape),
                         "data_offsets": [offset, offset + nbytes],
                         "nbytes": nbytes}
        offset += nbytes
    header = {name: {"dtype": entry["dtype"], "shape": entry["shape"],
                     "data_offsets": entry["data_offsets"]}
              for name, entry in entries.items()}
    raw = json.dumps(header).encode()
    shard = checkpoint / "model-00001-of-00001.safetensors"
    with shard.open("wb") as output:
        output.write(len(raw).to_bytes(8, "little"))
        output.write(raw)
        output.truncate(8 + len(raw) + offset)
    data_start = 8 + len(raw)
    with shard.open("r+b") as output:
        for name in names:
            if not (name.startswith("layers.1.") or name.startswith("layers.0.")
                    or name.startswith("layers.2.") or name.startswith("layers.3.")
                    or name.startswith("mtp.")):
                continue
            if name in ENGRAM_FIXTURES and isinstance(ENGRAM_FIXTURES[name], dict):
                for row, data in ENGRAM_FIXTURES[name].items():
                    output.seek(data_start + entries[name]["data_offsets"][0]
                                + row * len(data))
                    output.write(data)
                continue
            dtype = entries[name]["dtype"]
            nbytes = entries[name]["nbytes"]
            if name in ENGRAM_FIXTURES:
                data = ENGRAM_FIXTURES[name]
            elif name.startswith("layers.1."):
                data = block_fixture.fixture_data(_layer0_name(name), dtype, nbytes)
            else:
                data = payload_bytes(name, dtype, nbytes)
            assert len(data) == nbytes, (name, len(data), nbytes)
            output.seek(data_start + entries[name]["data_offsets"][0])
            output.write(data)
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": offset},
        "weight_map": {name: shard.name for name in names}}))
    return checkpoint, reference, entries, data_start


def build_multi_shard_checkpoint(root):
    """Sparse two-shard fixture with the Engram table alone in its own shard."""
    reference = root / "reference"
    checkpoint = root / "ckpt"
    for path in (reference, checkpoint):
        (path / "inference").mkdir(parents=True)
        (path / "config.json").write_text(json.dumps({"tiny": True}))
        (path / "inference" / "config.json").write_text(json.dumps(CFG))
    expected = expected_tensors(CFG)
    names = sorted(expected)
    exclusive = {tool.EMBED_WEIGHT, tool.EMBED_SCALE}
    groups = {"model-00001-of-00002.safetensors":
              [name for name in names if name not in exclusive],
              "model-00002-of-00002.safetensors":
              [name for name in names if name in exclusive]}
    offsets, weight_map, total_size = {}, {}, 0
    for shard_name, shard_names in groups.items():
        entries, offset = {}, 0
        for name in shard_names:
            item = expected[name]
            dtype = item.storage[0]
            nbytes = math.prod(item.shape) * DTYPE_BITS[dtype] // 8
            entries[name] = {"dtype": dtype, "shape": list(item.shape),
                             "data_offsets": [offset, offset + nbytes]}
            offsets[name] = {"dtype": dtype, "shape": list(item.shape),
                             "data_offsets": [offset, offset + nbytes],
                             "path": shard_name}
            weight_map[name] = shard_name
            offset += nbytes
        total_size += offset
        raw = json.dumps(entries).encode()
        path = checkpoint / shard_name
        with path.open("wb") as output:
            output.write(len(raw).to_bytes(8, "little"))
            output.write(raw)
            output.truncate(8 + len(raw) + offset)
        data_start = 8 + len(raw)
        with path.open("r+b") as output:
            for name in shard_names:
                if name in ENGRAM_FIXTURES and isinstance(ENGRAM_FIXTURES[name], dict):
                    for row, data in ENGRAM_FIXTURES[name].items():
                        output.seek(data_start + entries[name]["data_offsets"][0]
                                    + row * len(data))
                        output.write(data)
                elif name in ENGRAM_FIXTURES:
                    data = ENGRAM_FIXTURES[name]
                    output.seek(data_start + entries[name]["data_offsets"][0])
                    output.write(data)
                elif name.startswith("layers.1."):
                    data = block_fixture.fixture_data(
                        _layer0_name(name), entries[name]["dtype"],
                        entries[name]["data_offsets"][1]
                        - entries[name]["data_offsets"][0])
                    output.seek(data_start + entries[name]["data_offsets"][0])
                    output.write(data)
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": total_size},
        "weight_map": weight_map}))
    return checkpoint, reference, offsets


def raw_slice(checkpoint, offsets, data_start, name):
    path = Path(checkpoint) / "model-00001-of-00001.safetensors"
    begin, end = offsets[name]["data_offsets"]
    with path.open("rb") as source:
        source.seek(data_start + begin)
        return source.read(end - begin)


def response_for(expectation):
    chunks = []
    widths = RESPONSE_SCHEMA
    mapping = {
        "ordinary_output_bf16": "output_bf16",
        "ordinary_next_pre": "next_pre_bits",
        "ordinary_current_kv_bf16": "current_kv_bf16",
        "trace_output_bf16": "output_bf16",
        "trace_next_pre": "next_pre_bits",
        "trace_current_kv_bf16": "current_kv_bf16",
        "trace_engram_residual_bf16": "engram_residual_bf16",
        "trace_attention_residual_bf16": "attention_residual_bf16",
        "trace_attention_pre": "attention_pre_bits",
    }
    for name, width in widths.items():
        values = expectation[mapping[name]]
        chunks.append(name + "=" + " ".join(
            format(value, f"0{width}x") for value in values))
    return "ok ; " + " ; ".join(chunks)


class FakeExecutor:
    """Patch the oracle/executor so protocol and identity cases stay cheap."""

    def __init__(self, expectation, response=None):
        self.expectation = expectation
        self.response = response or response_for(expectation)
        self.calls = []

    def __call__(self, executable, request, context, env=None):
        self.calls.append((context, str(executable), env))
        if context == "convert":
            output = None
            rows = cols = 0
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
            output.write_bytes(bytes(rows * cols * 2))
            return f"ok ; converted_bytes={rows * cols * 2}", {
                "context": context, "path": str(executable), "returncode": 0,
                "stdout": "", "stderr": "", "completed": True}
        return self.response, {
            "context": context, "path": str(executable), "returncode": 0,
            "stdout": self.response + "\n", "stderr": "", "completed": True}

    def converted_sha(self):
        for context, _path, _env in self.calls:
            if context == "convert":
                return True
        return False


def sample_expectation(shape=SHAPE):
    lengths = tool._expected_lengths(shape)
    values = {}
    for name, length in lengths.items():
        values[name] = tuple(0 for _ in range(length))
    values["next_pre_bits"] = tuple(0x3F000000 for _ in range(lengths["next_pre_bits"]))
    values["attention_pre_bits"] = tuple(0x3F000000 for _ in range(lengths["attention_pre_bits"]))
    return values


class Layer1CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkpoint, self.reference, self.offsets, self.data_start = build_checkpoint(
            self.root)

    def assert_error(self, code, function, *args, **kwargs):
        with self.assertRaises(tool.ConsumptionError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.code, code, caught.exception.detail)
        self.assertTrue(caught.exception.detail)
        return caught.exception

    def snapshot(self):
        return tool.sb.sub.base.bounded.inspect_checkpoint(
            self.checkpoint, self.reference)

    def fake_run(self, executables=None, expectation=None, **options):
        expectation = expectation or sample_expectation()
        fake = FakeExecutor(expectation)
        values = {"shape": SHAPE, "ffn_shape": FFN_SHAPE,
                  "engram_shape": ENGRAM_SHAPE, "test_shape": True,
                  "stage": "worktree", "position": POSITION}
        values.update(options)
        with mock.patch.object(tool, "_execute", side_effect=fake), \
                mock.patch.object(tool, "_oracle", return_value=expectation), \
                mock.patch.object(tool.sb.sub.base.back, "verify_conversion",
                                  side_effect=lambda descriptors, converted, shape:
                                  {"elements": 1, "bytes": os.path.getsize(converted),
                                   "sha256": tool.sb._file_identity(converted)["sha256"],
                                   "pass": True, "reference": "synthetic"}):
            target = [EXES[0]] if executables is None else executables
            report = tool.run(self.checkpoint, target, self.reference, **values)
        return report, fake

    def test_public_contract_and_layer_names(self):
        self.assertEqual(tool.PROTOCOL, "layer1-block-v1")
        self.assertEqual(tool.MODEL_SHAPE, (5120, 1280, 64, 512, 8, 1024))
        self.assertEqual(tool.MODEL_FFN_SHAPE, (2304, 384))
        self.assertEqual(tool.MODEL_ENGRAM_SHAPE, (5120, 24, 256))
        self.assertEqual(tool.ENGRAM_ORDER[0], "layers.1.engram.embed.weight")
        self.assertEqual(len(tool.ENGRAM_ORDER), 6)
        self.assertEqual(len(tool._default_hash_ids(24)), 24)
        self.assertEqual(tool._layer_name("layers.0.attn.wq_a.weight"),
                         "layers.1.attn.wq_a.weight")

    def test_binding_is_real_layers1_and_never_layer0(self):
        snapshot = self.snapshot()
        descriptors, view, mapping = tool.tensor_descriptors(
            snapshot, SHAPE, FFN_SHAPE, ENGRAM_SHAPE)
        self.assertEqual(len(descriptors), 6 + 17 + 12 + 6 * N)
        self.assertTrue(all(item.name.startswith("layers.1.")
                            for item in descriptors))
        self.assertEqual(len(mapping), 17 + 12 + 6 * N)
        self.assertTrue(all(actual.startswith("layers.1.")
                            for actual in mapping.values()))
        binding = tool.verify_descriptors(
            snapshot, descriptors, SHAPE, FFN_SHAPE, ENGRAM_SHAPE)
        self.assertEqual([row["tensor"] for row in binding],
                         [item.name for item in descriptors])
        self.assertTrue(all(row["tensor"].startswith("layers.1.")
                            for row in binding))
        self.assertTrue(all(row["source"].startswith("real layers.1")
                            for row in binding))
        names = {item.name for item in descriptors}
        for expert in range(N):
            for matrix in ("w1", "w2", "w3"):
                for part in ("weight", "scale"):
                    self.assertIn(
                        f"layers.1.ffn.experts.{expert}.{matrix}.{part}", names)
        shard = (self.checkpoint / "model-00001-of-00001.safetensors").absolute()
        for item in descriptors:
            entry = self.offsets[item.name]
            begin, end = entry["data_offsets"]
            path, offset, length = (str(shard), self.data_start + begin,
                                    end - begin)
            self.assertEqual((item.path, item.offset, item.length,
                              item.dtype, item.shape),
                             (path, offset, length, entry["dtype"],
                              tuple(entry["shape"])), item.name)
        for accepted, actual in mapping.items():
            self.assertNotEqual(accepted, actual)
            self.assertEqual(accepted.replace("layers.0", "layers.1"), actual)

    def test_selected_rows_are_exact_and_bounded(self):
        snapshot = self.snapshot()
        descriptors = tool._engram_descriptors(snapshot, ENGRAM_SHAPE)
        ids = HASH_IDS
        rows = tool.read_rows(snapshot, descriptors, ENGRAM_SHAPE, ids)
        self.assertEqual([row["hash_id"] for row in rows.reads], list(ids))
        self.assertEqual(len(set(ids)), 16)
        for column, row in enumerate(ids):
            self.assertEqual(rows.w_codes[column * J:(column + 1) * J],
                             _engram_row_weight(row))
            self.assertEqual(
                rows.scales[column * (J // 32):(column + 1) * (J // 32)],
                _engram_row_scale(row))
            read = rows.reads[column]
            self.assertEqual(read["weight"]["length"], J)
            self.assertEqual(read["scale"]["length"], J // 32)
            begin, end = self.offsets[tool.EMBED_WEIGHT]["data_offsets"]
            self.assertEqual(read["weight"]["offset"], self.data_start + begin + row * J)
            self.assertEqual(read["weight"]["sha256"],
                             hashlib.sha256(_engram_row_weight(row)).hexdigest())
        self.assertEqual(rows.w_codes[0:J], rows.w_codes[2 * J:3 * J])
        self.assert_error("input", tool.read_rows, snapshot, descriptors,
                          ENGRAM_SHAPE, (TABLE_ROWS,))
        self.assert_error("input", tool.read_rows, snapshot, descriptors,
                          ENGRAM_SHAPE, (-1, 0, 1, 2))
        self.assert_error("input", tool.read_rows, snapshot, descriptors,
                          ENGRAM_SHAPE, ids[:2])

    def test_engram_payload_bytes_match_raw_intervals(self):
        snapshot = self.snapshot()
        descriptors = tool._engram_descriptors(snapshot, ENGRAM_SHAPE)
        by_name = {item.name: item for item in descriptors}
        for name in (tool.WKV_WEIGHT, tool.WKV_SCALE, tool.Q_WEIGHT,
                     tool.K_WEIGHT):
            data, read = tool._read_descriptor(by_name[name])
            self.assertEqual(data, ENGRAM_FIXTURES[name])
            self.assertEqual(read["sha256"],
                             hashlib.sha256(ENGRAM_FIXTURES[name]).hexdigest())
            self.assertEqual((read["offset"], read["length"]),
                             (by_name[name].offset, by_name[name].length))

    def test_missing_shortread_and_cross_layer_fail(self):
        snapshot = self.snapshot()
        descriptors = tool._engram_descriptors(snapshot, ENGRAM_SHAPE)
        truncated = list(descriptors)
        q_index = next(index for index, item in enumerate(truncated)
                       if item.name == tool.Q_WEIGHT)
        item = truncated[q_index]
        size = Path(item.path).stat().st_size
        truncated[q_index] = tool.TensorDescriptor(
            item.name, item.path, size - 1, 2, item.dtype, item.shape)
        self.assert_error("short_read", tool._read_descriptor,
                          truncated[q_index])

        def drop_q(tensors):
            return [tensor for tensor in tensors
                    if tensor[0] != tool.Q_WEIGHT]
        checkpoint, reference = self._rebuilt(drop_q)
        self.assert_error("missing", tool.sb.sub.base.bounded.inspect_checkpoint,
                          checkpoint, reference)

        def move_to_layer0(tensors):
            for tensor in tensors:
                if tensor[0] == tool.Q_WEIGHT:
                    tensor[0] = "layers.0.engram.q_weight"
            return tensors
        checkpoint, reference = self._rebuilt(move_to_layer0)
        with self.assertRaises(tool.ConsumptionError) as caught:
            tool.tensor_descriptors(
                tool.sb.sub.base.bounded.inspect_checkpoint(checkpoint, reference),
                SHAPE, FFN_SHAPE, ENGRAM_SHAPE)
        self.assertIn(caught.exception.code, {"missing", "matrix", "structure"})

    def _rebuilt(self, mutate):
        other = self.root / f"mutated-{len(list(self.root.iterdir()))}"
        reference = other / "reference"
        checkpoint = other / "ckpt"
        for path in (reference, checkpoint):
            (path / "inference").mkdir(parents=True)
            (path / "config.json").write_text(json.dumps({"tiny": True}))
            (path / "inference" / "config.json").write_text(json.dumps(CFG))
        expected = expected_tensors(CFG)
        tensors = []
        for name in sorted(expected):
            item = expected[name]
            dtype = item.storage[0]
            nbytes = math.prod(item.shape) * DTYPE_BITS[dtype] // 8
            tensors.append([name, dtype, item.shape, nbytes])
        tensors = mutate(tensors)
        entries, offset = {}, 0
        for name, dtype, shape, nbytes in tensors:
            entries[name] = {"dtype": dtype, "shape": list(shape),
                             "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
        raw = json.dumps(entries).encode()
        path = checkpoint / "model-00001-of-00001.safetensors"
        with path.open("wb") as output:
            output.write(len(raw).to_bytes(8, "little"))
            output.write(raw)
            output.truncate(8 + len(raw) + offset)
        (checkpoint / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": offset},
            "weight_map": {tensor[0]: path.name for tensor in tensors}}))
        return checkpoint, reference

    def test_layer0_decoy_only_proves_binding_isolation(self):
        first, _ = self.fake_run()
        shard = self.checkpoint / "model-00001-of-00001.safetensors"
        begin, end = self.offsets["layers.0.ffn.gate.weight"]["data_offsets"]
        with shard.open("r+b") as output:
            output.seek(self.data_start + begin)
            output.write(b"\xFF" * (end - begin))
        second, _ = self.fake_run()
        self.assertEqual(first["rows"], second["rows"])
        self.assertEqual(first["binding"], second["binding"])
        self.assertEqual(first["raw_payloads"], second["raw_payloads"])
        self.assertTrue(all(item["tensor"].startswith("layers.1.")
                            for item in second["raw_payloads"]))
        self.assertNotIn("layers.0.ffn.gate.weight",
                         {item["tensor"] for item in second["raw_payloads"]})

    def test_request_names_engram_and_block_materials(self):
        snapshot = self.snapshot()
        descriptors, _view, _mapping = tool.tensor_descriptors(
            snapshot, SHAPE, FFN_SHAPE, ENGRAM_SHAPE)
        rows = tool.read_rows(snapshot, descriptors[:6], ENGRAM_SHAPE, HASH_IDS)
        case = tool.sb.input_case(SHAPE, POSITION)
        converted = self.root / "wo_a.bf16"
        converted.write_bytes(bytes(M * GROUP_K * 2))
        request = tool.build_run_request(
            descriptors, converted, case, rows, HASH_IDS, SHAPE, FFN_SHAPE,
            ENGRAM_SHAPE, True)
        self.assertTrue(request.startswith(
            f"head op=run protocol=layer1-block-v1 d={D} r={R} a={A} l={L} "
            f"g={G} o={O} n={N} i={I} c={C} j={J} position={POSITION} "
            f"trace=1 test=1"))
        for key in ("engram_wkv_weight", "engram_wkv_scale", "engram_q_weight",
                    "engram_k_weight", "wq_a_weight", "wo_a_bf16",
                    "gate_weight", "expert 0 1 w", "shared 1 w"):
            self.assertIn(f"\n{key} ", request)
        self.assertEqual(request.count("\nrow "), C)
        self.assertIn("\nresidual ", request)
        self.assertIn("\npre ", request)
        self.assertIn("\nhistory ", request)
        conversion = tool.build_conversion_request(descriptors, converted,
                                                   SHAPE, True)
        self.assertTrue(conversion.startswith(
            f"head op=convert protocol=layer1-block-v1 rows={M} cols={GROUP_K} test=1"))
        self.assertIn("\noutput ", conversion)
        self.assertNotIn("wo_a_scale ", request)

    def test_protocol_faults_and_missing_executor_never_skip(self):
        expectation = sample_expectation()
        faults = {
            "exit": ("#!/bin/sh\nprintf 'partial'; printf 'full-error' >&2; exit 3\n",
                     "executor"),
            "garbage": ("#!/bin/sh\nprintf 'garbage\\n'; printf 'bad' >&2\n",
                        "protocol"),
            "two": ("#!/bin/sh\nprintf 'ok\\nok\\n'\n", "protocol"),
            "reject": ("#!/bin/sh\nprintf 'err kind=invalid_argument detail=x\\n'\n",
                       "invalid_argument"),
        }
        real_execute = tool._execute
        fake_convert = FakeExecutor(expectation)

        def dispatch(executable, request, context, env=None):
            if context == "convert":
                return fake_convert(executable, request, context, env)
            return real_execute(executable, request, context, env)

        for label, (body, code) in faults.items():
            with self.subTest(label=label):
                path = self.root / label
                path.write_text(body)
                path.chmod(0o755)
                values = {"shape": SHAPE, "ffn_shape": FFN_SHAPE,
                          "engram_shape": ENGRAM_SHAPE, "test_shape": True,
                          "stage": "worktree", "position": POSITION}
                with mock.patch.object(tool, "_execute", side_effect=dispatch), \
                        mock.patch.object(tool, "_oracle",
                                          return_value=expectation), \
                        mock.patch.object(
                            tool.sb.sub.base.back, "verify_conversion",
                            side_effect=lambda d, c, s: {
                                "elements": 1, "bytes": os.path.getsize(c),
                                "sha256": tool.sb._file_identity(c)["sha256"],
                                "pass": True, "reference": "synthetic"}):
                    error = self.assert_error(
                        code, tool.run, self.checkpoint, [path],
                        self.reference, **values)
                self.assertFalse(error.report["pass"])
                self.assertNotIn("skip", error.detail.lower())
        self.assert_error("argument", self.fake_run, [])
        self.assert_error("io", self.fake_run, [self.root / "missing-exe"])

    def test_response_tampering_is_detected_per_field(self):
        expectation = sample_expectation()
        canonical = response_for(expectation)
        for field, width in tool.RESPONSE_WIDTHS.items():
            with self.subTest(field=field):
                chunks = canonical.split(" ; ")
                for index, chunk in enumerate(chunks):
                    if chunk.startswith(field + "="):
                        name, encoded = chunk.split("=", 1)
                        tokens = encoded.split(" ")
                        tokens[0] = format(int(tokens[0], 16) ^ 1, f"0{width}x")
                        chunks[index] = name + "=" + " ".join(tokens)
                fake = FakeExecutor(expectation, " ; ".join(chunks))
                values = {"shape": SHAPE, "ffn_shape": FFN_SHAPE,
                          "engram_shape": ENGRAM_SHAPE, "test_shape": True,
                          "stage": "worktree", "position": POSITION}
                with mock.patch.object(tool, "_execute", side_effect=fake), \
                        mock.patch.object(tool, "_oracle",
                                          return_value=expectation), \
                        mock.patch.object(
                            tool.sb.sub.base.back, "verify_conversion",
                            side_effect=lambda d, c, s: {
                                "elements": 1, "bytes": os.path.getsize(c),
                                "sha256": tool.sb._file_identity(c)["sha256"],
                                "pass": True, "reference": "synthetic"}):
                    error = self.assert_error("mismatch", tool.run,
                                              self.checkpoint, [EXES[0]],
                                              self.reference, **values)
                self.assertTrue(error.report["failure"]["stage"].startswith(
                    "run_compare:"))

    def test_formal_gate_worktree_class_and_report_target(self):
        self.assert_error("argument", tool.run, self.checkpoint, [EXES[0]],
                          self.reference, stage="formal", test_shape=True,
                          shape=SHAPE, ffn_shape=FFN_SHAPE,
                          engram_shape=ENGRAM_SHAPE, position=POSITION)
        self.assert_error("argument", tool.run, self.checkpoint, [EXES[0]],
                          self.reference, stage="formal", shape=SHAPE,
                          ffn_shape=tool.MODEL_FFN_SHAPE,
                          engram_shape=tool.MODEL_ENGRAM_SHAPE,
                          position=POSITION)
        dirty = {"git_sha": "abc", "version": "0.1.0", "dirty": True}
        with mock.patch.object(tool.sb.sub.base.bounded, "_source_identity",
                               return_value=dirty):
            self.assert_error("dirty", tool.run, self.checkpoint, [EXES[0]],
                              self.reference, stage="formal",
                              shape=tool.MODEL_SHAPE,
                              ffn_shape=tool.MODEL_FFN_SHAPE,
                              engram_shape=tool.MODEL_ENGRAM_SHAPE,
                              position=POSITION)
            report, _ = self.fake_run(executables=[EXES[0]])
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

    def test_source_and_module_identity(self):
        sources = tool._source_records()
        relatives = {record["relative"] for record in sources}
        for required in ("tools/ckpt_layer1_block.py", "ref/layer1_block.py",
                         "ref/engram.py", "include/df/attn/engram.h",
                         "src/attn/engram.cpp",
                         "include/df/block/layer1_block.h",
                         "src/block/layer1_block.cpp",
                         "tests/block/layer1_block_ckpt_exec.cpp",
                         "tests/block/layer1_block_ckpt_support.h",
                         "tests/tools/test_ckpt_layer1_block.py"):
            self.assertIn(required, relatives)
        self.assertEqual(tool._verify_module_sources(sources),
                         len(tool.IMPORT_MODULE_IDENTITIES))
        for name in ("ref.layer1_block", "ref.engram", "ref.fp8_linear",
                     "ref.dequant", "ref.swa_block", "ref.ffn"):
            self.assertIn(name, tool.IMPORT_MODULE_IDENTITIES)
        self.assertEqual(type(tool.ref_layer1.__loader__).__name__,
                         "_SourceOnlyLoader")
        self.assertEqual(
            tool.IMPORT_MODULE_IDENTITIES["ref.layer1_block"]["source_sha256"],
            tool._DISK_BEFORE_IMPORT[(ROOT / "ref/layer1_block.py").resolve()])
        altered = [dict(record) for record in sources]
        target = next(record for record in altered
                      if record["relative"] == "ref/layer1_block.py")
        target["sha256"] = "0" * 64
        self.assert_error("identity", tool._verify_module_sources, altered)
        with mock.patch.object(tool.ref_engram, "__file__",
                               str(ROOT / "ref/ffn.py")):
            with self.assertRaisesRegex(RuntimeError, "origin differs"):
                tool._module_identities()

    def test_same_origin_preload_is_rejected(self):
        code = textwrap.dedent(f"""\
            import sys, types
            sys.path.insert(0, {str(ROOT)!r})
            fake = types.ModuleType("ref.layer1_block")
            fake.__file__ = {str((ROOT / "ref/layer1_block.py").resolve())!r}
            sys.modules["ref.layer1_block"] = fake
            import tools.ckpt_layer1_block
            """)
        process = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                 capture_output=True, text=True,
                                 env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("loaded before this tool", process.stderr)

    def test_source_only_loader_ignores_a_valid_stale_pyc(self):
        copied = self.root / "repo"
        for name in ("ref", "tools", "tests", "include", "src"):
            shutil.copytree(ROOT / name, copied / name,
                            ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(ROOT / "VERSION", copied / "VERSION")
        source = copied / "ref" / "layer1_block.py"
        mtime = 1_700_000_000
        os.utime(source, (mtime, mtime))
        size = source.stat().st_size
        cache = Path(importlib.util.cache_from_source(str(source)))
        cache.parent.mkdir(parents=True, exist_ok=True)
        poison = compile("POISON = 1\n", str(source), "exec")
        header = (importlib.util.MAGIC_NUMBER + b"\0\0\0\0"
                  + struct.pack("<II", mtime, size))
        cache.write_bytes(header + marshal.dumps(poison))
        normal = subprocess.run(
            [sys.executable, "-c",
             "import ref.layer1_block as m; print(getattr(m, 'POISON', 0))"],
            cwd=copied, capture_output=True, text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(normal.returncode, 0, normal.stderr)
        self.assertEqual(normal.stdout.strip(), "1",
                         "the poisoned pyc must be loadable by a normal import")
        code = textwrap.dedent(f"""\
            import sys
            sys.path.insert(0, {str(copied)!r})
            import tools.ckpt_layer1_block as tool
            assert type(tool.ref_layer1.__loader__).__name__ == "_SourceOnlyLoader"
            assert hasattr(tool.ref_layer1, "Layer1BlockParams")
            assert not hasattr(tool.ref_layer1, "POISON")
            """)
        process = subprocess.run([sys.executable, "-c", code], cwd=copied,
                                 capture_output=True, text=True,
                                 env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_import_window_drift_is_rejected(self):
        copied = self.root / "drift-repo"
        for name in ("ref", "tools", "tests", "include", "src"):
            shutil.copytree(ROOT / name, copied / name,
                            ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(ROOT / "VERSION", copied / "VERSION")
        code = textwrap.dedent(f"""\
            import builtins, pathlib, sys
            sys.path.insert(0, {str(copied)!r})
            original = builtins.__import__
            def intercept(name, globals=None, locals=None, fromlist=(), level=0):
                value = original(name, globals, locals, fromlist, level)
                if name == "tools" and "ckpt_swa_block" in fromlist:
                    pathlib.Path({str(copied / "ref/layer1_block.py")!r}).open("a").write("\\n")
                return value
            builtins.__import__ = intercept
            import tools.ckpt_layer1_block
            """)
        process = subprocess.run([sys.executable, "-c", code], cwd=copied,
                                 capture_output=True, text=True,
                                 env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertNotEqual(process.returncode, 0)
        self.assertTrue(
            "changed during its import window" in process.stderr
            or "source bytes changed before execution" in process.stderr,
            process.stderr)

    def test_asan_environment_is_scoped_to_the_selected_child(self):
        expectation = sample_expectation()
        fake = FakeExecutor(expectation)
        path = self.root / "asan-exec"
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
        values = {"shape": SHAPE, "ffn_shape": FFN_SHAPE,
                  "engram_shape": ENGRAM_SHAPE, "test_shape": True,
                  "stage": "worktree", "position": POSITION,
                  "executor_env": {str(path.absolute()): {"LD_PRELOAD": "/tmp/libasan.so"}}}
        with mock.patch.object(tool, "_execute", side_effect=fake), \
                mock.patch.object(tool, "_oracle", return_value=expectation), \
                mock.patch.object(tool.sb.sub.base.back, "verify_conversion",
                                  side_effect=lambda d, c, s: {
                                      "elements": 1, "bytes": os.path.getsize(c),
                                      "sha256": tool.sb._file_identity(c)["sha256"],
                                      "pass": True, "reference": "synthetic"}):
            tool.run(self.checkpoint, [path], self.reference, **values)
        self.assertTrue(any(env and env.get("LD_PRELOAD") == "/tmp/libasan.so"
                            for context, _path, env in fake.calls
                            if context.startswith("run ")))
        self.assertTrue(all(not env for context, _path, env in fake.calls
                            if context == "convert"))
        self.assertNotIn("LD_PRELOAD", os.environ)

    def test_hash_id_range_is_exact_24(self):
        snapshot = self.snapshot()
        descriptors = tool._engram_descriptors(snapshot, ENGRAM_SHAPE)
        for bad in (-1, TABLE_ROWS, True, TABLE_ROWS + 1):
            with self.subTest(bad=bad):
                ids = list(HASH_IDS)
                ids[3] = bad
                self.assert_error("input", tool.read_rows, snapshot,
                                  descriptors, ENGRAM_SHAPE, ids)

    def test_rows_use_j64_and_j256_scale_column_order(self):
        for j in (64, 256):
            with self.subTest(j=j):
                ids = (5,)
                path = self.root / f"rows-{j}.safetensors"
                with path.open("wb") as output:
                    output.truncate(min(TABLE_ROWS * j, (5 + 2) * j * 2))
                weight = bytes((0x20 + index % 32) for index in range(j))
                scale = bytes((0x70 + column) for column in range(j // 32))
                with path.open("r+b") as output:
                    output.seek(ids[0] * j)
                    output.write(weight)
                    output.seek(ids[0] * (j // 32))
                    output.write(scale)
                descriptors = [
                    tool.TensorDescriptor(tool.EMBED_WEIGHT, str(path), 0,
                                          (ids[0] + 1) * j, "F8_E4M3",
                                          (TABLE_ROWS, j)),
                    tool.TensorDescriptor(tool.EMBED_SCALE, str(path), 0,
                                          (ids[0] + 1) * (j // 32),
                                          "F8_E8M0",
                                          (TABLE_ROWS, j // 32)),
                ]
                rows = tool.read_rows(None, descriptors, (D, 1, j), ids)
                self.assertEqual(rows.w_codes, weight)
                self.assertEqual(rows.scales, scale)
                self.assertEqual(rows.reads[0]["weight"]["length"], j)
                self.assertEqual(rows.reads[0]["scale"]["length"], j // 32)

    def test_response_schema_is_fixed_and_negative_controls(self):
        self.assertEqual(tool.RESPONSE_WIDTHS, RESPONSE_SCHEMA)
        expectation = sample_expectation()
        canonical = response_for(expectation)
        fields = tool.parse_response(canonical, "baseline")
        for name, length in RESPONSE_LENGTHS.items():
            self.assertEqual(len(fields[name]), length)
        chunks = canonical.split(" ; ")
        missing = " ; ".join([chunks[0], *chunks[1:-1]])
        duplicate = canonical + " ; " + chunks[1]
        extra = canonical + " ; extra=00"
        token = format(fields["ordinary_output_bf16"][0], "04x")
        width = canonical.replace("ordinary_output_bf16=" + token,
                                  "ordinary_output_bf16=0", 1)
        self.assert_error("protocol", tool.parse_response, missing, "missing")
        self.assert_error("protocol", tool.parse_response, duplicate, "duplicate")
        self.assert_error("protocol", tool.parse_response, extra, "extra")
        self.assert_error("protocol", tool.parse_response, width, "width")
        shortened = {name: list(values) for name, values in fields.items()}
        shortened["trace_attention_pre"] = shortened["trace_attention_pre"][:-1]
        self.assert_error("mismatch", tool.compare_case, shortened,
                          expectation, SHAPE)
        common = {name: list(values) for name, values in fields.items()}
        common["ordinary_output_bf16"][0] ^= 1
        common["trace_output_bf16"][0] ^= 1
        self.assert_error("mismatch", tool.compare_case, common,
                          expectation, SHAPE)

    def test_convert_rejects_run_only_descriptors(self):
        snapshot = self.snapshot()
        descriptors, _view, _mapping = tool.tensor_descriptors(
            snapshot, SHAPE, FFN_SHAPE, ENGRAM_SHAPE)
        converted = self.root / "convert-whitelist.bf16"
        base = tool.build_conversion_request(
            descriptors, converted, SHAPE, True)
        extras = (
            "wq_a_weight f8_e4m3 0 0 1",
            "wq_a_scale f8_e8m0 0 0 1",
            "wq_b_weight f8_e4m3 0 0 1",
            "wq_b_scale f8_e8m0 0 0 1",
            "gate_weight bf16 0 0 2",
            "engram_q_weight bf16 0 0 2",
            "hc_attn_fn f32 0 0 4",
            "shared 1 w f8_e4m3 0 0 1",
            "expert 0 1 w i8 0 0 1",
            "wkv_weight f8_e4m3 0 0 1",
        )
        for extra in extras:
            with self.subTest(extra=extra):
                process = subprocess.run(
                    [EXES[0]], input=base + extra + "\n",
                    capture_output=True, text=True, timeout=120)
                self.assertIn(process.returncode, (1, 2),
                              process.stdout + process.stderr)
                self.assertTrue(process.stdout or process.stderr)

    def test_multi_shard_embed_rows_and_request_paths(self):
        checkpoint, reference, offsets = build_multi_shard_checkpoint(
            self.root / "multi")
        snapshot = tool.sb.sub.base.bounded.inspect_checkpoint(
            checkpoint, reference)
        descriptors, _view, _mapping = tool.tensor_descriptors(
            snapshot, SHAPE, FFN_SHAPE, ENGRAM_SHAPE)
        by_name = {item.name: item for item in descriptors}
        rows = tool.read_rows(snapshot, descriptors[:6], ENGRAM_SHAPE, HASH_IDS)
        self.assertEqual(rows.w_codes[0:J], _engram_row_weight(HASH_IDS[0]))
        case = tool.sb.input_case(SHAPE, POSITION)
        converted = self.root / "multi-wo_a.bf16"
        converted.write_bytes(bytes(M * GROUP_K * 2))
        request = tool.build_run_request(
            descriptors, converted, case, rows, HASH_IDS, SHAPE, FFN_SHAPE,
            ENGRAM_SHAPE, True)
        file_lines = [line for line in request.splitlines()
                      if line.startswith("file ")]
        paths = [bytes.fromhex(line.split()[2]).decode() for line in file_lines]
        shard1 = str((checkpoint / "model-00001-of-00002.safetensors").absolute())
        shard2 = str((checkpoint / "model-00002-of-00002.safetensors").absolute())
        self.assertIn(shard1, paths)
        self.assertIn(shard2, paths)
        row_line = next(line for line in request.splitlines()
                        if line.startswith("row "))
        self.assertEqual(paths[int(row_line.split()[4])], shard2)
        small = by_name[tool.Q_WEIGHT]
        page = os.sysconf("SC_PAGE_SIZE")
        aligned = small.offset - small.offset % page
        delta = small.offset - aligned
        owner = tool._MappedInterval(small)
        try:
            self.assertEqual(owner.offset, small.offset)
            self.assertEqual(owner.aligned, aligned)
            self.assertEqual(owner.delta, delta)
            self.assertEqual(owner.map_length, delta + small.length)
            self.assertEqual(len(owner._map), delta + small.length)
            self.assertEqual(owner.view.nbytes, small.length)
            self.assertLess(small.length, Path(small.path).stat().st_size)
        finally:
            owner.close()

    def test_same_shard_interval_mapping_is_bounded(self):
        snapshot = self.snapshot()
        descriptors, _view, _mapping = tool.tensor_descriptors(
            snapshot, SHAPE, FFN_SHAPE, ENGRAM_SHAPE)
        by_name = {item.name: item for item in descriptors}
        for name in (tool.WKV_WEIGHT, tool.WKV_SCALE,
                     "layers.1.attn.wo_b.weight"):
            descriptor = by_name[name]
            owner = tool._MappedInterval(descriptor)
            try:
                self.assertEqual(owner.view.nbytes, descriptor.length)
                self.assertLess(descriptor.length,
                                Path(descriptor.path).stat().st_size)
            finally:
                owner.close()

    def test_cpp_rejects_bad_file_index_and_huge_n_without_crash(self):
        snapshot = self.snapshot()
        descriptors, _view, _mapping = tool.tensor_descriptors(
            snapshot, SHAPE, FFN_SHAPE, ENGRAM_SHAPE)
        rows = tool.read_rows(snapshot, descriptors[:6], ENGRAM_SHAPE, HASH_IDS)
        case = tool.sb.input_case(SHAPE, POSITION)
        converted = self.root / "bounds-wo_a.bf16"
        converted.write_bytes(bytes(M * GROUP_K * 2))
        request = tool.build_run_request(
            descriptors, converted, case, rows, HASH_IDS, SHAPE, FFN_SHAPE,
            ENGRAM_SHAPE, True)
        lines = request.splitlines()
        index = next(index for index, line in enumerate(lines)
                     if line.startswith("engram_q_weight "))
        fields = lines[index].split()
        fields[2] = "99"
        bad_file = "\n".join(
            lines[:index] + [" ".join(fields)] + lines[index + 1:]) + "\n"
        huge = "\n".join(
            line.replace(f" n={N} ", " n=100000000 ", 1)
            if line.startswith("head ") else line for line in lines) + "\n"
        for label, text in (("file", bad_file), ("n", huge)):
            with self.subTest(label=label):
                process = subprocess.run([EXES[0]], input=text,
                                         capture_output=True, text=True,
                                         timeout=120)
                self.assertIn(process.returncode, (1, 2),
                              process.stdout + process.stderr)
                self.assertTrue(process.stdout or process.stderr)

    def test_live_module_origin_and_source_drift_are_identity_failures(self):
        import types
        fake = types.ModuleType("ref.layer1_block")
        with mock.patch.dict(sys.modules, {"ref.layer1_block": fake}):
            self.assert_error("identity", tool._identity, self.checkpoint,
                              [EXES[0]], self.reference)
        with mock.patch.object(tool.ref_layer1, "__file__",
                               str(ROOT / "ref/ffn.py")):
            self.assert_error("identity", tool._identity, self.checkpoint,
                              [EXES[0]], self.reference)
        other = types.ModuleType("ref.swa_block")
        with mock.patch.dict(sys.modules, {"ref.swa_block": other}):
            self.assert_error("identity", tool._identity, self.checkpoint,
                              [EXES[0]], self.reference)
        with mock.patch.object(tool.ref_layer1, "__loader__", object()):
            self.assert_error("identity", tool._identity, self.checkpoint,
                              [EXES[0]], self.reference)
        altered = {
            name: dict(item) for name, item in
            tool.IMPORT_MODULE_IDENTITIES.items()}
        altered["ref.layer1_block"]["source_sha256"] = "0" * 64
        with mock.patch.object(tool, "IMPORT_MODULE_IDENTITIES", altered):
            self.assert_error("identity", tool._identity, self.checkpoint,
                              [EXES[0]], self.reference)

    def test_missing_shard_header_is_an_error(self):
        checkpoint, reference = self._rebuilt(lambda tensors: tensors)
        shard = checkpoint / "model-00001-of-00001.safetensors"
        shard.write_bytes(b"\x01")
        self.assert_error("file_too_small",
                          tool.sb.sub.base.bounded.inspect_checkpoint,
                          checkpoint, reference)

    def test_wo_b_mapped_sha_drift_is_rejected(self):
        expectation = sample_expectation()
        fake = FakeExecutor(expectation)
        real = tool._MappedInterval

        class Wrong:
            def __init__(self, descriptor):
                self.inner = real(descriptor)
                self.view = self.inner.view
                self.sha256 = ("0" * 64 if ".wo_b." in descriptor.name
                               else self.inner.sha256)

            def close(self):
                self.inner.close()

        values = {"shape": SHAPE, "ffn_shape": FFN_SHAPE,
                  "engram_shape": ENGRAM_SHAPE, "test_shape": True,
                  "stage": "worktree", "position": POSITION}
        with mock.patch.object(tool, "_execute", side_effect=fake), \
                mock.patch.object(tool, "_oracle", return_value=expectation), \
                mock.patch.object(tool, "_MappedInterval", Wrong), \
                mock.patch.object(tool.sb.sub.base.back, "verify_conversion",
                                  side_effect=lambda d, c, s: {
                                      "elements": 1, "bytes": os.path.getsize(c),
                                      "sha256": tool.sb._file_identity(c)["sha256"],
                                      "pass": True, "reference": "synthetic"}):
            error = self.assert_error("identity", tool.run, self.checkpoint,
                                      [EXES[0]], self.reference, **values)
        self.assertIn("wo_b mapped payload differs", error.detail)

    def test_source_closure_includes_engram_support(self):
        relatives = {record["relative"] for record in tool._source_records()}
        self.assertIn("tests/attn/engram_ckpt_support.h", relatives)

    def test_owner_resources_are_released_on_every_failure(self):
        expectation = sample_expectation()
        values = {"shape": SHAPE, "ffn_shape": FFN_SHAPE,
                  "engram_shape": ENGRAM_SHAPE, "test_shape": True,
                  "stage": "worktree", "position": POSITION}
        real = tool._MappedInterval

        class Tracked:
            made = []

            def __init__(self, descriptor):
                self.inner = real(descriptor)
                self.view = self.inner.view
                self.sha256 = self.inner.sha256
                self.closed = False
                self.made.append(self)

            def close(self):
                if not self.closed:
                    self.closed = True
                    self.inner.close()

        class SecondFails(Tracked):
            made = []

            def __init__(self, descriptor):
                if len(self.made) == 1:
                    raise OSError("second owner failed")
                super().__init__(descriptor)

        with self.subTest(failure="second-owner"):
            with mock.patch.object(tool, "_MappedInterval", SecondFails), \
                    mock.patch.object(tool, "_oracle", return_value=expectation):
                self.assert_error("io", tool.run, self.checkpoint, [EXES[0]],
                                  self.reference, **values)
            self.assertEqual(len(SecondFails.made), 1)
            self.assertTrue(SecondFails.made[0].closed)

        with self.subTest(failure="conversion"):
            fake = FakeExecutor(expectation)
            def convert_fails(executable, request, context, env=None):
                if context == "convert":
                    raise tool.EvidenceError("io", "convert failed",
                                             {"process": {"context": context}})
                return fake(executable, request, context, env)
            with mock.patch.object(tool, "_MappedInterval", Tracked), \
                    mock.patch.object(tool, "_execute", side_effect=convert_fails), \
                    mock.patch.object(tool, "_oracle", return_value=expectation):
                self.assert_error("io", tool.run, self.checkpoint, [EXES[0]],
                                  self.reference, **values)
            self.assertTrue(Tracked.made)
            self.assertTrue(all(item.closed for item in Tracked.made))

        with self.subTest(failure="wo-b-sha"):
            fake = FakeExecutor(expectation)
            class Wrong(Tracked):
                made = []

                def __init__(self, descriptor):
                    super().__init__(descriptor)
                    if ".wo_b." in descriptor.name:
                        self.sha256 = "0" * 64

            with mock.patch.object(tool, "_MappedInterval", Wrong), \
                    mock.patch.object(tool, "_execute", side_effect=fake), \
                    mock.patch.object(tool, "_oracle", return_value=expectation), \
                    mock.patch.object(tool.sb.sub.base.back, "verify_conversion",
                                      side_effect=lambda d, c, s: {
                                          "elements": 1, "bytes": os.path.getsize(c),
                                          "sha256": tool.sb._file_identity(c)["sha256"],
                                          "pass": True, "reference": "synthetic"}):
                self.assert_error("identity", tool.run, self.checkpoint,
                                  [EXES[0]], self.reference, **values)
            self.assertTrue(Wrong.made)
            self.assertTrue(all(item.closed for item in Wrong.made))

        with self.subTest(failure="constructor"):
            shard = self.checkpoint / "model-00001-of-00001.safetensors"
            bad = tool.TensorDescriptor("bad", str(shard),
                                        shard.stat().st_size - 1, 4,
                                        "BF16", (2,))
            before = len(os.listdir("/proc/self/fd"))
            for _ in range(8):
                with self.assertRaises((OSError, ValueError)):
                    tool._MappedInterval(bad)
            self.assertLessEqual(len(os.listdir("/proc/self/fd")), before + 1)

    def test_same_object_reload_with_poison_loader_is_rejected(self):
        code = textwrap.dedent(f"""\
            import importlib, importlib.abc, importlib.machinery
            import pathlib, sys
            sys.path.insert(0, {str(ROOT)!r})
            import tools.ckpt_layer1_block as tool
            module = sys.modules["ref.layer1_block"]
            canonical = pathlib.Path(module.__file__).resolve()

            class PoisonLoader(importlib.abc.Loader):
                def create_module(self, spec):
                    return None
                def exec_module(self, module):
                    module.POISON = 1

            class PoisonFinder(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname != "ref.layer1_block" or target is not module:
                        return None
                    return importlib.machinery.ModuleSpec(
                        fullname, PoisonLoader(), origin=str(canonical),
                        is_package=False)

            finder = PoisonFinder()
            sys.meta_path.insert(0, finder)
            try:
                reloaded = importlib.reload(module)
            finally:
                sys.meta_path.remove(finder)
            assert reloaded is module
            assert pathlib.Path(module.__file__).resolve() == canonical
            assert getattr(module, "POISON", 0) == 1
            try:
                tool._verify_live_modules()
            except tool.ConsumptionError as exc:
                assert exc.code == "identity", exc.code
                print("REJECTED")
            else:
                raise SystemExit("reload escape was accepted")
            """)
        process = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                 capture_output=True, text=True,
                                 env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("REJECTED", process.stdout)

    def test_real_executor_small_shape_shared_reference(self):
        report = tool.run(self.checkpoint, EXES, self.reference,
                          shape=SHAPE, ffn_shape=FFN_SHAPE,
                          engram_shape=ENGRAM_SHAPE, test_shape=True,
                          stage="worktree", position=POSITION,
                          executor_env=EXECUTOR_ENV)
        self.assertTrue(report["pass"])
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")
        self.assertEqual(report["tensor_count"], 6 + 17 + 12 + 6 * N)
        self.assertEqual(report["engram_tensor_count"], 6)
        self.assertEqual(report["attention_tensor_count"], 17)
        self.assertEqual(report["ffn_tensor_count"], 12 + 6 * N)
        self.assertEqual(report["hash_ids"]["values"], list(HASH_IDS))
        self.assertEqual(report["hash_ids"]["count"], 24)
        self.assertEqual(report["oracle"]["calls"], 1)
        self.assertEqual(report["oracle"]["invocations"], 1)
        self.assertEqual(report["oracle"]["source"],
                         "ref/layer1_block.py::_evaluate(observe=True)")
        self.assertTrue(report["evidence_window"]["stable"])
        for executor in report["executors"]:
            self.assertTrue(executor["pass"])
            self.assertEqual(executor["process"]["returncode"], 0)
            self.assertEqual(executor["process"]["stderr"], "")
            for name, stage in executor["stages"].items():
                self.assertTrue(stage["pass"], name)
                self.assertEqual(stage["expected_sha256"],
                                 stage["actual_sha256"], name)
            self.assertEqual(
                executor["stages"]["ordinary_output_bf16_vs_trace_output_bf16"][
                    "pass"], True)
        self.assertEqual(report["executors"][0]["stages"],
                         report["executors"][-1]["stages"])


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_no_match_and_control_error_skip_are_nonzero(self):
        code, output, _ = self.invoke(
            ["--suite", "binding", "--case", "no-such-case", "--exe", EXES[0]])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        for control in ("error", "skip"):
            with self.subTest(control=control):
                code, _, _ = self.invoke(["--control", control, "--exe", EXES[0]])
                self.assertEqual(code, 1)

    def test_asan_requires_preload_and_rejects_duplicates(self):
        code, _, _ = self.invoke(["--exe", EXES[0], "--asan-exe", EXES[0]])
        self.assertEqual(code, 2)
        code, _, _ = self.invoke(["--exe", EXES[0], "--asan-exe", EXES[0],
                                  "--asan-preload", "/tmp/libasan.so"])
        self.assertEqual(code, 2)


MARKER = "P0046_LAYER1_BLOCK_CKPT_CASES"
SUITES = {
    "all": (Layer1CheckpointTests, HarnessTests),
    "binding": (Layer1CheckpointTests,),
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
                    self.skipTest("P0046 skip control")
                raise RuntimeError("P0046 error control")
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
