#!/usr/bin/env python3
"""P0054 synthetic checkpoint fixture for layer.2 Full -> layer.3 Reuse.

This module is deliberately import-safe: it uses only the standard library at
import time and loads the accepted P0052 checkpoint fixture lazily, the first
time a checkpoint is actually built.  Importing this file therefore never loads
``ref`` or the tool under test.

The fixture writes real safetensors shards containing the twenty-one fixed
``layers.2.attn`` tensors plus the thirteen ``layers.3.attn`` projection, norm
and sink tensors.  It never writes a layer.3 Compressor or Indexer tensor, and
it adds wrong-layer / wrong-suffix decoys so binding must be by name.  Raw
bytes, header offsets, dtype, shape and both wo_a conversions are independent
of ``tools.ckpt_reuse_compressed_attention.py`` and of its ``expected_layout``.
"""

import hashlib
import importlib.util
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128)
SHAPE = (32, 32, 2, 64, 2, 32, 2, 64)
ALT_SHAPE = (96, 32, 2, 64, 2, 32, 2, 64)

LAYER2 = 2
LAYER3 = 3
ATTN2 = f"layers.{LAYER2}.attn"
ATTN3 = f"layers.{LAYER3}.attn"

NAMES = {}
for _layer, _prefix in ((LAYER2, ATTN2), (LAYER3, ATTN3)):
    NAMES[_layer] = {
        "wq_a.weight": f"{_prefix}.wq_a.weight",
        "wq_a.scale": f"{_prefix}.wq_a.scale",
        "wq_b.weight": f"{_prefix}.wq_b.weight",
        "wq_b.scale": f"{_prefix}.wq_b.scale",
        "wkv.weight": f"{_prefix}.wkv.weight",
        "wkv.scale": f"{_prefix}.wkv.scale",
        "wo_a.weight": f"{_prefix}.wo_a.weight",
        "wo_a.scale": f"{_prefix}.wo_a.scale",
        "wo_b.weight": f"{_prefix}.wo_b.weight",
        "wo_b.scale": f"{_prefix}.wo_b.scale",
        "q_norm.weight": f"{_prefix}.q_norm.weight",
        "kv_norm.weight": f"{_prefix}.kv_norm.weight",
        "attn_sink": f"{_prefix}.attn_sink",
    }
NAMES[LAYER2].update({
    "indexer.wq_b.weight": f"{ATTN2}.indexer.wq_b.weight",
    "indexer.wq_b.scale": f"{ATTN2}.indexer.wq_b.scale",
    "indexer.weights_proj.weight": f"{ATTN2}.indexer.weights_proj.weight",
    "indexer.wk.weight": f"{ATTN2}.indexer.wk.weight",
    "indexer.k_norm.weight": f"{ATTN2}.indexer.k_norm.weight",
    "compressor.wkv.weight": f"{ATTN2}.compressor.wkv.weight",
    "compressor.wgate.weight": f"{ATTN2}.compressor.wgate.weight",
    "compressor.norm.weight": f"{ATTN2}.compressor.norm.weight",
})

_SHORT_KEYS_2 = (
    "wq_a.weight", "wq_a.scale", "wq_b.weight", "wq_b.scale",
    "wkv.weight", "wkv.scale", "wo_a.weight", "wo_a.scale",
    "wo_b.weight", "wo_b.scale", "q_norm.weight", "kv_norm.weight",
    "attn_sink", "indexer.wq_b.weight", "indexer.wq_b.scale",
    "indexer.weights_proj.weight", "indexer.wk.weight", "indexer.k_norm.weight",
    "compressor.wkv.weight", "compressor.wgate.weight", "compressor.norm.weight",
)
_SHORT_KEYS_3 = (
    "wq_a.weight", "wq_a.scale", "wq_b.weight", "wq_b.scale",
    "wkv.weight", "wkv.scale", "wo_a.weight", "wo_a.scale",
    "wo_b.weight", "wo_b.scale", "q_norm.weight", "kv_norm.weight",
    "attn_sink",
)

LAYER2_ORDER = tuple(NAMES[LAYER2][key] for key in _SHORT_KEYS_2)
LAYER3_ORDER = tuple(NAMES[LAYER3][key] for key in _SHORT_KEYS_3)
TENSOR_ORDER = LAYER2_ORDER + LAYER3_ORDER
SHORT = {}
for _layer in (LAYER2, LAYER3):
    for _key in (_SHORT_KEYS_2 if _layer == LAYER2 else _SHORT_KEYS_3):
        SHORT[NAMES[_layer][_key]] = f"l{_layer}_" + _key.replace(".", "_")
SHORT_ORDER = tuple(SHORT[name] for name in TENSOR_ORDER)

# Raw wo_a tensors are stored as FP8 codes; layer.3 uses the same shapes.
CONVERTED_WO_A = ("wo_a.bf16", "wo_a.bf16")
SEQ_MAGIC = b"P54SEQ01"

_OLD = None
_OLD_NAME = "p0054_accepted_checkpoint_fixture"


def _old():
    """Load the accepted P0052 fixture once, only when a checkpoint is built."""
    global _OLD
    if _OLD is None:
        path = Path(__file__).with_name("test_ckpt_compressed_attention.py")
        spec = importlib.util.spec_from_file_location(_OLD_NAME, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[_OLD_NAME] = module
        spec.loader.exec_module(module)
        _OLD = module
    return _OLD


def _product(shape):
    return math.prod(shape)


def layout(shape8=SHAPE):
    """Ordered layer.2 (21) plus layer.3 (13) tuples: runtime, shape, storage, bytes."""
    old = _old()
    base = old.layout(shape8)
    result = {}
    for name in LAYER2_ORDER:
        result[name] = base[name]
    for key in _SHORT_KEYS_3:
        result[NAMES[LAYER3][key]] = base[NAMES[LAYER2][key]]
    if set(result) != set(TENSOR_ORDER) or len(result) != 34:
        raise AssertionError("fixture layout must be exactly 34 tensors")
    return result


def layer3_decoys(shape8):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape8
    q_rows = heads * head_dim
    middle = groups * o_rank
    group_width = q_rows // groups
    return (
        (f"{ATTN3}.compressor.wkv.weight", "BF16", (head_dim, dim), 97),
        (f"{ATTN3}.compressor.wgate.weight", "BF16", (head_dim, dim), 101),
        (f"{ATTN3}.compressor.norm.weight", "BF16", (head_dim,), 103),
        (f"{ATTN3}.indexer.wq_b.weight", "F8_E4M3",
         (index_heads * index_dim, q_rank), 107),
        (f"{ATTN3}.indexer.wq_b.scale", "F8_E8M0",
         (index_heads * index_dim // 32, q_rank // 32), 109),
        (f"{ATTN3}.indexer.weights_proj.weight", "BF16",
         (index_heads, dim), 113),
        (f"{ATTN3}.indexer.wk.weight", "BF16", (index_dim, head_dim), 127),
        (f"{ATTN3}.indexer.k_norm.weight", "BF16", (index_dim,), 131),
        (f"{ATTN3}.wq_a.bias", "BF16", (q_rank,), 137),
        (f"{ATTN3}.wo_a.bias", "BF16", (middle,), 139),
        ("layers.4.attn.wq_a.weight", "F8_E4M3", (q_rank, dim), 149),
        ("layers.4.attn.wo_a.weight", "F8_E4M3", (middle, group_width), 151),
    )


def build_checkpoint(root, shape8=SHAPE, mutate=None, truncate_name=None,
                     index_mutate=None, layer3=True, layer3_mutate=None):
    """Write a minimal checkpoint/reference pair and return (ckpt, ref, truth)."""
    old = _old()
    tensors = layout(shape8)

    def add_layer3(entries):
        if layer3:
            for index, key in enumerate(_SHORT_KEYS_3):
                name = NAMES[LAYER3][key]
                _, dims, storage, nbytes = tensors[name]
                payload = old.payload_for(storage, dims, 401 + 53 * index)
                if len(payload) != nbytes:
                    raise AssertionError((name, len(payload), nbytes))
                entries[name] = {"dtype": storage, "shape": dims,
                                 "payload": payload}
            for name, storage, dims, seed in layer3_decoys(shape8):
                entries[name] = {"dtype": storage, "shape": dims,
                                 "payload": old.payload_for(storage, dims, seed)}
        if layer3_mutate is not None:
            entries = layer3_mutate(entries)
        if mutate is not None:
            entries = mutate(entries)
        if entries is None:
            raise AssertionError("fixture mutation must return entries")
        return entries

    return old.build_checkpoint(root, shape8=shape8, mutate=add_layer3,
                                truncate_name=truncate_name,
                                index_mutate=index_mutate)


def raw_offsets(checkpoint, name):
    return _old().raw_offsets(checkpoint, name)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def widened_sha(payload):
    return sha256(b"".join(
        (int.from_bytes(payload[index:index + 2], "little") << 16)
        .to_bytes(4, "little")
        for index in range(0, len(payload), 2)))


def convert_wo_a_bytes(truth, layer=LAYER2, shape8=SHAPE):
    """Independent raw wo_a -> BF16 conversion through the accepted dequant core."""
    from ref import dequant as ref_dequant

    dim, q_rank, heads, head_dim, groups, o_rank, _, _ = shape8
    del dim, q_rank
    middle = groups * o_rank
    group_width = heads * head_dim // groups
    weight = truth[NAMES[layer]["wo_a.weight"]]["payload"]
    scale = truth[NAMES[layer]["wo_a.scale"]]["payload"]
    scale_cols = group_width // 32
    converted = bytearray()
    for row in range(0, middle, 32):
        weight_raw = weight[row * group_width:(row + 32) * group_width]
        scale_raw = scale[(row // 32) * scale_cols:(row // 32 + 1) * scale_cols]
        block = ref_dequant.dequantize_fp8_weights(
            ref_dequant.Tensor(tuple(weight_raw), (32, group_width)),
            ref_dequant.Tensor(tuple(scale_raw), (1, scale_cols)),
            output="bf16").data
        converted.extend(b"".join(value.to_bytes(2, "little") for value in block))
    return bytes(converted)


def binding_records(report):
    value = report.get("binding")
    if isinstance(value, list):
        return {record["name"]: record for record in value}
    if isinstance(value, dict):
        result = {}
        for key, record in value.items():
            if isinstance(record, dict) and "name" in record:
                result[record["name"]] = record
            else:
                result[key] = record
        return result
    raise AssertionError("report has no binding records")


def conversion_records(report):
    """Normalise the per-layer conversion report or accept an ordered list."""
    value = report.get("conversion")
    if isinstance(value, dict) and all(
            isinstance(value.get(key), dict)
            for key in (str(LAYER2), str(LAYER3))):
        return {LAYER2: value[str(LAYER2)], LAYER3: value[str(LAYER3)]}
    if isinstance(value, dict) and all(
            isinstance(value.get(key), dict)
            for key in (f"layer{LAYER2}", f"layer{LAYER3}")):
        return {LAYER2: value[f"layer{LAYER2}"],
                LAYER3: value[f"layer{LAYER3}"]}
    if isinstance(value, list):
        result = {}
        for record in value:
            result[int(record["layer"])] = record
        return result
    if isinstance(value, dict) and "layers" in value:
        return conversion_records({"conversion": value["layers"]})
    raise AssertionError("report has no per-layer conversion records")


ROLE_CODES = (0x3F80, 0x3F81, 0x3F82, 0xBF80)


def sequence_pair(steps, shape8=SHAPE):
    """Two finite BF16 control sequences; neither uses a hidden output.

    The reuse sequence's first element is an explicit finite role code chosen
    against the source element at the same step and the previous reuse first
    element, so every step differs from the source and adjacent reuse steps
    differ regardless of the deterministic payload seed.
    """
    dim = shape8[0]
    old = _old()

    def codes(seed):
        payload = old.payload_for("BF16", (dim,), seed)
        return tuple(int.from_bytes(payload[index:index + 2], "little")
                     for index in range(0, dim * 2, 2))

    first = tuple(codes(11 + 7 * step) for step in range(steps))
    second = []
    previous = None
    for step in range(steps):
        row = list(codes(211 + 13 * step))
        blocked = {first[step][0], previous}
        row[0] = next(code for code in ROLE_CODES if code not in blocked)
        previous = row[0]
        second.append(tuple(row))
    return first, tuple(second)


def sequence_codes(blob):
    return tuple(int.from_bytes(blob[index:index + 2], "little")
                 for index in range(0, len(blob), 2))


def sequence_bytes(tokens, steps):
    header = SEQ_MAGIC + int(steps).to_bytes(4, "little") + b"\0\0\0\0"
    body = b"".join(int(code).to_bytes(2, "little")
                    for token in tokens for code in token)
    return header + body
