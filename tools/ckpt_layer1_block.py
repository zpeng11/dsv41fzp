#!/usr/bin/env python3
"""P0046 fixed layers.1 complete-layer checkpoint parity.

The accepted P0044 Block loader owns the seventeen `layers.1.attn` bindings, the
complete routed-expert/shared-expert table, the production `wo_a` conversion and
the source/checkpoint identity closure.  This orchestrator adds the six
`layers.1.engram` bindings and reads exactly the selected table rows through
bounded pread intervals; the table is never mapped or traversed as a whole.

One artificial finite residual, explicit non-default incoming pre, position,
history and an explicit ordered hash-id list enter `ref/layer1_block.py` once.
That result is shared by the ordinary/trace outputs of every `--exe`.  Public
snapshot evidence requires a committed clean checkout.  `stage="worktree"` and
`test_shape=True` are internal, explicitly non-formal modes; they can never
report `formal_clean`.  Exit: 0 pass, 1 validation/parity failure, 2 argument,
I/O, dirty-checkout, or identity failure; never skip.
"""

import argparse
import contextlib
import hashlib
import importlib.abc
import importlib.machinery
import json
import mmap
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_NEW_SOURCES = {
    "ref.layer1_block": "ref/layer1_block.py",
    "ref.engram": "ref/engram.py",
    "ref.fp8_linear": "ref/fp8_linear.py",
    "ref.dequant": "ref/dequant.py",
}
_SOURCE_EXPLICIT = (
    "include/df/attn/engram.h",
    "src/attn/engram.cpp",
    "src/attn/engram_detail.h",
    "include/df/block/layer1_block.h",
    "src/block/layer1_block.cpp",
    "src/block/layer1_block_detail.h",
    "tools/ckpt_layer1_block.py",
    "ref/layer1_block.py",
    "tests/block/layer1_block_ckpt_exec.cpp",
    "tests/block/layer1_block_ckpt_support.h",
    "tests/attn/engram_ckpt_support.h",
    "tests/tools/test_ckpt_layer1_block.py",
)

# Capture both the preloaded set and the new source bytes before the accepted
# Block loader runs.  The source-only finder below executes the four new-oracle
# modules (including the two also reached through the Block closure) directly
# from these bytes, so a stale pyc or a same-origin preloaded replacement cannot
# supply the code that is fingerprinted.
_PRELOADED_MODULES = frozenset(sys.modules)
_PRELOADED_REQUIRED = sorted(set(_NEW_SOURCES) & _PRELOADED_MODULES)
if _PRELOADED_REQUIRED:
    raise RuntimeError(
        "required layer.1 modules were loaded before this tool; run the "
        "verifier in a fresh process: " + ", ".join(_PRELOADED_REQUIRED))
_DISK_BEFORE_IMPORT = {
    (ROOT / relative).resolve(): hashlib.sha256(
        (ROOT / relative).read_bytes()).hexdigest()
    for relative in _NEW_SOURCES.values()
}
_MODULE_PATHS = {
    name: (ROOT / relative).resolve() for name, relative in _NEW_SOURCES.items()}


class _SourceOnlyLoader(importlib.abc.Loader):
    """Compile the captured repository source directly; never consult a pyc."""

    def __init__(self, fullname, path):
        self.fullname = fullname
        self.path = path

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        source = self.path.read_bytes()
        if hashlib.sha256(source).hexdigest() != _DISK_BEFORE_IMPORT[self.path]:
            raise RuntimeError(f"source bytes changed before execution: {self.path}")
        code = compile(source, str(self.path), "exec", dont_inherit=True)
        module.__file__ = str(self.path)
        module.__loader__ = self
        exec(code, module.__dict__)


class _SourceOnlyFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        file = _MODULE_PATHS.get(fullname)
        if file is None:
            return None
        return importlib.machinery.ModuleSpec(
            fullname, _SourceOnlyLoader(fullname, file), origin=str(file))


_SOURCE_ONLY_FINDER = _SourceOnlyFinder()
sys.meta_path.insert(0, _SOURCE_ONLY_FINDER)
try:
    # The Block loader brings the accepted attention/FFN/module closure with its
    # own strict fresh-process gate.  Its imports of ref.fp8_linear/ref.dequant
    # pass through the source-only finder as well.
    from tools import ckpt_swa_block as sb  # noqa: E402

    import ref.dequant as ref_dequant  # noqa: E402
    import ref.engram as ref_engram  # noqa: E402
    import ref.fp8_linear as ref_fp8_linear  # noqa: E402
    import ref.layer1_block as ref_layer1  # noqa: E402
finally:
    sys.meta_path.remove(_SOURCE_ONLY_FINDER)

for _name, _relative in _NEW_SOURCES.items():
    path = (ROOT / _relative).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != _DISK_BEFORE_IMPORT[path]:
        raise RuntimeError(f"{_relative} changed during its import window")
    module = sys.modules.get(_name)
    if getattr(module, "__file__", None) is None or Path(module.__file__).resolve() != path:
        raise RuntimeError(f"imported {_name} origin differs from the closure")
del _name, _relative, path, module

ConsumptionError = sb.ConsumptionError
EvidenceError = sb.EvidenceError
inv = sb.inv
TensorDescriptor = sb.TensorDescriptor
PREFIX = "layers.1"
ENGRAM_PREFIX = f"{PREFIX}.engram"
EMBED_WEIGHT = f"{ENGRAM_PREFIX}.embed.weight"
EMBED_SCALE = f"{ENGRAM_PREFIX}.embed.scale"
WKV_WEIGHT = f"{ENGRAM_PREFIX}.wkv.weight"
WKV_SCALE = f"{ENGRAM_PREFIX}.wkv.scale"
Q_WEIGHT = f"{ENGRAM_PREFIX}.q_weight"
K_WEIGHT = f"{ENGRAM_PREFIX}.k_weight"
ENGRAM_ORDER = (EMBED_WEIGHT, EMBED_SCALE, WKV_WEIGHT, WKV_SCALE,
                Q_WEIGHT, K_WEIGHT)
MODEL_SHAPE = sb.MODEL_SHAPE
MODEL_FFN_SHAPE = sb.MODEL_FFN_SHAPE
MODEL_ENGRAM_SHAPE = (ref_engram._MODEL.d, ref_engram._MODEL.c, ref_engram._MODEL.j)
TEST_SHAPE = sb.TEST_SHAPE
TEST_FFN_SHAPE = sb.TEST_FFN_SHAPE
TEST_ENGRAM_SHAPE = (TEST_SHAPE[0], MODEL_ENGRAM_SHAPE[1], 32)
TABLE_ROWS = ref_engram._MODEL.t
COPIES = ref_engram._MODEL.h
DEFAULT_POSITION = sb.DEFAULT_POSITION
EXECUTOR_TIMEOUT = sb.EXECUTOR_TIMEOUT
PROTOCOL = "layer1-block-v1"
H = sb.H
BYTES = {**sb.ELEMENT_BYTES}
DTYPE_TOKEN = dict(sb._DTYPE_TOKEN)

RESPONSE_WIDTHS = {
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
EXPECTATION_FIELDS = (
    "output_bf16", "next_pre_bits", "current_kv_bf16",
    "engram_residual_bf16", "attention_residual_bf16", "attention_pre_bits",
)
_INPUT_RECIPE = {
    "residual": sb.sub._INPUT_RECIPE["residual"],
    "incoming_pre_fp32_bits": sb.sub._INPUT_RECIPE["incoming_pre_fp32_bits"],
    "history": sb.sub._INPUT_RECIPE["history"],
    "hash_ids": "explicit ordered table rows; repeats preserved; range [0,T)",
    "encoding": "row-major [H,D] BF16 uint16, H raw FP32 uint32, [row,L] BF16 "
                "history and selected [C,J]/[C,J/32] Engram rows; little-endian",
}
@dataclass(frozen=True)
class Rows:
    w_codes: bytes
    scales: bytes
    reads: tuple


def _engram_shape(shape):
    try:
        d, c, j = shape
    except (TypeError, ValueError):
        raise ConsumptionError("structure", "engram shape must be (D,C,J)") from None
    for name, value in (("D", d), ("C", c), ("J", j)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConsumptionError("structure", f"Engram {name} must be a positive integer")
    if d % 32 or j % 32 or (COPIES + 1) * d % 32:
        raise ConsumptionError("structure", "Engram D/J and (H+1)*D must be 32-aligned")
    if d != shape[0]:
        raise ConsumptionError("structure", "Engram D differs from Block D")
    return d, c, j


def _tensor_length(shape, storage):
    return sb._tensor_length(shape, storage)


def _engram_layout(shape):
    d, c, j = _engram_shape(shape)
    n, k = (COPIES + 1) * d, c * j
    return {
        EMBED_WEIGHT: ("float8_e4m3fn", (TABLE_ROWS, j), frozenset({"F8_E4M3"})),
        EMBED_SCALE: ("float8_e8m0fnu", (TABLE_ROWS, j // 32),
                      frozenset({"F8_E8M0"})),
        WKV_WEIGHT: ("float8_e4m3fn", (n, k), frozenset({"F8_E4M3"})),
        WKV_SCALE: ("float8_e8m0fnu", (n // 32, k // 32),
                    frozenset({"F8_E8M0"})),
        Q_WEIGHT: ("bfloat16", (COPIES, d), frozenset({"BF16"})),
        K_WEIGHT: ("bfloat16", (COPIES, d), frozenset({"BF16"})),
    }


def _engram_descriptors(snapshot, shape):
    layout = _engram_layout(shape)
    descriptors = []
    for name, (runtime, wanted_shape, accepted) in layout.items():
        expected = snapshot.expected.get(name)
        actual = snapshot.tensors.get(name)
        if expected is None or actual is None:
            raise ConsumptionError("matrix", f"{name}: missing expectation or observed tensor")
        if (expected.name != name or expected.runtime != runtime
                or tuple(expected.shape) != wanted_shape
                or not accepted.issubset(set(expected.storage))):
            raise ConsumptionError("structure", f"{name}: independent expectation mismatch")
        sb.sub.base.bounded._checked(
            inv.compare({name: expected}, {name: actual})[0])
        shard, entry = actual
        if (entry.name != name or entry.dtype not in accepted
                or tuple(entry.shape) != wanted_shape):
            raise ConsumptionError(
                "matrix", f"{name}: observed dtype/shape {entry.dtype} "
                          f"{list(entry.shape)} is not accepted")
        length = entry.end - entry.begin
        if length != _tensor_length(wanted_shape, entry.dtype):
            raise ConsumptionError(
                "row_layout", f"{name}: byte length {length} != "
                              f"{_tensor_length(wanted_shape, entry.dtype)}")
        descriptors.append(TensorDescriptor(
            name, str(Path(shard.path).absolute()), shard.data_start + entry.begin,
            length, entry.dtype, tuple(entry.shape)))
    if tuple(item.name for item in descriptors) != ENGRAM_ORDER:
        raise ConsumptionError("descriptor", "Engram tensor order mismatch")
    return tuple(descriptors)


def _layer_name(name):
    if not name.startswith("layers.0."):
        raise ConsumptionError("descriptor", f"unexpected accepted-layer name: {name}")
    return PREFIX + name[len("layers.0"):]


def _layer_view(snapshot, names):
    """Present the real layers.1 entries under the accepted layers.0 key names.

    Only entries selected from the real layers.1 keys are copied into the view;
    the real layers.0 entries are never consulted.  The returned mapping is the
    only translation used by the reused Block loaders.
    """
    expected, tensors, mapping = {}, {}, {}
    for accepted in names:
        actual = _layer_name(accepted)
        if not actual.startswith(PREFIX + "."):
            raise ConsumptionError("descriptor", "layer view key is not layers.1")
        if actual not in snapshot.expected or actual not in snapshot.tensors:
            raise ConsumptionError("missing", f"required layer.1 tensor is absent: {actual}")
        expected[accepted] = snapshot.expected[actual]._replace(name=accepted)
        shard, entry = snapshot.tensors[actual]
        tensors[accepted] = (shard, entry._replace(name=accepted))
        mapping[accepted] = actual
    if set(mapping.values()) & set(names):
        raise ConsumptionError("descriptor", "layer view mixed real layer.0 entries")
    return sb.sub.base.bounded.Snapshot(
        snapshot.root, snapshot.revision, expected, tensors), mapping


def _block_descriptors(snapshot, shape, ffn_shape):
    accepted = sb.tensor_order(ffn_shape[1])
    view, mapping = _layer_view(snapshot, accepted)
    descriptors = []
    for item in sb.tensor_descriptors(view, shape, ffn_shape):
        if item.name not in mapping:
            raise ConsumptionError("descriptor", f"Block loader produced an unknown binding: {item.name}")
        descriptors.append(TensorDescriptor(
            mapping[item.name], item.path, item.offset, item.length,
            item.dtype, item.shape))
    return tuple(descriptors), view, mapping


def tensor_descriptors(snapshot, shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE,
                       engram_shape=MODEL_ENGRAM_SHAPE):
    engram = _engram_descriptors(snapshot, engram_shape)
    block, view, mapping = _block_descriptors(snapshot, shape, ffn_shape)
    return engram + block, view, mapping


def _tensor_order(count):
    return ENGRAM_ORDER + tuple(
        _layer_name(name) for name in sb.tensor_order(count))


def _observed_ffn_shape(snapshot):
    gate = snapshot.expected.get(f"{PREFIX}.ffn.gate.weight")
    expert = snapshot.expected.get(f"{PREFIX}.ffn.experts.0.w1.weight")
    if gate is None or expert is None or len(gate.shape) != 2 or len(expert.shape) != 2:
        raise ConsumptionError("structure", "missing real layers.1 FFN expectations")
    count, d = gate.shape
    inter, packed = expert.shape
    if packed * 2 != d:
        raise ConsumptionError("structure", "expert w1 packed K does not match D")
    return count, d, inter


def verify_descriptors(snapshot, descriptors, shape=MODEL_SHAPE,
                       ffn_shape=MODEL_FFN_SHAPE,
                       engram_shape=MODEL_ENGRAM_SHAPE):
    """Bind every selected tensor by its real layers.1 raw header."""
    expected_order = _tensor_order(ffn_shape[1])
    if tuple(item.name for item in descriptors) != expected_order:
        raise ConsumptionError("descriptor", "combined descriptor order differs")
    raw = sb.sub.base._raw_binding_records(snapshot.root, expected_order)
    records = []
    for descriptor in descriptors:
        expected = snapshot.expected.get(descriptor.name)
        parsed = raw.get(descriptor.name)
        if expected is None or parsed is None:
            raise ConsumptionError("descriptor", f"{descriptor.name}: no real layer binding")
        if (expected.name != descriptor.name
                or tuple(expected.shape) != tuple(descriptor.shape)
                or descriptor.dtype not in expected.storage):
            raise ConsumptionError(
                "structure", f"{descriptor.name}: independent expectation mismatch")
        if parsed.dtype != descriptor.dtype or parsed.shape != descriptor.shape:
            raise ConsumptionError(
                "descriptor", f"{descriptor.name}: raw dtype/shape differs")
        if parsed.length != _tensor_length(parsed.shape, parsed.dtype):
            raise ConsumptionError(
                "descriptor", f"{descriptor.name}: raw byte length mismatch")
        if descriptor != parsed:
            raise ConsumptionError(
                "descriptor", f"{descriptor.name}: bound path/offset/length/metadata "
                              "differs from the real layers.1 raw binding")
        records.append({"tensor": parsed.name, "path": parsed.path,
                        "offset": parsed.offset, "length": parsed.length,
                        "dtype": parsed.dtype, "shape": list(parsed.shape),
                        "source": "real layers.1 independent raw index and header parse",
                        "pass": True})
    return records


def _descriptor_map(descriptors):
    result = {item.name: item for item in descriptors}
    if len(result) != len(descriptors):
        raise ConsumptionError("descriptor", "duplicate tensor descriptor")
    return result


def _checked_hash_ids(hash_ids, count):
    if not isinstance(hash_ids, (tuple, list)):
        raise ConsumptionError("input", "hash_ids must be a sequence")
    if len(hash_ids) != count:
        raise ConsumptionError("input", f"hash_ids length {len(hash_ids)} != {count}")
    values = []
    for index, value in enumerate(hash_ids):
        if (not isinstance(value, int) or isinstance(value, bool)
                or not 0 <= value < TABLE_ROWS):
            raise ConsumptionError(
                "input", f"hash_ids[{index}] is outside [0,{TABLE_ROWS})")
        values.append(value)
    return tuple(values)


def _default_hash_ids(count):
    pattern = (TABLE_ROWS - 1, 0, TABLE_ROWS - 1, 5, 5, 17, 0, 3, 3, 11, 23,
               2, 2, 8, 19, 7, 7, 13, 1, 1, 21, 6, 6, 12)
    if count <= len(pattern):
        return tuple(pattern[:count])
    return tuple(pattern[index % len(pattern)] for index in range(count))


def _row_descriptor(parent, name, row, row_bytes):
    offset = parent.offset + row * row_bytes
    if (offset < parent.offset or row_bytes < 0
            or offset + row_bytes > parent.offset + parent.length):
        raise ConsumptionError("row_range", f"{name}: row {row} leaves its payload")
    return TensorDescriptor(name, parent.path, offset, row_bytes,
                            parent.dtype, (row_bytes,))


class _MappedInterval:
    """Exact read-only descriptor interval mapped with page-aligned bounds."""

    def __init__(self, descriptor):
        self.path = descriptor.path
        self.offset = descriptor.offset
        self.length = descriptor.length
        self._fd = None
        self._map = None
        self.view = None
        try:
            self._fd = os.open(descriptor.path, os.O_RDONLY)
            page = os.sysconf("SC_PAGE_SIZE")
            self.aligned = descriptor.offset - descriptor.offset % page
            self.delta = descriptor.offset - self.aligned
            self.map_length = self.delta + descriptor.length
            if self.map_length == 0:
                self.view = memoryview(b"")
            else:
                self._map = mmap.mmap(self._fd, self.map_length,
                                      access=mmap.ACCESS_READ,
                                      offset=self.aligned)
                self.view = memoryview(self._map)[
                    self.delta:self.delta + descriptor.length]
            self.sha256 = hashlib.sha256(self.view).hexdigest()
        except BaseException:
            self.close()
            raise

    def close(self):
        if getattr(self, "view", None) is not None:
            self.view.release()
            self.view = None
        if getattr(self, "_map", None) is not None:
            self._map.close()
            self._map = None
        if getattr(self, "_fd", None) is not None:
            os.close(self._fd)
            self._fd = None


def _read_descriptor(descriptor):
    data = b"".join(sb.sub.base._pread_chunks(descriptor))
    if len(data) != descriptor.length:
        raise ConsumptionError(
            "short_read", f"{descriptor.name}: {len(data)} != {descriptor.length}")
    return data, {"tensor": descriptor.name, "path": descriptor.path,
                  "offset": descriptor.offset, "length": descriptor.length,
                  "dtype": descriptor.dtype, "shape": list(descriptor.shape),
                  "sha256": hashlib.sha256(data).hexdigest()}


def read_rows(snapshot, descriptors, shape=MODEL_ENGRAM_SHAPE, hash_ids=None):
    d, c, j = _engram_shape(shape)
    if hash_ids is None:
        hash_ids = _default_hash_ids(c)
    hash_ids = _checked_hash_ids(hash_ids, c)
    by_name = _descriptor_map(descriptors)
    weight, scale = by_name[EMBED_WEIGHT], by_name[EMBED_SCALE]
    if weight.dtype != "F8_E4M3" or scale.dtype != "F8_E8M0":
        raise ConsumptionError("row_layout", "Engram table dtype mismatch")
    if weight.shape != (TABLE_ROWS, j) or scale.shape != (TABLE_ROWS, j // 32):
        raise ConsumptionError("row_layout", "Engram table shape mismatch")
    codes, factors, reads = [], [], []
    for column, row in enumerate(hash_ids):
        wd = _row_descriptor(weight, EMBED_WEIGHT, row, j)
        sd = _row_descriptor(scale, EMBED_SCALE, row, j // 32)
        wdata, wread = _read_descriptor(wd)
        sdata, sread = _read_descriptor(sd)
        codes.append(wdata)
        factors.append(sdata)
        reads.append({"column": column, "hash_id": row,
                      "weight": wread, "scale": sread, "pass": True})
    return Rows(b"".join(codes), b"".join(factors), tuple(reads))


def _read_pair(descriptors, name):
    descriptor = _descriptor_map(descriptors)[name]
    return _read_descriptor(descriptor)


def _actual_payloads(descriptors):
    records = []
    for item in descriptors:
        if item.name in (EMBED_WEIGHT, EMBED_SCALE):
            records.append({
                "tensor": item.name, "path": item.path, "offset": item.offset,
                "length": item.length, "dtype": item.dtype,
                "shape": list(item.shape), "sha256": None,
                "scope": "table metadata plus selected-row reads only"})
        else:
            records.append(sb.sub.base.descriptor_identity(item))
    return records


def _normalized_reads(reads, mapping):
    return [{**read, "tensor": mapping.get(read["tensor"], read["tensor"])}
            for read in reads]


def _build_block_params(attn_payloads, attn_hc, sink_bits, wo_a, codes,
                        scales, gate, experts, shared, ffn_hc, shape, ffn_shape):
    d, r, heads, head_dim, groups, o_rank = sb.sub._shape(shape)
    count, _, inter = ffn_shape[1], d, ffn_shape[0]
    q_count = heads * head_dim
    middle = groups * o_rank
    matrices = {short: sb.sub._matrix(attn_payloads.matrices[short])
                for short in sb.sub.base.front.MATRIX_ORDER}
    grouped = sb.sub.base.ref_grouped.Bf16GroupedMatrix(
        groups, o_rank, q_count // groups, wo_a)
    fp8 = sb.sub.base.ref_fp8.FP8Matrix(d, middle, codes, scales)
    attention_hc = sb.sub.base.ref_mhc.HcParams(
        d, attn_hc.fn, attn_hc.scale, attn_hc.base)
    gate_matrix, routed, shared_matrices, ffn_hc_params = sb._build_ffn_params(
        gate, experts, shared, ffn_hc, count, d, inter)
    attention_params = sb.ref_block.SwaBlockAttentionParams(
        attention_hc, attn_hc.norm, matrices["wq_a"], tuple(attn_payloads.q_norm),
        matrices["wq_b"], matrices["wkv"], tuple(attn_payloads.kv_norm),
        grouped, fp8, tuple(sink_bits))
    ffn_params = sb.ref_block.SwaBlockFfnParams(
        ffn_hc_params, ffn_hc.norm, gate_matrix, tuple(gate.bias), routed,
        shared_matrices[0], shared_matrices[1], shared_matrices[2], False, None)
    return sb.ref_block.SwaBlockParams(attention_params, ffn_params)


_ORACLE_INVOCATIONS = 0


def _oracle(residual, incoming_pre, position, history, rows, hash_ids,
            wkv_weight_owner, wkv_scale_owner, q_values, k_values,
            attn_payloads, attn_hc, sink_bits, wo_a, codes, scales, gate,
            experts, shared, ffn_hc, shape, ffn_shape, engram_shape):
    global _ORACLE_INVOCATIONS
    _ORACLE_INVOCATIONS += 1
    d, c, j = _engram_shape(engram_shape)
    private_engram = ref_engram._Shape(COPIES, d, c, j, TABLE_ROWS)
    n, k = (COPIES + 1) * d, c * j
    matrix = ref_fp8_linear.FP8Matrix(
        n, k, wkv_weight_owner.view, wkv_scale_owner.view)
    engram_params = ref_engram.EngramParams(
        ref_engram.EngramRows(hash_ids, rows.w_codes, rows.scales),
        matrix, q_values, k_values)
    block_params = _build_block_params(
        attn_payloads, attn_hc, sink_bits, wo_a, codes, scales, gate,
        experts, shared, ffn_hc, shape, ffn_shape)
    params = ref_layer1.Layer1BlockParams(engram_params, block_params)
    try:
        with sb.sub.base._bounded_reference(), sb.sub._sublayer_bounded():
            trace = ref_layer1._evaluate(
                residual, incoming_pre, position, history, params, observe=True,
                shape=shape, ffn_shape=ffn_shape, engram_shape=private_engram)
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise ConsumptionError("oracle", str(exc)) from None
    output = trace.output
    return {
        "output_bf16": tuple(output.output_bf16),
        "next_pre_bits": tuple(output.next_pre_bits),
        "current_kv_bf16": tuple(output.current_kv_bf16),
        "engram_residual_bf16": tuple(trace.engram_residual_bf16),
        "attention_residual_bf16": tuple(trace.attention_residual_bf16),
        "attention_pre_bits": tuple(trace.attention_pre_bits),
    }


def _expected_lengths(shape):
    d, _, _, head_dim, _, _ = sb.sub._shape(shape)
    return {
        "output_bf16": H * d,
        "next_pre_bits": H,
        "current_kv_bf16": head_dim,
        "engram_residual_bf16": H * d,
        "attention_residual_bf16": H * d,
        "attention_pre_bits": H,
    }


def _validate_expectation(expectation, shape, code="oracle"):
    lengths = _expected_lengths(shape)
    widths = {"output_bf16": 16, "next_pre_bits": 32, "current_kv_bf16": 16,
              "engram_residual_bf16": 16, "attention_residual_bf16": 16,
              "attention_pre_bits": 32}
    for name, length in lengths.items():
        values = expectation.get(name)
        if not isinstance(values, tuple) or len(values) != length:
            raise ConsumptionError(code, f"{name}: unexpected value count")
        for index, value in enumerate(values):
            if (not isinstance(value, int) or isinstance(value, bool)
                    or not 0 <= value < (1 << widths[name])):
                raise ConsumptionError(code, f"{name}[{index}]: invalid raw value")
    sb.sub._finite_or_inf_bf16(expectation["output_bf16"], "output_bf16")
    sb.sub._finite_fp32(expectation["next_pre_bits"], "next_pre_bits")
    sb.sub._finite_bf16(expectation["current_kv_bf16"], "current_kv_bf16")
    sb.sub._finite_bf16(expectation["engram_residual_bf16"], "engram_residual_bf16")
    sb.sub._finite_bf16(expectation["attention_residual_bf16"],
                        "attention_residual_bf16")
    sb.sub._finite_fp32(expectation["attention_pre_bits"], "attention_pre_bits")


def build_conversion_request(descriptors, output, shape=MODEL_SHAPE,
                             test_shape=False):
    d, _, heads, _, groups, o_rank = sb.sub._shape(shape)
    by_name = _descriptor_map(descriptors)
    raw_weight = by_name["layers.1.attn.wo_a.weight"]
    accepted_weight = sb.TensorDescriptor(
        "layers.0.attn.wo_a.weight", raw_weight.path, raw_weight.offset,
        raw_weight.length, raw_weight.dtype, raw_weight.shape)
    selected = [accepted_weight, sb.TensorDescriptor(
        "layers.0.attn.wo_a.scale", by_name["layers.1.attn.wo_a.scale"].path,
        by_name["layers.1.attn.wo_a.scale"].offset,
        by_name["layers.1.attn.wo_a.scale"].length,
        by_name["layers.1.attn.wo_a.scale"].dtype,
        by_name["layers.1.attn.wo_a.scale"].shape)]
    paths = []
    for descriptor in selected:
        if descriptor.path not in paths:
            paths.append(descriptor.path)
    middle, k = groups * o_rank, raw_weight.shape[1]
    lines = [f"head op=convert protocol={PROTOCOL} rows={middle} cols={k} "
             f"test={int(test_shape)}",
             *sb.sub._file_lines(paths)]
    for descriptor, key, dtype in zip(selected, ("wo_a_weight", "wo_a_scale"),
                                      ("f8_e4m3", "f8_e8m0")):
        lines.append(f"{key} {dtype} {paths.index(descriptor.path)} "
                     f"{descriptor.offset} {descriptor.length}")
    lines.append(f"output {sb.sub._path_hex(str(Path(output).absolute()))}")
    return "\n".join(lines) + "\n"


def _accepted_block_descriptors(descriptors):
    mapping = {}
    accepted = []
    for item in descriptors:
        if item.name.startswith(ENGRAM_PREFIX + "."):
            continue
        if not item.name.startswith(PREFIX + "."):
            raise ConsumptionError("descriptor", f"unexpected combined tensor: {item.name}")
        accepted_name = "layers.0" + item.name[len("layers.1"):]
        mapping[accepted_name] = item.name
        accepted.append(TensorDescriptor(
            accepted_name, item.path, item.offset, item.length,
            item.dtype, item.shape))
    return accepted, mapping


def build_run_request(descriptors, converted, case, rows, hash_ids,
                      shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE,
                      engram_shape=MODEL_ENGRAM_SHAPE, test_shape=False):
    d, r, heads, head_dim, groups, o_rank = sb.sub._shape(shape)
    inter, count = ffn_shape
    dc, c, j = _engram_shape(engram_shape)
    if dc != d:
        raise ConsumptionError("input", "Engram D differs from Block D")
    if len(case.residual_bf16) != H * d:
        raise ConsumptionError("input", "residual length does not equal H*D")
    if len(case.incoming_pre_bits) != H:
        raise ConsumptionError("input", "incoming pre length does not equal H")
    if len(case.history_bf16) != case.history_rows * head_dim:
        raise ConsumptionError("input", "history length does not equal h*L")
    by_name = _descriptor_map(descriptors)
    accepted, mapping = _accepted_block_descriptors(descriptors)
    selected = sb._selected_run_descriptors(accepted, converted)
    for name in (WKV_WEIGHT, WKV_SCALE, Q_WEIGHT, K_WEIGHT):
        selected.append(TensorDescriptor(
            name, by_name[name].path, by_name[name].offset, by_name[name].length,
            by_name[name].dtype, by_name[name].shape))
    paths = []
    for descriptor in selected:
        if descriptor.path not in paths:
            paths.append(descriptor.path)
    for read in rows.reads:
        for part in ("weight", "scale"):
            if read[part]["path"] not in paths:
                paths.append(read[part]["path"])
    lines = [
        f"head op=run protocol={PROTOCOL} d={d} r={r} a={heads} l={head_dim} "
        f"g={groups} o={o_rank} n={count} i={inter} c={c} j={j} "
        f"position={case.position} trace=1 test={int(test_shape)}",
        *sb.sub._file_lines(paths),
        "residual " + " ".join(f"{value:04x}" for value in case.residual_bf16),
        "pre " + " ".join(f"{value:08x}" for value in case.incoming_pre_bits),
        "history " + " ".join(f"{value:04x}" for value in case.history_bf16),
    ]
    for read in rows.reads:
        weight, scale = read["weight"], read["scale"]
        lines.append(
            f"row {read['column']} {read['hash_id']} f8_e4m3 "
            f"{paths.index(weight['path'])} {weight['offset']} {weight['length']} "
            f"f8_e8m0 {paths.index(scale['path'])} {scale['offset']} {scale['length']}")
    for name, key in ((WKV_WEIGHT, "engram_wkv_weight"),
                      (WKV_SCALE, "engram_wkv_scale"),
                      (Q_WEIGHT, "engram_q_weight"),
                      (K_WEIGHT, "engram_k_weight")):
        descriptor = by_name[name]
        token = DTYPE_TOKEN[descriptor.dtype]
        lines.append(f"{key} {token} {paths.index(descriptor.path)} "
                     f"{descriptor.offset} {descriptor.length}")
    for descriptor in selected:
        if descriptor.name in ENGRAM_ORDER:
            continue
        lines.append(f"{sb._run_key(descriptor.name)} {DTYPE_TOKEN[descriptor.dtype]} "
                     f"{paths.index(descriptor.path)} {descriptor.offset} "
                     f"{descriptor.length}")
    return "\n".join(lines) + "\n"


def _execute(executable, request, context, env=None):
    record = {"context": context, "path": str(executable), "returncode": None,
              "stdout": "", "stderr": "", "completed": False}
    environment = None
    if env:
        environment = os.environ.copy()
        environment.update({str(key): str(value) for key, value in env.items()})
        record["env_overrides"] = {str(key): str(value) for key, value in env.items()}
    payload = request.encode("utf-8") if isinstance(request, str) else request
    try:
        proc = subprocess.run([str(executable)], input=payload, capture_output=True,
                              timeout=EXECUTOR_TIMEOUT, env=environment)
    except subprocess.TimeoutExpired as exc:
        stdout, stdout_bytes, _ = sb.sub._decode_output(exc.stdout)
        stderr, stderr_bytes, _ = sb.sub._decode_output(exc.stderr)
        record.update({"stdout": stdout, "stderr": stderr, "failure": "timeout"})
        if stdout_bytes is not None:
            record["stdout_bytes"] = stdout_bytes
        if stderr_bytes is not None:
            record["stderr_bytes"] = stderr_bytes
        raise EvidenceError("executor", f"{context}: timed out",
                            {"process": record}) from None
    except OSError as exc:
        record.update({"stderr": str(exc), "failure": "launch"})
        raise EvidenceError("executor", f"{context}: {exc}",
                            {"process": record}) from None
    stdout, stdout_bytes, stdout_ok = sb.sub._decode_output(proc.stdout)
    stderr, stderr_bytes, _ = sb.sub._decode_output(proc.stderr)
    record.update({"returncode": proc.returncode, "stdout": stdout, "stderr": stderr,
                   "completed": True})
    if stdout_bytes is not None:
        record["stdout_bytes"] = stdout_bytes
    if stderr_bytes is not None:
        record["stderr_bytes"] = stderr_bytes
    if not stdout_ok:
        record["failure"] = "encoding"
        raise EvidenceError("protocol", f"{context}: executor stdout is not UTF-8",
                            {"process": record}) from None
    if proc.returncode != 0:
        record["failure"] = "exit"
        raise EvidenceError("executor", f"{context}: executor exited {proc.returncode}",
                            {"process": record}) from None
    lines = stdout.splitlines()
    if len(lines) != 1:
        record["failure"] = "response_lines"
        raise EvidenceError(
            "protocol", f"{context}: expected one stdout line, got {len(lines)}",
            {"process": record}) from None
    return lines[0], record


def parse_response(response, context):
    if response.startswith("err "):
        kind = next((token[5:] for token in response.split()
                     if token.startswith("kind=")), "executor")
        raise ConsumptionError(kind, f"{context}: {response}")
    if not response.startswith("ok ; "):
        raise ConsumptionError(
            "protocol", f"{context}: unexpected response {response[:64]!r}")
    fields = {}
    for chunk in response[len("ok ; "):].split(" ; "):
        if not chunk or chunk != chunk.strip() or chunk.count("=") != 1:
            raise ConsumptionError("protocol", f"{context}: malformed response chunk")
        name, values = chunk.split("=", 1)
        if name not in RESPONSE_WIDTHS:
            raise ConsumptionError(
                "protocol", f"{context}: unexpected response field {name!r}")
        if name in fields:
            raise ConsumptionError(
                "protocol", f"{context}: duplicate response field {name!r}")
        tokens = values.split(" ")
        width = RESPONSE_WIDTHS[name]
        if not tokens or any(not token or len(token) != width
                             or not sb.sub.base._HEX.fullmatch(token)
                             for token in tokens):
            raise ConsumptionError(
                "protocol", f"{context}: field {name!r} is not {width}-digit "
                            "lowercase hex")
        fields[name] = [int(token, 16) for token in tokens]
    if set(fields) != set(RESPONSE_WIDTHS):
        raise ConsumptionError(
            "protocol", f"{context}: response fields "
                        f"missing={sorted(set(RESPONSE_WIDTHS) - set(fields))} "
                        f"extra={sorted(set(fields) - set(RESPONSE_WIDTHS))}")
    return fields


def compare_case(fields, expectation, shape):
    pairs = (
        ("ordinary_output_bf16", "output_bf16", 16),
        ("ordinary_next_pre", "next_pre_bits", 32),
        ("ordinary_current_kv_bf16", "current_kv_bf16", 16),
        ("trace_output_bf16", "output_bf16", 16),
        ("trace_next_pre", "next_pre_bits", 32),
        ("trace_current_kv_bf16", "current_kv_bf16", 16),
        ("trace_engram_residual_bf16", "engram_residual_bf16", 16),
        ("trace_attention_residual_bf16", "attention_residual_bf16", 16),
        ("trace_attention_pre", "attention_pre_bits", 32),
    )
    compared, stages = 0, {}
    for actual_name, expected_name, width in pairs:
        want = expectation[expected_name]
        got = fields.get(actual_name)
        compared += sb.sub.base.values_equal(want, got, width, actual_name)
        stages[actual_name] = sb.sub.base._stage_record(want, got, width)
    for ordinary, traced, width in (
            ("ordinary_output_bf16", "trace_output_bf16", 16),
            ("ordinary_next_pre", "trace_next_pre", 32),
            ("ordinary_current_kv_bf16", "trace_current_kv_bf16", 16)):
        want, got = fields[ordinary], fields[traced]
        compared += sb.sub.base.values_equal(
            want, got, width, f"{ordinary} vs {traced}")
        stages[f"{ordinary}_vs_{traced}"] = sb.sub.base._stage_record(
            want, got, width)
    sb.sub._finite_or_inf_bf16(fields["ordinary_output_bf16"],
                               "ordinary_output_bf16")
    sb.sub._finite_or_inf_bf16(fields["trace_output_bf16"], "trace_output_bf16")
    sb.sub._finite_fp32(fields["ordinary_next_pre"], "ordinary_next_pre")
    sb.sub._finite_fp32(fields["trace_next_pre"], "trace_next_pre")
    sb.sub._finite_bf16(fields["ordinary_current_kv_bf16"],
                        "ordinary_current_kv_bf16")
    sb.sub._finite_bf16(fields["trace_current_kv_bf16"],
                        "trace_current_kv_bf16")
    sb.sub._finite_bf16(fields["trace_engram_residual_bf16"],
                        "trace_engram_residual_bf16")
    sb.sub._finite_bf16(fields["trace_attention_residual_bf16"],
                        "trace_attention_residual_bf16")
    sb.sub._finite_fp32(fields["trace_attention_pre"], "trace_attention_pre")
    lengths = _expected_lengths(shape)
    trace_fields = {
        "output_bf16": "trace_output_bf16",
        "next_pre_bits": "trace_next_pre",
        "current_kv_bf16": "trace_current_kv_bf16",
        "engram_residual_bf16": "trace_engram_residual_bf16",
        "attention_residual_bf16": "trace_attention_residual_bf16",
        "attention_pre_bits": "trace_attention_pre",
    }
    for name, expected in lengths.items():
        actual = fields[trace_fields[name]]
        if len(actual) != expected:
            raise ConsumptionError("mismatch", f"{name}: response length mismatch")
    return compared, stages


def _source_paths():
    paths = set(sb._source_paths())
    for relative in _SOURCE_EXPLICIT:
        path = (ROOT / relative).resolve()
        if not path.is_file():
            raise ConsumptionError("io", f"required source file is missing: {relative}")
        paths.add(path)
    return tuple(sorted(paths, key=str))


def _source_records():
    return [{"relative": path.relative_to(ROOT).as_posix(),
             **sb._file_identity(path)} for path in _source_paths()]


def _module_identities():
    identities = {name: dict(item) for name, item
                  in sb.IMPORT_MODULE_IDENTITIES.items()}
    for name, relative in _NEW_SOURCES.items():
        module = sys.modules.get(name)
        path = None if module is None else getattr(module, "__file__", None)
        if path is None:
            raise RuntimeError(f"required Engram module was not imported: {name}")
        resolved = Path(path).resolve()
        expected = (ROOT / relative).resolve()
        if resolved != expected:
            raise RuntimeError(f"required Engram module origin differs: {name}")
        source_hash = _DISK_BEFORE_IMPORT[expected]
        if hashlib.sha256(expected.read_bytes()).hexdigest() != source_hash:
            raise RuntimeError(f"{relative} changed after import")
        inherited = sb.IMPORT_MODULE_IDENTITIES.get(name)
        if inherited is not None and inherited["source_sha256"] != source_hash:
            raise RuntimeError(f"inherited source capture differs: {name}")
        identities[name] = {
            "origin": str(resolved), "source_sha256": source_hash,
            "preloaded_before_import": name in _PRELOADED_MODULES,
            "capture": "inherited accepted Block closure" if inherited is not None
                       else "fresh source-only before Block import",
        }
    for name in ("ref.mhc", "ref.router"):
        if name not in identities:
            raise RuntimeError(f"accepted Block closure did not capture {name}")
    return identities


IMPORT_MODULE_IDENTITIES = _module_identities()
_IMPORTED_MODULES = {
    name: sys.modules.get(name) for name in IMPORT_MODULE_IDENTITIES}
_IMPORTED_LOADERS = {
    name: (module.__loader__, getattr(module, "__spec__", None),
           getattr(getattr(module, "__spec__", None), "loader", None))
    for name, module in _IMPORTED_MODULES.items() if module is not None}


def _verify_live_modules():
    """Reject a swapped module object, changed origin, or changed loaded source."""
    for name, item in IMPORT_MODULE_IDENTITIES.items():
        module = sys.modules.get(name)
        if module is None or module is not _IMPORTED_MODULES[name]:
            raise ConsumptionError(
                "identity", f"module object changed after import: {name}")
        loader, spec, spec_loader = _IMPORTED_LOADERS[name]
        if (module.__loader__ is not loader
                or getattr(module, "__spec__", None) is not spec
                or getattr(spec, "loader", None) is not spec_loader):
            raise ConsumptionError(
                "identity", f"module loader or spec changed after import: {name}")
        origin = getattr(module, "__file__", None)
        if origin is None or Path(origin).resolve() != Path(item["origin"]).resolve():
            raise ConsumptionError(
                "identity", f"module origin changed after import: {name}")
        source = Path(item["origin"]).resolve()
        if (not source.is_file()
                or hashlib.sha256(source.read_bytes()).hexdigest()
                != item["source_sha256"]):
            raise ConsumptionError(
                "identity", f"module loaded source changed after import: {name}")
    return len(IMPORT_MODULE_IDENTITIES)


def _verify_module_sources(sources):
    by_relative = {record["relative"]: record["sha256"] for record in sources}
    for name, item in IMPORT_MODULE_IDENTITIES.items():
        origin = Path(item["origin"]).resolve()
        try:
            relative = origin.relative_to(ROOT).as_posix()
        except ValueError:
            raise ConsumptionError(
                "identity", f"module source is outside the repository: {name}") from None
        if by_relative.get(relative) != item["source_sha256"]:
            raise ConsumptionError(
                "identity", f"module source changed after import: {name} ({relative})")
    return len(IMPORT_MODULE_IDENTITIES)


def _identity(checkpoint, executables, reference):
    sources = _source_records()
    _verify_module_sources(sources)
    _verify_live_modules()
    return {
        "git": sb.sub.base.bounded._source_identity(),
        "sources": sources,
        "modules": IMPORT_MODULE_IDENTITIES,
        "binaries": [sb._file_identity(executable) for executable in executables],
        "checkpoint": sb._checkpoint_metadata_identity(checkpoint, reference),
    }


def _check_git(require_clean, identity, point):
    if require_clean and identity["git"]["dirty"]:
        raise ConsumptionError("dirty", f"evidence {point} snapshot is dirty")


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE, *,
        shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE,
        engram_shape=MODEL_ENGRAM_SHAPE, test_shape=False, stage="formal",
        position=DEFAULT_POSITION, hash_ids=None, executor_env=None,
        progress=None):
    """Run the fixed layer.1 composition on the selected real materials."""
    if stage not in ("formal", "worktree"):
        raise ConsumptionError("argument", "stage must be formal or worktree")
    d, c, j = _engram_shape(engram_shape)
    ffn_shape = sb._validate_ffn_shape(ffn_shape)
    if stage == "formal" and test_shape:
        raise ConsumptionError(
            "argument", "synthetic shape cannot be used as formal evidence")
    if stage == "formal" and (tuple(shape) != MODEL_SHAPE
                              or tuple(ffn_shape) != MODEL_FFN_SHAPE
                              or (d, c, j) != MODEL_ENGRAM_SHAPE):
        raise ConsumptionError(
            "argument", "formal evidence fixes the complete model shape")
    evidence_class = ("formal_clean" if stage == "formal" else
                      "synthetic_nonformal" if test_shape else
                      "stage_worktree_nonformal")
    require_clean = stage == "formal"
    shape = sb.sub._shape(shape)
    if shape[0] != d:
        raise ConsumptionError("structure", "Engram D differs from Block D")

    def note(phase, **detail):
        if progress is not None:
            progress(phase, detail)

    owners = contextlib.ExitStack()
    report = {"plan": "P0046", "pass": False, "evidence_class": evidence_class,
              "stage": stage, "test_shape": bool(test_shape), "processes": [],
              "executors": [], "protocol": PROTOCOL,
              "environment_contract": "ENV-A",
              "environment": {"platform": platform.platform(),
                              "machine": platform.machine(),
                              "python": platform.python_version(),
                              "byteorder": sys.byteorder}}
    current_stage = "arguments"
    try:
        if isinstance(executables, (str, os.PathLike)):
            executables = [executables]
        executables = [Path(executable).absolute() for executable in executables]
        if not executables:
            raise ConsumptionError("argument", "at least one --exe is required")
        if any(not executable.is_file() for executable in executables):
            raise ConsumptionError("io", "executor is not a file")
        env_by_path = {}
        for key, value in (executor_env or {}).items():
            env_by_path[str(Path(key).absolute())] = dict(value)
        if hash_ids is None:
            hash_ids = _default_hash_ids(c)
            hash_source = "tool default explicit recipe"
        else:
            hash_ids = _checked_hash_ids(tuple(hash_ids), c)
            hash_source = "caller supplied"
        case = sb.input_case(shape, position)
        case = sb.sub.Case(case.position, case.residual_bf16,
                           case.incoming_pre_bits, case.history_bf16,
                           case.history_rows, case.rows, case.slots)
        note("arguments", shape=[*shape], ffn_shape=list(ffn_shape),
             engram_shape=[d, c, j], executors=len(executables),
             test_shape=bool(test_shape))

        current_stage = "identity_initial"
        initial = _identity(checkpoint, executables, reference)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        _check_git(require_clean, initial, "initial")
        note("identity_initial", dirty=initial["git"]["dirty"])

        current_stage = "checkpoint_inspection"
        snapshot = sb.sub.base.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors, view, mapping = tensor_descriptors(
            snapshot, shape, ffn_shape, engram_shape)
        binding = verify_descriptors(snapshot, descriptors, shape, ffn_shape,
                                     engram_shape)
        count, d0, inter = _observed_ffn_shape(snapshot)
        if (inter, count) != tuple(ffn_shape) or d0 != shape[0]:
            raise ConsumptionError("structure", "observed FFN shape differs")
        report.update({
            "checkpoint": str(snapshot.root), "revision": snapshot.revision,
            "shape": {"d": shape[0], "r": shape[1], "a": shape[2],
                      "l": shape[3], "g": shape[4], "o": shape[5]},
            "ffn_shape": {"i": inter, "n": count},
            "engram_shape": {"d": d, "c": c, "j": j,
                             "table_rows": TABLE_ROWS},
            "tensor_count": len(descriptors),
            "engram_tensor_count": len(ENGRAM_ORDER),
            "attention_tensor_count": len(sb.ATTENTION_TENSOR_ORDER),
            "ffn_tensor_count": len(descriptors) - len(ENGRAM_ORDER)
                                - len(sb.ATTENTION_TENSOR_ORDER),
            "binding": binding,
            "layer_view": {"accepted_keys": mapping,
                           "source": "real layers.1 entries only"},
        })
        note("binding", tensors=len(binding))

        current_stage = "identity_start"
        start = _identity(snapshot.root, executables, reference)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding metadata "
                            "changed during checkpoint inspection")
        _check_git(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        current_stage = "payload_read"
        engram_descriptors = descriptors[:len(ENGRAM_ORDER)]
        block_descriptors = descriptors[len(ENGRAM_ORDER):]
        rows = read_rows(snapshot, engram_descriptors, engram_shape, hash_ids)
        by_actual = _descriptor_map(descriptors)
        wkv_weight = by_actual[WKV_WEIGHT]
        wkv_scale = by_actual[WKV_SCALE]
        wkv_weight_owner = _MappedInterval(wkv_weight)
        owners.callback(wkv_weight_owner.close)
        wkv_scale_owner = _MappedInterval(wkv_scale)
        owners.callback(wkv_scale_owner.close)
        q_data, q_read = _read_pair(engram_descriptors, Q_WEIGHT)
        k_data, k_read = _read_pair(engram_descriptors, K_WEIGHT)
        q_values = tuple(int.from_bytes(q_data[index:index + 2], "little")
                         for index in range(0, len(q_data), 2))
        k_values = tuple(int.from_bytes(k_data[index:index + 2], "little")
                         for index in range(0, len(k_data), 2))
        attn_payloads = sb.sub._build_payloads(view, shape)
        sink_bits, sink_payload = sb.sub.base.read_sink(
            _descriptor_map(block_descriptors)[
                _layer_name(f"{sb.PREFIX}.attn_sink")])
        attn_hc = sb.sub.read_hc(view, d)
        gate = sb.ffn.full.read_gate(view, count, d)
        ffn_hc = sb.ffn.read_hc(view, d)
        experts = sb.ffn.full.read_experts(view, range(count), inter, d)
        shared = sb.ffn.full.shared_payloads(view, inter, d)
        raw_payloads = _actual_payloads(descriptors)
        raw_by_name = {item["tensor"]: item for item in raw_payloads}
        view_records = [sb.sub.base.descriptor_identity(TensorDescriptor(
            accepted, by_actual[actual].path, by_actual[actual].offset,
            by_actual[actual].length, by_actual[actual].dtype,
            by_actual[actual].shape)) for accepted, actual in mapping.items()]
        view_by_name = {item["tensor"]: item for item in view_records}
        view_sink_payload = {**sink_payload,
                             "tensor": f"{sb.PREFIX}.attn_sink"}
        reads = sb._collect_reads(attn_payloads, attn_hc, view_sink_payload,
                                  gate, ffn_hc, experts, shared)
        sb._check_all_reads(view_records, reads, count, shared)
        for read in rows.reads:
            for part in ("weight", "scale"):
                record = read[part]
                actual = raw_by_name[record["tensor"]]
                if (record["path"] != actual["path"]
                        or record["offset"] < actual["offset"]
                        or record["length"] < 0
                        or record["offset"] + record["length"]
                        > actual["offset"] + actual["length"]):
                    raise ConsumptionError(
                        "identity", f"Engram row read leaves its tensor: "
                                    f"{record['tensor']}")
        for record in (q_read, k_read):
            actual = raw_by_name[record["tensor"]]
            if (record["offset"], record["length"], record["path"],
                    record["sha256"]) != (
                    actual["offset"], actual["length"], actual["path"],
                    actual["sha256"]):
                raise ConsumptionError(
                    "identity", f"Engram payload read differs: {record['tensor']}")
        for descriptor, owner in ((wkv_weight, wkv_weight_owner),
                                  (wkv_scale, wkv_scale_owner)):
            actual = raw_by_name[descriptor.name]
            if owner.sha256 != actual["sha256"]:
                raise ConsumptionError(
                    "identity", f"Engram mapped payload differs: {descriptor.name}")
        if sink_payload["sha256"] != raw_by_name[_layer_name(
                f"{sb.PREFIX}.attn_sink")]["sha256"]:
            raise ConsumptionError("identity", "sink read differs from the raw payload")
        for accepted, actual in mapping.items():
            record = view_by_name[accepted]
            truth = raw_by_name[actual]
            if (record["sha256"], record["offset"], record["length"]) != (
                    truth["sha256"], truth["offset"], truth["length"]):
                raise ConsumptionError(
                    "identity", f"layer view read differs from real layers.1: {actual}")
        report.update({
            "sink": {**sink_payload, "tensor": mapping.get(
                sink_payload["tensor"], sink_payload["tensor"])},
            "hc": {"attention": {"reads": _normalized_reads(attn_hc.reads, mapping),
                                 "storage": attn_hc.storage,
                                 "fn_fp32": sb._fingerprint_codes(attn_hc.fn, 4),
                                 "base_fp32": sb._fingerprint_codes(attn_hc.base, 4),
                                 "scale_fp32": sb._fingerprint_codes(attn_hc.scale, 4),
                                 "norm_bf16": sb._fingerprint_codes(attn_hc.norm, 2)},
                   "ffn": {"reads": _normalized_reads(ffn_hc.reads, mapping),
                           "storage": ffn_hc.storage,
                           "fn_fp32": sb._fingerprint_codes(ffn_hc.fn, 4),
                           "base_fp32": sb._fingerprint_codes(ffn_hc.base, 4),
                           "scale_fp32": sb._fingerprint_codes(ffn_hc.scale, 4),
                           "norm_bf16": sb._fingerprint_codes(ffn_hc.norm, 2)}},
            "gate": {"n": count, "d": d,
                     "reads": _normalized_reads(gate.reads, mapping),
                     "weight_sha256": sb._sequence_sha(gate.weight, 2),
                     "bias_sha256": sb._sequence_sha(gate.bias, 4)},
            "expert_table": {"routed_experts": count, "intermediate": inter,
                             "scope": "complete table bound and preflighted; "
                                      "FFN routing consumes the Attention seam"},
            "hash_ids": {"source": hash_source, "values": list(hash_ids),
                         "count": len(hash_ids), "table_rows": TABLE_ROWS,
                         "repeats": sorted({value for value in hash_ids
                                            if hash_ids.count(value) > 1})},
            "rows": list(rows.reads),
            "input_recipe": _INPUT_RECIPE,
            "case": {"position": case.position,
                     "history_rows": case.history_rows,
                     "residual": {"elements": len(case.residual_bf16),
                                  **sb._fingerprint_codes(case.residual_bf16, 2)},
                     "incoming_pre": {"elements": len(case.incoming_pre_bits),
                                      **sb._fingerprint_codes(case.incoming_pre_bits, 4)},
                     "history": {"elements": len(case.history_bf16),
                                 **sb._fingerprint_codes(case.history_bf16, 2)}},
            "raw_payloads": raw_payloads,
            "sources": start["sources"], "modules": start["modules"],
            "binaries": start["binaries"]})
        note("payload_read", tensors=len(raw_payloads), rows=len(rows.reads))

        with sb.sub._temporary_directory(checkpoint, "p0046-wo-a-") as directory:
            converted = Path(directory) / "wo_a.bf16"
            current_stage = "conversion_execute"
            request = build_conversion_request(
                block_descriptors, converted, shape, test_shape)
            try:
                response, convert_process = _execute(
                    executables[0], request, "convert")
            except EvidenceError as exc:
                if exc.report and "process" in exc.report:
                    report["processes"].append(exc.report["process"])
                raise
            report["processes"].append(convert_process)
            report["conversion_process"] = convert_process
            note("conversion_execute", returncode=convert_process["returncode"])

            current_stage = "conversion_protocol"
            try:
                converted_bytes = sb.sub.base.back.parse_conversion_response(
                    response, "convert")
            except ConsumptionError as exc:
                raise EvidenceError(exc.code, exc.detail,
                                    {"process": convert_process}) from None
            if converted_bytes != os.path.getsize(converted):
                raise EvidenceError("protocol", "executor converted byte count mismatch",
                                    {"process": convert_process})
            current_stage = "conversion_compare"
            view_attention = [TensorDescriptor(
                "layers.0" + item.name[len("layers.1"):], item.path, item.offset,
                item.length, item.dtype, item.shape)
                for item in block_descriptors
                if item.name.startswith("layers.1.attn.")]
            conversion = sb.sub.base.back.verify_conversion(
                view_attention, converted, sb.sub.base._back_shape(shape))
            converted_start = sb._file_identity(converted)
            if converted_start["sha256"] != conversion["sha256"]:
                raise ConsumptionError(
                    "identity", "converted fingerprint differs from verification")
            report["converted"] = {"start": converted_start,
                                   "verification": conversion}
            note("conversion_compare", elements=conversion["elements"],
                 sha256=conversion["sha256"])

            current_stage = "oracle"
            by_name = _descriptor_map(descriptors)
            owner_b = _MappedInterval(
                by_name[_layer_name(f"{sb.PREFIX}.wo_b.weight")])
            owners.callback(owner_b.close)
            owner_scale = _MappedInterval(
                by_name[_layer_name(f"{sb.PREFIX}.wo_b.scale")])
            owners.callback(owner_scale.close)
            codes_view = owner_b.view
            scales_view = owner_scale.view
            for descriptor, owner in (
                    (by_name[_layer_name(f"{sb.PREFIX}.wo_b.weight")], owner_b),
                    (by_name[_layer_name(f"{sb.PREFIX}.wo_b.scale")], owner_scale)):
                if owner.sha256 != raw_by_name[descriptor.name]["sha256"]:
                    raise ConsumptionError(
                        "identity", f"wo_b mapped payload differs: {descriptor.name}")
            owner_a = sb.sub.base.back.MappedU16(converted)
            owners.callback(owner_a.close)
            oracle_before = _ORACLE_INVOCATIONS
            try:
                expectation = _oracle(
                    case.residual_bf16, case.incoming_pre_bits, case.position,
                    case.history_bf16, rows, hash_ids, wkv_weight_owner,
                    wkv_scale_owner, q_values, k_values, attn_payloads, attn_hc,
                    sink_bits, owner_a, codes_view, scales_view, gate, experts,
                    shared, ffn_hc, shape, ffn_shape, engram_shape)
                _validate_expectation(expectation, shape)
            finally:
                report.setdefault("oracle", {})["invocations"] = (
                    _ORACLE_INVOCATIONS - oracle_before)
            report["oracle"] = {
                "source": "ref/layer1_block.py::_evaluate(observe=True)",
                "calls": 1,
                "invocations": _ORACLE_INVOCATIONS - oracle_before,
                "reuse": "same result shared by every executor and all formal results",
                "fields": {name: {"elements": len(values), **sb._fingerprint_codes(
                    values, 4 if name.endswith("bits") else 2)}
                    for name, values in expectation.items()},
            }
            note("oracle_done",
                 elements=sum(len(value) for value in expectation.values()))

            total = 0
            for executable in executables:
                record = {"path": str(executable),
                          "sha256": sb.sub.base.bounded._file_sha256(executable),
                          "pass": False}
                report["executors"].append(record)
                current_stage = f"run_execute:{executable}"
                request = build_run_request(
                    descriptors, converted, case, rows, hash_ids, shape,
                    ffn_shape, engram_shape, test_shape)
                try:
                    response, process = _execute(
                        executable, request, f"run {executable}",
                        env=env_by_path.get(str(executable)))
                except EvidenceError as exc:
                    if exc.report and "process" in exc.report:
                        record["process"] = exc.report["process"]
                        report["processes"].append(exc.report["process"])
                    raise
                record["process"] = process
                report["processes"].append(process)
                note("executor", path=str(executable),
                     returncode=process["returncode"])
                current_stage = f"run_protocol:{executable}"
                try:
                    fields = parse_response(response, f"run {executable}")
                except ConsumptionError as exc:
                    raise EvidenceError(exc.code, exc.detail,
                                        {"process": process}) from None
                current_stage = f"run_compare:{executable}"
                try:
                    comparisons, stages = compare_case(fields, expectation, shape)
                except ConsumptionError as exc:
                    raise EvidenceError(exc.code, exc.detail,
                                        {"process": process}) from None
                total += comparisons
                record.update({"comparisons": comparisons, "stages": stages,
                               "pass": True})

            converted_end = sb._file_identity(converted)
            report["converted"]["end"] = converted_end
            if converted_start != converted_end:
                raise ConsumptionError("identity", "converted payload drifted")

        current_stage = "identity_end"
        end_raw = _actual_payloads(descriptors)
        sb.sub.base._require_same_payloads(raw_payloads, end_raw)
        end = _identity(snapshot.root, executables, reference)
        report["evidence_window"]["end"] = end
        _check_git(require_clean, end, "end")
        if start != end:
            raise ConsumptionError(
                "identity", "source, executor, or checkpoint identity drifted")
        command = [sys.executable, str(Path(__file__).resolve()), str(snapshot.root)]
        for executable in executables:
            command += ["--exe", str(executable)]
        command += ["--reference", str(Path(reference).absolute())]
        if hash_source == "caller supplied":
            command += ["--hash-ids", ",".join(str(value) for value in hash_ids)]
        report.update({"pass": True, **start["git"], "comparisons": {"total": total},
                       "command": command})
        report["evidence_window"]["stable"] = True
        note("done", comparisons=total, evidence_class=evidence_class)
        return report
    except ConsumptionError as exc:
        raise EvidenceError(exc.code, exc.detail,
                            sb._failure_report(report, exc, current_stage)) from None
    except OSError as exc:
        wrapped = ConsumptionError("io", str(exc))
        raise EvidenceError("io", str(exc),
                            sb._failure_report(report, wrapped, current_stage)) from None
    finally:
        owners.close()


def _parse_hash_ids(text, count):
    stripped = text.strip()
    if stripped.startswith("["):
        try:
            values = json.loads(stripped, object_pairs_hook=inv._reject_duplicates,
                                parse_constant=inv._reject_constant)
        except (ValueError, TypeError, inv.CheckError) as exc:
            raise ConsumptionError("argument", f"cannot parse --hash-ids: {exc}") from None
        if not isinstance(values, list):
            raise ConsumptionError("argument", "--hash-ids JSON must be a list")
        return _checked_hash_ids(tuple(values), count)
    parts = [part for part in re.split(r"[,\s]+", stripped) if part]
    try:
        values = tuple(int(part, 10) for part in parts)
    except ValueError as exc:
        raise ConsumptionError("argument", f"malformed --hash-ids: {exc}") from None
    return _checked_hash_ids(values, count)


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0046 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0] +
        " Public evidence requires a committed clean checkout.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], type=Path, required=True)
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--hash-ids", default=None,
                        help="ordered decimal ids separated by commas/space or a JSON list")
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = sb._validate_report_target(args.checkpoint, args.json_path)
        hash_ids = None if args.hash_ids is None else _parse_hash_ids(
            args.hash_ids, MODEL_ENGRAM_SHAPE[1])
        report = run(args.checkpoint, args.exe, args.reference,
                     stage="formal", hash_ids=hash_ids, progress=_progress)
        report["command"] += ["--json", str(target)]
        sb._write_report(target, report)
    except ConsumptionError as exc:
        report = exc.report if isinstance(exc, EvidenceError) and exc.report else {
            "plan": "P0046", "pass": False,
            "failure": {"code": exc.code, "detail": exc.detail, "stage": "main"}}
        report.setdefault("command", [sys.executable, str(Path(__file__).resolve()),
                                      str(args.checkpoint)])
        for executable in args.exe:
            report["command"] += ["--exe", str(Path(executable).absolute())]
        report["command"] += ["--reference", str(Path(args.reference).absolute()),
                              "--json", str(Path(args.json_path).absolute())]
        if target is not None:
            try:
                sb._write_report(target, report)
            except OSError as write_error:
                print(f"RESULT FAIL {exc}; report write failed: {write_error}",
                      file=sys.stderr)
                return 2
        print(f"RESULT FAIL {exc}", file=sys.stderr)
        return 2 if exc.code in ("argument", "io", "dirty", "cache") else 1
    except OSError as exc:
        if target is not None:
            failure = {"plan": "P0046", "pass": False,
                       "failure": {"code": "io", "detail": str(exc), "stage": "main"}}
            try:
                sb._write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {exc}", file=sys.stderr)
        return 2
    print(f"P0046 checkpoint {report['revision']}: {report['tensor_count']} tensors; "
          f"{len(report['executors'])} executor(s); "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
