#!/usr/bin/env python3
"""P0044 fixed layers.0 pure-SWA Block checkpoint parity.

The public CLI binds the accepted seventeen `layers.0.attn`/mHC/norm materials
together with the FFN half of the same layer: mHC, RMSNorm, Gate weight/bias,
the complete routed-expert table and the shared expert.  The first executor
converts raw FP8 `wo_a` through the production `dequantize_fp8_weights` API into
a temporary BF16 file; Python checks every converted word against
`ref/dequant.py` before the same file is reused by ordinary/trace runs of every
executor.  Raw checkpoint files are opened read-only and never written.

The new `ref/swa_block.py` chain is the only oracle: one artificial finite
residual, explicit non-default incoming pre, position and history enter the
actual SWA sublayer -> FFN composition once.  The same result is shared by the
three formal outputs, the two Block seams and every `--exe`.  An optional strict
cache lets an internal worktree run reuse that result.  Public snapshot evidence
requires a committed clean checkout.  `stage="worktree"` is an internal,
explicitly non-formal mode used before human approval; it can never report
`formal_clean`.  Exit: 0 pass, 1 validation/parity failure, 2 argument, I/O,
dirty-checkout, or cache failure; never skip.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Capture the pre-tool module set before the accepted loaders run.  The
# sublayer tool owns its own fresh-process gate; this gate covers the modules
# added for the Block composition.
_PRELOADED_MODULES = frozenset(sys.modules)

from tools import ckpt_swa_sublayer as sub  # noqa: E402

_REQUIRED_NEW_MODULES = frozenset({
    "ref.swa_block", "ref.ffn", "ref.full_moe", "ref.moe", "ref.router",
    "ref.expert", "ref.shared_expert",
})
_REQUIRED_LOADERS = frozenset({
    "tools.ckpt_swa_sublayer", "tools.ckpt_ffn", "tools.ckpt_full_moe",
    "tools.ckpt_expert", "tools.ckpt_shared_expert",
})
_PRELOADED_REQUIRED = sorted(
    (sub._REQUIRED_FRESH_MODULES | _REQUIRED_NEW_MODULES | _REQUIRED_LOADERS)
    & _PRELOADED_MODULES)
if _PRELOADED_REQUIRED:
    raise RuntimeError(
        "required SWA Block modules were loaded before this tool; "
        "run the verifier in a fresh process: " + ", ".join(_PRELOADED_REQUIRED))

# The FFN loader is imported after the accepted sublayer loader, whose
# fresh-process gate must run first.  Neither loader is copied.  Hash the new
# FFN oracle sources before that import so a write during the import window
# cannot silently whiten the captured identity.
_NEW_FFN_SOURCES = {
    "ref.ffn": "ref/ffn.py",
    "ref.full_moe": "ref/full_moe.py",
    "ref.moe": "ref/moe.py",
    "tools.ckpt_ffn": "tools/ckpt_ffn.py",
    "tools.ckpt_full_moe": "tools/ckpt_full_moe.py",
    "tools.ckpt_shared_expert": "tools/ckpt_shared_expert.py",
}
_PRE_FFN_HASHES = {
    name: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    for name, relative in _NEW_FFN_SOURCES.items()
}
from tools import ckpt_ffn as ffn  # noqa: E402

for _name, _relative in _NEW_FFN_SOURCES.items():
    if hashlib.sha256((ROOT / _relative).read_bytes()).hexdigest() != _PRE_FFN_HASHES[_name]:
        raise RuntimeError(f"{_relative} changed during its import window")
del _name, _relative

_BLOCK_RELATIVE = "ref/swa_block.py"
_BLOCK_PATH = (ROOT / _BLOCK_RELATIVE).resolve()
_BLOCK_PRE_IMPORT_SHA = hashlib.sha256(_BLOCK_PATH.read_bytes()).hexdigest()
import ref.swa_block as ref_block  # noqa: E402
if Path(ref_block.__file__).resolve() != _BLOCK_PATH:
    raise RuntimeError("imported ref.swa_block origin differs from the closure")
if sub.base.bounded._file_sha256(_BLOCK_PATH) != _BLOCK_PRE_IMPORT_SHA:
    raise RuntimeError("ref/swa_block.py changed during its import window")

import ref.expert as ref_expert  # noqa: E402
import ref.ffn as ref_ffn  # noqa: E402
import ref.full_moe as ref_full_moe  # noqa: E402
import ref.moe as ref_moe  # noqa: E402
import ref.router as ref_router  # noqa: E402
import ref.shared_expert as ref_shared  # noqa: E402

ConsumptionError = sub.ConsumptionError
TensorDescriptor = sub.base.TensorDescriptor
EvidenceError = sub.EvidenceError
inv = sub.inv
PREFIX = sub.PREFIX
HC_ATTN = sub.HC_PREFIX
ATTN_NORM = sub.NORM_NAME
HC_FFN = ffn.HC_PREFIX
FFN_NORM = ffn.NORM_NAME
GATE_PREFIX = ffn.full.GATE_PREFIX
SHARED_PREFIX = ffn.full.SHARED_PREFIX
EXPERTS_PREFIX = ffn.full.EXPERTS_PREFIX
ATTENTION_TENSOR_ORDER = sub.TENSOR_ORDER
FFN_FIXED_ORDER = (
    f"{GATE_PREFIX}.weight", f"{GATE_PREFIX}.bias",
    f"{HC_FFN}_fn", f"{HC_FFN}_base", f"{HC_FFN}_scale", FFN_NORM,
)
SHARED_ORDER = tuple(f"{SHARED_PREFIX}.{matrix}.{part}"
                     for matrix in ffn.full.MATRICES
                     for part in ("weight", "scale"))
FFN_ORDER = FFN_FIXED_ORDER + SHARED_ORDER


def _expert_order(count):
    return tuple(f"{EXPERTS_PREFIX}.{expert_id}.{matrix}.{part}"
                 for expert_id in range(count) for matrix in ffn.full.MATRICES
                 for part in ("weight", "scale"))


def ffn_order(count):
    return FFN_ORDER + _expert_order(count)


def tensor_order(count):
    return ATTENTION_TENSOR_ORDER + ffn_order(count)


MODEL_SHAPE = sub.MODEL_SHAPE
MODEL_FFN_SHAPE = (2304, 384)
TENSOR_ORDER = tensor_order(MODEL_FFN_SHAPE[1])
TEST_SHAPE = (32, 32, 64, 512, 64, 1)
TEST_FFN_SHAPE = (32, 9)
DEFAULT_POSITION = sub.DEFAULT_POSITION
EXECUTOR_TIMEOUT = max(sub.EXECUTOR_TIMEOUT, ffn.EXECUTOR_TIMEOUT)
H = sub.H
WINDOW = sub.WINDOW
MIX = sub.MIX
ELEMENT_BYTES = {**sub._BYTES, "I8": 1}
_DTYPE_TOKEN = {**sub._DTYPE_TOKEN, "I8": "i8"}

RESPONSE_WIDTHS = {
    "ordinary_output_bf16": 4,
    "ordinary_next_pre": 8,
    "ordinary_current_kv_bf16": 4,
    "trace_output_bf16": 4,
    "trace_next_pre": 8,
    "trace_current_kv_bf16": 4,
    "trace_attention_residual_bf16": 4,
    "trace_attention_pre": 8,
}
EXPECTATION_FIELDS = (
    "output_bf16", "next_pre_bits", "current_kv_bf16",
    "attention_residual_bf16", "attention_pre_bits",
)
_INPUT_RECIPE = {
    "residual": sub._INPUT_RECIPE["residual"],
    "incoming_pre_fp32_bits": sub._INPUT_RECIPE["incoming_pre_fp32_bits"],
    "history": sub._INPUT_RECIPE["history"],
    "encoding": "row-major [H,D] BF16 uint16, H raw FP32 uint32 and [row,L] "
                "BF16 history; little-endian fingerprints",
}
_SOURCE_EXPLICIT = (
    "include/df/block/swa_block.h",
    "src/block/swa_block.cpp",
    "src/block/swa_block_detail.h",
    "tools/ckpt_swa_block.py",
    "tools/ckpt_ffn.py",
    "tools/ckpt_full_moe.py",
    "tools/ckpt_shared_expert.py",
    "tools/ckpt_expert.py",
    "tools/ckpt_inventory.py",
    "tests/block/swa_block_ckpt_exec.cpp",
    "tests/block/swa_block_ckpt_support.h",
    "tests/block/swa_block_fixture.h",
    "tests/tools/test_ckpt_swa_block.py",
)


@dataclass(frozen=True)
class Case:
    position: int
    residual_bf16: tuple
    incoming_pre_bits: tuple
    history_bf16: tuple
    history_rows: int
    rows: int
    slots: int


@dataclass(frozen=True)
class HcPair:
    attention: object
    ffn: object


def _source_paths():
    paths = set(sub._source_paths())
    for relative in _SOURCE_EXPLICIT:
        path = (ROOT / relative).resolve()
        if not path.is_file():
            raise ConsumptionError("io", f"required source file is missing: {relative}")
        paths.add(path)
    return tuple(sorted(paths, key=str))


def _source_records():
    return [{"relative": path.relative_to(ROOT).as_posix(),
             **sub.base._file_identity(path)} for path in _source_paths()]


def _module_path(module):
    path = getattr(module, "__file__", None)
    return None if path is None else Path(path).resolve()


def _module_identities():
    """Inherit accepted captures; fingerprint only the newly imported oracles."""
    identities = {name: dict(item) for name, item in sub.IMPORT_MODULE_IDENTITIES.items()}
    new_sources = {**_PRE_FFN_HASHES, "ref.swa_block": _BLOCK_PRE_IMPORT_SHA}
    for name, source_hash in new_sources.items():
        module = sys.modules.get(name)
        path = _module_path(module)
        expected = (ROOT / (name.replace(".", "/") + ".py")).resolve()
        if path != expected:
            raise RuntimeError(f"required Block module origin differs from canonical source: {name}")
        if hashlib.sha256(expected.read_bytes()).hexdigest() != source_hash:
            raise RuntimeError(f"{expected.relative_to(ROOT)} changed during its import window")
        if name in identities:
            if identities[name]["source_sha256"] != source_hash:
                raise RuntimeError(f"inherited module source differs from import capture: {name}")
            continue
        identities[name] = {
            "origin": str(path), "source_sha256": source_hash,
            "preloaded_before_import": name in _PRELOADED_MODULES,
        }
    inherited = {
        "ref.router": ref_router, "ref.expert": ref_expert,
        "ref.shared_expert": ref_shared,
    }
    for name, module in inherited.items():
        if name not in identities:
            raise RuntimeError(f"accepted sublayer did not capture {name}")
        path = _module_path(module)
        expected = (ROOT / (name.replace(".", "/") + ".py")).resolve()
        if path != expected:
            raise RuntimeError(f"inherited oracle origin differs from canonical source: {name}")
        if Path(identities[name]["origin"]).resolve() != path:
            raise RuntimeError(f"inherited oracle origin differs from import: {name}")
    missing = (set(sub.IMPORT_MODULE_IDENTITIES) | _REQUIRED_NEW_MODULES) - set(identities)
    if missing:
        raise RuntimeError(f"required Block oracle modules were not imported: {sorted(missing)}")
    return identities


IMPORT_MODULE_IDENTITIES = _module_identities()


def _element_bytes(storage):
    try:
        return ELEMENT_BYTES[storage]
    except KeyError as exc:
        raise ConsumptionError("structure", f"unsupported storage {storage!r}") from exc


def _tensor_length(shape, storage):
    length = _element_bytes(storage)
    for extent in shape:
        length *= extent
    return length


def _ffn_layout(d, inter, count):
    hc = {
        f"{HC_FFN}_fn": ("float32", ((2 + H) * H, H * d), frozenset({"F32", "BF16"})),
        f"{HC_FFN}_base": ("float32", ((2 + H) * H,), frozenset({"F32", "BF16"})),
        f"{HC_FFN}_scale": ("float32", (3,), frozenset({"F32", "BF16"})),
        FFN_NORM: ("bfloat16", (d,), frozenset({"BF16"})),
    }
    shared = {}
    for matrix in ffn.full.MATRICES:
        rows, cols = ffn.full.matrix_shape(matrix, inter, d)
        name = f"{SHARED_PREFIX}.{matrix}"
        shared[name + ".weight"] = ("float8_e4m3fn", (rows, cols), frozenset({"F8_E4M3"}))
        shared[name + ".scale"] = ("float8_e8m0fnu",
                                   (rows // 32, cols // 32), frozenset({"F8_E8M0"}))
    experts = {}
    for expert_id in range(count):
        for matrix in ffn.full.MATRICES:
            rows, cols = ffn.full.matrix_shape(matrix, inter, d)
            name = f"{EXPERTS_PREFIX}.{expert_id}.{matrix}"
            experts[name + ".weight"] = ("float4_e2m1fn_x2", (rows, cols // 2),
                                         frozenset({"I8"}))
            experts[name + ".scale"] = ("float8_e8m0fnu",
                                        (rows, cols // 32), frozenset({"F8_E8M0"}))
    layout = {
        f"{GATE_PREFIX}.weight": ("bfloat16", (count, d), frozenset({"BF16"})),
        f"{GATE_PREFIX}.bias": ("float32", (count,), frozenset({"F32"})),
    }
    layout.update(hc)
    layout.update(shared)
    layout.update(experts)
    return layout


def _ffn_sizes(snapshot, shape, ffn_shape):
    count, d, inter = ffn._dimensions(snapshot)
    if d != shape[0]:
        raise ConsumptionError(
            "structure", f"attention D {shape[0]} != FFN D {d}")
    if (inter, count) != tuple(ffn_shape):
        raise ConsumptionError(
            "structure", f"FFN shape {list(ffn_shape)} != observed {(inter, count)}")
    return count, d, inter


def _ffn_descriptors(snapshot, shape, ffn_shape):
    count, d, inter = _ffn_sizes(snapshot, shape, ffn_shape)
    layout = _ffn_layout(d, inter, count)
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
        sub.base.bounded._checked(sub.inv.compare({name: expected}, {name: actual})[0])
        shard, entry = actual
        if (entry.name != name or entry.dtype not in accepted
                or tuple(entry.shape) != wanted_shape):
            raise ConsumptionError(
                "matrix", f"{name}: observed dtype/shape {entry.dtype} "
                          f"{list(entry.shape)} is not accepted")
        length = entry.end - entry.begin
        wanted_length = _tensor_length(wanted_shape, entry.dtype)
        if length != wanted_length:
            raise ConsumptionError(
                "row_layout", f"{name}: byte length {length} != {wanted_length}")
        descriptors.append(TensorDescriptor(
            name, str(Path(shard.path).absolute()), shard.data_start + entry.begin,
            length, entry.dtype, tuple(entry.shape)))
    if tuple(item.name for item in descriptors) != ffn_order(count):
        raise ConsumptionError("descriptor", "FFN tensor order mismatch")
    return tuple(descriptors)


def tensor_descriptors(snapshot, shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE):
    """Validate all seventeen attention and all FFN bindings."""
    attention = sub.tensor_descriptors(snapshot, shape)
    descriptors = tuple(attention) + _ffn_descriptors(snapshot, shape, ffn_shape)
    expected = tensor_order(ffn_shape[1])
    if (tuple(item.name for item in descriptors) != expected
            or len(descriptors) != len(expected)):
        raise ConsumptionError("descriptor", "combined tensor order mismatch")
    return descriptors


def _raw_ffn_binding_records(root, shape, ffn_shape):
    """Independent parse of the FFN index and shard-header bindings."""
    root = Path(root).absolute()
    count, d, inter = _ffn_shape_from_config(root, shape, ffn_shape)
    names = ffn_order(count)
    try:
        with (root / inv.INDEX_NAME).open(encoding="utf-8") as source:
            index = json.load(source, object_pairs_hook=inv._reject_duplicates,
                              parse_constant=inv._reject_constant)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ConsumptionError("descriptor", "raw index weight_map is not an object")
        records = {}
        headers = {}
        for name in names:
            shard_name = weight_map.get(name)
            if not isinstance(shard_name, str):
                raise ConsumptionError("descriptor", f"raw index missing {name}")
            if (not shard_name or Path(shard_name).name != shard_name
                    or shard_name in (".", "..")):
                raise ConsumptionError("descriptor", f"unsafe raw shard name for {name}")
            path = (root / shard_name).absolute()
            if path not in headers:
                with path.open("rb") as source:
                    prefix = source.read(8)
                    if len(prefix) != 8:
                        raise ConsumptionError("descriptor", f"short raw header: {path}")
                    header_length = int.from_bytes(prefix, "little")
                    if header_length > inv.MAX_HEADER_BYTES:
                        raise ConsumptionError("descriptor", f"raw header too large: {path}")
                    raw = source.read(header_length)
                    if len(raw) != header_length:
                        raise ConsumptionError("descriptor", f"short raw header: {path}")
                headers[path] = (8 + header_length, json.loads(
                    raw.decode("utf-8"), object_pairs_hook=inv._reject_duplicates,
                    parse_constant=inv._reject_constant))
            data_start, header = headers[path]
            entry = header.get(name) if isinstance(header, dict) else None
            if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
                raise ConsumptionError("descriptor", f"invalid raw header entry for {name}")
            dtype, tensor_shape, offsets = (
                entry["dtype"], entry["shape"], entry["data_offsets"])
            if (not isinstance(dtype, str) or not isinstance(tensor_shape, list)
                    or not all(isinstance(value, int) and not isinstance(value, bool)
                               and value >= 0 for value in tensor_shape)
                    or not isinstance(offsets, list) or len(offsets) != 2
                    or not all(isinstance(value, int) and not isinstance(value, bool)
                               and value >= 0 for value in offsets)
                    or offsets[1] < offsets[0]):
                raise ConsumptionError("descriptor", f"malformed raw metadata for {name}")
            records[name] = TensorDescriptor(
                name, str(path), data_start + offsets[0], offsets[1] - offsets[0],
                dtype, tuple(tensor_shape))
        return records
    except ConsumptionError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError, KeyError,
            inv.CheckError) as exc:
        raise ConsumptionError("descriptor", f"raw metadata parse failed: {exc}") from None


def _ffn_shape_from_config(root, shape, ffn_shape):
    """Read only layer-independent FFN dimensions from the reference config."""
    count = ffn_shape[1]
    inter = ffn_shape[0]
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise ConsumptionError("structure", "FFN expert count must be positive")
    if not isinstance(inter, int) or isinstance(inter, bool) or inter <= 0:
        raise ConsumptionError("structure", "FFN intermediate dimension must be positive")
    if inter % 32:
        raise ConsumptionError("structure", "FFN intermediate dimension must be 32-aligned")
    return count, shape[0], inter


def verify_descriptors(snapshot, descriptors, shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE):
    """Check attention bindings with the accepted loader and FFN bindings independently."""
    expected = tensor_order(ffn_shape[1])
    if (tuple(item.name for item in descriptors) != expected
            or len(descriptors) != len(expected)):
        raise ConsumptionError("descriptor", "descriptor order or names differ")
    by_name = {item.name: item for item in descriptors}
    attention_records = sub.verify_descriptors(
        snapshot, [by_name[name] for name in ATTENTION_TENSOR_ORDER], shape)
    raw = _raw_ffn_binding_records(snapshot.root, shape, ffn_shape)
    layout = _ffn_layout(shape[0], ffn_shape[0], ffn_shape[1])
    records = []
    for name in ffn_order(ffn_shape[1]):
        descriptor = by_name[name]
        parsed = raw[name]
        _, wanted_shape, accepted = layout[name]
        if parsed.dtype not in accepted or parsed.shape != wanted_shape:
            raise ConsumptionError(
                "descriptor", f"{name}: raw header dtype/shape mismatch")
        if parsed.length != _tensor_length(wanted_shape, parsed.dtype):
            raise ConsumptionError(
                "descriptor", f"{name}: raw header byte length mismatch")
        if descriptor != parsed:
            raise ConsumptionError(
                "descriptor", f"{name}: bound path/offset/length/metadata differs from "
                              "the raw index/header binding")
        records.append({"tensor": name, "path": parsed.path,
                        "offset": parsed.offset, "length": parsed.length,
                        "dtype": parsed.dtype, "shape": list(parsed.shape),
                        "source": "independent raw index and safetensors header parse",
                        "pass": True})
    return list(attention_records) + records


def input_case(shape=MODEL_SHAPE, position=DEFAULT_POSITION):
    """The accepted sublayer's artificial finite residual/pre plus history."""
    return sub.input_case(shape, position)


def _fingerprint_codes(values, width):
    return sub._fingerprint_codes(values, width)


def _sequence_sha(values, width):
    return sub._sequence_sha(values, width)


def _collect_reads(attn_payloads, attn_hc, sink_payload, gate, ffn_hc,
                   experts, shared):
    reads = list(attn_payloads.reads) + list(attn_hc.reads) + [sink_payload]
    reads += list(gate.reads) + list(ffn_hc.reads)
    reads += [read for index in experts for read in experts[index][4]]
    reads += [read for matrix in ffn.full.MATRICES
              for row in shared[matrix]["rows"] for read in row["reads"]]
    return reads


_MMAP_VERIFIED = frozenset({
    f"{PREFIX}.wo_a.weight", f"{PREFIX}.wo_a.scale",
    f"{PREFIX}.wo_b.weight", f"{PREFIX}.wo_b.scale",
})


def _check_all_reads(raw_payloads, reads, count, shared):
    raw_by_name = {item["tensor"]: item for item in raw_payloads}
    for read in reads:
        raw = raw_by_name[read["tensor"]]
        if (read["offset"] == raw["offset"]
                and read["length"] == raw["length"]):
            sub.base._check_read_identity(raw_by_name, read)
            continue
        if (not isinstance(read["offset"], int) or not isinstance(read["length"], int)
                or read["offset"] < raw["offset"] or read["length"] < 0
                or read["offset"] + read["length"] > raw["offset"] + raw["length"]):
            raise ConsumptionError(
                "identity", f"read interval leaves its tensor: {read['tensor']}")
    names = {read["tensor"] for read in reads}
    for matrix in ffn.full.MATRICES:
        for part, field in (("weight", "w_codes"), ("scale", "scale_b")):
            name = f"{SHARED_PREFIX}.{matrix}.{part}"
            data = shared[matrix][field]
            if hashlib.sha256(bytes(data)).hexdigest() != raw_by_name[name]["sha256"]:
                raise ConsumptionError(
                    "identity",
                    f"assembled shared read differs from the raw payload: {name}")
            names.add(name)
    missing = set(tensor_order(count)) - names - _MMAP_VERIFIED
    if missing:
        raise ConsumptionError(
            "identity", f"loader did not read every bound tensor: {sorted(missing)[:4]}")


def _build_ffn_params(gate, experts, shared, ffn_hc, count, d, inter):
    gate_matrix = ffn.GateMatrix(count, d, gate.weight)
    routed = tuple(ffn.full._expert(experts[index][3]) for index in range(count))
    shared_matrices = tuple(ffn.full._shared_matrix(shared[matrix])
                            for matrix in ffn.full.MATRICES)
    hc_params = ffn.HcParams(d, ffn_hc.fn, ffn_hc.scale, ffn_hc.base)
    return gate_matrix, routed, shared_matrices, hc_params


_ORACLE_INVOCATIONS = 0


def _oracle(attn_payloads, attn_hc, sink_bits, wo_a, codes, scales,
            gate, experts, shared, ffn_hc, case, shape, ffn_shape):
    """Evaluate ref/swa_block once with bounded attention payload views."""
    global _ORACLE_INVOCATIONS
    _ORACLE_INVOCATIONS += 1
    d, r, heads, head_dim, groups, o_rank = sub._shape(shape)
    count, _, inter = ffn_shape[1], d, ffn_shape[0]
    q_count = heads * head_dim
    middle = groups * o_rank
    matrices = {short: sub._matrix(attn_payloads.matrices[short])
                for short in sub.base.front.MATRIX_ORDER}
    grouped = sub.base.ref_grouped.Bf16GroupedMatrix(groups, o_rank,
                                                     q_count // groups, wo_a)
    fp8 = sub.base.ref_fp8.FP8Matrix(d, middle, codes, scales)
    attention_hc = sub.base.ref_mhc.HcParams(d, attn_hc.fn, attn_hc.scale, attn_hc.base)
    gate_matrix, routed, shared_matrices, ffn_hc_params = _build_ffn_params(
        gate, experts, shared, ffn_hc, count, d, inter)
    attention_params = ref_block.SwaBlockAttentionParams(
        attention_hc, attn_hc.norm, matrices["wq_a"], tuple(attn_payloads.q_norm),
        matrices["wq_b"], matrices["wkv"], tuple(attn_payloads.kv_norm),
        grouped, fp8, tuple(sink_bits))
    ffn_params = ref_block.SwaBlockFfnParams(
        ffn_hc_params, ffn_hc.norm, gate_matrix, tuple(gate.bias), routed,
        shared_matrices[0], shared_matrices[1], shared_matrices[2],
        False, None)
    params = ref_block.SwaBlockParams(attention_params, ffn_params)
    try:
        with sub.base._bounded_reference(), sub._sublayer_bounded():
            trace = ref_block._evaluate(
                case.residual_bf16, case.incoming_pre_bits, case.position,
                case.history_bf16, params, observe=True, shape=shape,
                ffn_shape=ffn_shape)
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise ConsumptionError("oracle", str(exc)) from None
    output = trace.output
    return {
        "output_bf16": tuple(output.output_bf16),
        "next_pre_bits": tuple(output.next_pre_bits),
        "current_kv_bf16": tuple(output.current_kv_bf16),
        "attention_residual_bf16": tuple(trace.attention_residual_bf16),
        "attention_pre_bits": tuple(trace.attention_pre_bits),
    }


def _expected_lengths(shape):
    d, _, _, head_dim, _, _ = sub._shape(shape)
    return {
        "output_bf16": H * d,
        "next_pre_bits": H,
        "current_kv_bf16": head_dim,
        "attention_residual_bf16": H * d,
        "attention_pre_bits": H,
    }


_CACHE_WIDTHS = {"output_bf16": 16, "next_pre_bits": 32, "current_kv_bf16": 16,
                 "attention_residual_bf16": 16, "attention_pre_bits": 32}


def _validate_expectation_values(expectation, shape, code):
    lengths = _expected_lengths(shape)
    for name, width in _CACHE_WIDTHS.items():
        values = expectation[name]
        if len(values) != lengths[name]:
            raise ConsumptionError(
                code, f"{name}: {len(values)} values != expected {lengths[name]}")
        limit = 1 << width
        for index, value in enumerate(values):
            if (not isinstance(value, int) or isinstance(value, bool)
                    or not 0 <= value < limit):
                raise ConsumptionError(
                    code, f"{name}[{index}]: invalid {width}-bit value {value!r}")
    checks = (
        (sub._finite_or_inf_bf16, "output_bf16"),
        (sub._finite_fp32, "next_pre_bits"),
        (sub._finite_bf16, "current_kv_bf16"),
        (sub._finite_bf16, "attention_residual_bf16"),
        (sub._finite_fp32, "attention_pre_bits"),
    )
    for function, name in checks:
        try:
            function(expectation[name], name)
        except ConsumptionError as exc:
            raise ConsumptionError(code, exc.detail) from None


def _expectation_record(expectation):
    return {name: list(values) for name, values in expectation.items()}


def _expectation_from_record(record, shape):
    if not isinstance(record, dict) or set(record) != set(EXPECTATION_FIELDS):
        raise ConsumptionError("cache", "cached expectation has the wrong fields")
    values = {}
    for name in EXPECTATION_FIELDS:
        item = record[name]
        if not isinstance(item, list):
            raise ConsumptionError("cache", f"{name}: cached payload is not an array")
        values[name] = tuple(item)
    _validate_expectation_values(values, shape, "cache")
    return values


def _cache_identity(raw_payloads, sources, attn_hc, ffn_hc, gate, case,
                    shape, ffn_shape, converted_sha):
    return {
        "shape": list(shape), "ffn_shape": list(ffn_shape),
        "position": case.position,
        "residual_sha256": _sequence_sha(case.residual_bf16, 2),
        "incoming_pre_sha256": _sequence_sha(case.incoming_pre_bits, 4),
        "history_sha256": _sequence_sha(case.history_bf16, 2),
        "converted_wo_a_sha256": converted_sha,
        "tensors": {item["tensor"]: item["sha256"] for item in raw_payloads},
        "attn_hc_storage": attn_hc.storage,
        "attn_hc_fn_fp32_sha256": _sequence_sha(attn_hc.fn, 4),
        "attn_hc_base_fp32_sha256": _sequence_sha(attn_hc.base, 4),
        "attn_hc_scale_fp32_sha256": _sequence_sha(attn_hc.scale, 4),
        "attn_norm_bf16_sha256": _sequence_sha(attn_hc.norm, 2),
        "ffn_hc_storage": ffn_hc.storage,
        "ffn_hc_fn_fp32_sha256": _sequence_sha(ffn_hc.fn, 4),
        "ffn_hc_base_fp32_sha256": _sequence_sha(ffn_hc.base, 4),
        "ffn_hc_scale_fp32_sha256": _sequence_sha(ffn_hc.scale, 4),
        "ffn_norm_bf16_sha256": _sequence_sha(ffn_hc.norm, 2),
        "gate_weight_sha256": _sequence_sha(gate.weight, 2),
        "gate_bias_sha256": _sequence_sha(gate.bias, 4),
        "source_closure_sha256": sub._closure_sha(sources),
        "adapter": "tools/ckpt_swa_block.py:bounded-reference-v1",
        "modules": IMPORT_MODULE_IDENTITIES,
    }


def _load_expectation(path, identity, shape):
    try:
        with Path(path).open(encoding="utf-8") as source:
            record = json.load(source, object_pairs_hook=inv._reject_duplicates,
                               parse_constant=inv._reject_constant)
    except OSError as exc:
        raise ConsumptionError("io", f"cannot read expectation cache: {exc}") from None
    except (ValueError, TypeError, inv.CheckError) as exc:
        raise ConsumptionError("cache", f"invalid expectation cache: {exc}") from None
    try:
        if not isinstance(record, dict) or record.get("identity") != identity:
            raise ConsumptionError(
                "cache", "expectation cache identity does not match this run")
        return _expectation_from_record(record.get("expectation"), shape)
    except ConsumptionError:
        raise
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise ConsumptionError("cache", f"invalid expectation cache: {exc}") from None


def _store_expectation(path, identity, expectation):
    target = Path(path)
    temporary = target.with_name(target.name + f".tmp-{os.getpid()}")
    created = False
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            output = temporary.open("x", encoding="utf-8")
        except FileExistsError:
            raise ConsumptionError(
                "cache", f"temporary cache path already exists: {temporary}") from None
        created = True
        with output:
            json.dump({"identity": identity,
                       "expectation": _expectation_record(expectation)},
                      output, sort_keys=True)
            output.write("\n")
        try:
            os.link(temporary, target)
        except FileExistsError:
            raise ConsumptionError(
                "cache", f"expectation cache already exists: {target}") from None
    except ConsumptionError:
        raise
    except OSError as exc:
        raise ConsumptionError("io", f"cannot write expectation cache: {exc}") from None
    finally:
        if created:
            try:
                os.unlink(temporary)
            except OSError:
                pass


def build_conversion_request(descriptors, output, shape=MODEL_SHAPE, test_shape=False):
    return sub.build_conversion_request(descriptors, output, shape, test_shape)


def _selected_run_descriptors(descriptors, converted):
    by_name = {descriptor.name: descriptor for descriptor in descriptors}
    selected = []
    for name in (descriptor.name for descriptor in descriptors):
        if name == f"{PREFIX}.wo_a.scale":
            continue
        if name == f"{PREFIX}.wo_a.weight":
            selected.append(TensorDescriptor(
                name, str(Path(converted).absolute()), 0,
                os.path.getsize(converted), "BF16",
                by_name[name].shape))
        else:
            selected.append(by_name[name])
    return selected


_RUN_KEYS = {
    f"{PREFIX}.wq_a.weight": "wq_a_weight",
    f"{PREFIX}.wq_a.scale": "wq_a_scale",
    f"{PREFIX}.wq_b.weight": "wq_b_weight",
    f"{PREFIX}.wq_b.scale": "wq_b_scale",
    f"{PREFIX}.wkv.weight": "wkv_weight",
    f"{PREFIX}.wkv.scale": "wkv_scale",
    f"{PREFIX}.q_norm.weight": "q_norm",
    f"{PREFIX}.kv_norm.weight": "kv_norm",
    f"{PREFIX}.attn_sink": "sink",
    f"{PREFIX}.wo_a.weight": "wo_a_bf16",
    f"{PREFIX}.wo_b.weight": "wo_b_weight",
    f"{PREFIX}.wo_b.scale": "wo_b_scale",
    f"{HC_ATTN}_fn": "hc_attn_fn",
    f"{HC_ATTN}_base": "hc_attn_base",
    f"{HC_ATTN}_scale": "hc_attn_scale",
    ATTN_NORM: "attn_norm",
    f"{GATE_PREFIX}.weight": "gate_weight",
    f"{GATE_PREFIX}.bias": "gate_bias",
    f"{HC_FFN}_fn": "hc_ffn_fn",
    f"{HC_FFN}_base": "hc_ffn_base",
    f"{HC_FFN}_scale": "hc_ffn_scale",
    FFN_NORM: "ffn_norm",
}
for _matrix in ffn.full.MATRICES:
    _slot = ffn.full.MATRICES.index(_matrix) + 1
    _RUN_KEYS[f"{SHARED_PREFIX}.{_matrix}.weight"] = f"shared {_slot} w"
    _RUN_KEYS[f"{SHARED_PREFIX}.{_matrix}.scale"] = f"shared {_slot} s"
del _matrix, _slot


def _run_key(name):
    if name in _RUN_KEYS:
        return _RUN_KEYS[name]
    if name.startswith(EXPERTS_PREFIX + "."):
        remainder = name[len(EXPERTS_PREFIX) + 1:]
        expert_id, matrix, part = remainder.split(".")
        slot = ffn.full.MATRICES.index(matrix) + 1
        return f"expert {expert_id} {slot} {'w' if part == 'weight' else 's'}"
    raise ConsumptionError("descriptor", f"no request key for {name}")


def build_run_request(descriptors, converted, case, shape=MODEL_SHAPE,
                      ffn_shape=MODEL_FFN_SHAPE, test_shape=False):
    d, r, heads, head_dim, groups, o_rank = sub._shape(shape)
    inter, count = ffn_shape
    if len(case.residual_bf16) != H * d:
        raise ConsumptionError("input", "residual length does not equal H*D")
    if len(case.incoming_pre_bits) != H:
        raise ConsumptionError("input", "incoming pre length does not equal H")
    if len(case.history_bf16) != case.history_rows * head_dim:
        raise ConsumptionError("input", "history length does not equal h*L")
    selected = _selected_run_descriptors(descriptors, converted)
    paths = []
    for descriptor in selected:
        if descriptor.path not in paths:
            paths.append(descriptor.path)
    lines = [
        f"head op=run d={d} r={r} a={heads} l={head_dim} g={groups} "
        f"o={o_rank} n={count} i={inter} position={case.position} "
        f"trace=1 test={int(test_shape)}",
        *sub._file_lines(paths),
        "residual " + " ".join(f"{value:04x}" for value in case.residual_bf16),
        "pre " + " ".join(f"{value:08x}" for value in case.incoming_pre_bits),
        "history " + " ".join(f"{value:04x}" for value in case.history_bf16),
    ]
    for descriptor in selected:
        token = _DTYPE_TOKEN[descriptor.dtype]
        lines.append(f"{_run_key(descriptor.name)} {token} "
                     f"{paths.index(descriptor.path)} {descriptor.offset} "
                     f"{descriptor.length}")
    return "\n".join(lines) + "\n"


def _execute(executable, request, context):
    """Run one executor with the joint Block budget, preserving raw diagnostics."""
    record = {"context": context, "path": str(executable), "returncode": None,
              "stdout": "", "stderr": "", "completed": False}
    payload = request.encode("utf-8") if isinstance(request, str) else request
    try:
        proc = subprocess.run([str(executable)], input=payload, capture_output=True,
                              timeout=EXECUTOR_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        stdout, stdout_bytes, _ = sub._decode_output(exc.stdout)
        stderr, stderr_bytes, _ = sub._decode_output(exc.stderr)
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
    stdout, stdout_bytes, stdout_ok = sub._decode_output(proc.stdout)
    stderr, stderr_bytes, _ = sub._decode_output(proc.stderr)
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
        raise EvidenceError(
            "executor", f"{context}: executor exited {proc.returncode}",
            {"process": record}) from None
    lines = stdout.splitlines()
    if len(lines) != 1:
        record["failure"] = "response_lines"
        raise EvidenceError(
            "protocol", f"{context}: expected one stdout line, got {len(lines)}",
            {"process": record}) from None
    return lines[0], record


def parse_response(response, context):
    """Parse the canonical Block response: exactly the eight fixed fields."""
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
                             or not sub.base._HEX.fullmatch(token)
                             for token in tokens):
            raise ConsumptionError(
                "protocol", f"{context}: field {name!r} is not {width}-digit "
                            f"lowercase hex")
        fields[name] = [int(token, 16) for token in tokens]
    missing = set(RESPONSE_WIDTHS) - set(fields)
    extra = set(fields) - set(RESPONSE_WIDTHS)
    if missing or extra:
        raise ConsumptionError(
            "protocol", f"{context}: response fields missing={sorted(missing)} "
                        f"extra={sorted(extra)}")
    return fields


def _nan_bf16(value):
    return (value & 0x7F80) == 0x7F80 and (value & 0x7F) != 0


def _stage_record(expected, actual, width):
    return sub.base._stage_record(expected, actual, width)


def compare_case(fields, expectation, case, shape):
    if set(fields) != set(RESPONSE_WIDTHS):
        raise ConsumptionError(
            "protocol", f"response fields {sorted(fields)} != {sorted(RESPONSE_WIDTHS)}")
    d, _, heads, head_dim, _, _ = sub._shape(shape)
    pairs = (
        ("ordinary_output_bf16", "output_bf16", 16),
        ("ordinary_next_pre", "next_pre_bits", 32),
        ("ordinary_current_kv_bf16", "current_kv_bf16", 16),
        ("trace_output_bf16", "output_bf16", 16),
        ("trace_next_pre", "next_pre_bits", 32),
        ("trace_current_kv_bf16", "current_kv_bf16", 16),
        ("trace_attention_residual_bf16", "attention_residual_bf16", 16),
        ("trace_attention_pre", "attention_pre_bits", 32),
    )
    compared = 0
    stages = {}
    for actual_name, expected_name, width in pairs:
        want = expectation[expected_name]
        got = fields.get(actual_name)
        compared += sub.base.values_equal(want, got, width, actual_name)
        stages[actual_name] = _stage_record(want, got, width)
    for ordinary, traced, width in (
            ("ordinary_output_bf16", "trace_output_bf16", 16),
            ("ordinary_next_pre", "trace_next_pre", 32),
            ("ordinary_current_kv_bf16", "trace_current_kv_bf16", 16)):
        want = fields[ordinary]
        got = fields[traced]
        compared += sub.base.values_equal(want, got, width, f"{ordinary} vs {traced}")
        stages[f"{ordinary}_vs_{traced}"] = _stage_record(want, got, width)
    sub._finite_or_inf_bf16(fields["ordinary_output_bf16"], "ordinary_output_bf16")
    sub._finite_or_inf_bf16(fields["trace_output_bf16"], "trace_output_bf16")
    sub._finite_fp32(fields["ordinary_next_pre"], "ordinary_next_pre")
    sub._finite_fp32(fields["trace_next_pre"], "trace_next_pre")
    sub._finite_bf16(fields["ordinary_current_kv_bf16"], "ordinary_current_kv_bf16")
    sub._finite_bf16(fields["trace_current_kv_bf16"], "trace_current_kv_bf16")
    sub._finite_bf16(fields["trace_attention_residual_bf16"],
                     "trace_attention_residual_bf16")
    sub._finite_fp32(fields["trace_attention_pre"], "trace_attention_pre")
    if len(fields["ordinary_output_bf16"]) != H * d:
        raise ConsumptionError("mismatch", "output length does not equal H*D")
    if len(fields["trace_attention_residual_bf16"]) != H * d:
        raise ConsumptionError("mismatch", "seam residual length does not equal H*D")
    if len(fields["ordinary_current_kv_bf16"]) != head_dim:
        raise ConsumptionError("mismatch", "current KV length does not equal L")
    if len(fields["ordinary_next_pre"]) != H or len(fields["trace_attention_pre"]) != H:
        raise ConsumptionError("mismatch", "pre length does not equal H")
    return compared, stages


def _stat_identity(path):
    return sub._stat_identity(path)


def _file_identity(path):
    return sub._file_identity(path)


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


def _checkpoint_metadata_identity(root, reference):
    return sub._checkpoint_metadata_identity(root, reference)


def _identity(checkpoint, executables, reference):
    sources = _source_records()
    _verify_module_sources(sources)
    return {
        "git": sub.base.bounded._source_identity(),
        "sources": sources,
        "modules": IMPORT_MODULE_IDENTITIES,
        "binaries": [_file_identity(executable) for executable in executables],
        "checkpoint": _checkpoint_metadata_identity(checkpoint, reference),
    }


def _check_git(require_clean, identity, point):
    if require_clean and identity["git"]["dirty"]:
        raise ConsumptionError("dirty", f"evidence {point} snapshot is dirty")


def _failure_report(report, error, stage):
    return sub._failure_report(report, error, stage)


def _validate_ffn_shape(shape):
    try:
        values = tuple(shape)
    except TypeError as exc:
        raise ConsumptionError("structure", "ffn_shape must be a sequence") from exc
    if len(values) != 2:
        raise ConsumptionError("structure", "ffn_shape must be (I, N)")
    intermediate, count = values
    if (not isinstance(intermediate, int) or isinstance(intermediate, bool)
            or intermediate <= 0 or intermediate % 32):
        raise ConsumptionError("structure", "FFN intermediate dimension must be positive 32-aligned")
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise ConsumptionError("structure", "FFN expert count must be positive")
    return intermediate, count


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE, *,
        shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE, test_shape=False,
        stage="formal", position=DEFAULT_POSITION, expectation_cache=None,
        progress=None):
    """Run the fixed-layer real-weight Block composition.

    `stage="formal"` is the only CLI mode and requires a committed clean
    checkout.  `stage="worktree"` is internal and explicitly non-formal; it
    reports `stage_worktree_nonformal` and never claims formal acceptance.
    One reference evaluation is shared by the three formal results, both Block
    seams and every executor; `expectation_cache` optionally reuses it.
    """
    if stage not in ("formal", "worktree"):
        raise ConsumptionError("argument", "stage must be formal or worktree")
    require_clean = stage == "formal"
    if require_clean:
        if test_shape:
            raise ConsumptionError(
                "argument", "formal evidence fixes the complete model shape")
        if tuple(shape) != MODEL_SHAPE or tuple(ffn_shape) != MODEL_FFN_SHAPE:
            raise ConsumptionError(
                "argument", "formal evidence fixes the complete model shape")
        if expectation_cache is not None:
            raise ConsumptionError(
                "argument", "formal evidence requires a fresh reference; "
                            "the cache is internal worktree only")
    shape = sub._shape(shape)
    ffn_shape = _validate_ffn_shape(ffn_shape)
    if expectation_cache is not None:
        expectation_cache = sub._validate_cache_path(checkpoint, expectation_cache)
    evidence_class = "formal_clean" if require_clean else "stage_worktree_nonformal"

    def note(phase, **detail):
        if progress is not None:
            progress(phase, detail)

    report = {"plan": "P0044", "pass": False, "evidence_class": evidence_class,
              "stage": stage, "processes": [], "executors": [],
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
        case = input_case(shape, position)
        note("arguments", shape=list(shape), ffn_shape=list(ffn_shape),
             position=position, executors=len(executables), test_shape=bool(test_shape))

        current_stage = "identity_initial"
        initial = _identity(checkpoint, executables, reference)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        _check_git(require_clean, initial, "initial")
        note("identity_initial", dirty=initial["git"]["dirty"])

        current_stage = "checkpoint_inspection"
        snapshot = sub.base.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = tensor_descriptors(snapshot, shape, ffn_shape)
        binding = verify_descriptors(snapshot, descriptors, shape, ffn_shape)
        count, d, inter = _ffn_sizes(snapshot, shape, ffn_shape)
        report.update({"checkpoint": str(snapshot.root), "revision": snapshot.revision,
                       "shape": {"d": shape[0], "r": shape[1], "a": shape[2],
                                 "l": shape[3], "g": shape[4], "o": shape[5]},
                       "ffn_shape": {"i": inter, "n": count},
                       "tensor_count": len(descriptors),
                       "attention_tensor_count": len(ATTENTION_TENSOR_ORDER),
                       "ffn_tensor_count": len(descriptors) - len(ATTENTION_TENSOR_ORDER),
                       "binding": binding})
        note("binding", tensors=len(binding), attention=len(ATTENTION_TENSOR_ORDER),
             ffn=len(binding) - len(ATTENTION_TENSOR_ORDER))

        current_stage = "identity_start"
        start = _identity(snapshot.root, executables, reference)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding metadata changed "
                            "during checkpoint inspection")
        _check_git(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        current_stage = "payload_read"
        attn_payloads = sub._build_payloads(snapshot, shape)
        sink_bits, sink_payload = sub.base.read_sink(
            {item.name: item for item in descriptors}[sub.base.SINK_TENSOR])
        attn_hc = sub.read_hc(snapshot, d)
        gate = ffn.full.read_gate(snapshot, count, d)
        ffn_hc = ffn.read_hc(snapshot, d)
        experts = ffn.full.read_experts(snapshot, range(count), inter, d)
        shared = ffn.full.shared_payloads(snapshot, inter, d)
        raw_payloads = [sub.base.descriptor_identity(item) for item in descriptors]
        raw_by_name = {item["tensor"]: item for item in raw_payloads}
        reads = _collect_reads(attn_payloads, attn_hc, sink_payload, gate, ffn_hc,
                               experts, shared)
        _check_all_reads(raw_payloads, reads, count, shared)
        if raw_by_name[sub.base.SINK_TENSOR]["sha256"] != sink_payload["sha256"]:
            raise ConsumptionError("identity", "sink read differs from the raw payload")
        report.update({
            "sink": sink_payload,
            "hc": {"attention": {"reads": list(attn_hc.reads), "storage": attn_hc.storage,
                                 "fn_fp32": _fingerprint_codes(attn_hc.fn, 4),
                                 "base_fp32": _fingerprint_codes(attn_hc.base, 4),
                                 "scale_fp32": _fingerprint_codes(attn_hc.scale, 4),
                                 "norm_bf16": _fingerprint_codes(attn_hc.norm, 2)},
                   "ffn": {"reads": list(ffn_hc.reads), "storage": ffn_hc.storage,
                           "fn_fp32": _fingerprint_codes(ffn_hc.fn, 4),
                           "base_fp32": _fingerprint_codes(ffn_hc.base, 4),
                           "scale_fp32": _fingerprint_codes(ffn_hc.scale, 4),
                           "norm_bf16": _fingerprint_codes(ffn_hc.norm, 2)}},
            "gate": {"n": count, "d": d, "reads": list(gate.reads),
                     "weight_sha256": _sequence_sha(gate.weight, 2),
                     "bias_sha256": _sequence_sha(gate.bias, 4)},
            "expert_table": {"routed_experts": count, "intermediate": inter,
                             "descriptors": len(binding),
                             "scope": "complete table bound and preflighted; "
                                      "FFN routing consumes the Attention seam"},
            "input_recipe": _INPUT_RECIPE,
            "case": {"position": case.position, "history_rows": case.history_rows,
                     "rows": case.rows, "slots": case.slots,
                     "residual": {"elements": len(case.residual_bf16),
                                  **_fingerprint_codes(case.residual_bf16, 2)},
                     "incoming_pre": {"elements": len(case.incoming_pre_bits),
                                      **_fingerprint_codes(case.incoming_pre_bits, 4)},
                     "history": {"elements": len(case.history_bf16),
                                 **_fingerprint_codes(case.history_bf16, 2)}},
            "raw_payloads": raw_payloads,
            "sources": start["sources"], "modules": start["modules"],
            "binaries": start["binaries"]})
        note("payload_read", tensors=len(raw_payloads), hc_ffn_storage=ffn_hc.storage)

        with sub._temporary_directory(checkpoint, "p0044-wo-a-") as directory:
            converted = Path(directory) / "wo_a.bf16"
            current_stage = "conversion_execute"
            request = build_conversion_request(
                [item for item in descriptors if item.name in ATTENTION_TENSOR_ORDER],
                converted, shape, test_shape)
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
                converted_bytes = sub.base.back.parse_conversion_response(
                    response, "convert")
            except ConsumptionError as exc:
                raise EvidenceError(exc.code, exc.detail,
                                    {"process": convert_process}) from None
            if converted_bytes != os.path.getsize(converted):
                raise EvidenceError("protocol", "executor converted byte count mismatch",
                                    {"process": convert_process})
            current_stage = "conversion_compare"
            conversion = sub.base.back.verify_conversion(
                [item for item in descriptors if item.name in ATTENTION_TENSOR_ORDER],
                converted, sub.base._back_shape(shape))
            converted_start = _file_identity(converted)
            if converted_start["sha256"] != conversion["sha256"]:
                raise ConsumptionError(
                    "identity", "converted fingerprint differs from verification")
            report["converted"] = {"start": converted_start, "verification": conversion}
            note("conversion_compare", elements=conversion["elements"],
                 sha256=conversion["sha256"])

            current_stage = "oracle"
            identity = _cache_identity(raw_payloads, start["sources"], attn_hc, ffn_hc,
                                       gate, case, shape, ffn_shape,
                                       converted_start["sha256"])
            by_name = {item.name: item for item in descriptors}
            wo_b = by_name[f"{PREFIX}.wo_b.weight"]
            wo_b_scale = by_name[f"{PREFIX}.wo_b.scale"]
            owner_b, codes_view = sub.base._mapped_view(wo_b)
            owner_scale, scales_view = sub.base._mapped_view(wo_b_scale)
            if owner_b.sha256 != raw_by_name[wo_b.name]["sha256"]:
                raise ConsumptionError("identity", "wo_b mmap view differs from the raw payload")
            if owner_scale.sha256 != raw_by_name[wo_b_scale.name]["sha256"]:
                raise ConsumptionError(
                    "identity", "wo_b scale view differs from the raw payload")
            owner_a = sub.base.back.MappedU16(converted)
            oracle_before = _ORACLE_INVOCATIONS
            try:
                if expectation_cache is not None and Path(expectation_cache).is_file():
                    expectation = _load_expectation(expectation_cache, identity, shape)
                    report["oracle"] = {
                        "source": "strict expectation cache",
                        "identity": identity, "calls": 0,
                        "reuse": "cache shared by every executor and all formal results"}
                    note("oracle_cache",
                         elements=sum(len(value) for value in expectation.values()))
                else:
                    note("oracle_start", residual_elements=len(case.residual_bf16))
                    expectation = _oracle(
                        attn_payloads, attn_hc, sink_bits, owner_a, codes_view,
                        scales_view, gate, experts, shared, ffn_hc, case, shape,
                        ffn_shape)
                    if expectation_cache is not None:
                        _store_expectation(expectation_cache, identity, expectation)
                    report["oracle"] = {
                        "source": "ref/swa_block.py::_evaluate(observe=True)",
                        "identity": identity, "calls": 1,
                        "reuse": "same result shared by every executor and all formal results"}
                    note("oracle_done",
                         elements=sum(len(value) for value in expectation.values()))
            finally:
                owner_a.close()
                owner_scale.close()
                owner_b.close()
                report.setdefault("oracle", {})["invocations"] = (
                    _ORACLE_INVOCATIONS - oracle_before)

            total = 0
            for executable in executables:
                record = {"path": str(executable),
                          "sha256": sub.base.bounded._file_sha256(executable),
                          "pass": False}
                report["executors"].append(record)
                current_stage = f"run_execute:{executable}"
                request = build_run_request(descriptors, converted, case, shape,
                                            ffn_shape, test_shape)
                try:
                    response, process = _execute(
                        executable, request, f"run {executable}")
                except EvidenceError as exc:
                    if exc.report and "process" in exc.report:
                        process = exc.report["process"]
                        record["process"] = process
                        report["processes"].append(process)
                    raise
                record["process"] = process
                report["processes"].append(process)
                note("executor", path=str(executable),
                     returncode=process["returncode"])
                current_stage = f"run_protocol:{executable}"
                try:
                    fields = parse_response(response, f"run {executable}")
                except ConsumptionError as exc:
                    raise EvidenceError(exc.code, exc.detail, {"process": process}) from None
                current_stage = f"run_compare:{executable}"
                try:
                    comparisons, stages = compare_case(fields, expectation, case, shape)
                except ConsumptionError as exc:
                    raise EvidenceError(exc.code, exc.detail, {"process": process}) from None
                total += comparisons
                record.update({"comparisons": comparisons, "stages": stages, "pass": True})

            converted_end = _file_identity(converted)
            report["converted"]["end"] = converted_end
            if converted_start != converted_end:
                raise ConsumptionError("identity", "converted payload drifted during verification")

        current_stage = "identity_end"
        end_raw = [sub.base.descriptor_identity(item) for item in descriptors]
        sub.base._require_same_payloads(raw_payloads, end_raw)
        end = _identity(snapshot.root, executables, reference)
        report["evidence_window"]["end"] = end
        _check_git(require_clean, end, "end")
        if start != end:
            raise ConsumptionError("identity", "source, executor, or checkpoint identity drifted")
        command = [sys.executable, str(Path(__file__).resolve()), str(snapshot.root)]
        for executable in executables:
            command += ["--exe", str(executable)]
        command += ["--reference", str(Path(reference).absolute())]
        report.update({"pass": True, **start["git"], "comparisons": {"total": total},
                       "command": command})
        report["evidence_window"]["stable"] = True
        note("done", comparisons=total, evidence_class=evidence_class)
        return report
    except ConsumptionError as exc:
        raise EvidenceError(exc.code, exc.detail,
                            _failure_report(report, exc, current_stage)) from None
    except OSError as exc:
        wrapped = ConsumptionError("io", str(exc))
        raise EvidenceError("io", str(exc),
                            _failure_report(report, wrapped, current_stage)) from None


def _validate_report_target(checkpoint, json_path):
    return sub._validate_report_target(checkpoint, json_path)


def _write_report(target, report):
    with target.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0044 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0] +
        " Public evidence requires a committed clean checkout.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], type=Path, required=True)
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = _validate_report_target(args.checkpoint, args.json_path)
        report = run(args.checkpoint, args.exe, args.reference,
                     stage="formal", progress=_progress)
        report["command"] += ["--json", str(target)]
        _write_report(target, report)
    except ConsumptionError as exc:
        report = exc.report if isinstance(exc, EvidenceError) and exc.report else {
            "plan": "P0044", "pass": False,
            "failure": {"code": exc.code, "detail": exc.detail, "stage": "main"}}
        report.setdefault("command", [sys.executable, str(Path(__file__).resolve()),
                                      str(args.checkpoint)])
        for executable in args.exe:
            report["command"] += ["--exe", str(Path(executable).absolute())]
        report["command"] += ["--reference", str(Path(args.reference).absolute()),
                              "--json", str(Path(args.json_path).absolute())]
        if target is not None:
            try:
                _write_report(target, report)
            except OSError as write_error:
                print(f"RESULT FAIL {exc}; report write failed: {write_error}",
                      file=sys.stderr)
                return 2
        print(f"RESULT FAIL {exc}", file=sys.stderr)
        return 2 if exc.code in ("argument", "io", "dirty", "cache") else 1
    except OSError as exc:
        if target is not None:
            failure = {"plan": "P0044", "pass": False,
                       "failure": {"code": "io", "detail": str(exc), "stage": "main"}}
            try:
                _write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {exc}", file=sys.stderr)
        return 2
    print(f"P0044 checkpoint {report['revision']}: {report['tensor_count']} tensors; "
          f"{len(report['executors'])} executor(s); "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
