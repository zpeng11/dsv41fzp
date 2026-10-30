#!/usr/bin/env python3
"""P0055 layer.20 ratio-1 candidate-indexer checkpoint binding and parity.

One artificial finite BF16 sequence is driven from position zero.  Every step
actually runs the new ratio-1 row producer, appends its formal row to an explicit
history, produces the actual ``qr`` through ``fp8_linear(wq_a)`` and
``rms_norm(q_norm)``, then runs the new candidate indexer over the complete
history.  The single new composition is shared by ordinary/trace executor modes
and by every ``--exe``.

The accepted low-level source-only loader, bounded-read, safetensors header,
checkpoint and identity guards are reused.  The layer.2 selector and its
``wgate`` tensor are not used or read.  ``stage="formal"`` requires a clean
checkout and a stable identity window; ``stage="worktree"`` is explicitly
non-formal.  Exit: 0 pass, 1 validation or parity failure, 2 argument, I/O,
dirty, or identity failure; never skip.
"""

import argparse
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import marshal
import os
from pathlib import Path
import platform
import re
import sys
import types

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_BASE_NAME = "tools.ckpt_compressor"
_BASE_PATH = ROOT / "tools/ckpt_compressor.py"
_BASE_SOURCE = _BASE_PATH.read_bytes()
_BASE_SHA256 = hashlib.sha256(_BASE_SOURCE).hexdigest()
if _BASE_NAME in sys.modules:
    raise RuntimeError(f"required loader was loaded before this tool: {_BASE_NAME}")


class _BaseSourceLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if hashlib.sha256(_BASE_PATH.read_bytes()).hexdigest() != _BASE_SHA256:
            raise RuntimeError("Compressor loader source changed before execution")
        module.__file__ = str(_BASE_PATH)
        exec(compile(_BASE_SOURCE, str(_BASE_PATH), "exec", dont_inherit=True),
             module.__dict__)


_BASE_LOADER = _BaseSourceLoader()
_BASE_SPEC = importlib.machinery.ModuleSpec(
    _BASE_NAME, _BASE_LOADER, origin=str(_BASE_PATH))
base = importlib.util.module_from_spec(_BASE_SPEC)
sys.modules[_BASE_NAME] = base
try:
    _BASE_LOADER.exec_module(base)
    if base._DISK_BEFORE_IMPORT[_BASE_PATH] != _BASE_SHA256:
        raise RuntimeError("Compressor loader source changed during bootstrap")
except BaseException:
    sys.modules.pop(_BASE_NAME, None)
    raise

_EXTRA_FRESH = ("ref.full_indexer", "ref.fp8_linear", "ref.ratio1_index_k",
                "ref.candidate_indexer")
_PRELOADED_EXTRA = [name for name in _EXTRA_FRESH if name in sys.modules]
if _PRELOADED_EXTRA:
    raise RuntimeError(
        "required reference modules were loaded before this tool: "
        + ", ".join(_PRELOADED_EXTRA))

sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    import ref.full_indexer as ref_full_indexer  # noqa: E402
    import ref.fp8_linear as ref_fp8_linear  # noqa: E402
    import ref.mhc as ref_mhc  # noqa: E402
    import ref.ratio1_index_k as ref_ratio1  # noqa: E402
    import ref.candidate_indexer as ref_candidate  # noqa: E402
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)

_REQUIRED_MODULES = ("ref.full_indexer", "ref.fp8_linear", "ref.mhc",
                     "ref.ratio1_index_k", "ref.candidate_indexer")
_MISSING_MODULES = [name for name in _REQUIRED_MODULES if name not in sys.modules]
if _MISSING_MODULES:
    raise RuntimeError(
        f"required reference modules were not imported: {_MISSING_MODULES}")

_BASE_MODULE_INITIAL = base._module_identities()
_MODULE_OBJECTS = {
    name: (sys.modules[name], sys.modules[name].__loader__,
           sys.modules[name].__spec__)
    for name in _BASE_MODULE_INITIAL
}

ConsumptionError = base.ConsumptionError
EvidenceError = base.EvidenceError
inv = base.inv
bounded = base.bounded
PLAN = "P0055"
LAYER = 20
PROTOCOL = "candidate-indexer-ckpt-v1"
MODEL_SHAPE = (5120, 512, 128, 1280, 32)  # (D, L, I, R, H)
SMALL_SHAPES = ((32, 64, 64, 32, 2), (32, 64, 96, 32, 2))
DEFAULT_STEPS = 5
MIN_STEPS, MAX_STEPS = 1, 63
TOPK = 512
BLOCK_SIZE = 8
TOPK_BLOCKS = 2048

WKV = "layers.20.attn.compressor.wkv.weight"
NORM = "layers.20.attn.compressor.norm.weight"
WK = "layers.20.attn.indexer.wk.weight"
KNORM = "layers.20.attn.indexer.k_norm.weight"
WQA = "layers.20.attn.wq_a.weight"
WQA_SCALE = "layers.20.attn.wq_a.scale"
QNORM = "layers.20.attn.q_norm.weight"
WQB = "layers.20.attn.indexer.wq_b.weight"
WQB_SCALE = "layers.20.attn.indexer.wq_b.scale"
WPROJ = "layers.20.attn.indexer.weights_proj.weight"
TENSOR_ORDER = (WKV, NORM, WK, KNORM, WQA, WQA_SCALE, QNORM,
                WQB, WQB_SCALE, WPROJ)
SHORT = {WKV: "wkv", NORM: "norm", WK: "wk", KNORM: "knorm",
         WQA: "wqa_weight", WQA_SCALE: "wqa_scale", QNORM: "qnorm",
         WQB: "wqb_weight", WQB_SCALE: "wqb_scale", WPROJ: "wproj"}
DTYPE_TOKEN = {WKV: "bf16", NORM: "bf16", WK: "bf16", KNORM: "bf16",
               WQA: "f8_e4m3", WQA_SCALE: "f8_e8m0", QNORM: "bf16",
               WQB: "f8_e4m3", WQB_SCALE: "f8_e8m0", WPROJ: "bf16"}
STORAGE = {WKV: "BF16", NORM: "BF16", WK: "BF16", KNORM: "BF16",
           WQA: "F8_E4M3", WQA_SCALE: "F8_E8M0", QNORM: "BF16",
           WQB: "F8_E4M3", WQB_SCALE: "F8_E8M0", WPROJ: "BF16"}
RUNTIME = {WKV: "bfloat16", NORM: "bfloat16", WK: "bfloat16",
           KNORM: "bfloat16", WQA: "float8_e4m3fn",
           WQA_SCALE: "float8_e8m0fnu", QNORM: "bfloat16",
           WQB: "float8_e4m3fn", WQB_SCALE: "float8_e8m0fnu",
           WPROJ: "bfloat16"}
FORMAL_FIELDS = ("index_packed", "index_scales", "qr_bf16", "history_packed",
                 "history_scales", "selected", "blocks")
ROW_TRACE_FIELDS = ("row_projected_bf16", "row_latent_bf16",
                    "row_index_projected_bf16", "row_index_normalized_bf16",
                    "row_index_rotated_bf16")
CANDIDATE_TRACE_FIELDS = ("q_projected_bf16", "q_rotated_bf16", "q_packed",
                          "q_scales", "weights_projected_bf16",
                          "weights_scaled_bf16", "score_bf16",
                          "block_score_bf16")
TRACE_FIELDS = (*ROW_TRACE_FIELDS, *CANDIDATE_TRACE_FIELDS)
FIELD_WIDTH = {"index_packed": 1, "index_scales": 1, "qr_bf16": 2,
               "history_packed": 1, "history_scales": 1, "selected": 4,
               "blocks": 4, "row_projected_bf16": 2, "row_latent_bf16": 2,
               "row_index_projected_bf16": 2,
               "row_index_normalized_bf16": 2,
               "row_index_rotated_bf16": 2, "q_projected_bf16": 2,
               "q_rotated_bf16": 2, "q_packed": 1, "q_scales": 1,
               "weights_projected_bf16": 2, "weights_scaled_bf16": 2,
               "score_bf16": 2, "block_score_bf16": 2}
_ROW_TRACE_ATTRS = ("projected_bf16", "latent_bf16",
                    "index_projected_bf16", "index_normalized_bf16",
                    "index_rotated_bf16")
_HEX = re.compile(r"^[0-9a-f]*$")
_DECIMAL = re.compile(r"^[0-9]+$")

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_SELF_SPEC = globals().get("__spec__")
_SELF_LOADER = globals().get("__loader__")
_EXTRA_SOURCES_REL = ("tests/attn/candidate_indexer_ckpt_exec.cpp",
                      "tests/attn/candidate_indexer_production_fixture.h")
_EXTRA_SOURCES = tuple(ROOT / relative for relative in _EXTRA_SOURCES_REL)
_EXTRA_SOURCES_INITIAL = {
    path: (hashlib.sha256(path.read_bytes()).hexdigest()
           if path.is_file() else None)
    for path in _EXTRA_SOURCES
}


def _shape(shape):
    try:
        dimensions = tuple(shape)
    except TypeError as error:
        raise ConsumptionError(
            "argument", "shape must contain D, L, I, R, H") from error
    if len(dimensions) != 5:
        raise ConsumptionError("argument", "shape must contain D, L, I, R, H")
    for name, value in zip(("D", "L", "I", "R", "H"), dimensions):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConsumptionError(
                "argument", f"{name} must be a positive integer")
    dim, head, index, rank, heads = dimensions
    if dim % 32 or rank % 32:
        raise ConsumptionError("argument", "D and R must be multiples of 32")
    if head < 64 or head % 16 or head > 1 << 24:
        raise ConsumptionError(
            "argument", "L must be at least 64, a multiple of 16 and at most 2**24")
    if index < 64 or index % 32 or index > 1 << 24:
        raise ConsumptionError(
            "argument", "I must be at least 64, a multiple of 32 and at most 2**24")
    if (heads * index) % 32:
        raise ConsumptionError("argument", "H*I must be a multiple of 32")
    return dim, head, index, rank, heads


def expected_layout(shape=MODEL_SHAPE):
    """Return {tensor name: (runtime, shape, storage, bytes)} in fixed order."""
    dim, head, index, rank, heads = _shape(shape)
    q_rows = heads * index
    return {
        WKV: (RUNTIME[WKV], (head, dim), STORAGE[WKV], head * dim * 2),
        NORM: (RUNTIME[NORM], (head,), STORAGE[NORM], head * 2),
        WK: (RUNTIME[WK], (index, head), STORAGE[WK], index * head * 2),
        KNORM: (RUNTIME[KNORM], (index,), STORAGE[KNORM], index * 2),
        WQA: (RUNTIME[WQA], (rank, dim), STORAGE[WQA], rank * dim),
        WQA_SCALE: (RUNTIME[WQA_SCALE], (rank // 32, dim // 32),
                    STORAGE[WQA_SCALE], (rank // 32) * (dim // 32)),
        QNORM: (RUNTIME[QNORM], (rank,), STORAGE[QNORM], rank * 2),
        WQB: (RUNTIME[WQB], (q_rows, rank), STORAGE[WQB], q_rows * rank),
        WQB_SCALE: (RUNTIME[WQB_SCALE], (q_rows // 32, rank // 32),
                    STORAGE[WQB_SCALE], (q_rows // 32) * (rank // 32)),
        WPROJ: (RUNTIME[WPROJ], (heads, dim), STORAGE[WPROJ],
                heads * dim * 2),
    }


def _selected_snapshot(checkpoint, reference, shape):
    """Bind the fixed ten layer.20 tensors from headers and configs only."""
    shape = _shape(shape)
    root = Path(checkpoint).absolute()
    if not root.is_dir():
        raise ConsumptionError("argument", f"not a checkpoint directory: {root}")
    try:
        bounded._checked(inv.check_configs(root, reference))
        index_path = root / inv.INDEX_NAME
        with index_path.open(encoding="utf-8") as source:
            index = json.load(source,
                              object_pairs_hook=inv._reject_duplicates,
                              parse_constant=inv._reject_constant)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ConsumptionError("index_json", "weight_map must be an object")
        names = {bounded._basename(value) for value in weight_map.values()}
        names.update(bounded._basename(path.name) for path in root.iterdir()
                     if path.name.endswith(".safetensors"))
        shards = {name: inv.read_header(root / name) for name in sorted(names)}
        bounded._checked(inv.check_index(index_path, shards))
    except ConsumptionError:
        raise
    except inv.CheckError as error:
        raise ConsumptionError(error.code, error.detail) from None
    except inv.UsageError as error:
        raise ConsumptionError("argument", str(error)) from None
    except OSError as error:
        raise ConsumptionError("io", str(error)) from None
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise ConsumptionError("structure", str(error)) from None

    observed = {entry.name: (shard, entry)
                for shard in shards.values() for entry in shard.entries}
    layout = expected_layout(shape)
    expected, selected = {}, {}
    for name in TENSOR_ORDER:
        runtime, wanted_shape, storage, _ = layout[name]
        expected[name] = inv.Expected(
            name, wanted_shape, (storage,), runtime,
            "P0055 fixed layer.20 binding", None)
        if name in observed:
            selected[name] = observed[name]
    bounded._checked(inv.compare(expected, selected)[0])
    descriptors = {}
    for name in TENSOR_ORDER:
        shard, entry = selected[name]
        _, wanted_shape, storage, wanted_bytes = layout[name]
        if (entry.name != name or entry.dtype != storage
                or tuple(entry.shape) != wanted_shape
                or entry.end - entry.begin != wanted_bytes):
            raise ConsumptionError(
                "matrix", f"{name}: dtype, shape or byte length mismatch")
        descriptors[name] = base.TensorDescriptor(
            name, str(Path(shard.path).absolute()),
            shard.data_start + entry.begin, wanted_bytes, entry.dtype,
            tuple(entry.shape))
    return root, root.resolve().name, descriptors


def load_bindings(checkpoint, reference=None, shape=MODEL_SHAPE):
    """Read every fixed tensor once and validate its encoded payload domain."""
    shape = _shape(shape)
    reference = inv.DEFAULT_REFERENCE if reference is None else reference
    root, revision, descriptors = _selected_snapshot(checkpoint, reference, shape)
    tensors = {}
    for name in TENSOR_ORDER:
        descriptor = descriptors[name]
        data, read = base._read_interval(descriptor)
        if DTYPE_TOKEN[name] == "bf16":
            codes = base._codes_from_bytes(data, name)
            if len(codes) != base._product(descriptor.shape):
                raise ConsumptionError(
                    "row_layout", f"{name}: element count mismatch")
            _, widened_sha = base._widen_bf16(codes, name)
        else:
            codes = tuple(data)
            if len(codes) != base._product(descriptor.shape):
                raise ConsumptionError(
                    "row_layout", f"{name}: byte count mismatch")
            if (DTYPE_TOKEN[name] == "f8_e4m3"
                    and any(code in (0x7F, 0xFF) for code in codes)):
                raise ConsumptionError(
                    "payload", f"{name}: NaN weight code is not accepted")
            if DTYPE_TOKEN[name] == "f8_e8m0" and 0xFF in codes:
                raise ConsumptionError(
                    "payload", f"{name}: NaN scale code is not accepted")
            widened_sha = None
        tensors[name] = base.TensorBinding(
            descriptor.name, descriptor.path, descriptor.offset,
            descriptor.length, descriptor.dtype, descriptor.shape, codes,
            hashlib.sha256(data).hexdigest(), widened_sha, read)
    return base.Binding(root, revision, shape, tensors)


def input_tokens(steps, shape=MODEL_SHAPE):
    """The accepted deterministic finite BF16 sequence, one row per position."""
    dim, head, _, _, _ = _shape(shape)
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise ConsumptionError("argument", "steps must be a positive integer")
    return base.input_tokens(steps, (dim, head))


def _fp8_matrix(rows, columns, weight_codes, scale_codes):
    return ref_full_indexer.FP8Matrix(
        rows, columns, tuple(weight_codes), tuple(scale_codes))


def _row_params(binding):
    return ref_ratio1.Ratio1IndexKParams(
        tuple(binding.tensors[WKV].codes),
        tuple(binding.tensors[NORM].codes),
        tuple(binding.tensors[WK].codes),
        tuple(binding.tensors[KNORM].codes))


def _candidate_params(binding, shape):
    dim, _, index, rank, heads = _shape(shape)
    wq_b = _fp8_matrix(heads * index, rank,
                       binding.tensors[WQB].codes,
                       binding.tensors[WQB_SCALE].codes)
    return ref_full_indexer.FullIndexerParams(
        wq_b, tuple(binding.tensors[WPROJ].codes))


def _ratio1_row(token, position, params, shape, observe=True):
    dim, head, index, _, _ = _shape(shape)
    if tuple(shape) == MODEL_SHAPE:
        return ref_ratio1.trace_ratio1_index_k(
            tuple(token), position, params)
    return ref_ratio1._ratio1_index_k(
        tuple(token), position, params, dim=dim, head_dim=head,
        index_head_dim=index, observe=observe)


def _candidate(token, qr, position, history, params, shape, observe=True):
    dim, _, index, rank, heads = _shape(shape)
    if tuple(shape) == MODEL_SHAPE:
        return ref_candidate.trace_candidate_indexer(
            tuple(token), tuple(qr), position, history, params)
    return ref_candidate._candidate_indexer(
        tuple(token), tuple(qr), position, history, params, dim=dim,
        q_rank=rank, heads=heads, index_head_dim=index, observe=observe)


def _query(token, binding, shape, calls=None):
    dim, _, _, rank, _ = _shape(shape)
    try:
        wq_a = _fp8_matrix(rank, dim,
                           binding.tensors[WQA].codes,
                           binding.tensors[WQA_SCALE].codes)
        q_a = ref_fp8_linear.fp8_linear(tuple(token), wq_a)
        if calls is not None:
            calls["fp8_linear"] += 1
        if len(q_a) != rank:
            raise ValueError("wq_a projection width does not match R")
        qr = ref_mhc.rms_norm(tuple(q_a), tuple(binding.tensors[QNORM].codes))
        if calls is not None:
            calls["rms_norm"] += 1
        if len(qr) != rank:
            raise ValueError("q_norm output width does not match R")
    except ConsumptionError:
        raise
    except (TypeError, ValueError, ArithmeticError) as error:
        raise ConsumptionError("oracle", str(error)) from None
    return tuple(qr)


def _field_counts(shape, n):
    dim, head, index, rank, heads = _shape(shape)
    blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    return {
        "index_packed": index // 2, "index_scales": index // 32,
        "qr_bf16": rank, "history_packed": n * (index // 2),
        "history_scales": n * (index // 32),
        "selected": min(TOPK, n), "blocks": min(TOPK_BLOCKS, blocks),
        "row_projected_bf16": head, "row_latent_bf16": head,
        "row_index_projected_bf16": index,
        "row_index_normalized_bf16": index,
        "row_index_rotated_bf16": index,
        "q_projected_bf16": heads * index,
        "q_rotated_bf16": heads * index,
        "q_packed": heads * index // 2,
        "q_scales": heads * index // 32,
        "weights_projected_bf16": heads,
        "weights_scaled_bf16": heads,
        "score_bf16": n, "block_score_bf16": blocks,
    }


def _names(trace):
    return list(FORMAL_FIELDS) + (list(TRACE_FIELDS) if trace else [])


def oracle_steps(tokens, binding, steps, shape=MODEL_SHAPE):
    """One shared chain: row trace, actual qr and candidate trace per step."""
    shape = _shape(shape)
    dim, _, index, _, _ = shape
    if len(tokens) != steps or any(len(token) != dim for token in tokens):
        raise ConsumptionError(
            "input", "token shape differs from requested sequence")
    row_params = _row_params(binding)
    candidate_params = _candidate_params(binding, shape)
    history_packed, history_scales = [], []
    packed_stride, scale_stride = index // 2, index // 32
    calls = {"ratio1_trace": 0, "fp8_linear": 0, "rms_norm": 0,
             "candidate_trace": 0}
    records = []
    for position, token in enumerate(tokens):
        try:
            row_trace = _ratio1_row(token, position, row_params, shape)
            calls["ratio1_trace"] += 1
            row = row_trace.output
            if row.position != position:
                raise ValueError("row position does not match the step")
            if (len(row.packed) != packed_stride
                    or len(row.scales) != scale_stride):
                raise ValueError("formal row length does not match I")
            qr = _query(token, binding, shape, calls)
            history_packed.extend(row.packed)
            history_scales.extend(row.scales)
            visible = position + 1
            if (len(history_packed) != visible * packed_stride
                    or len(history_scales) != visible * scale_stride):
                raise ValueError("visible history length does not match p+1")
            history = ref_full_indexer.FullIndexerHistory(
                tuple(history_packed), tuple(history_scales))
            candidate_trace = _candidate(
                token, qr, position, history, candidate_params, shape)
            calls["candidate_trace"] += 1
            output = candidate_trace.output
            blocks = (visible + BLOCK_SIZE - 1) // BLOCK_SIZE
            if (output.pool.position != position
                    or output.pool.visible_rows != visible
                    or len(output.selected) != min(TOPK, visible)
                    or len(output.pool.blocks) != min(TOPK_BLOCKS, blocks)):
                raise ValueError("candidate selection or pool metadata mismatch")
            record = {
                "position": position, "row_position": row.position,
                "visible_rows": visible, "block_count": blocks,
                "index_packed": tuple(row.packed),
                "index_scales": tuple(row.scales),
                "qr_bf16": tuple(qr),
                "history_packed": tuple(history_packed),
                "history_scales": tuple(history_scales),
                "selected": tuple(output.selected),
                "blocks": tuple(output.pool.blocks),
            }
            for name, attribute in zip(ROW_TRACE_FIELDS, _ROW_TRACE_ATTRS):
                record[name] = tuple(getattr(row_trace, attribute))
            for name in CANDIDATE_TRACE_FIELDS:
                record[name] = tuple(getattr(candidate_trace, name))
            counts = _field_counts(shape, visible)
            for name in _names(True):
                if len(record[name]) != counts[name]:
                    raise ValueError(f"{name} length does not match its metadata")
            records.append(record)
        except ConsumptionError:
            raise
        except (TypeError, ValueError, ArithmeticError) as error:
            raise ConsumptionError(
                "oracle", f"position {position}: {error}") from None
    return {"steps": records, "calls": calls}


def build_request(binding, tokens, steps, trace, test_shape=False):
    dim, head, index, rank, heads = _shape(binding.shape)
    if trace not in (0, 1) or len(tokens) != steps:
        raise ConsumptionError("argument", "invalid request steps/trace")
    lines = [f"head op=run test={int(bool(test_shape))} d={dim} l={head} "
             f"i={index} r={rank} h={heads} steps={steps} trace={int(trace)} "
             f"layer={LAYER}"]
    for number, name in enumerate(TENSOR_ORDER):
        lines.append(
            f"file {number} {os.fsencode(binding.tensors[name].path).hex()}")
    for number, name in enumerate(TENSOR_ORDER):
        tensor = binding.tensors[name]
        lines.append(f"{SHORT[name]} {DTYPE_TOKEN[name]} {name} {number} "
                     f"{tensor.offset} {tensor.length}")
    for position, token in enumerate(tokens):
        if len(token) != dim:
            raise ConsumptionError("input", "token width differs from D")
        lines.append(f"input {position} "
                     + " ".join(f"{code:04x}" for code in token))
    return "\n".join(lines) + "\n"


def _decimal(text, name):
    if _DECIMAL.fullmatch(text) is None:
        raise ConsumptionError("protocol", f"{name} is not unsigned decimal")
    if len(text) > 1 and text[0] == "0":
        raise ConsumptionError("protocol", f"{name} is not canonical decimal")
    return int(text)


def _ordered_fields(tokens, names):
    if len(tokens) != len(names):
        raise ConsumptionError("protocol", "wrong response field count")
    values = {}
    for token, name in zip(tokens, names):
        prefix = name + "="
        if not token.startswith(prefix):
            raise ConsumptionError(
                "protocol", f"field order mismatch: expected {name}")
        values[name] = token[len(prefix):]
    return values


def _parse_segments(parts, names, counts):
    if len(parts) != len(names):
        raise ConsumptionError(
            "protocol", f"expected {len(names)} fields, got {len(parts)}")
    values = {}
    for segment, name in zip(parts, names):
        if segment.count("=") != 1:
            raise ConsumptionError("protocol", f"malformed field {segment!r}")
        key, encoded = segment.split("=", 1)
        if key != name:
            raise ConsumptionError(
                "protocol", f"field order mismatch: expected {name}, got {key}")
        values[name] = _decode(encoded, name, counts[name], FIELD_WIDTH[name])
    return values


def _decode(value, name, count, width):
    digits = width * 2
    if len(value) != count * digits or _HEX.fullmatch(value) is None:
        raise ConsumptionError(
            "protocol", f"{name}: wrong length or encoding")
    return tuple(int(value[index:index + digits], 16)
                 for index in range(0, len(value), digits))


def parse_response(text, binding, steps, trace, test_shape=False):
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    if not text.endswith("\n") or "\r" in text:
        raise ConsumptionError(
            "protocol", "response must be LF-terminated without CR")
    lines = text[:-1].split("\n")
    if any(line == "" for line in lines):
        raise ConsumptionError("protocol", "response contains an empty line")
    dim, head, index, rank, heads = _shape(binding.shape)
    if len(lines) != 11 + steps:
        raise ConsumptionError(
            "protocol", f"expected {11 + steps} response lines, got {len(lines)}")
    header = lines[0].split(" ")
    if len(header) != 12 or header[:2] != [PROTOCOL, "response"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = _ordered_fields(
        header[2:], ("op", "layer", "test", "d", "l", "i", "r", "h",
                     "steps", "trace"))
    if fields["op"] != "run" or fields["layer"] != str(LAYER):
        raise ConsumptionError("protocol", "response op or layer mismatch")
    if fields["test"] not in ("0", "1") or fields["trace"] not in ("0", "1"):
        raise ConsumptionError("protocol", "response test/trace must be 0 or 1")
    for name, wanted in (("test", int(bool(test_shape))), ("d", dim),
                         ("l", head), ("i", index), ("r", rank),
                         ("h", heads), ("steps", steps), ("trace", int(trace))):
        if _decimal(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"header {name} mismatch")
    for number, name in enumerate(TENSOR_ORDER):
        parts = lines[number + 1].split(" ")
        if len(parts) != 8 or parts[:2] != [PROTOCOL, "tensor"]:
            raise ConsumptionError(
                "protocol", f"tensor echo {name} malformed")
        echo = _ordered_fields(
            parts[2:], ("key", "name", "dtype", "file", "offset", "length"))
        tensor = binding.tensors[name]
        if (echo["key"] != SHORT[name] or echo["name"] != name
                or echo["dtype"] != DTYPE_TOKEN[name]
                or _decimal(echo["file"], "file") != number
                or _decimal(echo["offset"], "offset") != tensor.offset
                or _decimal(echo["length"], "length") != tensor.length):
            raise ConsumptionError(
                "protocol", f"{name}: tensor echo differs")
    results = []
    expected_names = _names(trace)
    for position in range(steps):
        parts = lines[11 + position].split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 5 or words[0] != PROTOCOL:
            raise ConsumptionError(
                "protocol", f"step {position}: malformed meta")
        prefixes = ("step=", "row_position=", "visible_rows=", "block_count=")
        meta = {}
        for token, prefix in zip(words[1:], prefixes):
            if not token.startswith(prefix):
                raise ConsumptionError(
                    "protocol", f"step {position}: expected {prefix}")
            meta[prefix[:-1]] = _decimal(token[len(prefix):], prefix[:-1])
        visible = position + 1
        blocks = (visible + BLOCK_SIZE - 1) // BLOCK_SIZE
        if (meta["step"] != position or meta["row_position"] != position
                or meta["visible_rows"] != visible
                or meta["block_count"] != blocks):
            raise ConsumptionError(
                "protocol", f"step {position}: progression mismatch")
        counts = _field_counts(binding.shape, visible)
        record = {"position": position, "row_position": meta["row_position"],
                  "visible_rows": visible, "block_count": blocks}
        record.update(_parse_segments(parts[1:], expected_names, counts))
        results.append(record)
    return results


def compare_steps(parsed, expected, trace, shape=MODEL_SHAPE):
    if len(parsed) != len(expected):
        raise ConsumptionError("protocol", "comparison step count mismatch")
    total, reports = 0, {}
    for got, want in zip(parsed, expected):
        for name in ("position", "row_position", "visible_rows", "block_count"):
            if got[name] != want[name]:
                raise ConsumptionError(
                    "mismatch", f"step {want['position']}.{name}: differs")
        stage = {}
        for name in _names(trace):
            stage[name] = base._compare_values(
                name, want[name], got[name], FIELD_WIDTH[name])
        total += sum(item["elements"] for item in stage.values())
        reports[str(want["position"])] = stage
    return total, reports


def _modules():
    if (globals().get("__spec__") is not _SELF_SPEC
            or globals().get("__loader__") is not _SELF_LOADER
            or Path(globals().get("__file__", "")).resolve() != _SELF_PATH):
        raise ConsumptionError(
            "identity", "tool module identity changed: loader/spec/file")
    if _SELF_SPEC is not None and (
            _SELF_SPEC.loader is not _SELF_LOADER
            or Path(_SELF_SPEC.origin).resolve() != _SELF_PATH):
        raise ConsumptionError(
            "identity", "tool module identity changed: spec")
    if (sys.modules.get(_BASE_NAME) is not base
            or base.__loader__ is not _BASE_LOADER
            or base.__spec__ is not _BASE_SPEC
            or _BASE_SPEC.loader is not _BASE_LOADER
            or Path(_BASE_SPEC.origin) != _BASE_PATH
            or Path(base.__file__) != _BASE_PATH):
        raise ConsumptionError("identity", "Compressor loader module identity changed")
    for name, (module, loader, spec) in _MODULE_OBJECTS.items():
        if (sys.modules.get(name) is not module
                or module.__loader__ is not loader
                or module.__spec__ is not spec):
            raise ConsumptionError("identity", f"loaded module changed: {name}")
    try:
        current = base._module_identities()
    except RuntimeError as error:
        raise ConsumptionError("identity", str(error)) from None
    if current != _BASE_MODULE_INITIAL:
        raise ConsumptionError("identity", "loaded source closure changed")
    current[_BASE_NAME] = {
        "origin": str(_BASE_PATH), "source_sha256": _BASE_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_compressor.py", "loader": "source-only"}
    current[__name__] = {
        "origin": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_candidate_indexer.py", "loader": "source-only"}
    return current


def _source_records():
    sources = base._source_records()
    seen = {record["path"] for record in sources}
    extras = ((_SELF_PATH, _SELF_SHA256,
               "tools/ckpt_candidate_indexer.py"),)
    extras += tuple(
        (path, _EXTRA_SOURCES_INITIAL[path], relative)
        for path, relative in zip(_EXTRA_SOURCES, _EXTRA_SOURCES_REL))
    for path, loaded, relative in extras:
        if not path.is_file():
            raise ConsumptionError(
                "io", f"required source file is missing: {relative}")
        if loaded is None:
            raise ConsumptionError(
                "identity", f"source appeared after import: {relative}")
        sha256 = base._file_sha256(path)
        if sha256 != loaded:
            raise ConsumptionError(
                "identity", f"source changed after import: {relative}")
        if str(path) not in seen:
            sources.append({"relative": relative, "path": str(path),
                            "sha256": sha256, "loaded_sha256": loaded})
            seen.add(str(path))
    return sources


def _identity(checkpoint, descriptors, executables, reference):
    return {"git": base._git_identity(checkpoint), "sources": _source_records(),
            "modules": _modules(), "callables": _callable_identity(),
            "self_code": _SELF_CODE,
            "binaries": [base._file_identity(path) for path in executables],
            "checkpoint": base._checkpoint_metadata(
                checkpoint, descriptors, reference)}


def _payload_digests(binding):
    return {name: binding.tensors[name].payload_sha256 for name in TENSOR_ORDER}


def _verify_payloads(binding, digests):
    for name in TENSOR_ORDER:
        _, read = base._read_interval(binding.tensors[name], f"{name} identity")
        if read["sha256"] != digests[name]:
            raise ConsumptionError(
                "identity", f"payload changed during the run: {name}")


def _hex_values(values, width):
    digits = width * 2
    return [f"{value:0{digits}x}" for value in values]


def _step_report(record):
    report = {name: record[name] for name in
              ("position", "row_position", "visible_rows", "block_count")}
    for name in _names(True):
        report[name] = _hex_values(record[name], FIELD_WIDTH[name])
    return report


def _binding_report(binding):
    report = {}
    for name in TENSOR_ORDER:
        tensor = binding.tensors[name]
        item = {"name": name, "path": tensor.path, "offset": tensor.offset,
                "length": tensor.length, "dtype": tensor.dtype,
                "shape": list(tensor.shape), "elements": len(tensor.codes),
                "payload": {"sha256": tensor.payload_sha256,
                            "storage": DTYPE_TOKEN[name]},
                "reads": [tensor.read]}
        if DTYPE_TOKEN[name] == "bf16":
            item["widening"] = {
                "fp32_sha256": tensor.widened_sha256, "pass": True,
                "element_rule": "BF16 code << 16, verified exact round trip"}
        report[SHORT[name]] = item
    return report


def _artifact_target(target, checkpoint):
    target = Path(target).absolute()
    if os.path.lexists(target):
        raise ConsumptionError(
            "argument", f"artifact target already exists: {target}")
    try:
        inside = target.resolve().is_relative_to(Path(checkpoint).resolve())
    except OSError as error:
        raise ConsumptionError(
            "io", f"cannot resolve artifact target: {error}") from None
    if inside:
        raise ConsumptionError("argument", "artifact target is inside checkpoint")
    return target


def _write_artifact(directory, name, data):
    path = directory / name
    with path.open("xb") as output:
        output.write(data)
    return {"path": str(path), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def _attach_request(process, request):
    encoded = request.encode("utf-8")
    process["request_utf8"] = request
    process["request_sha256"] = hashlib.sha256(encoded).hexdigest()
    process["request_bytes"] = len(encoded)
    return process


def _save_process(directory, number, trace, request, process):
    if directory is None or process is None:
        return []
    stem = f"exec{number}-trace{trace}"
    files = [_write_artifact(directory, f"{stem}.request.txt",
                             request.encode("utf-8"))]
    for name in ("stdout", "stderr"):
        try:
            raw = bytes.fromhex(process.get(name + "_bytes", ""))
        except ValueError:
            raw = b""
        files.append(_write_artifact(directory, f"{stem}.{name}.bin", raw))
    record = {key: process.get(key) for key in
              ("context", "argv", "status", "returncode", "completed",
               "failure", "request_sha256", "request_bytes", "environment")}
    payload = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    files.append(_write_artifact(directory, f"{stem}.process.json", payload))
    return files


def _check_clean(require_clean, identity, point):
    if require_clean and identity["git"]["dirty"]:
        raise ConsumptionError(
            "dirty", f"formal evidence {point} snapshot is dirty")


def run(checkpoint, executables, reference=None, *, steps=DEFAULT_STEPS,
        stage="formal", shape=MODEL_SHAPE, test_shape=False, executor_env=None,
        progress=None, artifacts=None):
    """Run the new layer.20 chain; only formal + clean can report formal_clean."""
    def note(phase, **detail):
        if progress is not None:
            progress(phase, detail)

    report = {"plan": PLAN, "pass": False, "requested_stage": stage,
              "test_shape": bool(test_shape), "steps": steps,
              "evidence_class": "none", "processes": [], "executors": [],
              "environment_contract": "ENV-A",
              "environment": {"platform": platform.platform(),
                              "machine": platform.machine(),
                              "python": platform.python_version(),
                              "byteorder": sys.byteorder}}
    current_stage = "arguments"
    artifact_directory = None
    artifact_files = []
    try:
        shape = _shape(shape)
        reference = inv.DEFAULT_REFERENCE if reference is None else reference
        if stage not in ("formal", "worktree"):
            raise ConsumptionError("argument", "stage must be formal or worktree")
        if test_shape and shape not in SMALL_SHAPES:
            raise ConsumptionError(
                "argument", "synthetic shape is outside the executor set")
        if test_shape and stage == "formal":
            raise ConsumptionError(
                "argument", "synthetic shape cannot be formal evidence")
        if not test_shape and shape != MODEL_SHAPE:
            raise ConsumptionError(
                "argument", "non-test evidence fixes the model shape")
        if (not isinstance(steps, int) or isinstance(steps, bool)
                or not MIN_STEPS <= steps <= MAX_STEPS):
            raise ConsumptionError(
                "argument",
                f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
        require_clean = stage == "formal"
        if isinstance(executables, (str, os.PathLike)):
            executables = [executables]
        executables = [Path(path).absolute() for path in executables]
        if not executables or any(not path.is_file() for path in executables):
            raise ConsumptionError(
                "io", "at least one existing executor is required")
        envs = {str(Path(path).absolute()): dict(value)
                for path, value in (executor_env or {}).items()}
        if artifacts is not None:
            artifact_directory = _artifact_target(artifacts, checkpoint)
            try:
                artifact_directory.mkdir(exist_ok=False)
            except FileExistsError:
                raise ConsumptionError(
                    "argument",
                    f"artifact target already exists: {artifact_directory}") from None
            except OSError as error:
                raise ConsumptionError(
                    "io", f"cannot create artifact target: {error}") from None
            report["artifacts"] = {"directory": str(artifact_directory)}
        tokens = input_tokens(steps, shape)
        for position, token in enumerate(tokens):
            base._widen_bf16(token, f"input[{position}]")
        note("arguments", shape=list(shape), steps=steps,
             executors=len(executables))

        current_stage = "identity_initial"
        root, revision, descriptors = _selected_snapshot(
            checkpoint, reference, shape)
        initial = _identity(root, descriptors, executables, reference)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        base._check_clean(require_clean, initial, "initial")
        note("identity_initial", dirty=initial["git"]["dirty"])

        current_stage = "binding"
        binding = load_bindings(checkpoint, reference, shape)
        if binding.root != root or binding.revision != revision:
            raise ConsumptionError("identity", "binding snapshot changed")
        descriptors = {name: base.TensorDescriptor(
            tensor.name, tensor.path, tensor.offset, tensor.length,
            tensor.dtype, tensor.shape)
            for name, tensor in binding.tensors.items()}
        report.update(
            checkpoint=str(binding.root), revision=binding.revision,
            layer=LAYER,
            shape={"dim": shape[0], "head_dim": shape[1],
                   "index_head_dim": shape[2], "q_rank": shape[3],
                   "heads": shape[4]})
        report["binding"] = _binding_report(binding)
        note("binding", tensors=len(TENSOR_ORDER))
        report["input_recipe"] = {
            "source": "ckpt_compressor.input_tokens accepted deterministic BF16 recipe",
            "semantics": "artificial finite BF16 token activations; every step x "
                         "feeds its own row, qr and candidate retrieval",
        }
        report["inputs"] = [
            {"position": position, "elements": shape[0],
             "codes": [f"{code:04x}" for code in token],
             "sha256": base._bits_sha(token, 2)}
            for position, token in enumerate(tokens)]
        digests = _payload_digests(binding)

        current_stage = "identity_start"
        start = _identity(root, descriptors, executables, reference)
        if start != initial:
            raise ConsumptionError("identity", "binding identity changed")
        base._check_clean(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        current_stage = "oracle_before"
        base._boundary(
            report, start,
            _identity(root, descriptors, executables, reference),
            "oracle_before")
        current_stage = "oracle"
        expected = oracle_steps(tokens, binding, steps, shape)
        report["oracle"] = {
            "source": "ref/ratio1_index_k.py::trace_ratio1_index_k + "
                      "ref/fp8_linear.py::fp8_linear + ref/mhc.py::rms_norm + "
                      "ref/candidate_indexer.py::trace_candidate_indexer",
            "steps": steps,
            "chain_calls": dict(expected["calls"]),
            "reuse": "one fresh per-step row+qr+candidate chain shared by "
                     "ordinary/trace and every executor",
            "records": [_step_report(record) for record in expected["steps"]],
        }
        current_stage = "oracle_after"
        base._boundary(
            report, start,
            _identity(root, descriptors, executables, reference),
            "oracle_after")
        _verify_payloads(binding, digests)
        note("oracle_done", steps=steps)

        total = 0
        for number, executable in enumerate(executables):
            record = {"path": str(executable),
                      "sha256": base._file_sha256(executable),
                      "modes": [], "pass": False}
            report["executors"].append(record)
            for trace in (0, 1):
                current_stage = f"executor_before:{executable}:trace={trace}"
                base._boundary(
                    report, start,
                    _identity(root, descriptors, executables, reference),
                    current_stage)
                _verify_payloads(binding, digests)
                request = build_request(
                    binding, tokens, steps, trace, test_shape)
                current_stage = f"execute:{executable}:trace={trace}"
                try:
                    process = base._execute(
                        executable, request, current_stage,
                        envs.get(str(executable)))
                except EvidenceError as error:
                    failed = error.report.get("process") if error.report else None
                    if failed is not None:
                        _attach_request(failed, request)
                        report["processes"].append(failed)
                        try:
                            artifact_files.extend(_save_process(
                                artifact_directory, number, trace, request,
                                failed))
                        except OSError:
                            pass
                    raise
                _attach_request(process, request)
                report["processes"].append(process)
                artifact_files.extend(_save_process(
                    artifact_directory, number, trace, request, process))
                mode = {"trace": trace, "process": process, "pass": False}
                record["modes"].append(mode)
                current_stage = f"compare:{executable}:trace={trace}"
                parsed = parse_response(
                    process["stdout"], binding, steps, trace, test_shape)
                comparisons, fields = compare_steps(
                    parsed, expected["steps"], trace, shape)
                total += comparisons
                mode.update(
                    {"comparisons": comparisons, "fields": fields,
                     "pass": True})
                current_stage = f"executor_after:{executable}:trace={trace}"
                base._boundary(
                    report, start,
                    _identity(root, descriptors, executables, reference),
                    current_stage)
                _verify_payloads(binding, digests)
                note("executor", path=str(executable), trace=trace,
                     comparisons=comparisons)
            record["pass"] = True

        current_stage = "identity_end"
        end = _identity(root, descriptors, executables, reference)
        base._check_clean(require_clean, end, "end")
        if start != end:
            raise ConsumptionError("identity", "identity drift at end")
        report["evidence_window"].update(end=end, stable=True)
        if artifact_directory is not None:
            report["artifacts"].update(
                files=artifact_files, raw="request/stdout/stderr/process records")
        report.update(
            {"pass": True, **start["git"], "payload_digests": digests,
             "comparisons": {"total": total},
             "evidence_class": base._evidence_class(stage, test_shape)})
        note("done", comparisons=total,
             evidence_class=report["evidence_class"])
        _callable_identity()
        return report
    except ConsumptionError as error:
        if artifact_directory is not None and "artifacts" in report:
            report["artifacts"].update(
                files=artifact_files, raw="request/stdout/stderr/process records")
        raise EvidenceError(
            error.code, error.detail,
            base._failure_report(report, error, current_stage)) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        if artifact_directory is not None and "artifacts" in report:
            report["artifacts"].update(
                files=artifact_files, raw="request/stdout/stderr/process records")
        raise EvidenceError(
            wrapped.code, wrapped.detail,
            base._failure_report(report, wrapped, current_stage)) from None


_CALLABLE_TARGETS = (
    ("ref.ratio1_index_k.trace_ratio1_index_k", ref_ratio1,
     "trace_ratio1_index_k"),
    ("ref.ratio1_index_k._ratio1_index_k", ref_ratio1, "_ratio1_index_k"),
    ("ref.candidate_indexer.trace_candidate_indexer", ref_candidate,
     "trace_candidate_indexer"),
    ("ref.candidate_indexer._candidate_indexer", ref_candidate,
     "_candidate_indexer"),
    ("ref.fp8_linear.fp8_linear", ref_fp8_linear, "fp8_linear"),
    ("ref.mhc.rms_norm", ref_mhc, "rms_norm"),
    ("_ratio1_row", None, "_ratio1_row"),
    ("_candidate", None, "_candidate"),
    ("_query", None, "_query"),
)


def _callable_get(module, name):
    return globals()[name] if module is None else getattr(module, name)


def _callable_state(targets):
    state = {}
    for label, module, name in targets:
        function = _callable_get(module, name)
        code = getattr(function, "__code__", None)
        if not callable(function) or code is None:
            raise ConsumptionError(
                "identity", f"required callable is missing: {label}")
        defaults = (None if function.__defaults__ is None
                    else tuple(function.__defaults__))
        kwdefaults = (None if function.__kwdefaults__ is None
                      else dict(function.__kwdefaults__))
        state[label] = (function, code, defaults, kwdefaults)
    return state


def _callable_identity():
    current = _callable_state(_CALLABLE_TARGETS)
    if set(current) != set(_CALLABLE_INITIAL):
        raise ConsumptionError("identity", "called function set changed")
    for label, value in current.items():
        initial = _CALLABLE_INITIAL[label]
        if (value[0] is not initial[0] or value[1] is not initial[1]
                or value[2] != initial[2] or value[3] != initial[3]):
            raise ConsumptionError(
                "identity", f"called function identity changed: {label}")
    report = {}
    for label, module, name in _CALLABLE_TARGETS:
        function = _callable_get(module, name)
        code = function.__code__
        report[label] = {
            "module": __name__ if module is None else getattr(module, "__name__", label),
            "qualname": function.__qualname__,
            "firstlineno": code.co_firstlineno,
            "argcount": code.co_argcount,
            "code_sha256": hashlib.sha256(code.co_code).hexdigest(),
        }
    return report


_CALLABLE_INITIAL = _callable_state(_CALLABLE_TARGETS)


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0055 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], required=True,
                        type=Path)
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help=f"sequence length in [{MIN_STEPS}, {MAX_STEPS}]")
    parser.add_argument("--artifacts", type=Path, default=None,
                        help="new directory for raw per-process evidence")
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = base._validate_report_target(args.checkpoint, args.json_path)
        report = run(args.checkpoint, args.exe, args.reference,
                     steps=args.steps, stage="formal",
                     artifacts=args.artifacts, progress=_progress)
        report["command"] = [sys.executable, *sys.argv]
        base._write_report(target, report)
    except ConsumptionError as error:
        report = (error.report
                  if isinstance(error, EvidenceError) and error.report else {
                      "plan": PLAN, "pass": False, "evidence_class": "none",
                      "failure": {"code": error.code, "detail": error.detail,
                                  "stage": "main"}})
        report["evidence_class"] = "none"
        report["command"] = [sys.executable, *sys.argv]
        if target is not None:
            try:
                base._write_report(target, report)
            except OSError as failure:
                print(f"RESULT FAIL {error}; report: {failure}", file=sys.stderr)
                return 2
        print(f"RESULT FAIL {error}", file=sys.stderr)
        return 2 if error.code in ("argument", "io", "dirty", "identity") else 1
    except OSError as error:
        failure = {"plan": PLAN, "pass": False, "evidence_class": "none",
                   "failure": {"code": "io", "detail": str(error),
                               "stage": "main"},
                   "command": [sys.executable, *sys.argv]}
        if target is not None:
            try:
                base._write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {error}", file=sys.stderr)
        return 2
    print(f"P0055 layer.{LAYER}: {len(TENSOR_ORDER)} tensors; "
          f"{len(report['executors'])} executor(s); steps={report['steps']}; "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


def _code_children(code):
    return {item.co_name: item for item in code.co_consts
            if isinstance(item, types.CodeType)}


def _self_source_check():
    """Prove the executing top-level code matches the current tool source."""
    source = _SELF_PATH.read_bytes()
    if hashlib.sha256(source).hexdigest() != _SELF_SHA256:
        raise RuntimeError("tool source changed before the execution self-check")
    functions, classes = {}, {}
    for name, value in globals().items():
        if isinstance(value, types.FunctionType) and value.__module__ == __name__:
            functions[name] = value
        elif (isinstance(value, type)
              and getattr(value, "__module__", None) == __name__):
            classes[name] = value
    if not functions:
        raise RuntimeError("tool self-check found no executing functions")
    filename = next(iter(functions.values())).__code__.co_filename
    compiled = compile(source, filename, "exec", dont_inherit=True)
    top = _code_children(compiled)
    for name, function in functions.items():
        expected = top.get(name)
        if (expected is None
                or function.__code__ != expected):
            raise RuntimeError(
                f"executing function does not match its source: {name}")
    for name, klass in classes.items():
        class_code = top.get(name)
        if class_code is None:
            raise RuntimeError(
                f"executing class does not match its source: {name}")
        methods = _code_children(class_code)
        for member_name, member in vars(klass).items():
            if not isinstance(member, types.FunctionType):
                continue
            expected = methods.get(member_name)
            if (expected is None
                    or member.__code__ != expected):
                raise RuntimeError(
                    f"executing method does not match its source: "
                    f"{name}.{member_name}")
    return {"path": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
            "functions": len(functions), "classes": len(classes),
            "code_matches_source": True}


_SELF_CODE = _self_source_check()


if __name__ == "__main__":
    sys.exit(main())
