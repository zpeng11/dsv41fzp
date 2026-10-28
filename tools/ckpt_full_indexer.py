#!/usr/bin/env python3
"""P0051 layer.2 Full indexer checkpoint binding and end-to-end parity.

One artificial finite BF16 sequence is driven from the empty Compressor state.
Every completed group's actual latent enters compressed-KV and its actual index
row is appended to the history.  Only the final position is retrieved: the same
input token feeds the formal `fp8_linear(wq_a)` + `rms_norm(q_norm)` query path
and the new explicit-history Full indexer.  The single new composition reference
is reused by the ordinary/trace executor modes and every `--exe`.

The accepted P0050 loader and reference primitives are reused, not extended.
`stage="formal"` requires a clean checkout and a stable identity window; the
internal `stage="worktree"` mode is explicitly non-formal.  Exit: 0 pass,
1 validation or parity failure, 2 argument, I/O, dirty, or identity failure;
never skip.
"""

import argparse
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_CKV_NAME = "tools.ckpt_compressed_kv"
_CKV_PATH = ROOT / "tools/ckpt_compressed_kv.py"
_CKV_SOURCE = _CKV_PATH.read_bytes()
_CKV_SHA256 = hashlib.sha256(_CKV_SOURCE).hexdigest()
if _CKV_NAME in sys.modules:
    raise RuntimeError(f"required loader was loaded before this tool: {_CKV_NAME}")


class _CkvSourceLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if hashlib.sha256(_CKV_PATH.read_bytes()).hexdigest() != _CKV_SHA256:
            raise RuntimeError("compressed-KV loader source changed before execution")
        module.__file__ = str(_CKV_PATH)
        exec(compile(_CKV_SOURCE, str(_CKV_PATH), "exec", dont_inherit=True), module.__dict__)


_CKV_LOADER = _CkvSourceLoader()
_CKV_SPEC = importlib.machinery.ModuleSpec(_CKV_NAME, _CKV_LOADER, origin=str(_CKV_PATH))
ckv = importlib.util.module_from_spec(_CKV_SPEC)
sys.modules[_CKV_NAME] = ckv
try:
    _CKV_LOADER.exec_module(ckv)
    if hashlib.sha256(_CKV_PATH.read_bytes()).hexdigest() != _CKV_SHA256:
        raise RuntimeError("compressed-KV loader source changed during bootstrap")
except BaseException:
    sys.modules.pop(_CKV_NAME, None)
    raise

base = ckv.base
sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    import ref.fp8_linear as ref_fp8_linear  # noqa: E402
    import ref.full_indexer as ref_full_indexer  # noqa: E402
    import ref.mhc as ref_mhc  # noqa: E402
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)

ref_compressor = base.ref_compressor
ref_compressed_kv = ckv.ref_compressed_kv

_REQUIRED_MODULES = (
    "ref.full_indexer", "ref.fp8_linear", "ref.mhc", "ref.compressor",
    "ref.compressed_kv", "ref.dequant")
_MISSING_MODULES = [name for name in _REQUIRED_MODULES if name not in sys.modules]
if _MISSING_MODULES:
    raise RuntimeError(f"required reference modules were not imported: {_MISSING_MODULES}")

_MODULE_INITIAL = ckv._module_identities()
_MODULE_OBJECTS = {
    name: (sys.modules[name], sys.modules[name].__loader__, sys.modules[name].__spec__)
    for name in _MODULE_INITIAL
}

ConsumptionError = ckv.ConsumptionError
EvidenceError = ckv.EvidenceError
inv = base.inv
bounded = ckv.bounded
PLAN = "P0051"
LAYER = 2
MODEL_SHAPE = (5120, 512, 128, 1280, 32)  # (D, L, I, R, H)
SMALL_SHAPES = ((32, 96, 64, 32, 2), (32, 128, 96, 32, 2))
PROTOCOL = "full-indexer-ckpt-v1"
DEFAULT_STEPS = 5
MIN_STEPS, MAX_STEPS = 5, 63

WKV = "layers.2.attn.compressor.wkv.weight"
WGATE = "layers.2.attn.compressor.wgate.weight"
NORM = "layers.2.attn.compressor.norm.weight"
WK = "layers.2.attn.indexer.wk.weight"
KNORM = "layers.2.attn.indexer.k_norm.weight"
WQA = "layers.2.attn.wq_a.weight"
WQA_SCALE = "layers.2.attn.wq_a.scale"
QNORM = "layers.2.attn.q_norm.weight"
WQB = "layers.2.attn.indexer.wq_b.weight"
WQB_SCALE = "layers.2.attn.indexer.wq_b.scale"
WPROJ = "layers.2.attn.indexer.weights_proj.weight"
TENSOR_ORDER = (WKV, WGATE, NORM, WK, KNORM, WQA, WQA_SCALE, QNORM,
                WQB, WQB_SCALE, WPROJ)
SHORT = {WKV: "wkv", WGATE: "wgate", NORM: "norm", WK: "wk", KNORM: "knorm",
         WQA: "wqa_weight", WQA_SCALE: "wqa_scale", QNORM: "qnorm",
         WQB: "wqb_weight", WQB_SCALE: "wqb_scale", WPROJ: "wproj"}
DTYPE_TOKEN = {WKV: "bf16", WGATE: "bf16", NORM: "bf16", WK: "bf16",
               KNORM: "bf16", WQA: "f8_e4m3", WQA_SCALE: "f8_e8m0",
               QNORM: "bf16", WQB: "f8_e4m3", WQB_SCALE: "f8_e8m0",
               WPROJ: "bf16"}
STORAGE = {WKV: "BF16", WGATE: "BF16", NORM: "BF16", WK: "BF16",
           KNORM: "BF16", WQA: "F8_E4M3", WQA_SCALE: "F8_E8M0",
           QNORM: "BF16", WQB: "F8_E4M3", WQB_SCALE: "F8_E8M0",
           WPROJ: "BF16"}
RUNTIME = {WKV: "float32", WGATE: "float32", NORM: "bfloat16", WK: "bfloat16",
           KNORM: "bfloat16", WQA: "float8_e4m3fn", WQA_SCALE: "float8_e8m0fnu",
           QNORM: "bfloat16", WQB: "float8_e4m3fn",
           WQB_SCALE: "float8_e8m0fnu", WPROJ: "bfloat16"}
TRACE_FIELDS = ("q_projected_bf16", "q_rotated_bf16", "q_packed", "q_scales",
                "weights_projected_bf16", "weights_scaled_bf16", "score_bf16")
TRACE_WIDTH = {"q_projected_bf16": 2, "q_rotated_bf16": 2, "q_packed": 1,
               "q_scales": 1, "weights_projected_bf16": 2,
               "weights_scaled_bf16": 2, "score_bf16": 2}
QUERY_WIDTH = {"qr_bf16": 2, "history_packed": 1, "history_scales": 1,
               "selected": 4, **TRACE_WIDTH}
STEP_WIDTH = {"pending_kv": 4, "pending_score": 4, "latent": 2,
              "main_packed": 1, "main_scales": 1, "index_packed": 1,
              "index_scales": 1}
_ROW_FIELDS = ("main_packed", "main_scales", "index_packed", "index_scales")

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_EXECUTOR_REL = "tests/attn/full_indexer_ckpt_exec.cpp"
_EXECUTOR_PATH = ROOT / _EXECUTOR_REL
_EXECUTOR_INITIAL = (hashlib.sha256(_EXECUTOR_PATH.read_bytes()).hexdigest()
                     if _EXECUTOR_PATH.is_file() else None)


def _shape(shape):
    try:
        dimensions = tuple(shape)
    except TypeError as error:
        raise ConsumptionError("argument", "shape must contain D, L, I, R, H") from error
    if len(dimensions) != 5:
        raise ConsumptionError("argument", "shape must contain D, L, I, R, H")
    for name, value in zip(("D", "L", "I", "R", "H"), dimensions):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConsumptionError("argument", f"{name} must be a positive integer")
    dim, head, index, rank, heads = dimensions
    if dim % 32 or rank % 32:
        raise ConsumptionError("argument", "D and R must be multiples of 32")
    if head < 64 or head % 16:
        raise ConsumptionError("argument", "L must be at least 64 and a multiple of 16")
    if index < 64 or index % 32:
        raise ConsumptionError("argument", "I must be at least 64 and a multiple of 32")
    if (heads * index) % 32:
        raise ConsumptionError("argument", "H*I must be a multiple of 32")
    return dim, head, index, rank, heads


def expected_layout(shape=MODEL_SHAPE):
    """Return {tensor name: (runtime, shape, storage, bytes)} in fixed order."""
    dim, head, index, rank, heads = _shape(shape)
    q_rows = heads * index
    return {
        WKV: (RUNTIME[WKV], (head, dim), STORAGE[WKV], head * dim * 2),
        WGATE: (RUNTIME[WGATE], (head, dim), STORAGE[WGATE], head * dim * 2),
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
        WPROJ: (RUNTIME[WPROJ], (heads, dim), STORAGE[WPROJ], heads * dim * 2),
    }


def _json_load(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source, object_pairs_hook=inv._reject_duplicates,
                         parse_constant=inv._reject_constant)


def _selected_snapshot(checkpoint, reference, shape):
    """Bind the fixed 11 layer.2 tensors; only headers and configs are read."""
    dim, head, index, _, _ = _shape(shape)
    root, revision, descriptors = ckv._selected_snapshot(
        checkpoint, reference, (dim, head, index))
    try:
        index_entry = _json_load(root / inv.INDEX_NAME)
        weight_map = index_entry.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ConsumptionError("index_json", "weight_map must be an object")
        layout = expected_layout(shape)
        headers = {}

        def shard_header(name):
            if name not in headers:
                headers[name] = inv.read_header(root / bounded._basename(name))
            return headers[name]

        for name in (WQA, WQA_SCALE, QNORM, WQB, WQB_SCALE, WPROJ):
            shard_name = weight_map.get(name)
            if shard_name is None:
                raise ConsumptionError("matrix", f"missing {name}")
            shard = shard_header(shard_name)
            entries = [entry for entry in shard.entries if entry.name == name]
            if len(entries) != 1:
                raise ConsumptionError("matrix", f"missing unique {name}")
            entry = entries[0]
            runtime, wanted_shape, storage, wanted_bytes = layout[name]
            expected = inv.Expected(name, wanted_shape, (storage,), runtime,
                                    "P0051 fixed layer.2 binding", None)
            bounded._checked(inv.compare({name: expected}, {name: (shard, entry)})[0])
            if (entry.dtype != storage or tuple(entry.shape) != wanted_shape
                    or entry.end - entry.begin != wanted_bytes):
                raise ConsumptionError("matrix", f"{name}: dtype, shape or byte length mismatch")
            descriptors[name] = ckv.TensorDescriptor(
                name, str(Path(shard.path).absolute()),
                shard.data_start + entry.begin, wanted_bytes, entry.dtype,
                tuple(entry.shape))
    except ConsumptionError:
        raise
    except inv.CheckError as error:
        raise ConsumptionError(error.code, error.detail) from None
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ConsumptionError("structure", str(error)) from None
    return root, revision, descriptors


def load_bindings(checkpoint, reference=inv.DEFAULT_REFERENCE, shape=MODEL_SHAPE):
    """Read every fixed tensor once and validate its encoded payload domain."""
    shape = _shape(shape)
    root, revision, descriptors = _selected_snapshot(checkpoint, reference, shape)
    tensors = {}
    for name in TENSOR_ORDER:
        descriptor = descriptors[name]
        data, read = base._read_interval(descriptor)
        if DTYPE_TOKEN[name] == "bf16":
            codes = base._codes_from_bytes(data, name)
            if len(codes) != base._product(descriptor.shape):
                raise ConsumptionError("row_layout", f"{name}: element count mismatch")
            _, widened = base._widen_bf16(codes, name)
            widened_sha = widened
        else:
            codes = tuple(data)
            if len(codes) != base._product(descriptor.shape):
                raise ConsumptionError("row_layout", f"{name}: byte count mismatch")
            if DTYPE_TOKEN[name] == "f8_e4m3" and any(code in (0x7F, 0xFF) for code in codes):
                raise ConsumptionError("payload", f"{name}: NaN weight code is not accepted")
            if DTYPE_TOKEN[name] == "f8_e8m0" and 0xFF in codes:
                raise ConsumptionError("payload", f"{name}: NaN scale code is not accepted")
            widened_sha = None
        tensors[name] = ckv.TensorBinding(
            descriptor.name, descriptor.path, descriptor.offset, descriptor.length,
            descriptor.dtype, descriptor.shape, codes,
            hashlib.sha256(data).hexdigest(), widened_sha, read)
    return ckv.Binding(root, revision, shape, tensors)


def input_tokens(steps, shape=MODEL_SHAPE):
    """The accepted P0050 deterministic finite BF16 sequence, one row per position."""
    dim, head, _, _, _ = _shape(shape)
    return base.input_tokens(steps, (dim, head))


def initial_state(shape=MODEL_SHAPE):
    _, head, _, _, _ = _shape(shape)
    return 0, (0,) * head, (0,) * head


def _fp8_matrix(n, k, weight_codes, scale_codes):
    return ref_full_indexer.FP8Matrix(n, k, tuple(weight_codes), tuple(scale_codes))


def _query_reference(token, position, binding, history_packed, history_scales, shape):
    dim, head, index, rank, heads = _shape(shape)
    try:
        wq_a = _fp8_matrix(rank, dim,
                           binding.tensors[WQA].codes, binding.tensors[WQA_SCALE].codes)
        q_a = ref_fp8_linear.fp8_linear(tuple(token), wq_a)
        if len(q_a) != rank:
            raise ValueError("wq_a projection width does not match R")
        qr = ref_mhc.rms_norm(tuple(q_a), tuple(binding.tensors[QNORM].codes))
        if len(qr) != rank:
            raise ValueError("q_norm output width does not match R")
        wq_b = _fp8_matrix(heads * index, rank,
                           binding.tensors[WQB].codes, binding.tensors[WQB_SCALE].codes)
        params = ref_full_indexer.FullIndexerParams(
            wq_b, tuple(binding.tensors[WPROJ].codes))
        history = ref_full_indexer.FullIndexerHistory(
            tuple(history_packed), tuple(history_scales))
        if tuple(shape) == MODEL_SHAPE:
            trace = ref_full_indexer.trace_full_indexer(
                tuple(token), tuple(qr), position, history, params)
        else:
            trace = ref_full_indexer._full_indexer(
                tuple(token), tuple(qr), position, history, params,
                dim=dim, q_rank=rank, heads=heads, index_head_dim=index, observe=True)
    except (TypeError, ValueError, ArithmeticError) as error:
        raise ConsumptionError("oracle", f"query position {position}: {error}") from None
    record = {"position": position, "rows": len(history_packed) // (index // 2),
              "n": len(trace.output), "qr_bf16": tuple(qr),
              "history_packed": tuple(history_packed),
              "history_scales": tuple(history_scales),
              "selected": tuple(trace.output)}
    for name in TRACE_FIELDS:
        record[name] = tuple(getattr(trace, name))
    return record


def oracle_steps(tokens, binding, steps, shape=MODEL_SHAPE):
    """One shared composition: actual upstream state/latent/rows plus the final query."""
    dim, head, index, _, _ = _shape(shape)
    if len(tokens) != steps or any(len(token) != dim for token in tokens):
        raise ConsumptionError("input", "token shape differs from requested sequence")
    compressor_params = ref_compressor.CompressorParams(
        binding.tensors[WKV].codes, binding.tensors[WGATE].codes,
        binding.tensors[NORM].codes)
    compressed_params = ref_compressed_kv.CompressedKvParams(
        binding.tensors[WK].codes, binding.tensors[KNORM].codes)
    state = ref_compressor.CompressorState(*initial_state(shape))
    packed_stride = index // 2
    scale_stride = index // 32
    history_packed, history_scales = [], []
    records = []
    for position, token in enumerate(tokens):
        try:
            if tuple(shape) == MODEL_SHAPE:
                step = ref_compressor.compressor_step(
                    token, position, state, compressor_params)
            else:
                step = ref_compressor._compressor_step(
                    token, position, state, compressor_params,
                    dim=dim, head_dim=head)
            state = step.state
            completed = step.latent_bf16 is not None
            if state.next_position != position + 1 or completed != bool(position % 2):
                raise ConsumptionError("oracle", "Compressor completion/state mismatch")
            record = {"position": position, "next": state.next_position,
                      "completed": completed, "rows": (position + 1) // 2,
                      "pending_kv": tuple(state.pending_kv_bits),
                      "pending_score": tuple(state.pending_score_bits)}
            if completed:
                if tuple(shape) == MODEL_SHAPE:
                    output = ref_compressed_kv.compressed_kv(
                        step.latent_bf16, position, compressed_params)
                else:
                    output = ref_compressed_kv._compressed_kv(
                        step.latent_bf16, position, compressed_params,
                        head_dim=head, index_head_dim=index)
                if (output.location.group_start_position != position - 1
                        or output.location.cache_slot != position // 2):
                    raise ConsumptionError("oracle", "completed group location mismatch")
                if output.location.cache_slot != len(history_packed) // packed_stride:
                    raise ConsumptionError("oracle", "completed group slot is not contiguous")
                record.update(
                    latent=tuple(step.latent_bf16),
                    start=output.location.group_start_position,
                    slot=output.location.cache_slot,
                    main_packed=tuple(output.main_packed),
                    main_scales=tuple(output.main_scales),
                    index_packed=tuple(output.index_packed),
                    index_scales=tuple(output.index_scales))
                history_packed.extend(output.index_packed)
                history_scales.extend(output.index_scales)
            if (len(history_packed) != record["rows"] * packed_stride
                    or len(history_scales) != record["rows"] * scale_stride):
                raise ConsumptionError("oracle", "visible history length mismatch")
            records.append(record)
        except ConsumptionError:
            raise
        except (TypeError, ValueError, ArithmeticError) as error:
            raise ConsumptionError("oracle", f"position {position}: {error}") from None
    query = _query_reference(tokens[-1], steps - 1, binding,
                             tuple(history_packed), tuple(history_scales), shape)
    if query["rows"] != records[-1]["rows"] or query["n"] != min(512, records[-1]["rows"]):
        raise ConsumptionError("oracle", "final query rows or selected length mismatch")
    return {"upstream": records, "query": query}


def build_request(binding, tokens, steps, trace, test_shape=False):
    dim, head, index, rank, heads = _shape(binding.shape)
    if trace not in (0, 1) or len(tokens) != steps or not MIN_STEPS <= steps <= MAX_STEPS:
        raise ConsumptionError("argument", "invalid request steps/trace")
    lines = [f"head op=run test={int(bool(test_shape))} d={dim} l={head} i={index} "
             f"r={rank} h={heads} steps={steps} trace={int(trace)} layer={LAYER}"]
    for number, name in enumerate(TENSOR_ORDER):
        lines.append(f"file {number} {os.fsencode(binding.tensors[name].path).hex()}")
    for number, name in enumerate(TENSOR_ORDER):
        tensor = binding.tensors[name]
        lines.append(f"{SHORT[name]} {DTYPE_TOKEN[name]} {name} {number} "
                     f"{tensor.offset} {tensor.length}")
    for position, token in enumerate(tokens):
        if len(token) != dim:
            raise ConsumptionError("input", "token width differs from D")
        lines.append(f"input {position} " + " ".join(f"{code:04x}" for code in token))
    return "\n".join(lines) + "\n"


def _integer(text, name):
    if re.fullmatch(r"[0-9]+", text) is None:
        raise ConsumptionError("protocol", f"{name} is not unsigned decimal")
    return int(text)


def _field_counts(shape):
    _, head, index, rank, heads = _shape(shape)
    return {"pending_kv": head, "pending_score": head, "latent": head,
            "main_packed": head // 2, "main_scales": head // 16,
            "index_packed": index // 2, "index_scales": index // 32,
            "qr_bf16": rank, "q_projected_bf16": heads * index,
            "q_rotated_bf16": heads * index, "q_packed": heads * index // 2,
            "q_scales": heads * index // 32,
            "weights_projected_bf16": heads, "weights_scaled_bf16": heads}


def parse_response(text, binding, steps, trace, test_shape=False):
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    dim, head, index, rank, heads = _shape(binding.shape)
    lines = text.splitlines()
    if len(lines) != 13 + steps:
        raise ConsumptionError(
            "protocol", f"expected {13 + steps} response lines, got {len(lines)}")
    header = lines[0].split(" ")
    if len(header) != 11 or header[:2] != [PROTOCOL, "request"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = base._pairs(header[2:], {"layer", "test", "d", "l", "i", "r", "h",
                                      "steps", "trace"})
    for name, wanted in (("layer", LAYER), ("test", int(bool(test_shape))),
                         ("d", dim), ("l", head), ("i", index), ("r", rank),
                         ("h", heads), ("steps", steps), ("trace", int(trace))):
        if _integer(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"header {name} mismatch")
    for number, name in enumerate(TENSOR_ORDER):
        parts = lines[number + 1].split(" ")
        if len(parts) != 8 or parts[:2] != [PROTOCOL, "tensor"]:
            raise ConsumptionError("protocol", f"tensor echo {name} malformed")
        echo = base._pairs(parts[2:], {"key", "name", "dtype", "file", "offset",
                                       "length"})
        tensor = binding.tensors[name]
        if (echo["key"] != SHORT[name] or echo["name"] != name
                or echo["dtype"] != DTYPE_TOKEN[name]
                or _integer(echo["file"], "file") != number
                or _integer(echo["offset"], "offset") != tensor.offset
                or _integer(echo["length"], "length") != tensor.length):
            raise ConsumptionError("protocol", f"{name}: tensor echo differs")
    counts = _field_counts(binding.shape)
    results = []
    for position, line in enumerate(lines[12:12 + steps]):
        parts = line.split(" ; ")
        words = parts[0].split(" ")
        completed = bool(position % 2)
        expected_meta = {"step", "next", "completed", "rows"}
        if completed:
            expected_meta |= {"start", "slot"}
        if not words or words[0] != PROTOCOL:
            raise ConsumptionError("protocol", "step version mismatch")
        meta = base._pairs(words[1:], expected_meta)
        completed_value = _integer(meta["completed"], "completed")
        if completed_value not in (0, 1):
            raise ConsumptionError("protocol", "completed must be 0 or 1")
        record = {"position": _integer(meta["step"], "step"),
                  "next": _integer(meta["next"], "next"),
                  "completed": bool(completed_value),
                  "rows": _integer(meta["rows"], "rows")}
        if (record["position"] != position or record["next"] != position + 1
                or record["completed"] != completed
                or record["rows"] != (position + 1) // 2):
            raise ConsumptionError("protocol", "step progression/completion/rows mismatch")
        required = {"pending_kv", "pending_score"}
        if completed:
            record["start"] = _integer(meta["start"], "start")
            record["slot"] = _integer(meta["slot"], "slot")
            if record["start"] != position - 1 or record["slot"] != position // 2:
                raise ConsumptionError("protocol", "step group location mismatch")
            required |= {"latent", *_ROW_FIELDS}
        values = base._pairs(parts[1:], required)
        for name, value in values.items():
            record[name] = base._decode(value, name, counts[name], STEP_WIDTH[name])
        results.append(record)
    line = lines[12 + steps]
    parts = line.split(" ; ")
    words = parts[0].split(" ")
    if not words or words[0] != PROTOCOL:
        raise ConsumptionError("protocol", "query version mismatch")
    meta = base._pairs(words[1:], {"query", "rows", "n"})
    query = {"position": _integer(meta["query"], "query"),
             "rows": _integer(meta["rows"], "rows"),
             "n": _integer(meta["n"], "n")}
    if (query["position"] != steps - 1
            or query["rows"] != (steps) // 2
            or query["n"] != min(512, query["rows"])):
        raise ConsumptionError("protocol", "query position/rows/n mismatch")
    required = {"qr_bf16", "history_packed", "history_scales", "selected"}
    if trace:
        required |= set(TRACE_FIELDS)
    values = base._pairs(parts[1:], required)
    for name, value in values.items():
        if name in ("history_packed", "history_scales"):
            width = TRACE_WIDTH_LIKE[name]
            count = query["rows"] * (index // 2) if name == "history_packed" \
                else query["rows"] * (index // 32)
        elif name == "selected":
            width, count = 4, query["n"]
        elif name == "score_bf16":
            width, count = 2, query["rows"]
        else:
            width, count = QUERY_WIDTH[name], counts[name]
        query[name] = base._decode(value, name, count, width)
    return results, query


TRACE_WIDTH_LIKE = {"history_packed": 1, "history_scales": 1}


def _step_names(completed):
    names = ["pending_kv", "pending_score"]
    if completed:
        names += ["latent", *_ROW_FIELDS]
    return names


def compare_steps(parsed, expected, trace, shape):
    parsed_steps, parsed_query = parsed
    want_steps, want_query = expected["upstream"], expected["query"]
    if len(parsed_steps) != len(want_steps):
        raise ConsumptionError("protocol", "comparison step count mismatch")
    total, reports = 0, {}
    for got, want in zip(parsed_steps, want_steps):
        for name in ("position", "next", "completed", "rows", "start", "slot"):
            if (name in want) != (name in got) or (
                    name in want and got[name] != want[name]):
                raise ConsumptionError("mismatch", f"step {want['position']}: {name} differs")
        stage = {}
        for name in _step_names(want["completed"]):
            stage[name] = base._compare_values(name, want[name], got[name], STEP_WIDTH[name])
        total += sum(item["elements"] for item in stage.values())
        reports[str(want["position"])] = stage
    for name in ("position", "rows", "n"):
        if parsed_query[name] != want_query[name]:
            raise ConsumptionError("mismatch", f"query {name} differs")
    query = {}
    names = ["qr_bf16", "history_packed", "history_scales", "selected"]
    if trace:
        names += list(TRACE_FIELDS)
    for name in names:
        query[name] = base._compare_values(name, want_query[name], parsed_query[name],
                                           QUERY_WIDTH[name])
    total += sum(item["elements"] for item in query.values())
    return total, {"steps": reports, "query": query}


def _modules():
    for name, (module, loader, spec) in _MODULE_OBJECTS.items():
        if (sys.modules.get(name) is not module or module.__loader__ is not loader
                or module.__spec__ is not spec):
            raise ConsumptionError("identity", f"loaded module changed: {name}")
    if (_CKV_NAME not in sys.modules or sys.modules[_CKV_NAME] is not ckv
            or ckv.__loader__ is not _CKV_LOADER or ckv.__spec__ is not _CKV_SPEC
            or _CKV_SPEC.loader is not _CKV_LOADER
            or Path(_CKV_SPEC.origin) != _CKV_PATH
            or Path(ckv.__file__) != _CKV_PATH):
        raise ConsumptionError("identity", "compressed-KV loader module identity changed")
    try:
        current = ckv._module_identities()
    except RuntimeError as error:
        raise ConsumptionError("identity", str(error)) from None
    if current != _MODULE_INITIAL:
        raise ConsumptionError("identity", "loaded module identity changed")
    current[_CKV_NAME] = {"origin": str(_CKV_PATH), "source_sha256": _CKV_SHA256,
                          "preloaded_before_import": False,
                          "source": "tools/ckpt_compressed_kv.py",
                          "loader": "source-only"}
    return current


def _source_records():
    sources = base._source_records()
    seen = {record["path"] for record in sources}
    for path, loaded, relative in (
            (_SELF_PATH, _SELF_SHA256, "tools/ckpt_full_indexer.py"),
            (_CKV_PATH, _CKV_SHA256, "tools/ckpt_compressed_kv.py")):
        if not path.is_file():
            raise ConsumptionError("io", f"required source file is missing: {relative}")
        sha256 = base._file_sha256(path)
        if sha256 != loaded:
            raise ConsumptionError("identity", f"source changed after import: {relative}")
        if str(path) not in seen:
            sources.append({"relative": relative, "path": str(path),
                            "sha256": sha256, "loaded_sha256": loaded})
            seen.add(str(path))
    if not _EXECUTOR_PATH.is_file():
        raise ConsumptionError("io", f"required source file is missing: {_EXECUTOR_REL}")
    if _EXECUTOR_INITIAL is None:
        raise ConsumptionError("identity", f"executor source appeared after import: {_EXECUTOR_REL}")
    sha256 = base._file_sha256(_EXECUTOR_PATH)
    if sha256 != _EXECUTOR_INITIAL:
        raise ConsumptionError("identity", f"source changed after import: {_EXECUTOR_REL}")
    if str(_EXECUTOR_PATH) not in seen:
        sources.append({"relative": _EXECUTOR_REL, "path": str(_EXECUTOR_PATH),
                        "sha256": sha256, "loaded_sha256": _EXECUTOR_INITIAL})
    return sources


def _identity(checkpoint, descriptors, executables, reference):
    return {"git": base._git_identity(checkpoint), "sources": _source_records(),
            "modules": _modules(),
            "binaries": [base._file_identity(path) for path in executables],
            "checkpoint": base._checkpoint_metadata(checkpoint, descriptors,
                                                    reference)}


def _payload_digests(binding):
    return {name: binding.tensors[name].payload_sha256 for name in TENSOR_ORDER}


def _verify_payloads(binding, digests):
    for name in TENSOR_ORDER:
        _, read = base._read_interval(binding.tensors[name], f"{name} identity")
        if read["sha256"] != digests[name]:
            raise ConsumptionError("identity", f"payload changed during the run: {name}")


def _hex_values(values, width):
    digits = width * 2
    return [f"{value:0{digits}x}" for value in values]


def _step_report(record):
    report = {name: record[name] for name in ("position", "next", "completed", "rows")}
    if record["completed"]:
        report.update(start=record["start"], slot=record["slot"])
    names = ["pending_kv", "pending_score"]
    if record["completed"]:
        names += ["latent", *_ROW_FIELDS]
    for name in names:
        report[name] = _hex_values(record[name], STEP_WIDTH[name])
    return report


def _query_report(record):
    report = {name: record[name] for name in ("position", "rows", "n")}
    report["qr_bf16"] = _hex_values(record["qr_bf16"], QUERY_WIDTH["qr_bf16"])
    report["history_packed"] = _hex_values(record["history_packed"], 1)
    report["history_scales"] = _hex_values(record["history_scales"], 1)
    report["selected"] = _hex_values(record["selected"], 4)
    for name in TRACE_FIELDS:
        report[name] = _hex_values(record[name], TRACE_WIDTH[name])
    return report


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE, *,
        steps=DEFAULT_STEPS, stage="formal", shape=MODEL_SHAPE, test_shape=False,
        executor_env=None, progress=None):
    shape = _shape(shape)
    if stage not in ("formal", "worktree"):
        raise ConsumptionError("argument", "stage must be formal or worktree")
    if test_shape and shape not in SMALL_SHAPES:
        raise ConsumptionError("argument", "synthetic shape is outside the executor set")
    if test_shape and stage == "formal":
        raise ConsumptionError("argument", "synthetic shape cannot be formal evidence")
    if not test_shape and shape != MODEL_SHAPE:
        raise ConsumptionError("argument", "non-test evidence fixes the model shape")
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError("argument", "steps must be an integer in [5, 63]")
    require_clean = stage == "formal"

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
    try:
        if isinstance(executables, (str, os.PathLike)):
            executables = [executables]
        executables = [Path(path).absolute() for path in executables]
        if not executables or any(not path.is_file() for path in executables):
            raise ConsumptionError("io", "at least one existing executor is required")
        envs = {str(Path(path).absolute()): dict(value)
                for path, value in (executor_env or {}).items()}
        tokens = input_tokens(steps, shape)
        for position, token in enumerate(tokens):
            base._widen_bf16(token, f"input[{position}]")
        note("arguments", shape=list(shape), steps=steps, executors=len(executables))

        current_stage = "identity_initial"
        root, revision, descriptors = _selected_snapshot(checkpoint, reference, shape)
        initial = _identity(root, descriptors, executables, reference)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        base._check_clean(require_clean, initial, "initial")
        note("identity_initial", dirty=initial["git"]["dirty"])

        current_stage = "binding"
        binding = load_bindings(checkpoint, reference, shape)
        if binding.root != root or binding.revision != revision:
            raise ConsumptionError("identity", "binding snapshot changed")
        descriptors = {name: ckv.TensorDescriptor(
            tensor.name, tensor.path, tensor.offset, tensor.length,
            tensor.dtype, tensor.shape) for name, tensor in binding.tensors.items()}
        report.update(checkpoint=str(binding.root), revision=binding.revision, layer=LAYER,
                      shape={"dim": shape[0], "head_dim": shape[1],
                             "index_head_dim": shape[2], "q_rank": shape[3],
                             "heads": shape[4]})
        report["binding"] = {}
        for name in TENSOR_ORDER:
            tensor = binding.tensors[name]
            item = {"name": name, "path": tensor.path, "offset": tensor.offset,
                    "length": tensor.length, "dtype": tensor.dtype,
                    "shape": list(tensor.shape), "elements": len(tensor.codes),
                    "payload": {"sha256": tensor.payload_sha256,
                                "storage": DTYPE_TOKEN[name]},
                    "reads": [tensor.read]}
            if DTYPE_TOKEN[name] == "bf16":
                item["widening"] = {"fp32_sha256": tensor.widened_sha256,
                                    "pass": True,
                                    "element_rule": "BF16 code << 16, verified exact round trip"}
            report["binding"][SHORT[name]] = item
        report["input_recipe"] = {
            "source": "ckpt_compressor.input_tokens accepted deterministic BF16 recipe",
            "semantics": "artificial finite BF16 token activations; final token is the query x",
        }
        report["inputs"] = [{"position": position, "elements": shape[0],
                             "codes": [f"{code:04x}" for code in token],
                             "sha256": base._bits_sha(token, 2)}
                            for position, token in enumerate(tokens)]
        report["initial_state"] = {"next_position": 0,
                                   "pending_kv": ["00000000"] * shape[1],
                                   "pending_score": ["00000000"] * shape[1]}
        digests = _payload_digests(binding)

        current_stage = "identity_start"
        start = _identity(root, descriptors, executables, reference)
        if start != initial:
            raise ConsumptionError("identity", "binding identity changed")
        _check_clean(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        current_stage = "oracle_before"
        base._boundary(report, start, _identity(root, descriptors, executables, reference),
                       "oracle_before")
        current_stage = "oracle"
        expected = oracle_steps(tokens, binding, steps, shape)
        report["oracle"] = {
            "source": "ref/compressor.py::compressor_step + "
                      "ref/compressed_kv.py::compressed_kv + "
                      "ref/fp8_linear.py::fp8_linear + ref/mhc.py::rms_norm + "
                      "ref/full_indexer.py::trace_full_indexer",
            "compressor_calls": steps, "compressed_kv_calls": steps // 2,
            "wq_a_calls": 1, "rms_norm_calls": 1, "full_indexer_trace_calls": 1,
            "query_position": steps - 1,
            "reuse": "one new composition shared by ordinary/trace and every executor; "
                     "the ordinary output is derived from the same trace",
            "upstream_steps": [_step_report(step) for step in expected["upstream"]],
            "query": _query_report(expected["query"]),
        }
        current_stage = "oracle_after"
        base._boundary(report, start, _identity(root, descriptors, executables, reference),
                       "oracle_after")
        _verify_payloads(binding, digests)
        note("oracle_done", steps=steps, query_position=steps - 1)

        total = 0
        for executable in executables:
            record = {"path": str(executable), "sha256": base._file_sha256(executable),
                      "modes": [], "pass": False}
            report["executors"].append(record)
            for trace in (0, 1):
                current_stage = f"executor_before:{executable}:trace={trace}"
                base._boundary(report, start, _identity(
                    root, descriptors, executables, reference), current_stage)
                _verify_payloads(binding, digests)
                request = build_request(binding, tokens, steps, trace, test_shape)
                current_stage = f"execute:{executable}:trace={trace}"
                process = base._execute(executable, request, current_stage,
                                        envs.get(str(executable)))
                report["processes"].append(process)
                mode = {"trace": trace, "process": process, "pass": False}
                record["modes"].append(mode)
                current_stage = f"compare:{executable}:trace={trace}"
                parsed = parse_response(process["stdout"], binding, steps, trace, test_shape)
                comparisons, fields = compare_steps(parsed, expected, trace, shape)
                total += comparisons
                mode.update({"comparisons": comparisons, "fields": fields, "pass": True})
                current_stage = f"executor_after:{executable}:trace={trace}"
                base._boundary(report, start, _identity(
                    root, descriptors, executables, reference), current_stage)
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
        report.update({"pass": True, **start["git"], "payload_digests": digests,
                       "comparisons": {"total": total},
                       "evidence_class": base._evidence_class(stage, test_shape)})
        note("done", comparisons=total, evidence_class=report["evidence_class"])
        return report
    except ConsumptionError as error:
        raise EvidenceError(error.code, error.detail,
                            base._failure_report(report, error, current_stage)) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        raise EvidenceError(wrapped.code, wrapped.detail,
                            base._failure_report(report, wrapped, current_stage)) from None


def _check_clean(require_clean, identity, point):
    if require_clean and identity["git"]["dirty"]:
        raise ConsumptionError("dirty", f"formal evidence {point} snapshot is dirty")


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0051 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], required=True, type=Path)
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help="sequence length in [5, 63]")
    parser.add_argument("--stage", choices=("formal", "worktree"), default="formal",
                        help="worktree is explicitly non-formal")
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = base._validate_report_target(args.checkpoint, args.json_path)
        report = run(args.checkpoint, args.exe, args.reference, steps=args.steps,
                     stage=args.stage, progress=_progress)
        report["command"] = [sys.executable, *sys.argv]
        base._write_report(target, report)
    except ConsumptionError as error:
        report = error.report if isinstance(error, EvidenceError) and error.report else {
            "plan": PLAN, "pass": False, "evidence_class": "none",
            "failure": {"code": error.code, "detail": error.detail, "stage": "main"}}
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
                   "failure": {"code": "io", "detail": str(error), "stage": "main"},
                   "command": [sys.executable, *sys.argv]}
        if target is not None:
            try:
                base._write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {error}", file=sys.stderr)
        return 2
    print(f"P0051 checkpoint {report['revision']}: {len(TENSOR_ORDER)} tensors; "
          f"{len(report['executors'])} executor(s); query={report['oracle']['query_position']}; "
          f"{report['comparisons']['total']} comparisons; {report['evidence_class']}; "
          f"RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
