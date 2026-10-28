#!/usr/bin/env python3
"""P0052 layer.2 compressed-attention checkpoint binding and parity.

One artificial finite BF16 sequence is driven from the empty Compressor state:
every completed latent enters compressed-KV, its two rows are appended, and the
same step's x and updated two-way history enter the new compressed-attention
reference.  The current local KV returned by attention maintains the next SWA
window.  One fresh per-step reference is reused by ordinary/trace and every
executable; the converted wo_a payload is verified once and shared by all
modes.

`stage="formal"` requires a clean checkout and a stable identity window; the
internal `stage="worktree"` mode is explicitly non-formal.  Exit: 0 pass,
1 validation or parity failure, 2 argument, I/O, dirty, or identity failure;
never skip.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Reuse the accepted P0051 source-only bootstrap, bounded reader and identity
# primitives instead of duplicating the loader/management layer.
from tools import ckpt_full_indexer as _indexer  # noqa: E402

ckv = _indexer.ckv
base = ckv.base
inv = base.inv
ConsumptionError = ckv.ConsumptionError
EvidenceError = ckv.EvidenceError
_check_clean = base._check_clean

_NEW_MODULES = (
    "ref.compressed_attention", "ref.attention_output_projection",
    "ref.bf16_grouped_linear", "ref.act_quant", "ref.rope",
    "ref.sparse_attention", "ref.swa_attention",
)
_PRELOADED_NEW_MODULES = sorted(
    name for name in _NEW_MODULES
    if name in sys.modules
    and not isinstance(sys.modules[name].__loader__, base._SourceOnlyLoader))
if _PRELOADED_NEW_MODULES:
    raise RuntimeError(
        "required compressed-attention modules were loaded before this tool: "
        + ", ".join(_PRELOADED_NEW_MODULES))

sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    import ref.act_quant as ref_act_quant  # noqa: E402,F401
    import ref.attention_output_projection as ref_output  # noqa: E402,F401
    import ref.bf16_grouped_linear as ref_bf16_grouped  # noqa: E402
    import ref.compressed_attention as ref_compressed_attention  # noqa: E402
    import ref.compressed_kv as ref_compressed_kv  # noqa: E402
    import ref.compressor as ref_compressor  # noqa: E402
    import ref.dequant as ref_dequant  # noqa: E402
    import ref.formats as ref_formats  # noqa: E402,F401
    import ref.fp8_linear as ref_fp8_linear  # noqa: E402
    import ref.full_indexer as ref_full_indexer  # noqa: E402
    import ref.rope as ref_rope  # noqa: E402,F401
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)

_REQUIRED_MODULES = _NEW_MODULES + (
    "ref.compressor", "ref.compressed_kv", "ref.dequant", "ref.fp8_linear",
    "ref.full_indexer", "ref.formats", "ref.mhc",
)
_MISSING_MODULES = [name for name in _REQUIRED_MODULES if name not in sys.modules]
if _MISSING_MODULES:
    raise RuntimeError(f"required reference modules were not imported: {_MISSING_MODULES}")

_MODULE_INITIAL = ckv._module_identities()
if "ref.compressed_attention" not in _MODULE_INITIAL:
    raise RuntimeError("ref.compressed_attention is outside the source closure")
_MODULE_OBJECTS = {
    name: (sys.modules[name], sys.modules[name].__loader__, sys.modules[name].__spec__)
    for name in _MODULE_INITIAL
}

PLAN = "P0052"
PROTOCOL = "p0052-compressed-attention-ckpt-v1"
MAGIC = b"P52SEQ01"
LAYER = 2
DEFAULT_STEPS = 5
MIN_STEPS, MAX_STEPS = 5, 63
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128)  # D,R,A,L,G,O,H,I
SMALL_SHAPES = (
    (32, 32, 2, 64, 2, 32, 2, 64),
    (96, 32, 2, 64, 2, 32, 2, 64),
    (32, 32, 2, 96, 2, 32, 2, 96),
)
WINDOW = ref_compressed_attention._WINDOW
TOPK = ref_compressed_attention._TOPK
RATIO = ref_compressed_attention._RATIO
EXECUTOR_TIMEOUT = 24 * 60 * 60
BLOCK = 32
CONVERTED_WO_A = "wo_a.bf16"

PREFIX = "layers.2.attn"
INDEXER = f"{PREFIX}.indexer"
COMPRESSOR = f"{PREFIX}.compressor"

WQA = f"{PREFIX}.wq_a.weight"
WQA_SCALE = f"{PREFIX}.wq_a.scale"
WQB = f"{PREFIX}.wq_b.weight"
WQB_SCALE = f"{PREFIX}.wq_b.scale"
WKV = f"{PREFIX}.wkv.weight"
WKV_SCALE = f"{PREFIX}.wkv.scale"
WOA = f"{PREFIX}.wo_a.weight"
WOA_SCALE = f"{PREFIX}.wo_a.scale"
WOB = f"{PREFIX}.wo_b.weight"
WOB_SCALE = f"{PREFIX}.wo_b.scale"
QNORM = f"{PREFIX}.q_norm.weight"
KVNORM = f"{PREFIX}.kv_norm.weight"
SINK = f"{PREFIX}.attn_sink"
IWQB = f"{INDEXER}.wq_b.weight"
IWQB_SCALE = f"{INDEXER}.wq_b.scale"
IWPROJ = f"{INDEXER}.weights_proj.weight"
IWK = f"{INDEXER}.wk.weight"
IKNORM = f"{INDEXER}.k_norm.weight"
CWKV = f"{COMPRESSOR}.wkv.weight"
CWGATE = f"{COMPRESSOR}.wgate.weight"
CNORM = f"{COMPRESSOR}.norm.weight"

TENSOR_ORDER = (
    WQA, WQA_SCALE, WQB, WQB_SCALE, WKV, WKV_SCALE, WOA, WOA_SCALE, WOB,
    WOB_SCALE, QNORM, KVNORM, SINK, IWQB, IWQB_SCALE, IWPROJ, IWK, IKNORM,
    CWKV, CWGATE, CNORM,
)
SHORT = {
    WQA: "wqa_weight", WQA_SCALE: "wqa_scale",
    WQB: "wqb_weight", WQB_SCALE: "wqb_scale",
    WKV: "wkv_weight", WKV_SCALE: "wkv_scale",
    WOA: "woa_weight", WOA_SCALE: "woa_scale",
    WOB: "wob_weight", WOB_SCALE: "wob_scale",
    QNORM: "qnorm_weight", KVNORM: "kvnorm_weight", SINK: "sink",
    IWQB: "indexer_wqb_weight", IWQB_SCALE: "indexer_wqb_scale",
    IWPROJ: "indexer_weights_proj", IWK: "indexer_wk",
    IKNORM: "indexer_k_norm", CWKV: "compressor_wkv",
    CWGATE: "compressor_wgate", CNORM: "compressor_norm",
}
STORAGE = {
    WQA: "F8_E4M3", WQA_SCALE: "F8_E8M0", WQB: "F8_E4M3",
    WQB_SCALE: "F8_E8M0", WKV: "F8_E4M3", WKV_SCALE: "F8_E8M0",
    WOA: "F8_E4M3", WOA_SCALE: "F8_E8M0", WOB: "F8_E4M3",
    WOB_SCALE: "F8_E8M0", QNORM: "BF16", KVNORM: "BF16", SINK: "F32",
    IWQB: "F8_E4M3", IWQB_SCALE: "F8_E8M0", IWPROJ: "BF16",
    IWK: "BF16", IKNORM: "BF16", CWKV: "BF16", CWGATE: "BF16",
    CNORM: "BF16",
}
DTYPE_TOKEN = {
    "F8_E4M3": "f8e4m3", "F8_E8M0": "f8e8m0", "BF16": "bf16", "F32": "f32",
}
RUNTIME = {
    WQA: "float8_e4m3fn", WQA_SCALE: "float8_e8m0fnu",
    WQB: "float8_e4m3fn", WQB_SCALE: "float8_e8m0fnu",
    WKV: "float8_e4m3fn", WKV_SCALE: "float8_e8m0fnu",
    WOA: "bfloat16", WOA_SCALE: None, WOB: "float8_e4m3fn",
    WOB_SCALE: "float8_e8m0fnu", QNORM: "bfloat16", KVNORM: "bfloat16",
    SINK: "float32", IWQB: "float8_e4m3fn",
    IWQB_SCALE: "float8_e8m0fnu", IWPROJ: "bfloat16", IWK: "bfloat16",
    IKNORM: "bfloat16", CWKV: "float32", CWGATE: "float32",
    CNORM: "bfloat16",
}
TRACE_FIELDS = (
    "qr_bf16", "projected_q_bf16", "projected_kv_bf16", "rotated_q_bf16",
    "rotated_kv_bf16", "kv_codes", "kv_scales", "selected", "candidates_bf16",
    "indices", "attention_bf16", "inverse_bf16",
)
TRACE_WIDTH = {
    "qr_bf16": 2, "projected_q_bf16": 2, "projected_kv_bf16": 2,
    "rotated_q_bf16": 2, "rotated_kv_bf16": 2, "kv_codes": 1,
    "kv_scales": 1, "selected": 4, "candidates_bf16": 2, "indices": 4,
    "attention_bf16": 2, "inverse_bf16": 2,
}
UPSTREAM_WIDTH = {
    "pending_kv": 4, "pending_score": 4, "latent": 2, "main_packed": 1,
    "main_scales": 1, "index_packed": 1, "index_scales": 1,
    "hidden_bf16": 2, "current_kv_bf16": 2,
}
_WIDTH = {**UPSTREAM_WIDTH, **TRACE_WIDTH}

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_EXECUTOR_REL = "tests/attn/compressed_attention_ckpt_exec.cpp"
_EXECUTOR_PATH = ROOT / _EXECUTOR_REL
_HEX = re.compile(r"^[0-9a-f]*$")


def _shape(shape):
    try:
        values = tuple(shape)
    except TypeError as error:
        raise ConsumptionError("argument", "shape must contain D,R,A,L,G,O,H,I") from error
    if len(values) != 8:
        raise ConsumptionError("argument", "shape must contain D,R,A,L,G,O,H,I")
    try:
        return ref_compressed_attention._shape(values)
    except (TypeError, ValueError) as error:
        raise ConsumptionError("argument", str(error)) from None


def _product(values):
    total = 1
    for value in values:
        total *= value
    return total


def expected_layout(shape=MODEL_SHAPE):
    """Return {name: (runtime, shape, storage, exact bytes)} in fixed order."""
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = _shape(shape)
    q_rows = heads * head_dim
    o_rows = groups * o_rank
    group_width = q_rows // groups
    return {
        WQA: (RUNTIME[WQA], (rank, dim), STORAGE[WQA], rank * dim),
        WQA_SCALE: (RUNTIME[WQA_SCALE], (rank // 32, dim // 32),
                    STORAGE[WQA_SCALE], (rank // 32) * (dim // 32)),
        WQB: (RUNTIME[WQB], (q_rows, rank), STORAGE[WQB], q_rows * rank),
        WQB_SCALE: (RUNTIME[WQB_SCALE], (q_rows // 32, rank // 32),
                    STORAGE[WQB_SCALE], (q_rows // 32) * (rank // 32)),
        WKV: (RUNTIME[WKV], (head_dim, dim), STORAGE[WKV], head_dim * dim),
        WKV_SCALE: (RUNTIME[WKV_SCALE], (head_dim // 32, dim // 32),
                    STORAGE[WKV_SCALE], (head_dim // 32) * (dim // 32)),
        WOA: (RUNTIME[WOA], (o_rows, group_width), STORAGE[WOA],
              o_rows * group_width),
        WOA_SCALE: (RUNTIME[WOA_SCALE], (o_rows // 32, group_width // 32),
                    STORAGE[WOA_SCALE], (o_rows // 32) * (group_width // 32)),
        WOB: (RUNTIME[WOB], (dim, o_rows), STORAGE[WOB], dim * o_rows),
        WOB_SCALE: (RUNTIME[WOB_SCALE], (dim // 32, o_rows // 32),
                    STORAGE[WOB_SCALE], (dim // 32) * (o_rows // 32)),
        QNORM: (RUNTIME[QNORM], (rank,), STORAGE[QNORM], rank * 2),
        KVNORM: (RUNTIME[KVNORM], (head_dim,), STORAGE[KVNORM], head_dim * 2),
        SINK: (RUNTIME[SINK], (heads,), STORAGE[SINK], heads * 4),
        IWQB: (RUNTIME[IWQB], (index_heads * index_dim, rank), STORAGE[IWQB],
               index_heads * index_dim * rank),
        IWQB_SCALE: (RUNTIME[IWQB_SCALE],
                     (index_heads * index_dim // 32, rank // 32),
                     STORAGE[IWQB_SCALE],
                     (index_heads * index_dim // 32) * (rank // 32)),
        IWPROJ: (RUNTIME[IWPROJ], (index_heads, dim), STORAGE[IWPROJ],
                 index_heads * dim * 2),
        IWK: (RUNTIME[IWK], (index_dim, head_dim), STORAGE[IWK],
              index_dim * head_dim * 2),
        IKNORM: (RUNTIME[IKNORM], (index_dim,), STORAGE[IKNORM], index_dim * 2),
        CWKV: (RUNTIME[CWKV], (head_dim, dim), STORAGE[CWKV], head_dim * dim * 2),
        CWGATE: (RUNTIME[CWGATE], (head_dim, dim), STORAGE[CWGATE],
                 head_dim * dim * 2),
        CNORM: (RUNTIME[CNORM], (head_dim,), STORAGE[CNORM], head_dim * 2),
    }


def _json_load(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source, object_pairs_hook=inv._reject_duplicates,
                         parse_constant=inv._reject_constant)


def _selected_snapshot(checkpoint, reference, shape):
    """Bind the fixed 21 layer.2 tensors; only configs, index and headers are read."""
    dim, _, _, head_dim, _, _, index_heads, index_dim = _shape(shape)
    root, revision, descriptors = ckv._selected_snapshot(
        checkpoint, reference, (dim, head_dim, index_dim))
    try:
        index_entry = _json_load(root / inv.INDEX_NAME)
        weight_map = index_entry.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ConsumptionError("index_json", "weight_map must be an object")
        layout = expected_layout(shape)
        headers = {}

        def shard_header(name):
            if name not in headers:
                headers[name] = inv.read_header(root / bounded_name(name))
            return headers[name]

        def bounded_name(value):
            if (not isinstance(value, str) or not value
                    or Path(value).name != value or value in (".", "..")):
                raise ConsumptionError("index_json", f"unsafe shard name: {value!r}")
            return value

        for name in TENSOR_ORDER:
            if name in descriptors:
                continue
            shard_name = weight_map.get(name)
            if shard_name is None:
                raise ConsumptionError("matrix", f"missing {name}")
            shard = shard_header(shard_name)
            entries = [entry for entry in shard.entries if entry.name == name]
            if len(entries) != 1:
                raise ConsumptionError("matrix", f"missing unique {name}")
            entry = entries[0]
            _, wanted_shape, storage, wanted_bytes = layout[name]
            if (entry.dtype != storage or tuple(entry.shape) != wanted_shape
                    or entry.end - entry.begin != wanted_bytes):
                raise ConsumptionError(
                    "matrix", f"{name}: dtype, shape or byte length mismatch")
            descriptors[name] = ckv.TensorDescriptor(
                name, str(Path(shard.path).absolute()),
                shard.data_start + entry.begin, wanted_bytes, entry.dtype,
                tuple(entry.shape))
        if set(descriptors) != set(TENSOR_ORDER) or len(descriptors) != len(TENSOR_ORDER):
            raise ConsumptionError("descriptor", "selected tensor set mismatch")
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
        if descriptor.dtype == "BF16":
            codes = base._codes_from_bytes(data, name)
            if len(codes) != _product(descriptor.shape):
                raise ConsumptionError("row_layout", f"{name}: element count mismatch")
            _, widened_sha = base._widen_bf16(codes, name)
        elif descriptor.dtype == "F32":
            if len(data) % 4:
                raise ConsumptionError("row_layout", f"{name}: F32 payload is not 4-byte aligned")
            codes = tuple(int.from_bytes(data[index:index + 4], "little")
                          for index in range(0, len(data), 4))
            if len(codes) != _product(descriptor.shape):
                raise ConsumptionError("row_layout", f"{name}: element count mismatch")
            if any((code & 0x7F800000) == 0x7F800000 for code in codes):
                raise ConsumptionError("payload", f"{name}: non-finite F32 payload")
            widened_sha = None
        else:
            codes = tuple(data)
            if len(codes) != _product(descriptor.shape):
                raise ConsumptionError("row_layout", f"{name}: byte count mismatch")
            if descriptor.dtype == "F8_E4M3" and any(
                    code in (0x7F, 0xFF) for code in codes):
                raise ConsumptionError("payload", f"{name}: NaN weight code is not accepted")
            if descriptor.dtype == "F8_E8M0" and 0xFF in codes:
                raise ConsumptionError("payload", f"{name}: NaN scale code is not accepted")
            widened_sha = None
        tensors[name] = ckv.TensorBinding(
            descriptor.name, descriptor.path, descriptor.offset, descriptor.length,
            descriptor.dtype, descriptor.shape, codes,
            hashlib.sha256(data).hexdigest(), widened_sha, read)
    return ckv.Binding(root, revision, shape, tensors)


def input_tokens(steps, shape=MODEL_SHAPE):
    """The accepted P0049/P0050 deterministic finite BF16 sequence."""
    dim, _, _, head_dim, _, _, _, _ = _shape(shape)
    return base.input_tokens(steps, (dim, head_dim))


def initial_state(shape=MODEL_SHAPE):
    _, _, _, head_dim, _, _, _, _ = _shape(shape)
    return 0, (0,) * head_dim, (0,) * head_dim


def _fp8_matrix(name, n, k, binding):
    pair = {
        WQA: WQA_SCALE, WQB: WQB_SCALE, WKV: WKV_SCALE,
        WOB: WOB_SCALE, IWQB: IWQB_SCALE,
    }[name]
    return ref_fp8_linear.FP8Matrix(
        n, k, tuple(binding.tensors[name].codes),
        tuple(binding.tensors[pair].codes))


def _attention_params(binding, converted, shape):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = _shape(shape)
    q_rows = heads * head_dim
    o_rows = groups * o_rank
    return ref_compressed_attention.CompressedAttentionParams(
        wq_a=_fp8_matrix(WQA, rank, dim, binding),
        q_norm_weight_bf16=tuple(binding.tensors[QNORM].codes),
        wq_b=_fp8_matrix(WQB, q_rows, rank, binding),
        wkv=_fp8_matrix(WKV, head_dim, dim, binding),
        kv_norm_weight_bf16=tuple(binding.tensors[KVNORM].codes),
        indexer=ref_full_indexer.FullIndexerParams(
            _fp8_matrix(IWQB, index_heads * index_dim, rank, binding),
            tuple(binding.tensors[IWPROJ].codes)),
        wo_a=ref_bf16_grouped.Bf16GroupedMatrix(
            groups, o_rank, q_rows // groups, tuple(converted.codes)),
        wo_b=_fp8_matrix(WOB, dim, o_rows, binding),
        sink_bits=tuple(binding.tensors[SINK].codes),
    )


def _compressor_params(binding):
    return ref_compressor.CompressorParams(
        tuple(binding.tensors[CWKV].codes),
        tuple(binding.tensors[CWGATE].codes),
        tuple(binding.tensors[CNORM].codes))


def _compressed_params(binding):
    return ref_compressed_kv.CompressedKvParams(
        tuple(binding.tensors[IWK].codes),
        tuple(binding.tensors[IKNORM].codes))


def _compressor_step(token, position, state, params, shape):
    dim, _, _, head_dim, _, _, _, _ = _shape(shape)
    if tuple(shape) == MODEL_SHAPE:
        return ref_compressor.compressor_step(token, position, state, params)
    return ref_compressor._compressor_step(
        token, position, state, params, dim=dim, head_dim=head_dim)


def _compressed_row(latent, position, params, shape):
    _, _, _, head_dim, _, _, _, index_dim = _shape(shape)
    if tuple(shape) == MODEL_SHAPE:
        return ref_compressed_kv.compressed_kv(latent, position, params)
    return ref_compressed_kv._compressed_kv(
        latent, position, params, head_dim=head_dim, index_head_dim=index_dim)


def _trace(input_bf16, position, history, params, shape):
    return ref_compressed_attention._evaluate(
        input_bf16, position, history, params, observe=True, shape=shape)


def oracle_steps(tokens, binding, steps, converted, shape=MODEL_SHAPE, progress=None):
    """One actual upstream chain plus one per-step compressed-attention core."""
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = _shape(shape)
    if len(tokens) != steps or any(len(token) != dim for token in tokens):
        raise ConsumptionError("input", "token shape differs from requested sequence")
    compressor_params = _compressor_params(binding)
    compressed_params = _compressed_params(binding)
    attention_params = _attention_params(binding, converted, shape)
    state = ref_compressor.CompressorState(*initial_state(shape))
    local_history = []
    main_packed, main_scales = [], []
    index_packed, index_scales = [], []
    packed_stride, scale_stride = head_dim // 2, head_dim // 16
    index_packed_stride, index_scale_stride = index_dim // 2, index_dim // 32
    records = []
    for position, token in enumerate(tokens):
        started = time.monotonic()
        try:
            step = _compressor_step(token, position, state, compressor_params, shape)
            state = step.state
            completed = step.latent_bf16 is not None
            if state.next_position != position + 1 or completed != bool(position % RATIO):
                raise ConsumptionError("oracle", "Compressor completion/state mismatch")
            if (len(state.pending_kv_bits) != head_dim
                    or len(state.pending_score_bits) != head_dim):
                raise ConsumptionError("oracle", "Compressor pending length mismatch")
            record = {
                "position": position, "next": state.next_position,
                "completed": completed, "rows": (position + 1) // RATIO,
                "pending_kv": tuple(state.pending_kv_bits),
                "pending_score": tuple(state.pending_score_bits),
            }
            if completed:
                latent = tuple(step.latent_bf16)
                if len(latent) != head_dim:
                    raise ConsumptionError("oracle", "latent length mismatch")
                output = _compressed_row(latent, position, compressed_params, shape)
                if (output.location.group_start_position != position - RATIO + 1
                        or output.location.cache_slot != position // RATIO):
                    raise ConsumptionError("oracle", "completed group location mismatch")
                if output.location.cache_slot != len(main_packed) // packed_stride:
                    raise ConsumptionError("oracle", "completed group slot is not contiguous")
                if (len(output.main_packed) != packed_stride
                        or len(output.main_scales) != scale_stride
                        or len(output.index_packed) != index_packed_stride
                        or len(output.index_scales) != index_scale_stride):
                    raise ConsumptionError("oracle", "compressed row length mismatch")
                record.update(
                    start=output.location.group_start_position,
                    slot=output.location.cache_slot, latent=latent,
                    main_packed=tuple(output.main_packed),
                    main_scales=tuple(output.main_scales),
                    index_packed=tuple(output.index_packed),
                    index_scales=tuple(output.index_scales))
                main_packed.extend(output.main_packed)
                main_scales.extend(output.main_scales)
                index_packed.extend(output.index_packed)
                index_scales.extend(output.index_scales)
            rows = record["rows"]
            if (len(main_packed) != rows * packed_stride
                    or len(main_scales) != rows * scale_stride
                    or len(index_packed) != rows * index_packed_stride
                    or len(index_scales) != rows * index_scale_stride):
                raise ConsumptionError("oracle", "visible history length mismatch")
            history = ref_compressed_attention.CompressedAttentionHistory(
                tuple(local_history), tuple(main_packed), tuple(main_scales),
                ref_full_indexer.FullIndexerHistory(
                    tuple(index_packed), tuple(index_scales)))
            trace = _trace(tuple(token), position, history, attention_params, shape)
            output = trace.output
            record.update(
                hidden_bf16=tuple(output.hidden_bf16),
                current_kv_bf16=tuple(output.current_kv_bf16),
                **{name: tuple(getattr(trace, name)) for name in TRACE_FIELDS})
            record["indices"] = tuple(value & 0xFFFFFFFF
                                      for value in record["indices"])
            local_rows = min(position, WINDOW - 1)
            source_rows = local_rows + 1
            compressed_rows = record["rows"]
            selected_rows = min(TOPK, compressed_rows)
            expected = {
                "hidden_bf16": dim, "current_kv_bf16": head_dim,
                "qr_bf16": rank, "projected_q_bf16": heads * head_dim,
                "projected_kv_bf16": head_dim,
                "rotated_q_bf16": heads * head_dim,
                "rotated_kv_bf16": head_dim, "kv_codes": head_dim,
                "kv_scales": head_dim // 32, "selected": selected_rows,
                "candidates_bf16": (source_rows + selected_rows) * head_dim,
                "indices": (1 if position == 0 else WINDOW) + selected_rows,
                "attention_bf16": heads * head_dim,
                "inverse_bf16": heads * head_dim,
            }
            for name, length in expected.items():
                if len(record[name]) != length:
                    raise ConsumptionError(
                        "oracle", f"position {position}: {name} length mismatch")
            local_history.extend(output.current_kv_bf16)
            keep = (WINDOW - 1) * head_dim
            if len(local_history) > keep:
                del local_history[:len(local_history) - keep]
            records.append(record)
            if progress is not None:
                progress("oracle_step", position=position,
                         completed=int(completed), rows=record["rows"],
                         seconds=round(time.monotonic() - started, 3))
        except ConsumptionError:
            raise
        except (TypeError, ValueError, ArithmeticError) as error:
            raise ConsumptionError("oracle", f"position {position}: {error}") from None
    return records


def _field_counts(shape, position):
    dim, rank, heads, head_dim, _, _, _, _ = _shape(shape)
    local_rows = min(position, WINDOW - 1)
    source_rows = local_rows + 1
    compressed_rows = (position + 1) // RATIO
    selected_rows = min(TOPK, compressed_rows)
    counts = {
        "pending_kv": head_dim, "pending_score": head_dim, "latent": head_dim,
        "main_packed": head_dim // 2, "main_scales": head_dim // 16,
        "index_packed": shape[7] // 2, "index_scales": shape[7] // 32,
        "hidden_bf16": dim, "current_kv_bf16": head_dim,
        "qr_bf16": rank, "projected_q_bf16": heads * head_dim,
        "projected_kv_bf16": head_dim, "rotated_q_bf16": heads * head_dim,
        "rotated_kv_bf16": head_dim, "kv_codes": head_dim,
        "kv_scales": head_dim // 32, "selected": selected_rows,
        "candidates_bf16": (source_rows + selected_rows) * head_dim,
        "indices": (1 if position == 0 else WINDOW) + selected_rows,
        "attention_bf16": heads * head_dim,
        "inverse_bf16": heads * head_dim,
    }
    return counts


def _decimal(text, name):
    if re.fullmatch(r"[0-9]+", text) is None:
        raise ConsumptionError("protocol", f"{name} is not unsigned decimal")
    return int(text)


def _decode_field(value, name, count, width):
    """Decode one space-separated, fixed-width hexadecimal value list."""
    digits = width * 2
    if count == 0:
        if value:
            raise ConsumptionError("protocol", f"{name}: expected an empty value list")
        return ()
    tokens = value.split(" ")
    if len(tokens) != count:
        raise ConsumptionError(
            "protocol", f"{name}: expected {count} values, got {len(tokens)}")
    if any(len(token) != digits or not _HEX.fullmatch(token) for token in tokens):
        raise ConsumptionError("protocol", f"{name}: wrong width or encoding")
    return tuple(int(token, 16) for token in tokens)


def parse_response(text, binding, steps, trace, test_shape=False, shape=MODEL_SHAPE):
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    if binding is not None and shape == MODEL_SHAPE:
        shape = tuple(binding.shape)
    shape = _shape(shape)
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    lines = text.splitlines()
    if len(lines) != steps + 1:
        raise ConsumptionError(
            "protocol", f"expected {steps + 1} response lines, got {len(lines)}")
    header = lines[0].split(" ")
    if len(header) != 14 or header[:2] != [PROTOCOL, "response"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = base._pairs(header[2:], {
        "op", "layer", "d", "r", "a", "l", "g", "o", "h", "i", "steps", "trace"})
    if fields["op"] != "run":
        raise ConsumptionError("protocol", "response op mismatch")
    for name, wanted in (
            ("layer", LAYER), ("d", dim), ("r", rank), ("a", heads),
            ("l", head_dim), ("g", groups), ("o", o_rank), ("h", index_heads),
            ("i", index_dim), ("steps", steps), ("trace", int(trace))):
        if _decimal(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"header {name} mismatch")
    results = []
    for position in range(steps):
        parts = lines[position + 1].split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 3 or words[:2] != [PROTOCOL, "step"]:
            raise ConsumptionError("protocol", f"step {position}: malformed line")
        if _decimal(words[2], "position") != position:
            raise ConsumptionError("protocol", f"step {position}: wrong position")
        completed = bool(position % RATIO)
        expected_meta = {"next", "completed", "rows", "pending_kv", "pending_score"}
        if completed:
            expected_meta |= {
                "start", "slot", "latent", "main_packed", "main_scales",
                "index_packed", "index_scales"}
        expected_meta |= {"hidden_bf16", "current_kv_bf16"}
        if trace:
            expected_meta |= set(TRACE_FIELDS)
        meta = base._pairs(parts[1:], expected_meta)
        values = {}
        for name, encoded in meta.items():
            values[name] = _decimal(encoded, name) if name in (
                "next", "completed", "rows", "start", "slot") else encoded
        if (values["next"] != position + 1
                or values["completed"] != int(completed)
                or values["rows"] != (position + 1) // RATIO):
            raise ConsumptionError(
                "protocol", f"step {position}: progression/completion/rows mismatch")
        if completed and (values["start"] != position - RATIO + 1
                          or values["slot"] != position // RATIO):
            raise ConsumptionError("protocol", f"step {position}: group location mismatch")
        record = {"position": position, "next": values["next"],
                  "completed": completed, "rows": values["rows"]}
        if completed:
            record.update(start=values["start"], slot=values["slot"])
        counts = _field_counts(shape, position)
        for name in meta:
            if name in ("next", "completed", "rows", "start", "slot"):
                continue
            record[name] = _decode_field(
                values[name], f"step {position}.{name}",
                counts[name], _WIDTH[name])
        results.append(record)
    return results


def compare_steps(parsed, expected, trace, shape=MODEL_SHAPE):
    if len(parsed) != len(expected):
        raise ConsumptionError("protocol", "comparison step count mismatch")
    total, reports = 0, {}
    for got, want in zip(parsed, expected):
        for name in ("position", "next", "completed", "rows"):
            if got[name] != want[name]:
                raise ConsumptionError("mismatch", f"step {want['position']}: {name} differs")
        if want["completed"] and (got.get("start") != want["start"]
                                  or got.get("slot") != want["slot"]):
            raise ConsumptionError("mismatch", f"step {want['position']}: group location differs")
        stage = {}
        names = ["pending_kv", "pending_score"]
        if want["completed"]:
            names += ["latent", "main_packed", "main_scales",
                      "index_packed", "index_scales"]
        names += ["hidden_bf16", "current_kv_bf16"]
        if trace:
            names += list(TRACE_FIELDS)
        for name in names:
            if name == "hidden_bf16":
                stage[name] = _compare_nan_class(
                    name, want[name], got[name], _WIDTH[name])
            else:
                stage[name] = base._compare_values(
                    name, want[name], got[name], _WIDTH[name])
        total += sum(item["elements"] for item in stage.values())
        reports[str(want["position"])] = stage
    return total, reports


def _raw_unsigned(value, width):
    return int(value) & ((1 << (width * 8)) - 1)


def _is_nan(value, width):
    if width == 2:
        return (value & 0x7FFF) > 0x7F80
    if width == 4:
        return (value & 0x7FFFFFFF) > 0x7F800000
    return False


def _compare_nan_class(name, expected, actual, width):
    """Finite/Inf/signed-zero stay bit-exact; only NaN payloads compare by class."""
    if len(expected) != len(actual):
        raise ConsumptionError(
            "mismatch", f"{name}: length {len(actual)} != {len(expected)}")
    for index, (left, right) in enumerate(zip(expected, actual)):
        if left == right:
            continue
        if _is_nan(left, width) and _is_nan(right, width):
            continue
        raise ConsumptionError(
            "mismatch", f"{name}[{index}]: expected {left:#x}, got {right:#x}")
    return {"elements": len(expected),
            "expected_sha256": _bits_sha(expected, width),
            "actual_sha256": _bits_sha(actual, width),
            "nan_class_only": True, "pass": True}


def _bits_sha(values, width):
    digest = hashlib.sha256()
    for value in values:
        digest.update(_raw_unsigned(value, width).to_bytes(width, "little"))
    return digest.hexdigest()


def _hex_values(values, width):
    digits = width * 2
    return [f"{_raw_unsigned(value, width):0{digits}x}" for value in values]


def _step_report(record):
    report = {name: record[name] for name in ("position", "next", "completed", "rows")}
    if record["completed"]:
        report.update(start=record["start"], slot=record["slot"])
    names = ["pending_kv", "pending_score"]
    if record["completed"]:
        names += ["latent", "main_packed", "main_scales",
                  "index_packed", "index_scales"]
    names += ["hidden_bf16", "current_kv_bf16", *TRACE_FIELDS]
    for name in names:
        report[name] = _hex_values(record[name], _WIDTH[name])
    return report


def cost_estimate(shape=MODEL_SHAPE, steps=DEFAULT_STEPS):
    """Static multiply-accumulate count; not a performance measurement."""
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = _shape(shape)
    per_step = {
        "wq_a": rank * dim,
        "wq_b": heads * head_dim * rank,
        "wkv": head_dim * dim,
        "indexer_wq_b": index_heads * index_dim * rank,
        "indexer_score_max": TOPK * index_heads * index_dim,
        "wo_a_grouped": heads * head_dim * o_rank,
        "wo_b": dim * groups * o_rank,
    }
    return {"per_step_macs": per_step, "total_macs": sum(per_step.values()) * steps,
            "steps": steps,
            "note": "reference Python scalar; no performance claim"}


def sequence_payload(tokens, shape=MODEL_SHAPE):
    dim, _, _, _, _, _, _, _ = _shape(shape)
    if any(len(token) != dim for token in tokens):
        raise ConsumptionError("input", "token width differs from D")
    body = bytearray()
    for token in tokens:
        for code in token:
            body += int(code).to_bytes(2, "little")
    return MAGIC + struct.pack("<II", len(tokens), 0) + bytes(body)


def write_sequence(path, tokens, shape=MODEL_SHAPE):
    payload = sequence_payload(tokens, shape)
    target = Path(path).absolute()
    with target.open("wb") as output:
        output.write(payload)
    return {"path": str(target), "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(), "steps": len(tokens)}


def _path_hex(path):
    return os.fsencode(str(Path(path).absolute())).hex()


def _row_line(key, dtype, shape, path, offset, length):
    dimensions = ",".join(str(value) for value in shape)
    return f"row {key} {dtype} {dimensions} {_path_hex(path)} {offset} {length}"


def _head_line(op, shape, steps, trace):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = _shape(shape)
    return (f"head {PROTOCOL} op={op} layer={LAYER} d={dim} r={rank} a={heads} "
            f"l={head_dim} g={groups} o={o_rank} h={index_heads} "
            f"i={index_dim} steps={steps} trace={int(trace)}")


def conversion_descriptor(binding, output, shape=MODEL_SHAPE):
    shape = _shape(shape)
    lines = [_head_line("convert-woa", shape, DEFAULT_STEPS, 0),
             _row_line("woa_weight", "f8e4m3", binding.tensors[WOA].shape,
                       binding.tensors[WOA].path, binding.tensors[WOA].offset,
                       binding.tensors[WOA].length),
             _row_line("woa_scale", "f8e8m0", binding.tensors[WOA_SCALE].shape,
                       binding.tensors[WOA_SCALE].path,
                       binding.tensors[WOA_SCALE].offset,
                       binding.tensors[WOA_SCALE].length),
             f"output {_path_hex(output)}"]
    return "\n".join(lines) + "\n"


def descriptor_text(binding, steps, trace, converted, shape, sequence):
    shape = _shape(shape)
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    q_rows = heads * head_dim
    o_rows = groups * o_rank
    rows = (
        _row_line("wqa_weight", "f8e4m3", (rank, dim), binding.tensors[WQA].path,
                  binding.tensors[WQA].offset, binding.tensors[WQA].length),
        _row_line("wqa_scale", "f8e8m0", binding.tensors[WQA_SCALE].shape,
                  binding.tensors[WQA_SCALE].path, binding.tensors[WQA_SCALE].offset,
                  binding.tensors[WQA_SCALE].length),
        _row_line("wqb_weight", "f8e4m3", (q_rows, rank), binding.tensors[WQB].path,
                  binding.tensors[WQB].offset, binding.tensors[WQB].length),
        _row_line("wqb_scale", "f8e8m0", binding.tensors[WQB_SCALE].shape,
                  binding.tensors[WQB_SCALE].path, binding.tensors[WQB_SCALE].offset,
                  binding.tensors[WQB_SCALE].length),
        _row_line("wkv_weight", "f8e4m3", (head_dim, dim), binding.tensors[WKV].path,
                  binding.tensors[WKV].offset, binding.tensors[WKV].length),
        _row_line("wkv_scale", "f8e8m0", binding.tensors[WKV_SCALE].shape,
                  binding.tensors[WKV_SCALE].path, binding.tensors[WKV_SCALE].offset,
                  binding.tensors[WKV_SCALE].length),
        _row_line("woa_weight", "bf16", (o_rows, q_rows // groups),
                  converted.path, 0, converted.size),
        _row_line("wob_weight", "f8e4m3", (dim, o_rows), binding.tensors[WOB].path,
                  binding.tensors[WOB].offset, binding.tensors[WOB].length),
        _row_line("wob_scale", "f8e8m0", binding.tensors[WOB_SCALE].shape,
                  binding.tensors[WOB_SCALE].path, binding.tensors[WOB_SCALE].offset,
                  binding.tensors[WOB_SCALE].length),
        _row_line("qnorm_weight", "bf16", (rank,), binding.tensors[QNORM].path,
                  binding.tensors[QNORM].offset, binding.tensors[QNORM].length),
        _row_line("kvnorm_weight", "bf16", (head_dim,), binding.tensors[KVNORM].path,
                  binding.tensors[KVNORM].offset, binding.tensors[KVNORM].length),
        _row_line("sink", "f32", (heads,), binding.tensors[SINK].path,
                  binding.tensors[SINK].offset, binding.tensors[SINK].length),
        _row_line("indexer_wqb_weight", "f8e4m3",
                  (index_heads * index_dim, rank), binding.tensors[IWQB].path,
                  binding.tensors[IWQB].offset, binding.tensors[IWQB].length),
        _row_line("indexer_wqb_scale", "f8e8m0",
                  binding.tensors[IWQB_SCALE].shape, binding.tensors[IWQB_SCALE].path,
                  binding.tensors[IWQB_SCALE].offset,
                  binding.tensors[IWQB_SCALE].length),
        _row_line("indexer_weights_proj", "bf16", (index_heads, dim),
                  binding.tensors[IWPROJ].path, binding.tensors[IWPROJ].offset,
                  binding.tensors[IWPROJ].length),
        _row_line("indexer_wk", "bf16", (index_dim, head_dim),
                  binding.tensors[IWK].path, binding.tensors[IWK].offset,
                  binding.tensors[IWK].length),
        _row_line("indexer_k_norm", "bf16", (index_dim,), binding.tensors[IKNORM].path,
                  binding.tensors[IKNORM].offset, binding.tensors[IKNORM].length),
        _row_line("compressor_wkv", "bf16", (head_dim, dim), binding.tensors[CWKV].path,
                  binding.tensors[CWKV].offset, binding.tensors[CWKV].length),
        _row_line("compressor_wgate", "bf16", (head_dim, dim),
                  binding.tensors[CWGATE].path, binding.tensors[CWGATE].offset,
                  binding.tensors[CWGATE].length),
        _row_line("compressor_norm", "bf16", (head_dim,), binding.tensors[CNORM].path,
                  binding.tensors[CNORM].offset, binding.tensors[CNORM].length),
    )
    lines = [_head_line("run", shape, steps, trace),
             f"sequence {_path_hex(sequence['path'])} {sequence['bytes']} "
             f"{sequence['sha256']}", *rows]
    return "\n".join(lines) + "\n"


def write_descriptor(path, text):
    target = Path(path).absolute()
    data = text.encode("utf-8")
    with target.open("wb") as output:
        output.write(data)
    return {"path": str(target), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


class ConvertedWoA:
    """Verified converted BF16 payload plus its source/executor identity."""

    def __init__(self, path, size, sha256, codes, widened_sha256, process, verification):
        self.path = path
        self.size = size
        self.sha256 = sha256
        self.codes = codes
        self.widened_sha256 = widened_sha256
        self.process = process
        self.verification = verification


def verify_conversion(binding, converted, shape=MODEL_SHAPE):
    """Stream all wo_a blocks through the independent Python dequant reference."""
    shape = _shape(shape)
    dim, _, heads, head_dim, groups, o_rank, _, _ = shape
    rows = groups * o_rank
    cols = heads * head_dim // groups
    weight = binding.tensors[WOA]
    scale = binding.tensors[WOA_SCALE]
    expected_bytes = rows * cols * 2
    if os.path.getsize(converted) != expected_bytes:
        raise ConsumptionError("conversion", "converted payload byte length mismatch")
    digest = hashlib.sha256()
    comparisons = 0
    try:
        weight_fd = os.open(weight.path, os.O_RDONLY)
        scale_fd = os.open(scale.path, os.O_RDONLY)
        converted_fd = os.open(converted, os.O_RDONLY)
        try:
            scale_cols = cols // BLOCK
            for row in range(0, rows, BLOCK):
                weight_raw = os.pread(weight_fd, BLOCK * cols, weight.offset + row * cols)
                scale_raw = os.pread(scale_fd, scale_cols,
                                     scale.offset + (row // BLOCK) * scale_cols)
                actual = os.pread(converted_fd, 2 * BLOCK * cols, 2 * row * cols)
                if (len(weight_raw), len(scale_raw), len(actual)) != (
                        BLOCK * cols, scale_cols, 2 * BLOCK * cols):
                    raise ConsumptionError("short_read", f"wo_a conversion band row={row}")
                try:
                    expected = ref_dequant.dequantize_fp8_weights(
                        ref_dequant.Tensor(weight_raw, (BLOCK, cols)),
                        ref_dequant.Tensor(scale_raw, (1, scale_cols)),
                        output="bf16").data
                except (TypeError, ValueError, ArithmeticError) as error:
                    raise ConsumptionError(
                        "oracle", f"wo_a conversion row={row}: {error}") from None
                for index, value in enumerate(expected):
                    offset = 2 * index
                    got = actual[offset] | (actual[offset + 1] << 8)
                    if value != got:
                        raise ConsumptionError(
                            "conversion_mismatch",
                            f"wo_a row={row + index // cols} col={index % cols}: "
                            f"{value:#06x} != {got:#06x}")
                comparisons += len(expected)
                digest.update(actual)
        finally:
            os.close(weight_fd)
            os.close(scale_fd)
            os.close(converted_fd)
    except ConsumptionError:
        raise
    except OSError as error:
        raise ConsumptionError("io", f"conversion verification: {error}") from None
    return {"elements": comparisons, "bytes": expected_bytes,
            "sha256": digest.hexdigest(), "pass": True,
            "reference": "ref/dequant.py::dequantize_fp8_weights(output='bf16')",
            "bands": rows // BLOCK, "block": BLOCK}


def _load_converted(path, binding, process, verification, shape=MODEL_SHAPE):
    data = Path(path).read_bytes()
    if len(data) % 2:
        raise ConsumptionError("conversion", "converted BF16 payload is not 2-byte aligned")
    digest = hashlib.sha256(data).hexdigest()
    if (verification.get("sha256") != digest
            or verification.get("bytes") != len(data)):
        raise ConsumptionError(
            "identity", "converted payload changed after independent verification")
    codes = tuple(int.from_bytes(data[index:index + 2], "little")
                  for index in range(0, len(data), 2))
    _, widened_sha = base._widen_bf16(codes, "wo_a converted")
    shape = _shape(shape)
    rows = shape[4] * shape[5]
    cols = shape[2] * shape[3] // shape[4]
    if len(codes) != rows * cols:
        raise ConsumptionError("conversion", "converted wo_a element count mismatch")
    return ConvertedWoA(str(Path(path).absolute()), len(data), digest, codes,
                        widened_sha, process, verification)


def _capture(record, name, raw):
    raw = raw or b""
    record[name] = raw.decode("utf-8", errors="backslashreplace")
    record[name + "_hex"] = raw.hex()


def _execute_cli(executable, arguments, context, *, environment=None, identity=None):
    record = {"context": context, "argv": [str(executable), *arguments],
              "returncode": None, "stdout": "", "stderr": "",
              "stdout_hex": "", "stderr_hex": "", "completed": False}
    if identity is not None:
        record["request"] = dict(identity)
    env = None
    if environment is not None:
        env = dict(os.environ)
        env.update({str(key): str(value) for key, value in environment.items()})
        record["environment"] = {key: env[key] for key in base._ENV_WHITELIST
                                 if key in env}
    try:
        proc = subprocess.run([str(executable), *arguments], capture_output=True,
                              timeout=EXECUTOR_TIMEOUT, env=env)
    except subprocess.TimeoutExpired as error:
        _capture(record, "stdout", error.stdout)
        _capture(record, "stderr", error.stderr)
        record.update(status="timeout", failure="timeout")
        raise EvidenceError("executor", f"{context}: timed out",
                            {"process": record}) from None
    except OSError as error:
        record.update(status="launch", stderr=str(error), failure="launch")
        raise EvidenceError("executor", f"{context}: {error}",
                            {"process": record}) from None
    _capture(record, "stdout", proc.stdout)
    _capture(record, "stderr", proc.stderr)
    record.update(status="exited", returncode=proc.returncode, completed=True)
    if proc.returncode != 0:
        record["failure"] = "exit"
        raise EvidenceError("executor", f"{context}: exited {proc.returncode}",
                            {"process": record})
    try:
        proc.stdout.decode("utf-8")
    except UnicodeDecodeError:
        record["failure"] = "encoding"
        raise EvidenceError("protocol", f"{context}: stdout is not UTF-8",
                            {"process": record}) from None
    if proc.stderr:
        record["failure"] = "stderr"
        raise EvidenceError("executor", f"{context}: executor wrote to stderr",
                            {"process": record})
    return record


def _parse_conversion(text):
    if text.startswith("err "):
        kind = next((token[5:] for token in text.split() if token.startswith("kind=")),
                    "executor")
        raise ConsumptionError(kind, text)
    match = re.fullmatch(r"ok ; converted_bytes=([1-9][0-9]*)", text.strip())
    if match is None:
        raise ConsumptionError("protocol", "malformed conversion response")
    return int(match.group(1))


def _convert(executable, binding, workdir, environment, shape, progress=None):
    output = Path(workdir) / CONVERTED_WO_A
    descriptor_path = Path(workdir) / "convert-woa.descriptor"
    text = conversion_descriptor(binding, output, shape)
    descriptor = write_descriptor(descriptor_path, text)
    _artifact_guard(descriptor, "convert descriptor")
    if progress is not None:
        progress("conversion", executor=str(executable))
    process = _execute_cli(
        executable, ["convert-woa", "--descriptor", str(descriptor_path)],
        "convert-woa", environment=environment, identity=descriptor)
    try:
        _artifact_guard(descriptor, "convert descriptor after")
        if not output.is_file():
            raise ConsumptionError(
                "conversion", "executor did not create the converted payload")
        declared = _parse_conversion(process["stdout"])
        if declared != output.stat().st_size:
            raise ConsumptionError(
                "conversion", "declared and actual byte lengths differ")
        verification = verify_conversion(binding, output, shape)
        return _load_converted(output, binding, process, verification, shape)
    except EvidenceError:
        raise
    except ConsumptionError as error:
        raise EvidenceError(error.code, error.detail,
                            {"process": process}) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        raise EvidenceError(wrapped.code, wrapped.detail,
                            {"process": process}) from None


def _file_sha256(path):
    return base._file_sha256(path)


def _source_records(executor_sources=None):
    sources = base._source_records()
    seen = {record["path"] for record in sources}
    for path, loaded, relative in (
            (_indexer._CKV_PATH, _indexer._CKV_SHA256, "tools/ckpt_compressed_kv.py"),
            (_indexer._SELF_PATH, _indexer._SELF_SHA256, "tools/ckpt_full_indexer.py"),
            (_SELF_PATH, _SELF_SHA256, "tools/ckpt_compressed_attention.py")):
        if not path.is_file():
            raise ConsumptionError("io", f"required source file is missing: {relative}")
        sha256 = _file_sha256(path)
        if sha256 != loaded:
            raise ConsumptionError("identity", f"source changed after import: {relative}")
        if str(path) not in seen:
            sources.append({"relative": relative, "path": str(path),
                            "sha256": sha256, "loaded_sha256": loaded})
            seen.add(str(path))
    paths = [Path(path).absolute() for path in (executor_sources or [])]
    if not paths:
        paths = [_EXECUTOR_PATH]
    for path in paths:
        if not path.is_file():
            raise ConsumptionError("io", f"required source file is missing: {path}")
        sha256 = _file_sha256(path)
        if str(path) not in seen:
            sources.append({
                "relative": path.relative_to(ROOT).as_posix()
                if path.is_relative_to(ROOT) else str(path),
                "path": str(path), "sha256": sha256, "loaded_sha256": sha256})
            seen.add(str(path))
    return sources


def _modules():
    for name, (module, loader, spec) in _MODULE_OBJECTS.items():
        if (sys.modules.get(name) is not module or module.__loader__ is not loader
                or module.__spec__ is not spec):
            raise ConsumptionError("identity", f"loaded module changed: {name}")
    if (_indexer._CKV_NAME not in sys.modules or sys.modules[_indexer._CKV_NAME] is not ckv
            or ckv.__loader__ is not _indexer._CKV_LOADER
            or ckv.__spec__ is not _indexer._CKV_SPEC
            or _indexer._CKV_SPEC.loader is not _indexer._CKV_LOADER
            or Path(_indexer._CKV_SPEC.origin) != _indexer._CKV_PATH
            or Path(ckv.__file__) != _indexer._CKV_PATH):
        raise ConsumptionError("identity", "compressed-KV loader module identity changed")
    try:
        current = ckv._module_identities()
    except RuntimeError as error:
        raise ConsumptionError("identity", str(error)) from None
    if current != _MODULE_INITIAL:
        raise ConsumptionError("identity", "loaded module identity changed")
    current[_indexer._CKV_NAME] = {
        "origin": str(_indexer._CKV_PATH), "source_sha256": _indexer._CKV_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_compressed_kv.py", "loader": "source-only"}
    return current


def _identity(checkpoint, descriptors, executables, reference, executor_sources=None):
    return {"git": base._git_identity(checkpoint),
            "sources": _source_records(executor_sources),
            "modules": _modules(),
            "binaries": [base._file_identity(path) for path in executables],
            "checkpoint": base._checkpoint_metadata(checkpoint, descriptors, reference)}


def _payload_digests(binding):
    return {name: binding.tensors[name].payload_sha256 for name in TENSOR_ORDER}


def _verify_payloads(binding, digests):
    for name in TENSOR_ORDER:
        _, read = base._read_interval(binding.tensors[name], f"{name} identity")
        if read["sha256"] != digests[name]:
            raise ConsumptionError("identity", f"payload changed during the run: {name}")


def _artifact_guard(record, name):
    path = Path(record["path"])
    try:
        size = path.stat().st_size
        sha256 = _file_sha256(path)
    except OSError as error:
        raise ConsumptionError(
            "identity", f"{name}: runtime artifact is unavailable: {error}") from None
    if size != record["bytes"] or sha256 != record["sha256"]:
        raise ConsumptionError("identity", f"{name}: runtime artifact changed during the run")


def _verify_artifacts(sequence, converted=None, descriptor_map=None):
    _artifact_guard(sequence, "sequence")
    if converted is not None:
        _artifact_guard({"path": converted.path, "bytes": converted.size,
                         "sha256": converted.sha256}, "converted wo_a")
    for trace, record in (descriptor_map or {}).items():
        _artifact_guard(record, f"run descriptor trace={trace}")


def _boundary(report, start, current, point):
    if current != start:
        raise ConsumptionError(
            "identity", f"source, executor, or checkpoint identity changed at {point}")
    report["evidence_window"].setdefault("boundaries", []).append(
        {"point": point, "stable": True})


def _binding_report(binding):
    items = {}
    for name in TENSOR_ORDER:
        tensor = binding.tensors[name]
        item = {"name": name, "path": tensor.path, "offset": tensor.offset,
                "length": tensor.length, "dtype": tensor.dtype,
                "shape": list(tensor.shape), "elements": len(tensor.codes),
                "payload": {"sha256": tensor.payload_sha256,
                            "storage": STORAGE[name]},
                "reads": [tensor.read]}
        if tensor.dtype == "BF16":
            item["widening"] = {
                "fp32_sha256": tensor.widened_sha256, "pass": True,
                "element_rule": "BF16 code << 16, verified exact round trip"}
        items[SHORT[name]] = item
    return items


def _mode_report(record):
    return {key: value for key, value in record.items() if key != "process"}


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE, *,
        steps=DEFAULT_STEPS, stage="formal", shape=MODEL_SHAPE, test_shape=False,
        executor_env=None, executor_sources=None, progress=None):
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
            or not MIN_STEPS <= steps <= MAX_STEPS or steps % 2 != 1):
        raise ConsumptionError(
            "argument", f"steps must be odd in [{MIN_STEPS}, {MAX_STEPS}]")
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
        initial = _identity(root, descriptors, executables, reference, executor_sources)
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
        report.update(checkpoint=str(binding.root), revision=binding.revision,
                      layer=LAYER,
                      shape={"dim": shape[0], "q_rank": shape[1], "heads": shape[2],
                             "head_dim": shape[3], "groups": shape[4],
                             "o_rank": shape[5], "index_heads": shape[6],
                             "index_head_dim": shape[7]})
        report["binding"] = _binding_report(binding)
        report["input_recipe"] = {
            "source": "ckpt_compressor.input_tokens accepted deterministic BF16 recipe",
            "semantics": "artificial finite BF16 token activations; x is shared by "
                         "Compressor and attention at each step",
        }
        report["inputs"] = [
            {"position": position, "elements": shape[0],
             "codes": [f"{code:04x}" for code in token],
             "sha256": _bits_sha(token, 2)}
            for position, token in enumerate(tokens)]
        report["initial_state"] = {"next_position": 0,
                                   "pending_kv": ["00000000"] * shape[3],
                                   "pending_score": ["00000000"] * shape[3]}
        digests = _payload_digests(binding)

        current_stage = "identity_start"
        start = _identity(root, descriptors, executables, reference, executor_sources)
        if start != initial:
            raise ConsumptionError("identity", "binding identity changed")
        base._check_clean(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        workdir = Path(tempfile.mkdtemp(prefix="p0052-compressed-attention-"))
        try:
            workdir.resolve().relative_to(root.resolve())
        except ValueError:
            pass
        else:
            raise ConsumptionError("argument", "working directory is inside checkpoint")
        report["working_directory"] = str(workdir)
        report["working_artifacts"] = {
            "directory": str(workdir),
            "retention": "runtime-only temporary files; not repository evidence",
            "identities_survive_cleanup": True,
            "note": "descriptor, sequence and converted payload may be removed "
                    "after the run; path/bytes/sha256 records in this report stay "
                    "authoritative, and no checkpoint weight is copied into the report",
        }
        sequence = write_sequence(workdir / "sequence.bin", tokens, shape)
        report["sequence"] = sequence
        _verify_artifacts(sequence)

        current_stage = "conversion_before"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_before")
        _verify_artifacts(sequence)
        current_stage = "conversion"
        converted = _convert(executables[0], binding, workdir,
                             envs.get(str(executables[0])), shape, note)
        report["conversion"] = {
            "executor": str(executables[0]),
            "raw": {
                "weight": {"name": WOA, "path": binding.tensors[WOA].path,
                           "offset": binding.tensors[WOA].offset,
                           "length": binding.tensors[WOA].length,
                           "payload_sha256": binding.tensors[WOA].payload_sha256},
                "scale": {"name": WOA_SCALE,
                          "path": binding.tensors[WOA_SCALE].path,
                          "offset": binding.tensors[WOA_SCALE].offset,
                          "length": binding.tensors[WOA_SCALE].length,
                          "payload_sha256": binding.tensors[WOA_SCALE].payload_sha256},
            },
            "converted": {"path": converted.path, "bytes": converted.size,
                          "sha256": converted.sha256,
                          "widened_sha256": converted.widened_sha256},
            "verification": converted.verification,
            "process": converted.process,
        }
        report["processes"].append(converted.process)
        current_stage = "conversion_after"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_after")
        _verify_artifacts(sequence, converted)
        _verify_payloads(binding, digests)
        note("conversion_done", bytes=converted.size)

        current_stage = "oracle_before"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_before")
        _verify_artifacts(sequence, converted)
        current_stage = "oracle"
        expected = oracle_steps(tokens, binding, steps, converted, shape, note)
        report["oracle"] = {
            "source": "ref/compressor.py::compressor_step + "
                      "ref/compressed_kv.py::compressed_kv + "
                      "ref/compressed_attention.py::_evaluate(observe=True)",
            "steps": steps, "compressor_calls": steps,
            "compressed_kv_calls": steps // RATIO,
            "attention_calls": steps,
            "reuse": "one fresh per-step composition shared by ordinary/trace and "
                     "every executor",
            "cost": cost_estimate(shape, steps),
            "records": [_step_report(record) for record in expected],
        }
        current_stage = "oracle_after"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_after")
        _verify_artifacts(sequence, converted)
        _verify_payloads(binding, digests)
        note("oracle_done", steps=steps)

        total = 0
        descriptors_text = {}
        for trace in (0, 1):
            text = descriptor_text(binding, steps, trace, converted, shape, sequence)
            target = workdir / f"run-trace{trace}.descriptor"
            descriptors_text[trace] = write_descriptor(target, text)
        _verify_artifacts(sequence, converted, descriptors_text)
        for executable in executables:
            record = {"path": str(executable), "sha256": _file_sha256(executable),
                      "modes": [], "pass": False}
            report["executors"].append(record)
            for trace in (0, 1):
                descriptor = descriptors_text[trace]
                current_stage = f"executor_before:{executable}:trace={trace}"
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference, executor_sources),
                    current_stage)
                _verify_artifacts(sequence, converted, descriptors_text)
                _verify_payloads(binding, digests)
                current_stage = f"execute:{executable}:trace={trace}"
                process = _execute_cli(
                    executable,
                    ["run", "--descriptor", descriptor["path"],
                     "--sequence", sequence["path"], "--trace", str(trace)],
                    current_stage, environment=envs.get(str(executable)),
                    identity={"descriptor": descriptor, "sequence": sequence})
                report["processes"].append(process)
                mode = {"trace": trace, "process": process, "pass": False}
                record["modes"].append(mode)
                current_stage = f"compare:{executable}:trace={trace}"
                parsed = parse_response(process["stdout"], binding, steps, trace,
                                        test_shape, shape)
                comparisons, fields = compare_steps(parsed, expected, trace, shape)
                total += comparisons
                mode.update({"comparisons": comparisons, "fields": fields, "pass": True})
                current_stage = f"executor_after:{executable}:trace={trace}"
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference, executor_sources),
                    current_stage)
                _verify_artifacts(sequence, converted, descriptors_text)
                _verify_payloads(binding, digests)
                note("executor", path=str(executable), trace=trace,
                     comparisons=comparisons)
            record["pass"] = True

        current_stage = "identity_end"
        _verify_artifacts(sequence, converted, descriptors_text)
        end = _identity(root, descriptors, executables, reference, executor_sources)
        base._check_clean(require_clean, end, "end")
        if start != end:
            raise ConsumptionError("identity", "identity drift at end")
        report["evidence_window"].update(end=end, stable=True)
        report["working_artifacts"]["removed_after_run"] = True
        shutil.rmtree(workdir, ignore_errors=True)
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


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0052 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], required=True, type=Path)
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help="odd sequence length in [5, 63]")
    parser.add_argument("--stage", choices=("formal", "worktree"), default="formal",
                        help="worktree is explicitly non-formal")
    parser.add_argument("--executor-source", action="append", default=[], type=Path,
                        help="executor C++ source for the identity window")
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = base._validate_report_target(args.checkpoint, args.json_path)
        report = run(args.checkpoint, args.exe, args.reference, steps=args.steps,
                     stage=args.stage, executor_sources=args.executor_source or None,
                     progress=_progress)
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
                   "failure": {"code": "io", "detail": str(error), "stage": "main"},
                   "command": [sys.executable, *sys.argv]}
        if target is not None:
            try:
                base._write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {error}", file=sys.stderr)
        return 2
    print(f"P0052 checkpoint {report['revision']}: {len(TENSOR_ORDER)} tensors; "
          f"{len(report['executors'])} executor(s); steps={report['steps']}; "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
