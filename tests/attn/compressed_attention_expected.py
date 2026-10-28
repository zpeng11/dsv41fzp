#!/usr/bin/env python3
"""P0052 independent expectations for explicit-history Full compressed attention.

The chain reuses only accepted independent expectation components: activation
quantization and FP8 dots (tests/quant), RMSNorm/grouped BF16 and certified YaRN
(tests/core), index_qk/main_kv FP4 packing and reconstruction plus the Full
indexer (tests/attn), and the online sparse evaluator from
tests/attn/test_sparse_attention.  The new seams (shared qr, local write-back,
candidate assembly, compact slot offset and branch visibility) are rebuilt here
from those components and exact bit-level arithmetic.  No helper from ref/ is
imported and no expectation calls the composition under test.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import bf16_grouped_expected as grouped_expected  # noqa: E402
import compressed_kv_expected as kv_expected  # noqa: E402
import full_indexer_expected as indexer_expected  # noqa: E402
import rope_expected  # noqa: E402
import swa_attention_expected as swa_expected  # noqa: E402
import test_formats as fmt  # noqa: E402

WINDOW = swa_expected.WINDOW
TOPK = indexer_expected.TOPK
RATIO = 2
ROPE_DIM = rope_expected.ROPE_DIM
CONTEXT = rope_expected.CONTEXT
expected_indices = swa_expected.expected_indices

OUTPUT_FIELDS = ("hidden_bf16", "current_kv_bf16")
TRACE_FIELDS = (
    "output", "qr_bf16", "projected_q_bf16", "projected_kv_bf16",
    "rotated_q_bf16", "rotated_kv_bf16", "kv_codes", "kv_scales",
    "selected", "candidates_bf16", "indices", "attention_bf16",
    "inverse_bf16",
)
FAULTS = (
    "qr-uses-x", "forward-base", "inverse-base", "omit-compressed",
    "wrong-selected", "constant-main", "stale-current", "bypass-writeback",
    "unoffset-slots",
)

_CONSTANT_MAIN = 0x3F80


def _shape(shape):
    try:
        values = tuple(shape)
    except TypeError as error:
        raise TypeError("shape must be an eight-dimensional sequence") from error
    if len(values) != 8:
        raise ValueError("shape must contain D, R, A, L, G, O rank, index heads and I")
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("shape dimensions must be integers")
        if value <= 0:
            raise ValueError("shape dimensions must be positive")
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = values
    if hidden % 32 or q_rank % 32 or head_dim % 32:
        raise ValueError("D, R and L must be multiples of 32")
    if head_dim < ROPE_DIM:
        raise ValueError("L must preserve the rotary width")
    if index_dim < ROPE_DIM or index_dim % 32:
        raise ValueError("I must preserve the rotary width and index groups")
    if (heads * head_dim) % 32:
        raise ValueError("A*L must satisfy the FP8 row group")
    if (heads * head_dim) % groups:
        raise ValueError("A*L must be divisible by G")
    if (groups * o_rank) % 32:
        raise ValueError("G*O rank must be a multiple of 32")
    return values


def _sequence(value, name):
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an encoded sequence")
    return tuple(value)


def _require_finite_bf16(values, name):
    for bits in values:
        if not isinstance(bits, int) or isinstance(bits, bool):
            raise TypeError(f"{name} must contain integer bit patterns")
        if not 0 <= bits <= 0xFFFF or (bits & 0x7F80) == 0x7F80:
            raise ValueError(f"{name} must contain finite BF16 encodings")


def _matrix(matrix, name):
    for attribute in ("n", "k", "w_codes", "scale_b"):
        if not hasattr(matrix, attribute):
            raise TypeError(f"{name} must be an FP8 matrix descriptor")
    return matrix


def _grouped(matrix, name):
    for attribute in ("g", "n", "k", "weight_bf16"):
        if not hasattr(matrix, attribute):
            raise TypeError(f"{name} must be a BF16 grouped matrix descriptor")
    return matrix


def _positive_main_scales(values):
    for code in values:
        if not isinstance(code, int) or isinstance(code, bool):
            raise TypeError("main KV scales must be integer codes")
        if not 0 <= code <= 0xFF:
            raise ValueError("main KV scales must fit in one byte")
        value = fmt.expected_e4m3fn(code)
        if value is None or value <= 0:
            raise ValueError("main KV scales must be finite and strictly positive")


def _projection(input_bf16, params, shape):
    """Rebuild pre_rope_projection_with_qr from the accepted component oracles."""
    hidden, q_rank, heads, head_dim, _, _, _, _ = shape
    codes, scales = swa_expected.expected_quant(input_bf16)
    q_a = swa_expected.expected_linear_codes(codes, scales, params.wq_a)
    qr = swa_expected.expected_rms(q_a, params.q_norm_weight_bf16)
    qr_codes, qr_scales = swa_expected.expected_quant(qr)
    projected_q = swa_expected.expected_linear_codes(
        qr_codes, qr_scales, params.wq_b)
    kv_projected = swa_expected.expected_linear_codes(
        codes, scales, params.wkv)
    projected_kv = swa_expected.expected_rms(
        kv_projected, params.kv_norm_weight_bf16)
    return qr, tuple(projected_q), tuple(projected_kv)


def _rotate(position, profile, values, *, heads, head_dim, inverse=False):
    factors = rope_expected.factors(position, profile)
    output, _ = rope_expected.rotate(
        tuple(values), factors["cos_bits"], factors["sin_bits"],
        heads=heads, head_dim=head_dim, rope_dim=ROPE_DIM, inverse=inverse,
    )
    return tuple(output)


def _writeback(rotated_kv):
    codes, scales = swa_expected.expected_quant(rotated_kv)
    return tuple(codes), tuple(scales), swa_expected.expected_dequant_row(codes, scales)


def decode_main_row(history, slot, head_dim):
    """Independently decode one selected compact main-KV slot."""
    packed_stride = head_dim // 2
    scale_stride = head_dim // 16
    row = kv_expected.expected_reconstruct(
        history.main_packed[slot * packed_stride:(slot + 1) * packed_stride],
        history.main_scales[slot * scale_stride:(slot + 1) * scale_stride],
        "main_kv",
    )
    _require_finite_bf16(row, "decoded main row")
    return row


def _selected_slots(input_bf16, qr, position, history, params, shape, fault):
    hidden, q_rank, _, _, _, _, index_heads, index_dim = shape
    if not hasattr(history, "index"):
        raise TypeError("history must describe the Full indexer rows")
    if not hasattr(params, "indexer"):
        raise TypeError("params must describe the Full indexer parameters")
    index_qr = tuple(input_bf16) if fault == "qr-uses-x" else tuple(qr)
    if len(index_qr) != q_rank:
        raise ValueError("the qr wiring fault needs D equal to R")
    result = indexer_expected.expected_full_indexer(
        input_bf16, index_qr, position, history.index, params.indexer,
        dim=hidden, q_rank=q_rank, heads=index_heads, index_head_dim=index_dim,
    )
    return tuple(result["output"])


def _faulty_selection(selected, fault):
    if fault == "omit-compressed":
        return ()
    if fault == "wrong-selected":
        if not selected:
            return ()
        return (selected[0],) + tuple(selected[:-1])
    return tuple(selected)


def expected_compressed_attention(
    input_bf16, position, history, params, *, shape=(5120, 1280, 64, 512, 8,
    1024, 32, 128), max_precision=12288, fault=None, forward_profile="yarn",
    inverse_profile="yarn", forward_position=None, inverse_position=None,
):
    """Rebuild the public/private composition and every contracted trace seam."""
    del max_precision
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown compressed-attention expectation fault")
    shape = _shape(shape)
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    if not isinstance(position, int) or isinstance(position, bool):
        raise TypeError("position must be an integer")
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")
    forward_position = position if forward_position is None else forward_position
    inverse_position = position if inverse_position is None else inverse_position
    if fault == "forward-base":
        forward_profile = "base"
    if fault == "inverse-base":
        inverse_profile = "base"

    inputs = _sequence(input_bf16, "input_bf16")
    if len(inputs) != hidden:
        raise ValueError("input_bf16 length must equal D")
    _require_finite_bf16(inputs, "input_bf16")
    for attribute in ("wq_a", "q_norm_weight_bf16", "wq_b", "wkv",
                      "kv_norm_weight_bf16", "indexer", "wo_a", "wo_b",
                      "sink_bits"):
        if not hasattr(params, attribute):
            raise TypeError(f"params must describe {attribute}")
    _matrix(params.wq_a, "wq_a")
    _matrix(params.wq_b, "wq_b")
    _matrix(params.wkv, "wkv")
    _matrix(params.wo_b, "wo_b")
    _grouped(params.wo_a, "wo_a")

    local_rows = min(position, WINDOW - 1)
    compressed_rows = (position + 1) // RATIO
    for attribute in ("swa_bf16", "main_packed", "main_scales", "index"):
        if not hasattr(history, attribute):
            raise TypeError(f"history must describe {attribute}")
    swa = _sequence(history.swa_bf16, "history.swa_bf16")
    if len(swa) != local_rows * head_dim:
        raise ValueError("history.swa_bf16 length does not match the position")
    _require_finite_bf16(swa, "history.swa_bf16")
    main_packed = _sequence(history.main_packed, "history.main_packed")
    main_scales = _sequence(history.main_scales, "history.main_scales")
    if len(main_packed) != compressed_rows * head_dim // 2:
        raise ValueError("history.main_packed length does not match N")
    if len(main_scales) != compressed_rows * head_dim // 16:
        raise ValueError("history.main_scales length does not match N")
    _positive_main_scales(main_scales)
    if not hasattr(history.index, "packed") or not hasattr(history.index, "scales"):
        raise TypeError("history.index must describe packed and scales")
    index_packed = _sequence(history.index.packed, "history.index.packed")
    index_scales = _sequence(history.index.scales, "history.index.scales")
    if len(index_packed) != compressed_rows * index_dim // 2:
        raise ValueError("history.index.packed length does not match N")
    if len(index_scales) != compressed_rows * index_dim // 32:
        raise ValueError("history.index.scales length does not match N")

    qr, projected_q, projected_kv = _projection(inputs, params, shape)
    rotated_q = _rotate(
        forward_position, forward_profile, projected_q,
        heads=heads, head_dim=head_dim)
    rotated_kv = _rotate(
        forward_position, forward_profile, projected_kv,
        heads=1, head_dim=head_dim)
    kv_codes, kv_scales, current_kv = _writeback(rotated_kv)
    if fault == "stale-current":
        if local_rows == 0:
            raise ValueError("the stale-current fault needs at least one local row")
        current_kv = tuple(swa[(local_rows - 1) * head_dim:local_rows * head_dim])
    elif fault == "bypass-writeback":
        current_kv = tuple(rotated_kv)

    selected = _selected_slots(
        inputs, qr, position, history, params, shape, fault)
    selected = _faulty_selection(selected, fault)
    if len(selected) > min(TOPK, compressed_rows):
        raise ValueError("selected slots exceed the visible compressed prefix")

    source_rows = local_rows + 1
    candidates = tuple(swa) + tuple(current_kv)
    decoded = []
    for slot in selected:
        if not isinstance(slot, int) or isinstance(slot, bool):
            raise TypeError("selected slots must be integers")
        if not 0 <= slot < compressed_rows:
            raise ValueError("selected slot is outside the visible history")
        if fault == "constant-main":
            row = (_CONSTANT_MAIN,) * head_dim
        else:
            row = decode_main_row(history, slot, head_dim)
        decoded.append(row)
        candidates += tuple(row)

    local_indices = swa_expected.expected_indices(position)
    if fault == "unoffset-slots":
        compressed_indices = tuple(selected)
    else:
        compressed_indices = tuple(
            source_rows + offset for offset in range(len(selected)))
    indices = tuple(local_indices) + compressed_indices
    if len(indices) != len(local_indices) + len(selected):
        raise ValueError("candidate slot count is inconsistent")

    attention = tuple(swa_expected.expected_sparse(
        rotated_q, candidates, source_rows + len(selected), indices,
        params.sink_bits, heads, head_dim,
    )["output_bf16"])
    inverse = _rotate(
        inverse_position, inverse_profile, attention,
        heads=heads, head_dim=head_dim, inverse=True)
    middle, _accumulators = grouped_expected.expected_grouped(
        inverse, groups, o_rank, heads * head_dim // groups,
        tuple(params.wo_a.weight_bf16),
    )
    middle_codes, middle_scales = swa_expected.expected_quant(middle)
    hidden_result = tuple(swa_expected.expected_linear_codes(
        middle_codes, middle_scales, params.wo_b))

    return {
        "output": {"hidden_bf16": hidden_result,
                   "current_kv_bf16": tuple(current_kv)},
        "qr_bf16": tuple(qr),
        "projected_q_bf16": tuple(projected_q),
        "projected_kv_bf16": tuple(projected_kv),
        "rotated_q_bf16": tuple(rotated_q),
        "rotated_kv_bf16": tuple(rotated_kv),
        "kv_codes": tuple(kv_codes),
        "kv_scales": tuple(kv_scales),
        "selected": tuple(selected),
        "candidates_bf16": tuple(candidates),
        "indices": tuple(indices),
        "attention_bf16": tuple(attention),
        "inverse_bf16": tuple(inverse),
    }


def differs(left, right, fields=TRACE_FIELDS):
    """True when any contracted seam or formal output differs."""
    return any(left[name] != right[name] for name in fields)


__all__ = (
    "CONTEXT", "FAULTS", "OUTPUT_FIELDS", "RATIO", "ROPE_DIM", "TOPK",
    "TRACE_FIELDS", "WINDOW", "decode_main_row", "differs",
    "expected_compressed_attention", "expected_indices",
)
