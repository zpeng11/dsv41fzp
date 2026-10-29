#!/usr/bin/env python3
"""P0054 independent expectations for single-token Reuse compressed attention.

Every numeric stage is rebuilt by calling the already accepted upper-level
expectation components directly:

* activation quantization, FP8 rows, RMSNorm and the local write-back from
  ``swa_attention_expected``;
* certified YaRN factors and rotation from ``rope_expected``;
* grouped BF16 output projection from ``bf16_grouped_expected``;
* selected main-row decoding from ``compressed_kv_expected``;
* the online sparse evaluator from ``swa_attention_expected.expected_sparse``.

The only new material is the external selection descriptor, which this module
validates and consumes exactly as the contract states.  It never imports
``ref``, never imports the Reuse module under test, never calls an old Full
entry, and never rebuilds an expectation from the implementation's trace.
"""

import math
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
import rope_expected  # noqa: E402
import swa_attention_expected as swa_expected  # noqa: E402
import test_formats as fmt  # noqa: E402

MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024)
WINDOW = swa_expected.WINDOW
TOPK = 512
RATIO = 2
ROPE_DIM = rope_expected.ROPE_DIM
CONTEXT = rope_expected.CONTEXT

OUTPUT_FIELDS = ("hidden_bf16", "current_kv_bf16")
TRACE_FIELDS = (
    "output", "rotated_q_bf16", "candidates_bf16", "indices",
    "attention_bf16", "inverse_bf16",
)
FAULTS = (
    "omit-compressed", "constant-main", "forward-base", "inverse-base",
    "unoffset-slots", "stale-current", "bypass-writeback",
)

_CONSTANT_MAIN = 0x3F80
_INF32 = 0x7F800000


def _shape(shape):
    try:
        values = tuple(shape)
    except TypeError as error:
        raise TypeError("shape must be a six-dimensional sequence") from error
    if len(values) != 6:
        raise ValueError("shape must contain D, R, A, L, G and O rank")
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("shape dimensions must be integers")
        if value <= 0:
            raise ValueError("shape dimensions must be positive")
    hidden, q_rank, heads, head_dim, groups, o_rank = values
    if hidden % 32 or q_rank % 32 or head_dim % 32:
        raise ValueError("D, R and L must be multiples of 32")
    if head_dim < ROPE_DIM:
        raise ValueError("L must preserve the rotary width")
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
    try:
        return tuple(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an encoded sequence") from error


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _require_finite_bf16(values, name):
    result = _sequence(values, name)
    for bits in result:
        if not isinstance(bits, int) or isinstance(bits, bool):
            raise TypeError(f"{name} must contain integer bit patterns")
        if not 0 <= bits <= 0xFFFF or (bits & 0x7F80) == 0x7F80:
            raise ValueError(f"{name} must contain finite BF16 encodings")
    return result


def _require_finite_fp32(values, name):
    result = _sequence(values, name)
    for bits in result:
        if not isinstance(bits, int) or isinstance(bits, bool):
            raise TypeError(f"{name} must contain integer bit patterns")
        if not 0 <= bits <= 0xFFFFFFFF or (bits & 0x7FFFFFFF) >= _INF32:
            raise ValueError(f"{name} must contain finite FP32 encodings")
    return result


def _byte_codes(values, name):
    result = _sequence(values, name)
    for code in result:
        if not isinstance(code, int) or isinstance(code, bool):
            raise TypeError(f"{name} must contain integer codes")
        if not 0 <= code <= 0xFF:
            raise ValueError(f"{name} contains an out-of-domain code")
    return result


def _matrix(matrix, name, shape):
    for attribute in ("n", "k", "w_codes", "scale_b"):
        if not hasattr(matrix, attribute):
            raise TypeError(f"{name} must be an FP8 matrix descriptor")
    n = _integer(matrix.n, f"{name}.n")
    k = _integer(matrix.k, f"{name}.k")
    if (n, k) != shape:
        raise ValueError(f"{name} shape does not match the reuse shape")
    codes = _byte_codes(matrix.w_codes, f"{name}.w_codes")
    scales = _byte_codes(matrix.scale_b, f"{name}.scale_b")
    if len(codes) != n * k:
        raise ValueError(f"{name}.w_codes length does not match its shape")
    if len(scales) != (n // 32) * (k // 32):
        raise ValueError(f"{name}.scale_b length does not match its shape")
    if any(code in (0x7F, 0xFF) for code in codes):
        raise ValueError(f"{name}.w_codes contains a NaN E4M3FN code")
    if 0xFF in scales:
        raise ValueError(f"{name}.scale_b contains a NaN scale code")
    return SimpleMatrix(n, k, codes, scales)


def _grouped(matrix, name, shape):
    for attribute in ("g", "n", "k", "weight_bf16"):
        if not hasattr(matrix, attribute):
            raise TypeError(f"{name} must be a BF16 grouped matrix descriptor")
    g = _integer(matrix.g, f"{name}.g")
    n = _integer(matrix.n, f"{name}.n")
    k = _integer(matrix.k, f"{name}.k")
    if (g, n, k) != shape:
        raise ValueError(f"{name} shape does not match the reuse groups")
    weights = _require_finite_bf16(matrix.weight_bf16, f"{name}.weight_bf16")
    if len(weights) != g * n * k:
        raise ValueError(f"{name}.weight_bf16 length does not match its shape")
    return SimpleGrouped(g, n, k, weights)


class SimpleMatrix:
    """Passive matrix view understood by the accepted expectation helpers."""

    __slots__ = ("n", "k", "w_codes", "scale_b")

    def __init__(self, n, k, w_codes, scale_b):
        self.n, self.k = n, k
        self.w_codes, self.scale_b = w_codes, scale_b


class SimpleGrouped:
    """Passive grouped BF16 view understood by the expectation helpers."""

    __slots__ = ("g", "n", "k", "weight_bf16")

    def __init__(self, g, n, k, weight_bf16):
        self.g, self.n, self.k = g, n, k
        self.weight_bf16 = weight_bf16


def _positive_main_scales(values):
    """Every declared row, including unselected slots, uses a positive scale."""
    for code in values:
        if not isinstance(code, int) or isinstance(code, bool):
            raise TypeError("main KV scales must be integer codes")
        if not 0 <= code <= 0xFF:
            raise ValueError("main KV scales must fit in one byte")
        value = fmt.expected_e4m3fn(code)
        if value is None or value <= 0:
            raise ValueError("main KV scales must be finite and strictly positive")


def _selection(selection, position, rows):
    for attribute in ("position", "visible_rows", "selected"):
        if not hasattr(selection, attribute):
            raise TypeError(f"selection must describe {attribute}")
    selected_position = _integer(selection.position, "selection.position")
    if selected_position != position:
        raise ValueError("selection.position must equal position")
    visible = _integer(selection.visible_rows, "selection.visible_rows")
    if visible != rows:
        raise ValueError("selection.visible_rows must equal N")
    raw = _sequence(selection.selected, "selection.selected")
    expected = min(TOPK, rows)
    if len(raw) != expected:
        raise ValueError("selection.selected length must equal min(K, N)")
    previous = -1
    for slot in raw:
        slot = _integer(slot, "selection.selected entry")
        if not 0 <= slot < rows:
            raise ValueError("selection.selected slot is outside [0, N)")
        if slot <= previous:
            raise ValueError("selection.selected must be strictly ascending")
        previous = slot
    return tuple(raw)


def _projection(inputs, params, shape):
    """Rebuild the projection/qr/forward chain from accepted component oracles."""
    hidden, q_rank, heads, head_dim, _, _ = shape
    codes, scales = swa_expected.expected_quant(inputs)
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
    return (tuple(codes), tuple(scales),
            swa_expected.expected_dequant_row(codes, scales))


def decode_main_row(history, slot, head_dim):
    """Independently decode one selected compact main-KV slot."""
    packed_stride = head_dim // 2
    scale_stride = head_dim // 16
    row = kv_expected.expected_reconstruct(
        history.main_packed[slot * packed_stride:(slot + 1) * packed_stride],
        history.main_scales[slot * scale_stride:(slot + 1) * scale_stride],
        "main_kv",
    )
    return _require_finite_bf16(row, "decoded main row")


def expected_reuse_compressed_attention(
    input_bf16, position, history, selection, params, *, shape=MODEL_SHAPE,
    fault=None, forward_profile="yarn", inverse_profile="yarn",
    forward_position=None, inverse_position=None,
):
    """Rebuild the Reuse composition and its contracted trace seams."""
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown reuse expectation fault")
    shape = _shape(shape)
    hidden, q_rank, heads, head_dim, groups, o_rank = shape
    position = _integer(position, "position")
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")
    forward_position = position if forward_position is None else forward_position
    inverse_position = position if inverse_position is None else inverse_position
    if fault == "forward-base":
        forward_profile = "base"
    if fault == "inverse-base":
        inverse_profile = "base"

    inputs = _require_finite_bf16(input_bf16, "input_bf16")
    if len(inputs) != hidden:
        raise ValueError("input_bf16 length must equal D")

    for attribute in ("swa_bf16", "main_packed", "main_scales"):
        if not hasattr(history, attribute):
            raise TypeError(f"history must describe {attribute}")
    for attribute in ("wq_a", "q_norm_weight_bf16", "wq_b", "wkv",
                      "kv_norm_weight_bf16", "wo_a", "wo_b", "sink_bits"):
        if not hasattr(params, attribute):
            raise TypeError(f"params must describe {attribute}")

    wq_a = _matrix(params.wq_a, "wq_a", (q_rank, hidden))
    wq_b = _matrix(params.wq_b, "wq_b", (heads * head_dim, q_rank))
    wkv = _matrix(params.wkv, "wkv", (head_dim, hidden))
    wo_b = _matrix(params.wo_b, "wo_b", (hidden, groups * o_rank))
    wo_a = _grouped(params.wo_a, "wo_a",
                    (groups, o_rank, heads * head_dim // groups))
    q_weight = _require_finite_bf16(
        params.q_norm_weight_bf16, "q_norm_weight_bf16")
    kv_weight = _require_finite_bf16(
        params.kv_norm_weight_bf16, "kv_norm_weight_bf16")
    sink = _require_finite_fp32(params.sink_bits, "sink_bits")
    if len(q_weight) != q_rank:
        raise ValueError("q_norm_weight_bf16 length must equal R")
    if len(kv_weight) != head_dim:
        raise ValueError("kv_norm_weight_bf16 length must equal L")
    if len(sink) != heads:
        raise ValueError("sink_bits length must equal A")

    local_rows = min(position, WINDOW - 1)
    compressed_rows = (position + 1) // RATIO
    swa = _require_finite_bf16(history.swa_bf16, "history.swa_bf16")
    if len(swa) != local_rows * head_dim:
        raise ValueError("history.swa_bf16 length does not match the position")
    main_packed = _byte_codes(history.main_packed, "history.main_packed")
    main_scales = _byte_codes(history.main_scales, "history.main_scales")
    if len(main_packed) != compressed_rows * head_dim // 2:
        raise ValueError("history.main_packed length does not match N")
    if len(main_scales) != compressed_rows * head_dim // 16:
        raise ValueError("history.main_scales length does not match N")
    _positive_main_scales(main_scales)

    if fault == "omit-compressed":
        selected = ()
    else:
        selected = _selection(selection, position, compressed_rows)

    params_view = SimpleMatrixView(
        wq_a, q_weight, wq_b, wkv, kv_weight, wo_a, wo_b, sink)
    _qr, projected_q, projected_kv = _projection(inputs, params_view, shape)
    rotated_q = _rotate(
        forward_position, forward_profile, projected_q,
        heads=heads, head_dim=head_dim)
    rotated_kv = _rotate(
        forward_position, forward_profile, projected_kv,
        heads=1, head_dim=head_dim)
    kv_codes, kv_scales, current_kv = _writeback(rotated_kv)
    if fault == "stale-current":
        if local_rows == 0:
            raise ValueError("the stale-current fault needs a local row")
        current_kv = tuple(
            swa[(local_rows - 1) * head_dim:local_rows * head_dim])
    elif fault == "bypass-writeback":
        current_kv = tuple(rotated_kv)

    source_rows = local_rows + 1
    candidates = tuple(swa) + tuple(current_kv)
    decoded = []
    for slot in selected:
        if fault == "constant-main":
            row = (_CONSTANT_MAIN,) * head_dim
        else:
            row = decode_main_row(history, slot, head_dim)
        decoded.append(row)
        candidates += tuple(row)

    local_indices = swa_expected.expected_indices(position)
    if fault == "unoffset-slots":
        compressed_indices = tuple(range(len(selected)))
    elif fault == "omit-compressed":
        compressed_indices = ()
    else:
        compressed_indices = tuple(
            source_rows + offset for offset in range(len(selected)))
    indices = tuple(local_indices) + compressed_indices

    attention = tuple(swa_expected.expected_sparse(
        rotated_q, candidates, source_rows + len(selected), indices,
        sink, heads, head_dim,
    )["output_bf16"])
    inverse = _rotate(
        inverse_position, inverse_profile, attention,
        heads=heads, head_dim=head_dim, inverse=True)
    middle, _accumulators = grouped_expected.expected_grouped(
        inverse, groups, o_rank, heads * head_dim // groups,
        tuple(wo_a.weight_bf16),
    )
    middle_codes, middle_scales = swa_expected.expected_quant(middle)
    hidden_result = tuple(swa_expected.expected_linear_codes(
        middle_codes, middle_scales, wo_b))

    return {
        "output": {"hidden_bf16": hidden_result,
                   "current_kv_bf16": tuple(current_kv)},
        "rotated_q_bf16": tuple(rotated_q),
        "rotated_kv_bf16": tuple(rotated_kv),
        "kv_codes": tuple(kv_codes),
        "kv_scales": tuple(kv_scales),
        "selected": tuple(selected),
        "candidates_bf16": tuple(candidates),
        "indices": tuple(indices),
        "attention_bf16": tuple(attention),
        "inverse_bf16": tuple(inverse),
        "source_rows": source_rows,
        "visible_rows": compressed_rows,
    }


class SimpleMatrixView:
    """Read-only params view holding already validated independent matrices."""

    __slots__ = ("wq_a", "q_norm_weight_bf16", "wq_b", "wkv",
                 "kv_norm_weight_bf16", "wo_a", "wo_b", "sink_bits")

    def __init__(self, wq_a, q_weight, wq_b, wkv, kv_weight, wo_a, wo_b,
                 sink):
        self.wq_a, self.q_norm_weight_bf16 = wq_a, q_weight
        self.wq_b, self.wkv, self.kv_norm_weight_bf16 = wq_b, wkv, kv_weight
        self.wo_a, self.wo_b, self.sink_bits = wo_a, wo_b, sink


def differs(left, right, fields=TRACE_FIELDS):
    """True when any contracted seam or formal output differs."""
    return any(left[name] != right[name] for name in fields)


__all__ = (
    "CONTEXT", "FAULTS", "MODEL_SHAPE", "OUTPUT_FIELDS", "RATIO", "ROPE_DIM",
    "TOPK", "TRACE_FIELDS", "WINDOW", "decode_main_row", "differs",
    "expected_reuse_compressed_attention",
)
