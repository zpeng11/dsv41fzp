#!/usr/bin/env python3
"""P0053 independent expectations for one single-sequence runtime step.

The stateful composition is rebuilt only from the already reviewed independent
expectation modules: ``compressor_expected`` forms or completes the pending
group, ``compressed_kv_expected`` derives the two completed rows, and
``compressed_attention_expected`` consumes the visible two-way history.  This
module owns only the runtime seams: explicit state metadata, phase checks,
history visibility, local-window rolling and the unified commit.

No helper from ``ref/`` is imported and no expectation calls the module under
test.  Faults complete a wrong but still evaluable history, so a wrong result is
compared numerically with the correct baseline instead of being counted as a
rejection.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import compressed_attention_expected as attention_expected  # noqa: E402
import compressed_kv_expected as kv_expected  # noqa: E402
import compressor_expected as compressor_expected  # noqa: E402

WINDOW = attention_expected.WINDOW
TOPK = attention_expected.TOPK
RATIO = attention_expected.RATIO
CONTEXT = attention_expected.CONTEXT
ROPE_DIM = attention_expected.ROPE_DIM
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128)

STATE_FIELDS = (
    "next_position", "pending_kv_bits", "pending_score_bits", "main_packed",
    "main_scales", "index_packed", "index_scales", "swa_bf16",
)
OUTPUT_FIELDS = ("state", "hidden_bf16", "current_kv_bf16")
TRACE_FIELDS = ("output", "latent_bf16", "selected")
FAULTS = ("omit-completed", "swap-completed", "dual-slot-mismatch",
          "stale-window")

_INF16 = 0x7F80
_INF32 = 0x7F800000
_MAX32 = 0xFFFFFFFF


@dataclass(frozen=True)
class ExpectedState:
    """The eight frozen runtime-state fields, each holding its valid prefix."""

    next_position: int
    pending_kv_bits: tuple
    pending_score_bits: tuple
    main_packed: tuple
    main_scales: tuple
    index_packed: tuple
    index_scales: tuple
    swa_bf16: tuple


def make_state(next_position, pending_kv_bits, pending_score_bits, main_packed,
               main_scales, index_packed, index_scales, swa_bf16):
    """Build an expected state from already valid payloads."""
    return ExpectedState(
        next_position, tuple(pending_kv_bits), tuple(pending_score_bits),
        tuple(main_packed), tuple(main_scales), tuple(index_packed),
        tuple(index_scales), tuple(swa_bf16),
    )


def empty_state(shape=MODEL_SHAPE):
    """Return the canonical p=0 state: positive-zero pending and empty history."""
    _, _, _, head_dim, _, _, _, index_dim = _shape(shape)
    return ExpectedState(
        0, (0,) * head_dim, (0,) * head_dim, (), (), (), (), (),
    )


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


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


def _sequence(values, name, length):
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an encoded sequence")
    try:
        result = tuple(values)
    except TypeError as error:
        raise TypeError(f"{name} must be an encoded sequence") from error
    if len(result) != length:
        raise ValueError(f"{name} length does not match its metadata")
    return result


def _encoded_bf16(values, name, length):
    result = _sequence(values, name, length)
    for bits in result:
        if not isinstance(bits, int) or isinstance(bits, bool):
            raise TypeError(f"{name} must contain integer bit patterns")
        if not 0 <= bits <= 0xFFFF or (bits & 0x7F80) == _INF16:
            raise ValueError(f"{name} must contain finite BF16 encodings")
    return result


def _encoded_fp32(values, name, length):
    result = _sequence(values, name, length)
    for bits in result:
        if not isinstance(bits, int) or isinstance(bits, bool):
            raise TypeError(f"{name} must contain integer bit patterns")
        if not 0 <= bits <= _MAX32 or (bits & 0x7FFFFFFF) >= _INF32:
            raise ValueError(f"{name} must contain finite FP32 encodings")
    return result


def _byte_codes(values, name, length, low, high):
    result = _sequence(values, name, length)
    for code in result:
        if not isinstance(code, int) or isinstance(code, bool):
            raise TypeError(f"{name} must contain integer codes")
        if not low <= code <= high:
            raise ValueError(f"{name} contains an out-of-domain code")
    return result


def _rows(values, width, count):
    return [tuple(values[index * width:(index + 1) * width])
            for index in range(count)]


def _flatten(rows):
    return tuple(value for row in rows for value in row)


def _state_payload(state, position, shape):
    """Check complete state metadata, then snapshot and validate every field."""
    for name in STATE_FIELDS:
        if not hasattr(state, name):
            raise TypeError(f"state must describe {name}")
    next_position = _integer(state.next_position, "state.next_position")
    if next_position != position:
        raise ValueError("state.next_position must equal position")
    _, _, _, head_dim, _, _, _, index_dim = shape
    rows = position // RATIO
    local_rows = min(position, WINDOW - 1)
    lengths = (
        ("pending_kv_bits", head_dim),
        ("pending_score_bits", head_dim),
        ("main_packed", rows * head_dim // 2),
        ("main_scales", rows * head_dim // 16),
        ("index_packed", rows * index_dim // 2),
        ("index_scales", rows * index_dim // 32),
        ("swa_bf16", local_rows * head_dim),
    )
    raw = {}
    for name, length in lengths:
        raw[name] = _sequence(getattr(state, name), f"state.{name}", length)

    pending_kv = _encoded_fp32(
        raw["pending_kv_bits"], "state.pending_kv_bits", head_dim)
    pending_score = _encoded_fp32(
        raw["pending_score_bits"], "state.pending_score_bits", head_dim)
    if position % RATIO == 0 and (any(pending_kv) or any(pending_score)):
        raise ValueError("even-position pending rows must be positive zero")
    main_packed = _byte_codes(
        raw["main_packed"], "state.main_packed", rows * head_dim // 2, 0, 0xFF)
    main_scales = _byte_codes(
        raw["main_scales"], "state.main_scales", rows * head_dim // 16, 1, 0x7E)
    index_packed = _byte_codes(
        raw["index_packed"], "state.index_packed", rows * index_dim // 2, 0, 0xFF)
    index_scales = _byte_codes(
        raw["index_scales"], "state.index_scales", rows * index_dim // 32, 0, 0xFE)
    swa = _encoded_bf16(raw["swa_bf16"], "state.swa_bf16",
                        local_rows * head_dim)
    return ExpectedState(
        next_position, pending_kv, pending_score, main_packed, main_scales,
        index_packed, index_scales, swa,
    )


def _roll(old_swa, current_kv, position, head_dim):
    """Append the current row and retain only the last min(p+1, W-1) rows."""
    combined = tuple(old_swa) + tuple(current_kv)
    keep = min(position + 1, WINDOW - 1)
    return combined[len(combined) - keep * head_dim:] if keep else ()


def _visible_history(state, completed, rows, fault, head_dim, index_dim):
    """Return the two-way history visible to this step's attention."""
    main_rows = _rows(state.main_packed, head_dim // 2, state.next_position // RATIO)
    main_scales = _rows(state.main_scales, head_dim // 16,
                        state.next_position // RATIO)
    index_rows = _rows(state.index_packed, index_dim // 2,
                       state.next_position // RATIO)
    index_scales = _rows(state.index_scales, index_dim // 32,
                         state.next_position // RATIO)
    if completed:
        main_rows = main_rows + [tuple(rows["main_packed"])]
        main_scales = main_scales + [tuple(rows["main_scales"])]
        index_rows = index_rows + [tuple(rows["index_packed"])]
        index_scales = index_scales + [tuple(rows["index_scales"])]
        if fault in FAULTS[:3] and len(main_rows) < 2:
            raise ValueError("the completed-row fault needs a previous slot")
        if fault == "omit-completed":
            main_rows[-1] = main_rows[-2]
            main_scales[-1] = main_scales[-2]
            index_rows[-1] = index_rows[-2]
            index_scales[-1] = index_scales[-2]
        elif fault == "swap-completed":
            main_rows[-1], main_rows[-2] = main_rows[-2], main_rows[-1]
            main_scales[-1], main_scales[-2] = main_scales[-2], main_scales[-1]
            index_rows[-1], index_rows[-2] = index_rows[-2], index_rows[-1]
            index_scales[-1], index_scales[-2] = index_scales[-2], index_scales[-1]
        elif fault == "dual-slot-mismatch":
            main_rows[-1], main_rows[-2] = main_rows[-2], main_rows[-1]
            main_scales[-1], main_scales[-2] = main_scales[-2], main_scales[-1]
    return SimpleNamespace(
        swa_bf16=state.swa_bf16,
        main_packed=_flatten(main_rows),
        main_scales=_flatten(main_scales),
        index=SimpleNamespace(packed=_flatten(index_rows),
                              scales=_flatten(index_scales)),
    )


def expected_step(input_bf16, position, state, params, *, shape=MODEL_SHAPE,
                  max_precision=12288, observe=False, fault=None):
    """Evaluate one runtime step and return the committed state plus outputs."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    shape = _shape(shape)
    position = _integer(position, "position")
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown runtime expectation fault")
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape

    inputs = _encoded_bf16(input_bf16, "input_bf16", hidden)
    for owner, names in (
            ("compressor", ("wkv_weight_bf16", "wgate_weight_bf16",
                            "norm_weight_bf16")),
            ("compressed_kv", ("wk_weight_bf16", "k_norm_weight_bf16")),
            ("attention", ("wq_a", "q_norm_weight_bf16", "wq_b", "wkv",
                           "kv_norm_weight_bf16", "indexer", "wo_a", "wo_b",
                           "sink_bits"))):
        if not hasattr(params, owner):
            raise TypeError(f"params must describe {owner}")
        for name in names:
            if not hasattr(getattr(params, owner), name):
                raise TypeError(f"params.{owner} must describe {name}")
    state = _state_payload(state, position, shape)
    rows_before = position // RATIO

    compressor_result = compressor_expected.expected_step(
        inputs, position, state.pending_kv_bits, state.pending_score_bits,
        params.compressor.wkv_weight_bf16,
        params.compressor.wgate_weight_bf16,
        params.compressor.norm_weight_bf16,
        dim=hidden, head_dim=head_dim,
    )
    completed = compressor_result["latent_bf16"] is not None
    if completed:
        rows = kv_expected.expected_compressed_kv(
            compressor_result["latent_bf16"], position,
            params.compressed_kv.wk_weight_bf16,
            params.compressed_kv.k_norm_weight_bf16,
            head_dim=head_dim, index_head_dim=index_dim,
        )
        next_main = state.main_packed + tuple(rows["main_packed"])
        next_main_scales = state.main_scales + tuple(rows["main_scales"])
        next_index = state.index_packed + tuple(rows["index_packed"])
        next_index_scales = state.index_scales + tuple(rows["index_scales"])
    else:
        rows = None
        next_main = state.main_packed
        next_main_scales = state.main_scales
        next_index = state.index_packed
        next_index_scales = state.index_scales

    history = _visible_history(state, completed, rows, fault, head_dim,
                               index_dim)
    attention_result = attention_expected.expected_compressed_attention(
        inputs, position, history, params.attention, shape=shape,
        max_precision=max_precision,
    )
    current_kv = tuple(attention_result["output"]["current_kv_bf16"])
    swa_next = _roll(state.swa_bf16, current_kv, position, head_dim)
    if fault == "stale-window":
        if min(position, WINDOW - 1) != WINDOW - 1:
            raise ValueError("the stale-window fault needs a full local window")
        swa_next = tuple(state.swa_bf16)

    next_state = ExpectedState(
        compressor_result["next_position"],
        tuple(compressor_result["pending_kv_bits"]),
        tuple(compressor_result["pending_score_bits"]),
        next_main, next_main_scales, next_index, next_index_scales, swa_next,
    )
    return {
        "state": next_state,
        "hidden_bf16": tuple(attention_result["output"]["hidden_bf16"]),
        "current_kv_bf16": current_kv,
        "latent_bf16": (None if compressor_result["latent_bf16"] is None
                        else tuple(compressor_result["latent_bf16"])),
        "selected": tuple(attention_result["selected"]),
        "rows_before": rows_before,
        "completed": completed,
    }


def differs(left, right, fields=("hidden_bf16", "current_kv_bf16",
                                 "latent_bf16", "selected")):
    """True when any contracted seam or formal output differs."""
    return any(left[name] != right[name] for name in fields)


def state_differs(left, right):
    """True when any of the eight committed state fields differs."""
    return any(getattr(left, name) != getattr(right, name) for name in STATE_FIELDS)


__all__ = (
    "CONTEXT", "FAULTS", "MODEL_SHAPE", "OUTPUT_FIELDS", "RATIO", "ROPE_DIM",
    "STATE_FIELDS", "TOPK", "TRACE_FIELDS", "WINDOW", "ExpectedState",
    "differs", "empty_state", "expected_step", "make_state", "state_differs",
)
