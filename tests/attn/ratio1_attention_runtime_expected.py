#!/usr/bin/env python3
"""P0061 independent expectations for one ratio-1 runtime step.

The step is rebuilt only from accepted test-side expectations:

* ``ratio1_kv_expected`` for this step's same-source main and index row,
* ``ratio1_attention_expected`` for the visible ``p + 1`` row Full closure.

This module owns only the runtime seams: the explicit prefix metadata, the
same-step dual-row append, the local-window roll and the unified commit.  No
helper from ``ref/`` is imported and no expectation calls the composition under
test.  A recorded fault completes an evaluable wrong step, so a wrong result is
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

import compressed_attention_expected as shared_expected  # noqa: E402
import ratio1_attention_expected as attention_expected  # noqa: E402
import ratio1_kv_expected as kv_expected  # noqa: E402

WINDOW = attention_expected.WINDOW
TOPK = attention_expected.TOPK
CONTEXT = attention_expected.CONTEXT
ROPE_DIM = attention_expected.ROPE_DIM
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128)

STATE_FIELDS = (
    "next_position", "main_packed", "main_scales", "index_packed",
    "index_scales", "swa_bf16",
)
OUTPUT_FIELDS = ("state", "attention")
TRACE_FIELDS = ("output", "qr_bf16")
FAULTS = (
    "stale-current-row", "stale-prefix", "wrong-selection",
    "pool-from-selection", "window-not-rolled",
)

_ATTENTION_FAULTS = {
    "wrong-selection": "wrong-selected",
    "pool-from-selection": "pool-from-selected",
}


@dataclass(frozen=True)
class ExpectedState:
    """The six frozen runtime-state fields, each holding its valid prefix."""

    next_position: int
    main_packed: tuple
    main_scales: tuple
    index_packed: tuple
    index_scales: tuple
    swa_bf16: tuple


def make_state(next_position, main_packed, main_scales, index_packed,
               index_scales, swa_bf16):
    """Build an expected state from already valid payloads."""
    return ExpectedState(
        next_position, tuple(main_packed), tuple(main_scales),
        tuple(index_packed), tuple(index_scales), tuple(swa_bf16),
    )


def empty_state(shape=MODEL_SHAPE):
    """Return the canonical p=0 state with every valid prefix empty."""
    shared_expected._shape(shape)
    return ExpectedState(0, (), (), (), (), ())


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _codes(values, name, length, low, high):
    values = shared_expected._sequence(values, name)
    if len(values) != length:
        raise ValueError(f"{name} length does not match its prefix")
    for code in values:
        if not isinstance(code, int) or isinstance(code, bool):
            raise TypeError(f"{name} must contain integer codes")
        if not low <= code <= high:
            raise ValueError(f"{name} contains an out-of-domain code")
    return values


def _finite_bf16(values, name, length):
    values = shared_expected._sequence(values, name)
    if len(values) != length:
        raise ValueError(f"{name} length does not match its prefix")
    shared_expected._require_finite_bf16(values, name)
    return values


def _state_payload(state, position, shape):
    """Check the complete committed prefix before any step evaluation."""
    for name in STATE_FIELDS:
        if not hasattr(state, name):
            raise TypeError(f"state must describe {name}")
    next_position = _integer(state.next_position, "state.next_position")
    if next_position != position:
        raise ValueError("state.next_position must equal position")
    _, _, _, head_dim, _, _, _, index_dim = shape
    rows = position
    local_rows = min(position, WINDOW - 1)
    main_packed = _codes(
        state.main_packed, "state.main_packed", rows * head_dim // 2, 0, 0xFF)
    main_scales = _codes(
        state.main_scales, "state.main_scales", rows * head_dim // 16, 1, 0x7E)
    index_packed = _codes(
        state.index_packed, "state.index_packed", rows * index_dim // 2, 0, 0xFF)
    index_scales = _codes(
        state.index_scales, "state.index_scales", rows * index_dim // 32, 0, 0xFE)
    swa = _finite_bf16(
        state.swa_bf16, "state.swa_bf16", local_rows * head_dim)
    return ExpectedState(
        next_position, main_packed, main_scales, index_packed, index_scales,
        swa,
    )


def _rows(values, width):
    return [tuple(values[index:index + width])
            for index in range(0, len(values), width)]


def _flatten(rows):
    return tuple(value for row in rows for value in row)


def _visible_history(state, rows, fault, position, head_dim, index_dim):
    """Append this step's dual row and apply the recorded wrong-prefix variant."""
    main_packed = _rows(state.main_packed, head_dim // 2)
    main_scales = _rows(state.main_scales, head_dim // 16)
    index_packed = _rows(state.index_packed, index_dim // 2)
    index_scales = _rows(state.index_scales, index_dim // 32)
    produced = rows["output"]
    main_packed.append(tuple(produced["main_packed"]))
    main_scales.append(tuple(produced["main_scales"]))
    index_packed.append(tuple(produced["index_packed"]))
    index_scales.append(tuple(produced["index_scales"]))
    if fault == "stale-current-row":
        if position < 1:
            raise ValueError("the stale-current-row fault needs a previous row")
        main_packed[-1] = main_packed[-2]
        main_scales[-1] = main_scales[-2]
        index_packed[-1] = index_packed[-2]
        index_scales[-1] = index_scales[-2]
    elif fault == "stale-prefix":
        if position < 2:
            raise ValueError("the stale-prefix fault needs two previous rows")
        main_packed[position - 1] = main_packed[position - 2]
        main_scales[position - 1] = main_scales[position - 2]
        index_packed[position - 1] = index_packed[position - 2]
        index_scales[position - 1] = index_scales[position - 2]
    return SimpleNamespace(
        swa_bf16=state.swa_bf16,
        main_packed=_flatten(main_packed),
        main_scales=_flatten(main_scales),
        index=SimpleNamespace(
            packed=_flatten(index_packed), scales=_flatten(index_scales)),
    )


def _roll(swa, current_kv, position, head_dim):
    """Append the current local row and retain only the last min(p+1, W-1) rows."""
    combined = tuple(swa) + tuple(current_kv)
    keep = min(position + 1, WINDOW - 1)
    return combined[len(combined) - keep * head_dim:] if keep else ()


def expected_step(input_bf16, position, state, params, *, shape=MODEL_SHAPE,
                  max_precision=12288, observe=False, fault=None):
    """Evaluate one runtime step and return the committed state plus attention."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown runtime expectation fault")
    shape = shared_expected._shape(shape)
    position = _integer(position, "position")
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")
    if not hasattr(params, "kv") or not hasattr(params, "attention"):
        raise TypeError("params must describe kv and attention")
    state = _state_payload(state, position, shape)
    _, _, _, head_dim, _, _, _, index_dim = shape

    rows = kv_expected.expected_ratio1_kv(
        input_bf16, position, params.kv,
        dim=shape[0], head_dim=head_dim, index_head_dim=index_dim,
        max_precision=max_precision,
    )
    history = _visible_history(
        state, rows, fault, position, head_dim, index_dim)
    attention_result = attention_expected.expected_ratio1_attention(
        input_bf16, position, history, params.attention, shape=shape,
        max_precision=max_precision, fault=_ATTENTION_FAULTS.get(fault),
    )
    produced = rows["output"]
    swa = _roll(
        state.swa_bf16, attention_result["output"]["current_kv_bf16"],
        position, head_dim,
    )
    if fault == "window-not-rolled":
        swa = tuple(state.swa_bf16)
    next_state = ExpectedState(
        position + 1,
        state.main_packed + tuple(produced["main_packed"]),
        state.main_scales + tuple(produced["main_scales"]),
        state.index_packed + tuple(produced["index_packed"]),
        state.index_scales + tuple(produced["index_scales"]),
        swa,
    )
    return {
        "state": next_state,
        "attention": attention_result,
        "qr_bf16": tuple(attention_result["qr_bf16"]),
        "rows": rows,
    }


def output_differs(left, right,
                   fields=("hidden_bf16", "current_kv_bf16", "selection")):
    """True when any formal attention field differs."""
    left_output = left["attention"]["output"]
    right_output = right["attention"]["output"]
    return any(left_output[name] != right_output[name] for name in fields)


def state_differs(left, right):
    """True when any committed state field differs."""
    return any(getattr(left["state"], name) != getattr(right["state"], name)
               for name in STATE_FIELDS)


def differs(left, right):
    """True when the formal output or the committed state differs."""
    return output_differs(left, right) or state_differs(left, right)


expected_ratio1_attention_runtime = expected_step


__all__ = (
    "CONTEXT", "FAULTS", "MODEL_SHAPE", "OUTPUT_FIELDS", "ROPE_DIM",
    "STATE_FIELDS", "TOPK", "TRACE_FIELDS", "WINDOW", "ExpectedState",
    "differs", "empty_state", "expected_ratio1_attention_runtime",
    "expected_step", "make_state", "output_differs", "state_differs",
)
