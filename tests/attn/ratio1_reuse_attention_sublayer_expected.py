#!/usr/bin/env python3
"""P0066 independent component expectation for the ratio-1 Reuse residual sublayer.

Only accepted test-side expectations are composed here: ``mhc_expected`` for
``hc_mixes`` / ``hc_pre`` / ``rms_norm`` / ``hc_post`` and
``ratio1_reuse_attention_expected`` for the Reuse step.  The progress and window
rule is restated directly from the reviewed contract.  This module imports no
``ref/`` module and never calls the composition under test.  The fault names
model controlled wrong wiring on the same material; they are not claims about
natural failures or an expanded success domain.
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

import mhc_expected  # noqa: E402
import ratio1_reuse_attention_expected as reuse_expected  # noqa: E402

WINDOW = reuse_expected.WINDOW
TOPK = reuse_expected.TOPK
CONTEXT = reuse_expected.CONTEXT
MODEL_SHAPE = reuse_expected.MODEL_SHAPE
OUTPUT_FIELDS = ("state", "residual_bf16", "next_pre_bits", "current_kv_bf16")
TRACE_FIELDS = (
    "output", "collapsed_bf16", "normalized_bf16", "attention_hidden_bf16",
)
FAULTS = (
    "reinject-next-pre", "omit-residual", "bypass-normalize",
    "wrong-norm-weight", "runtime-sees-collapsed", "post-uses-normalized",
    "source-local-window",
)


@dataclass(frozen=True)
class ExpectedState:
    """The Reuse runtime state as an independent tuple value."""

    next_position: int
    swa_bf16: tuple


def _state_payload(state):
    return ExpectedState(state.next_position, tuple(state.swa_bf16))


def _roll(swa_bf16, current_kv, position, head_dim):
    combined = tuple(swa_bf16) + tuple(current_kv)
    keep = min(position + 1, WINDOW - 1)
    return combined[len(combined) - keep * head_dim:] if keep else ()


def expected_step(residual_bf16, incoming_pre_bits, position, state, shared,
                  selection, params, *, shape=MODEL_SHAPE,
                  max_precision=12288, fault=None, source_swa=None):
    """Rebuild one sublayer step from accepted component expectations."""
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown Reuse sublayer expectation fault")
    shape = tuple(shape)
    state = _state_payload(state)
    residual = tuple(residual_bf16)
    incoming = tuple(incoming_pre_bits)

    next_pre, post, comb = mhc_expected.expected_hc_mixes(
        residual, tuple(params.hc.fn_bits), tuple(params.hc.scale_bits),
        tuple(params.hc.base_bits),
    )["output"]
    collapse_pre = next_pre if fault == "reinject-next-pre" else incoming
    collapsed = mhc_expected.expected_hc_pre(residual, collapse_pre)["output"]
    weight = tuple(params.norm_weight_bf16)
    if fault == "wrong-norm-weight":
        weight = tuple(reversed(weight))
    normalized = (
        collapsed if fault == "bypass-normalize"
        else mhc_expected.expected_rms_norm(collapsed, weight)["output"]
    )

    reuse_input = collapsed if fault == "runtime-sees-collapsed" else normalized
    history = SimpleNamespace(
        swa_bf16=state.swa_bf16,
        main_packed=shared.main_packed,
        main_scales=shared.main_scales,
    )
    reuse_fault = "source-local-kv" if fault == "source-local-window" else None
    reuse = reuse_expected.expected_ratio1_reuse_attention(
        reuse_input, position, history, selection, params.attention,
        shape=shape, max_precision=max_precision, fault=reuse_fault,
        source_swa=source_swa,
    )
    hidden = tuple(reuse["output"]["hidden_bf16"])
    current_kv = tuple(reuse["output"]["current_kv_bf16"])
    post_input = normalized if fault == "post-uses-normalized" else hidden
    residual_out = mhc_expected.expected_hc_post(
        post_input, residual, post, comb,
        fault="omit-residual" if fault == "omit-residual" else None,
    )["output"]

    return {
        "state": ExpectedState(
            position + 1,
            _roll(source_swa if fault == "source-local-window" else state.swa_bf16,
                  current_kv, position, shape[3]),
        ),
        "residual_bf16": residual_out,
        "next_pre_bits": tuple(next_pre),
        "current_kv_bf16": current_kv,
        "collapsed_bf16": tuple(collapsed),
        "normalized_bf16": tuple(normalized),
        "attention_hidden_bf16": hidden,
        "reuse": reuse,
    }


def formal_diff(left, right):
    """Return the formal result names that differ between two expectations."""
    names = []
    if left["state"] != right["state"]:
        names.append("state")
    for name in ("residual_bf16", "next_pre_bits", "current_kv_bf16"):
        if left[name] != right[name]:
            names.append(name)
    return tuple(names)


__all__ = (
    "CONTEXT", "ExpectedState", "FAULTS", "MODEL_SHAPE", "OUTPUT_FIELDS",
    "TOPK", "TRACE_FIELDS", "WINDOW", "expected_step", "formal_diff",
)
