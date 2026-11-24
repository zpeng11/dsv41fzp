#!/usr/bin/env python3
"""P0077 independent expectations for the ratio-2 Full/Reuse Block composition.

Truth is rebuilt only from accepted test-side expectations: the exact mHC /
RMSNorm stages, the ratio-2 runtime and Reuse compositions, and the accepted
FFN sublayer.  Nothing here imports ref/ratio2_block or replays its wiring.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT, _ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn", _ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import compressed_attention_runtime_expected as runtime_expected  # noqa: E402
import mhc_expected  # noqa: E402
import reuse_compressed_attention_expected as reuse_expected  # noqa: E402
import swa_block_expected as ffn_expected  # noqa: E402


WINDOW = runtime_expected.WINDOW
RATIO = runtime_expected.RATIO

FULL_OUTPUT_FIELDS = ("state", "residual_bf16", "next_pre_bits",
                      "current_kv_bf16", "selection")
FULL_TRACE_FIELDS = ("output", "attention_residual_bf16",
                     "attention_pre_bits")
REUSE_OUTPUT_FIELDS = ("state", "residual_bf16", "next_pre_bits",
                       "current_kv_bf16")
REUSE_TRACE_FIELDS = ("output", "attention_residual_bf16",
                      "attention_pre_bits")


@dataclass(frozen=True)
class ExpectedReuseState:
    """The Reuse layer's next progress and rolled local SWA window."""

    next_position: int
    swa_bf16: tuple


def _mhc_stages(residual, incoming, hc):
    next_pre, post, comb = mhc_expected.expected_hc_mixes(
        tuple(residual), tuple(hc.fn_bits), tuple(hc.scale_bits),
        tuple(hc.base_bits),
    )["output"]
    collapsed = mhc_expected.expected_hc_pre(
        tuple(residual), tuple(incoming),
    )["output"]
    return next_pre, post, comb, collapsed


def _ffn(seam_residual, seam_pre, params, *, image_token=None,
         bias_vl_bits=None):
    image = params.image_token if image_token is None else image_token
    bias_vl = params.bias_vl_bits if bias_vl_bits is None else bias_vl_bits
    return ffn_expected.ffn_stage(
        tuple(seam_residual), tuple(seam_pre), params,
        image_token=image, bias_vl_bits=bias_vl,
    )


def _selection(position, selected):
    return SimpleNamespace(
        position=position,
        visible_rows=(position + 1) // RATIO,
        selected=tuple(selected),
    )


def full_chain(residual, incoming, position, state, params, *, shape,
               max_precision=12288, image_token=None, bias_vl_bits=None,
               attention_residual=None, attention_pre=None):
    """Rebuild one ratio-2 Full Block step on explicit materials."""
    hc = params.attention.hc
    norm = tuple(params.attention.norm_weight_bf16)
    next_pre, post, comb, collapsed = _mhc_stages(residual, incoming, hc)
    normalized = mhc_expected.expected_rms_norm(collapsed, norm)["output"]
    attention = runtime_expected.expected_step(
        normalized, position, state, params.attention.attention,
        shape=shape, max_precision=max_precision,
    )
    hidden = attention["hidden_bf16"]
    seam_residual = (attention_residual if attention_residual is not None
                     else mhc_expected.expected_hc_post(
                         hidden, tuple(residual), post, comb,
                     )["output"])
    seam_pre = tuple(next_pre) if attention_pre is None else tuple(attention_pre)
    ffn = _ffn(seam_residual, seam_pre, params.ffn,
               image_token=image_token, bias_vl_bits=bias_vl_bits)
    return {
        "state": attention["state"],
        "residual_bf16": ffn["output_bf16"],
        "next_pre_bits": ffn["next_pre_bits"],
        "current_kv_bf16": attention["current_kv_bf16"],
        "selection": _selection(position, attention["selected"]),
        "attention_residual_bf16": tuple(seam_residual),
        "attention_pre_bits": seam_pre,
        "attention_hidden_bf16": tuple(hidden),
        "collapsed_bf16": tuple(collapsed),
        "normalized_bf16": tuple(normalized),
        "ffn_post_bits": ffn["post_bits"],
        "ffn_comb_bits": ffn["comb_bits"],
        "ffn_normalized_bf16": ffn["normalized_bf16"],
    }


def reuse_chain(residual, incoming, position, state, shared, selection,
                params, *, shape, fault=None, image_token=None,
                bias_vl_bits=None, attention_residual=None,
                attention_pre=None):
    """Rebuild one ratio-2 Reuse Block step on explicit borrowed materials."""
    hc = params.attention.hc
    norm = tuple(params.attention.norm_weight_bf16)
    next_pre, post, comb, collapsed = _mhc_stages(residual, incoming, hc)
    normalized = mhc_expected.expected_rms_norm(collapsed, norm)["output"]
    history = SimpleNamespace(
        swa_bf16=tuple(state.swa_bf16),
        main_packed=tuple(shared.main_packed),
        main_scales=tuple(shared.main_scales),
    )
    attention = reuse_expected.expected_reuse_compressed_attention(
        normalized, position, history, selection,
        params.attention.attention, shape=shape, fault=fault,
    )
    hidden = attention["output"]["hidden_bf16"]
    seam_residual = (attention_residual if attention_residual is not None
                     else mhc_expected.expected_hc_post(
                         hidden, tuple(residual), post, comb,
                     )["output"])
    seam_pre = tuple(next_pre) if attention_pre is None else tuple(attention_pre)
    ffn = _ffn(seam_residual, seam_pre, params.ffn,
               image_token=image_token, bias_vl_bits=bias_vl_bits)
    head_dim = shape[3]
    window = (tuple(state.swa_bf16) + tuple(attention["output"]["current_kv_bf16"]))[
        -(WINDOW - 1) * head_dim:
    ]
    return {
        "state": ExpectedReuseState(position + 1, window),
        "residual_bf16": ffn["output_bf16"],
        "next_pre_bits": ffn["next_pre_bits"],
        "current_kv_bf16": attention["output"]["current_kv_bf16"],
        "attention_residual_bf16": tuple(seam_residual),
        "attention_pre_bits": seam_pre,
        "attention_hidden_bf16": tuple(hidden),
        "collapsed_bf16": tuple(collapsed),
        "normalized_bf16": tuple(normalized),
    }


__all__ = (
    "ExpectedReuseState", "FULL_OUTPUT_FIELDS", "FULL_TRACE_FIELDS",
    "RATIO", "REUSE_OUTPUT_FIELDS", "REUSE_TRACE_FIELDS", "WINDOW",
    "full_chain", "reuse_chain",
)
