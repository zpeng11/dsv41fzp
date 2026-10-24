#!/usr/bin/env python3
"""P0044 independent expectations for the SWA Block composition tests.

The two accepted sublayers are rebuilt from their existing independent
expectations and joined only at the contracted Block seams.  Nothing here
imports ref/swa_block or replays the composition under test.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT, _ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn", _ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected  # noqa: E402
import swa_sublayer_expected  # noqa: E402
import test_full_moe as full_expected  # noqa: E402

OUTPUT_FIELDS = ("output_bf16", "next_pre_bits", "current_kv_bf16")
TRACE_FIELDS = ("output", "attention_residual_bf16", "attention_pre_bits")


def attention_stage(residual, incoming, position, history, params, *, shape):
    """Rebuild the accepted SWA sublayer on its actual external materials."""
    return swa_sublayer_expected.chain(
        tuple(residual), tuple(incoming), position, tuple(history),
        params.hc_params, tuple(params.norm_weight_bf16), params.wq_a,
        tuple(params.q_norm_weight_bf16), params.wq_b, params.wkv,
        tuple(params.kv_norm_weight_bf16), params.wo_a, params.wo_b,
        tuple(params.sink_bits), shape=shape,
    )


def ffn_stage(residual, incoming, params, *, image_token, bias_vl_bits):
    """Rebuild the accepted FFN sublayer on the Block's Attention seam."""
    hc = params.hc_params
    next_pre, post, comb = mhc_expected.expected_hc_mixes(
        tuple(residual), tuple(hc.fn_bits), tuple(hc.scale_bits),
        tuple(hc.base_bits),
    )["output"]
    collapsed = mhc_expected.expected_hc_pre(
        tuple(residual), tuple(incoming)
    )["output"]
    normalized = mhc_expected.expected_rms_norm(
        collapsed, tuple(params.norm_weight_bf16)
    )["output"]
    moe = full_expected.expected_case(
        (normalized, params.gate, tuple(params.bias_bits), tuple(params.experts),
         params.shared_w1, params.shared_w2, params.shared_w3),
        {"image_token": image_token, "bias_vl_bits": bias_vl_bits},
    )
    output = mhc_expected.expected_hc_post(
        moe["output_bf16"], tuple(residual), post, comb
    )["output"]
    return {
        "output_bf16": output,
        "next_pre_bits": next_pre,
        "post_bits": post,
        "comb_bits": comb,
        "collapsed_bf16": collapsed,
        "normalized_bf16": normalized,
        "moe_bf16": moe["output_bf16"],
        "moe_indices": moe["routed"]["indices"],
    }


def chain(residual, incoming, position, history, params, *, shape, ffn_shape,
          image_token=None, bias_vl_bits=None, attention_residual=None,
          attention_pre=None):
    """Build both seams and the three formal Block results.

    ``attention_residual`` and ``attention_pre`` replay completed wrong wirings
    without recomputing the unchanged Attention stages.
    """
    attention = attention_stage(
        residual, incoming, position, history, params.attention, shape=shape
    )
    seam_residual = (attention["output_bf16"] if attention_residual is None
                     else tuple(attention_residual))
    seam_pre = (attention["next_pre_bits"] if attention_pre is None
                else tuple(attention_pre))
    ffn_params = params.ffn
    image = ffn_params.image_token if image_token is None else image_token
    bias_vl = (ffn_params.bias_vl_bits if bias_vl_bits is None
               else bias_vl_bits)
    ffn = ffn_stage(seam_residual, seam_pre, ffn_params,
                    image_token=image, bias_vl_bits=bias_vl)
    return {
        "output_bf16": ffn["output_bf16"],
        "next_pre_bits": ffn["next_pre_bits"],
        "current_kv_bf16": attention["current_kv_bf16"],
        "attention_residual_bf16": seam_residual,
        "attention_pre_bits": seam_pre,
        "attention_output_bf16": attention["output_bf16"],
        "attention_next_pre_bits": attention["next_pre_bits"],
        "ffn_post_bits": ffn["post_bits"],
        "ffn_comb_bits": ffn["comb_bits"],
        "ffn_normalized_bf16": ffn["normalized_bf16"],
        "ffn_moe_bf16": ffn["moe_bf16"],
        "moe_indices": ffn["moe_indices"],
    }


def ffn_output(residual, incoming, params, *, image_token=None, bias_vl_bits=None):
    """Return only FFN formal results for an explicit seam value."""
    image = params.image_token if image_token is None else image_token
    bias_vl = params.bias_vl_bits if bias_vl_bits is None else bias_vl_bits
    return ffn_stage(residual, incoming, params, image_token=image,
                     bias_vl_bits=bias_vl)


def post_output(hidden, residual, post_bits, comb_bits, *, fault=None):
    """Complete hc_post evaluation for an alternative residual wiring."""
    return mhc_expected.expected_hc_post(
        tuple(hidden), tuple(residual), tuple(post_bits), tuple(comb_bits),
        fault=fault,
    )["output"]
