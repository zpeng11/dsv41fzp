#!/usr/bin/env python3
"""P0065 independent expectations for the ratio-1 Full Block composition.

The two accepted half-layers are rebuilt from their existing independent
expectations and joined only at the contracted Block seams.  Nothing here
imports ref/ratio1_block, ref/swa_block, or replays the composition under test.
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
import ratio1_attention_sublayer_test_support as attention_expected  # noqa: E402
import swa_block_expected as ffn_expected  # noqa: E402
import test_full_moe as full_expected  # noqa: E402

OUTPUT_FIELDS = ("state", "residual_bf16", "next_pre_bits",
                 "current_kv_bf16", "selection")
TRACE_FIELDS = ("output", "attention_residual_bf16", "attention_pre_bits")


def attention_stage(residual, incoming, position, state, params, *, shape,
                    max_precision=12288):
    """Rebuild the accepted ratio-1 Full residual sublayer on its materials."""
    return attention_expected.expected_step(
        tuple(residual), tuple(incoming), position, state, params,
        shape=shape, max_precision=max_precision,
    )


def ffn_from_normalized(normalized, residual, params, *, image_token,
                        bias_vl_bits, post_fault=None):
    """Compose the accepted FFN expectation from an explicit norm boundary."""
    hc = params.hc_params
    next_pre, post, comb = mhc_expected.expected_hc_mixes(
        tuple(residual), tuple(hc.fn_bits), tuple(hc.scale_bits),
        tuple(hc.base_bits),
    )["output"]
    moe = full_expected.expected_case(
        (tuple(normalized), params.gate, tuple(params.bias_bits),
         tuple(params.experts), params.shared_w1, params.shared_w2,
         params.shared_w3),
        {"image_token": image_token, "bias_vl_bits": bias_vl_bits},
    )
    output = mhc_expected.expected_hc_post(
        moe["output_bf16"], tuple(residual), post, comb, fault=post_fault,
    )["output"]
    return {
        "output_bf16": output,
        "next_pre_bits": next_pre,
        "post_bits": post,
        "comb_bits": comb,
        "normalized_bf16": tuple(normalized),
        "moe_bf16": moe["output_bf16"],
        "moe_indices": moe["routed"]["indices"],
    }


def ffn_stage(residual, incoming, params, *, image_token, bias_vl_bits,
              norm_weight=None, post_fault=None):
    """Rebuild the accepted FFN sublayer on the Block's Attention seam."""
    if norm_weight is None and post_fault is None:
        return ffn_expected.ffn_stage(
            tuple(residual), tuple(incoming), params,
            image_token=image_token, bias_vl_bits=bias_vl_bits,
        )
    collapsed = mhc_expected.expected_hc_pre(
        tuple(residual), tuple(incoming)
    )["output"]
    weight = (params.norm_weight_bf16 if norm_weight is None
              else norm_weight)
    normalized = mhc_expected.expected_rms_norm(
        collapsed, tuple(weight)
    )["output"]
    result = ffn_from_normalized(
        normalized, residual, params, image_token=image_token,
        bias_vl_bits=bias_vl_bits, post_fault=post_fault,
    )
    result["collapsed_bf16"] = collapsed
    return result


def chain(residual, incoming, position, state, params, *, shape,
          image_token=None, bias_vl_bits=None, attention_residual=None,
          attention_pre=None, ffn_normalized=None, post_fault=None,
          max_precision=12288):
    """Build both seams, the updated state and every formal Block result.

    ``attention_residual`` and ``attention_pre`` replay completed wrong wirings
    without recomputing the unchanged Attention stages.  ``ffn_normalized``
    replays a completed norm-boundary fault.
    """
    attention = attention_stage(
        residual, incoming, position, state, params.attention,
        shape=shape, max_precision=max_precision,
    )
    seam_residual = (attention["residual_bf16"] if attention_residual is None
                     else tuple(attention_residual))
    seam_pre = (attention["next_pre_bits"] if attention_pre is None
                else tuple(attention_pre))
    ffn_params = params.ffn
    image = ffn_params.image_token if image_token is None else image_token
    bias_vl = (ffn_params.bias_vl_bits if bias_vl_bits is None
               else bias_vl_bits)
    if ffn_normalized is None:
        ffn = ffn_stage(
            seam_residual, seam_pre, ffn_params, image_token=image,
            bias_vl_bits=bias_vl, post_fault=post_fault,
        )
    else:
        ffn = ffn_from_normalized(
            ffn_normalized, seam_residual, ffn_params, image_token=image,
            bias_vl_bits=bias_vl, post_fault=post_fault,
        )
        ffn["collapsed_bf16"] = mhc_expected.expected_hc_pre(
            tuple(seam_residual), tuple(seam_pre)
        )["output"]
    return {
        "state": attention["state"],
        "residual_bf16": ffn["output_bf16"],
        "next_pre_bits": ffn["next_pre_bits"],
        "current_kv_bf16": attention["current_kv_bf16"],
        "selection": attention["selection"],
        "attention_residual_bf16": seam_residual,
        "attention_pre_bits": seam_pre,
        "attention_output_bf16": attention["residual_bf16"],
        "attention_next_pre_bits": attention["next_pre_bits"],
        "attention_collapsed_bf16": attention["collapsed_bf16"],
        "attention_normalized_bf16": attention["normalized_bf16"],
        "ffn_post_bits": ffn["post_bits"],
        "ffn_comb_bits": ffn["comb_bits"],
        "ffn_collapsed_bf16": ffn["collapsed_bf16"],
        "ffn_normalized_bf16": ffn["normalized_bf16"],
        "ffn_moe_bf16": ffn["moe_bf16"],
        "moe_indices": ffn["moe_indices"],
    }


def ffn_output(residual, incoming, params, *, image_token=None,
               bias_vl_bits=None, norm_weight=None, post_fault=None):
    """Return only FFN formal results for an explicit Block seam."""
    image = params.image_token if image_token is None else image_token
    bias_vl = params.bias_vl_bits if bias_vl_bits is None else bias_vl_bits
    return ffn_stage(
        residual, incoming, params, image_token=image, bias_vl_bits=bias_vl,
        norm_weight=norm_weight, post_fault=post_fault,
    )


def post_output(hidden, residual, post_bits, comb_bits, *, fault=None):
    """Complete hc_post evaluation for an alternative residual wiring."""
    return mhc_expected.expected_hc_post(
        tuple(hidden), tuple(residual), tuple(post_bits), tuple(comb_bits),
        fault=fault,
    )["output"]
