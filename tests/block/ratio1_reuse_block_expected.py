#!/usr/bin/env python3
"""P0067 independent expectations for the ratio-1 Reuse Block composition.

The two accepted half-layers are rebuilt from their existing independent
expectations and joined only at the contracted Block seams. Nothing here
imports ref/ratio1_reuse_block or replays the composition under test.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn", _ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ratio1_block_expected as ffn_expected  # noqa: E402
import ratio1_reuse_attention_sublayer_test_support as attention_support  # noqa: E402

OUTPUT_FIELDS = ("state", "residual_bf16", "next_pre_bits",
                 "current_kv_bf16")
TRACE_FIELDS = ("output", "attention_residual_bf16", "attention_pre_bits")


def chain(residual, incoming, position, state, shared, selection, params, *,
          shape, image_token=None, bias_vl_bits=None, attention_fault=None,
          source_swa=None, attention_residual=None, attention_pre=None,
          post_fault=None, max_precision=12288):
    """Build both seams, the updated state and every formal Block result."""
    attention = attention_support.expected_step(
        residual, incoming, position, state, shared, selection,
        params.attention, shape=shape, max_precision=max_precision,
        fault=attention_fault, source_swa=source_swa,
    )
    seam_residual = (attention["residual_bf16"]
                     if attention_residual is None
                     else tuple(attention_residual))
    seam_pre = (attention["next_pre_bits"]
                if attention_pre is None else tuple(attention_pre))
    ffn_params = params.ffn
    image = ffn_params.image_token if image_token is None else image_token
    bias_vl = (ffn_params.bias_vl_bits if bias_vl_bits is None
               else bias_vl_bits)
    ffn = ffn_expected.ffn_stage(
        seam_residual, seam_pre, ffn_params, image_token=image,
        bias_vl_bits=bias_vl, post_fault=post_fault,
    )
    return {
        "state": attention["state"],
        "residual_bf16": ffn["output_bf16"],
        "next_pre_bits": ffn["next_pre_bits"],
        "current_kv_bf16": attention["current_kv_bf16"],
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
               bias_vl_bits=None, post_fault=None):
    """Return only FFN formal results for an explicit Block seam."""
    ffn = params.ffn
    image = ffn.image_token if image_token is None else image_token
    bias_vl = ffn.bias_vl_bits if bias_vl_bits is None else bias_vl_bits
    return ffn_expected.ffn_stage(
        residual, incoming, ffn, image_token=image, bias_vl_bits=bias_vl,
        post_fault=post_fault,
    )


def post_output(hidden, residual, post_bits, comb_bits, *, fault=None):
    """Complete hc_post evaluation for an alternative residual wiring."""
    return ffn_expected.post_output(
        hidden, residual, post_bits, comb_bits, fault=fault,
    )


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
    "OUTPUT_FIELDS", "TRACE_FIELDS", "chain", "ffn_output", "formal_diff",
    "post_output",
)
