#!/usr/bin/env python3
"""P0046 independent expectations for the layer.1 composition tests.

The Engram prefix is rebuilt from the accepted P0045 expectation and the pure
SWA Block from the accepted P0044 expectation; the two are joined only at the
contracted Engram-to-Block residual handoff.  Nothing here imports
ref/layer1_block.py or replays the composition under test.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT, _ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn", _ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import engram_expected  # noqa: E402
import swa_block_expected as block_expected  # noqa: E402

OUTPUT_FIELDS = block_expected.OUTPUT_FIELDS
TRACE_FIELDS = (
    "output", "engram_residual_bf16", "attention_residual_bf16",
    "attention_pre_bits",
)


def engram_stage(residual, params, *, shape):
    """Rebuild the accepted Engram consumption on the layer input residual."""
    rows = params.rows
    return engram_expected.expected_chain(
        tuple(residual), tuple(rows.hash_ids), tuple(rows.w_codes),
        tuple(rows.scales), params.wkv, tuple(params.q_weight_bf16),
        tuple(params.k_weight_bf16), shape=shape,
    )


def engram_output(residual, params, *, shape):
    """Return only the formal Engram residual for an explicit input."""
    return engram_stage(residual, params, shape=shape)["output_bf16"]


def block_stage(residual, incoming, position, history, params, *, shape,
                ffn_shape, image_token=None, bias_vl_bits=None):
    """Rebuild the accepted pure SWA Block on an explicit residual/pre seam."""
    return block_expected.chain(
        tuple(residual), tuple(incoming), position, tuple(history), params,
        shape=shape, ffn_shape=ffn_shape, image_token=image_token,
        bias_vl_bits=bias_vl_bits,
    )


def chain(residual, incoming, position, history, params, *, shape, ffn_shape,
          engram_shape, block_residual=None, block_pre=None, image_token=None,
          bias_vl_bits=None):
    """Build the real Engram seam and the three formal layer.1 results.

    ``block_residual`` and ``block_pre`` replay completed wrong wirings without
    recomputing the unchanged Engram stage.
    """
    engram = engram_output(residual, params.engram, shape=engram_shape)
    seam_residual = engram if block_residual is None else tuple(block_residual)
    seam_pre = tuple(incoming) if block_pre is None else tuple(block_pre)
    block = block_stage(
        seam_residual, seam_pre, position, history, params.block, shape=shape,
        ffn_shape=ffn_shape, image_token=image_token,
        bias_vl_bits=bias_vl_bits,
    )
    return {
        "output_bf16": block["output_bf16"],
        "next_pre_bits": block["next_pre_bits"],
        "current_kv_bf16": block["current_kv_bf16"],
        "engram_residual_bf16": engram,
        "attention_residual_bf16": block["attention_residual_bf16"],
        "attention_pre_bits": block["attention_pre_bits"],
        "attention_output_bf16": block["attention_output_bf16"],
        "attention_next_pre_bits": block["attention_next_pre_bits"],
        "moe_indices": block["moe_indices"],
    }


def reordered_chain(residual, incoming, position, history, params, *, shape,
                    ffn_shape, engram_shape):
    """Complete the alternate Block-Engram-Block order used by a wiring fault."""
    first = block_stage(
        residual, incoming, position, history, params.block, shape=shape,
        ffn_shape=ffn_shape,
    )
    engram = engram_output(first["output_bf16"], params.engram,
                           shape=engram_shape)
    final = block_stage(
        engram, incoming, position, history, params.block, shape=shape,
        ffn_shape=ffn_shape,
    )
    return {
        "output_bf16": final["output_bf16"],
        "next_pre_bits": final["next_pre_bits"],
        "current_kv_bf16": final["current_kv_bf16"],
        "engram_residual_bf16": engram,
        "attention_residual_bf16": final["attention_residual_bf16"],
        "attention_pre_bits": final["attention_pre_bits"],
        "first_block_output_bf16": first["output_bf16"],
        "moe_indices": final["moe_indices"],
    }
