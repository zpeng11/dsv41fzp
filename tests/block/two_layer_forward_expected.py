#!/usr/bin/env python3
"""P0047 independent expectations for the layer.0 -> layer.1 composition.

The two accepted layers are rebuilt only from their existing independent
expectations (P0044 SWA Block and P0046 layer.1) and joined at the two
cross-layer seams: the layer.0 formal residual entering layer.1 Engram and the
layer.0 FFN pre entering the layer.1 Block.  Nothing here imports
ref/two_layer_forward.py or replays the composition under test.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT, _ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn", _ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import layer1_block_expected as layer1_expected  # noqa: E402
import swa_block_expected as block_expected  # noqa: E402

OUTPUT_FIELDS = (
    "output_bf16",
    "next_pre_bits",
    "layer0_current_kv_bf16",
    "layer1_current_kv_bf16",
)
TRACE_FIELDS = ("output", "layer0_residual_bf16", "layer0_next_pre_bits")


def layer0_stage(residual, incoming, position, history, params, *, shape,
                 ffn_shape, image_token=None, bias_vl_bits=None):
    """Rebuild the accepted layer.0 Block on its actual external materials."""
    return block_expected.chain(
        tuple(residual), tuple(incoming), position, tuple(history), params,
        shape=shape, ffn_shape=ffn_shape, image_token=image_token,
        bias_vl_bits=bias_vl_bits,
    )


def layer1_stage(residual, incoming, position, history, params, *, shape,
                 ffn_shape, engram_shape, image_token=None, bias_vl_bits=None):
    """Rebuild the accepted layer.1 composition on explicit seam values."""
    return layer1_expected.chain(
        tuple(residual), tuple(incoming), position, tuple(history), params,
        shape=shape, ffn_shape=ffn_shape, engram_shape=engram_shape,
        image_token=image_token, bias_vl_bits=bias_vl_bits,
    )


def combine(first, last):
    """Join the two completed layer results into the four formal values."""
    return {
        "output_bf16": last["output_bf16"],
        "next_pre_bits": last["next_pre_bits"],
        "layer0_current_kv_bf16": first["current_kv_bf16"],
        "layer1_current_kv_bf16": last["current_kv_bf16"],
        "layer0_residual_bf16": first["output_bf16"],
        "layer0_next_pre_bits": first["next_pre_bits"],
        "layer0": first,
        "layer1": last,
        "layer0_moe_indices": first["moe_indices"],
        "layer1_moe_indices": last["moe_indices"],
    }


def finish(first, position, layer1_history, layer1_params, *, shape, ffn_shape,
           engram_shape, image_token=None, bias_vl_bits=None):
    """Feed an explicit layer.0 result through the independently rebuilt layer.1."""
    last = layer1_stage(
        first["output_bf16"], first["next_pre_bits"], position,
        layer1_history, layer1_params, shape=shape, ffn_shape=ffn_shape,
        engram_shape=engram_shape, image_token=image_token,
        bias_vl_bits=bias_vl_bits,
    )
    return combine(first, last)


def chain(residual, incoming, position, layer0_history, layer1_history, params,
          *, shape, ffn_shape, engram_shape):
    """Build the real cross-layer seam and all four formal results."""
    first = layer0_stage(
        residual, incoming, position, layer0_history, params.layer0,
        shape=shape, ffn_shape=ffn_shape,
    )
    return finish(
        first, position, layer1_history, params.layer1, shape=shape,
        ffn_shape=ffn_shape, engram_shape=engram_shape,
    )
