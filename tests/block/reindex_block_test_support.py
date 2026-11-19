#!/usr/bin/env python3
"""P0076 test-side Reindex Block composition for the decoder-group chain.

Numeric truth rebuilds the mHC/RMSNorm stages from ``tests/core/mhc_expected``
and the pooled Attention step from the accepted Reindex-runtime expectation;
the FFN half is the accepted Block FFN expectation.  Nothing here calls
``ref/reindex_block`` or replays the composition under test.  Only descriptors
and the actual runner come from the implementation side.
"""

import dataclasses
import sys
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT, _ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn", _ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected  # noqa: E402
import ratio1_attention_sublayer_test_support as attention_support  # noqa: E402
import ratio1_block_expected as ffn_expected  # noqa: E402
import ratio1_reuse_block_test_support as reuse_support  # noqa: E402
import reindex_attention_runtime_test_support as runtime_support  # noqa: E402
from ref import reindex_block as impl  # noqa: E402

SHAPE = attention_support.SHAPE
FFN_SHAPE = reuse_support.FFN_SHAPE
PARAMS_TYPE = impl.ReindexBlockParams
_PARAMS = {}


def params(shape=SHAPE, bias_variant=0):
    """Build the Reindex Attention and FFN groups from accepted fixtures."""
    key = (tuple(shape), bias_variant)
    if key not in _PARAMS:
        _, hc, norm = attention_support.material(shape)
        runtime_params = runtime_support.fixture(0, shape=shape)[5]
        ffn = reuse_support.ffn_params(image_token=False, bias_vl=True)
        if bias_variant:
            ffn = dataclasses.replace(
                ffn,
                bias_bits=tuple(reversed(ffn.bias_bits))
                if bias_variant & 1 else ffn.bias_bits,
                norm_weight_bf16=tuple(reversed(ffn.norm_weight_bf16))
                if bias_variant & 2 else ffn.norm_weight_bf16,
            )
        _PARAMS[key] = PARAMS_TYPE(
            attention=impl.ReindexAttentionSublayerParams(
                hc=hc, norm_weight_bf16=norm, attention=runtime_params,
            ),
            ffn=ffn,
        )
    return _PARAMS[key]


def empty_state():
    return runtime_support.runtime_state(runtime_support.empty_state())


def prefilled_state(position, shape=SHAPE, offset=0):
    return runtime_support.fixture(
        position, shape=shape, offset=offset)[2]


def expected_step(residual_bf16, incoming_pre_bits, position, state, shared,
                  pool, params_value, *, shape=SHAPE, max_precision=12288):
    """Rebuild one Reindex Block from accepted component expectations."""
    residual_bf16 = tuple(residual_bf16)
    incoming_pre_bits = tuple(incoming_pre_bits)
    hc = params_value.attention.hc
    next_pre, post, comb = mhc_expected.expected_hc_mixes(
        residual_bf16, tuple(hc.fn_bits), tuple(hc.scale_bits),
        tuple(hc.base_bits),
    )["output"]
    collapsed = mhc_expected.expected_hc_pre(
        residual_bf16, incoming_pre_bits)["output"]
    normalized = mhc_expected.expected_rms_norm(
        collapsed, tuple(params_value.attention.norm_weight_bf16))["output"]
    runtime = runtime_support.expected_step(
        normalized, position, state, shared, pool,
        params_value.attention.attention, shape=shape,
        max_precision=max_precision,
    )
    attention = runtime["attention"]["output"]
    attention_residual = mhc_expected.expected_hc_post(
        attention["hidden_bf16"], residual_bf16, post, comb,
    )["output"]
    ffn_params = params_value.ffn
    ffn = ffn_expected.ffn_stage(
        attention_residual, next_pre, ffn_params,
        image_token=ffn_params.image_token,
        bias_vl_bits=ffn_params.bias_vl_bits,
    )
    return {
        "state": runtime["state"],
        "residual_bf16": ffn["output_bf16"],
        "next_pre_bits": ffn["next_pre_bits"],
        "current_kv_bf16": attention["current_kv_bf16"],
        "selection": attention["selection"],
        "attention_residual_bf16": attention_residual,
        "attention_pre_bits": tuple(next_pre),
        "collapsed_bf16": collapsed,
        "normalized_bf16": normalized,
        "hidden_bf16": tuple(attention["hidden_bf16"]),
    }


def run(residual_bf16, incoming_pre_bits, position, state, shared, pool,
        params_value, *, shape=SHAPE, ffn_shape=FFN_SHAPE, observe=False,
        max_precision=12288):
    """Call the private shared core at the requested private shape."""
    return impl._evaluate(
        residual_bf16, incoming_pre_bits, position, state, shared, pool,
        params_value, observe=observe, shape=shape, ffn_shape=ffn_shape,
        max_precision=max_precision,
    )
