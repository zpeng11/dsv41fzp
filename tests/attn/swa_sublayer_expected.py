#!/usr/bin/env python3
"""P0043 independent expectations for the SWA sublayer tests.

Rebuilds the contracted sublayer boundaries from the accepted mHC/RMSNorm and
SWA expectations; it does not import the sublayer reference.
"""

import sys
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT, _ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected  # noqa: E402
import swa_attention_expected  # noqa: E402

OUTPUT_FIELDS = ("output_bf16", "next_pre_bits", "current_kv_bf16")
TRACE_FIELDS = ("output", "post_bits", "comb_bits", "collapsed_bf16",
                "normalized_bf16", "swa_hidden_bf16")


def fp32(value):
    return mhc_expected.fp32(Fraction(value))


def bf16(value):
    return mhc_expected.bf16_of(fp32(value))


def mixes(residual, hc):
    """Return the next pre and the post/comb coefficients of this call."""
    return mhc_expected.expected_hc_mixes(
        tuple(residual), tuple(hc.fn_bits), tuple(hc.scale_bits),
        tuple(hc.base_bits),
    )["output"]


def collapse(residual, pre_bits):
    """Collapse the residual copies with the supplied pre coefficients."""
    return mhc_expected.expected_hc_pre(
        tuple(residual), tuple(pre_bits)
    )["output"]


def normalize(collapsed, weight):
    """Apply the attn_norm RMSNorm to one BF16 row."""
    return mhc_expected.expected_rms_norm(
        tuple(collapsed), tuple(weight)
    )["output"]


def swa(input_bf16, position, history, wq_a, q_norm, wq_b, wkv, kv_norm,
        wo_a, wo_b, sink, *, shape):
    """Evaluate the accepted pure SWA chain on the actual normalized row."""
    return swa_attention_expected.stages(
        tuple(input_bf16), position, tuple(history), wq_a, tuple(q_norm),
        wq_b, wkv, tuple(kv_norm), wo_a, wo_b, tuple(sink), shape=shape,
    )


def post(hidden, residual, post_bits, comb_bits, *, fault=None):
    """Write the hidden row back through the accepted mHC residual mixing."""
    return mhc_expected.expected_hc_post(
        tuple(hidden), tuple(residual), tuple(post_bits), tuple(comb_bits),
        fault=fault,
    )["output"]


def chain(residual, incoming, position, history, hc, norm, wq_a, q_norm,
          wq_b, wkv, kv_norm, wo_a, wo_b, sink, *, shape):
    """Build every contracted sublayer boundary and the three formal results."""
    next_pre, post_bits, comb_bits = mixes(residual, hc)
    collapsed = collapse(residual, incoming)
    normalized = normalize(collapsed, norm)
    swa_bits = swa(normalized, position, history, wq_a, q_norm, wq_b, wkv,
                   kv_norm, wo_a, wo_b, sink, shape=shape)
    output = post(swa_bits["hidden_bf16"], residual, post_bits, comb_bits)
    return {
        "output_bf16": output,
        "next_pre_bits": next_pre,
        "current_kv_bf16": swa_bits["current_kv_bf16"],
        "post_bits": post_bits,
        "comb_bits": comb_bits,
        "collapsed_bf16": collapsed,
        "normalized_bf16": normalized,
        "swa_hidden_bf16": swa_bits["hidden_bf16"],
    }
