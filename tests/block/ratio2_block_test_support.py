#!/usr/bin/env python3
"""P0077 shared fixtures for ratio-2 Block and encoder-group composition tests.

Fixture functions only encode descriptors and state.  Numeric truth is always
rebuilt by ``ratio2_block_expected`` from accepted test-side expectations.
"""

import dataclasses
import sys
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT, _ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn", _ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected  # noqa: E402
import reuse_compressed_attention_fixture as fixture  # noqa: E402
import test_engram as engram_fixtures  # noqa: E402
import test_ffn as ffn_fixtures  # noqa: E402
import test_mhc as mhc_fixtures  # noqa: E402
from ref import compressed_attention as full_ref  # noqa: E402
from ref import compressed_attention_runtime as runtime_ref  # noqa: E402
from ref import compressed_kv, compressor, engram, full_indexer  # noqa: E402
from ref import encoder_group as encoder_impl  # noqa: E402
from ref import ratio2_block as impl  # noqa: E402
from ref import reuse_compressed_attention as reuse_ref  # noqa: E402
from ref import swa_block  # noqa: E402
from ref.bf16_grouped_linear import Bf16GroupedMatrix  # noqa: E402
from ref.compressed_attention_selection import CompressedAttentionSelection  # noqa: E402
from ref.encoder_group import (  # noqa: E402
    EncoderGroupEngramRows,
    EncoderGroupParams,
    EncoderGroupState,
    EngramStaticParams,
)
from ref.fp8_linear import FP8Matrix  # noqa: E402
from ref.ratio2_block import (  # noqa: E402
    Ratio2BlockParams,
    Ratio2FullAttentionParams,
    Ratio2ReuseAttentionParams,
    Ratio2ReuseBlockParams,
    Ratio2ReuseSharedHistory,
    Ratio2ReuseState,
)
from ref.router import GateMatrix  # noqa: E402

MODEL_SHAPE = runtime_ref._MODEL_SHAPE
MODEL_SWA_SHAPE = swa_block._MODEL_SHAPE
MODEL_FFN_SHAPE = swa_block._MODEL_FFN_SHAPE
SHAPE_FULL = (32, 32, 2, 64, 2, 32, 2, 64)
SHAPE = SHAPE_FULL[:6]
SWA_SHAPE = (32, 32, 64, 512, 8, 32)
FFN_SHAPE = (32, 8)
ENGRAM_SHAPE = engram._Shape(4, 32, 2, 32, engram._MODEL.t)
ENGRAM14_SHAPE = engram._Shape(4, 32, 2, 32, 384_016_682)
H = mhc_expected.H
WINDOW = 128
RATIO = 2
INF16, NAN16 = 0x7F80, 0x7FC1
INF32, NAN32 = 0x7F800000, 0x7FC00001
INCOMING = tuple(
    mhc_expected.fp32(value)
    for value in (Fraction(1, 2), Fraction(-1, 4),
                  Fraction(5, 4), Fraction(3, 4))
)
INITIAL = (mhc_expected.fp32(Fraction(1)), 0, 0, 0)

FULL_PARAMS_TYPE = impl.Ratio2BlockParams
FULL_OUTPUT_TYPE = impl.Ratio2BlockOutput
FULL_TRACE_TYPE = impl.Ratio2BlockTrace
REUSE_PARAMS_TYPE = impl.Ratio2ReuseBlockParams
REUSE_OUTPUT_TYPE = impl.Ratio2ReuseBlockOutput
REUSE_TRACE_TYPE = impl.Ratio2ReuseBlockTrace
REUSE_STATE_TYPE = impl.Ratio2ReuseState
SHARED_TYPE = impl.Ratio2ReuseSharedHistory
ENCODER_PARAMS_TYPE = encoder_impl.EncoderGroupParams
ENCODER_STATE_TYPE = encoder_impl.EncoderGroupState
ENCODER_OUTPUT_TYPE = encoder_impl.EncoderGroupOutput
ENCODER_TRACE_TYPE = encoder_impl.EncoderGroupTrace

_CACHE = {}


def _fp8(matrix):
    return FP8Matrix(matrix.n, matrix.k, matrix.w_codes, matrix.scale_b)


def _grouped(matrix):
    return Bf16GroupedMatrix(matrix.g, matrix.n, matrix.k, matrix.weight_bf16)


def _hc(dimension):
    _, fn, scale, base = mhc_fixtures.mix_fixture(dimension)
    return mhc_fixtures.params(dimension, fn, scale, base)


def _norm(dimension, offset):
    return fixture.sequence(dimension, fixture.NORM_ANCHORS, offset)


def residual(position, shape=SHAPE_FULL, variant=0):
    hidden = shape[0]
    return tuple(
        value
        for copy in range(H)
        for value in fixture.sequence(
            hidden, fixture.INPUT_ANCHORS, position + copy * 3 + variant)
    )


def _runtime_params(shape=SHAPE_FULL, mutation=False):
    payload = fixture.runtime_params(shape, mutation=mutation)
    attention = payload.attention
    indexer = full_indexer.FullIndexerParams(
        _fp8(attention.indexer.wq_b), attention.indexer.weights_proj_bf16,
    )
    return runtime_ref.CompressedAttentionRuntimeParams(
        compressor=compressor.CompressorParams(
            payload.compressor.wkv_weight_bf16,
            payload.compressor.wgate_weight_bf16,
            payload.compressor.norm_weight_bf16,
        ),
        compressed_kv=compressed_kv.CompressedKvParams(
            payload.compressed_kv.wk_weight_bf16,
            payload.compressed_kv.k_norm_weight_bf16,
        ),
        attention=full_ref.CompressedAttentionParams(
            wq_a=_fp8(attention.wq_a),
            q_norm_weight_bf16=attention.q_norm_weight_bf16,
            wq_b=_fp8(attention.wq_b),
            wkv=_fp8(attention.wkv),
            kv_norm_weight_bf16=attention.kv_norm_weight_bf16,
            indexer=indexer,
            wo_a=_grouped(attention.wo_a),
            wo_b=_fp8(attention.wo_b),
            sink_bits=attention.sink_bits,
        ),
    )


def _reuse_attention_params(shape=SHAPE):
    payload = fixture.reuse_params(shape)
    return reuse_ref.ReuseCompressedAttentionParams(
        wq_a=_fp8(payload.wq_a),
        q_norm_weight_bf16=payload.q_norm_weight_bf16,
        wq_b=_fp8(payload.wq_b),
        wkv=_fp8(payload.wkv),
        kv_norm_weight_bf16=payload.kv_norm_weight_bf16,
        wo_a=_grouped(payload.wo_a),
        wo_b=_fp8(payload.wo_b),
        sink_bits=payload.sink_bits,
    )


def ffn_params(*, image_token=False, bias_vl=False):
    args, _ = ffn_fixtures.fixture()
    (_residual, _incoming, hc, norm, gate, bias, experts,
     shared_w1, shared_w2, shared_w3) = args
    count = FFN_SHAPE[1]
    gate = GateMatrix(count, gate.k, gate.weight_bf16[:count * gate.k])
    experts = experts[:count]
    bias = bias[:count]
    bias_vl_bits = tuple(reversed(bias)) if bias_vl else None
    return swa_block.SwaBlockFfnParams(
        hc_params=hc,
        norm_weight_bf16=norm,
        gate=gate,
        bias_bits=bias,
        experts=experts,
        shared_w1=shared_w1,
        shared_w2=shared_w2,
        shared_w3=shared_w3,
        image_token=image_token,
        bias_vl_bits=bias_vl_bits,
    )


def full_params(shape=SHAPE_FULL, variant=0):
    key = ("full", tuple(shape), variant)
    if key not in _CACHE:
        _CACHE[key] = Ratio2BlockParams(
            attention=Ratio2FullAttentionParams(
                _hc(shape[0]), _norm(shape[0], 1 + variant),
                _runtime_params(shape),
            ),
            ffn=ffn_params(),
        )
    return _CACHE[key]


def reuse_params(shape=SHAPE, variant=0):
    key = ("reuse", tuple(shape), variant)
    if key not in _CACHE:
        _CACHE[key] = Ratio2ReuseBlockParams(
            attention=Ratio2ReuseAttentionParams(
                _hc(shape[0]), _norm(shape[0], 2 + variant),
                _reuse_attention_params(shape),
            ),
            ffn=ffn_params(),
        )
    return _CACHE[key]


def swa_params(shape=SWA_SHAPE, variant=0):
    key = ("swa", tuple(shape), variant)
    if key not in _CACHE:
        payload = fixture.attention_payload(shape, seed=10 + variant)
        _CACHE[key] = swa_block.SwaBlockParams(
            attention=swa_block.SwaBlockAttentionParams(
                hc_params=_hc(shape[0]),
                norm_weight_bf16=_norm(shape[0], 3 + variant),
                wq_a=_fp8(payload.wq_a),
                q_norm_weight_bf16=payload.q_norm_weight_bf16,
                wq_b=_fp8(payload.wq_b),
                wkv=_fp8(payload.wkv),
                kv_norm_weight_bf16=payload.kv_norm_weight_bf16,
                wo_a=_grouped(payload.wo_a),
                wo_b=_fp8(payload.wo_b),
                sink_bits=payload.sink_bits,
            ),
            ffn=ffn_params(),
        )
    return _CACHE[key]


def runtime_state(position, shape=SHAPE_FULL, variant=0):
    payload = fixture.runtime_state(position, shape, variant=variant)
    return runtime_ref.CompressedAttentionRuntimeState(
        *(getattr(payload, name) for name in (
            "next_position", "pending_kv_bits", "pending_score_bits",
            "main_packed", "main_scales", "index_packed", "index_scales",
            "swa_bf16",
        ))
    )


def empty_runtime_state(shape=SHAPE_FULL):
    return runtime_state(0, shape)


def reuse_state(position, shape=SHAPE, variant=0):
    head_dim = shape[3]
    return Ratio2ReuseState(
        position, fixture.local_rows(min(position, WINDOW - 1), head_dim, variant),
    )


def empty_reuse_state(shape=SHAPE):
    return reuse_state(0, shape)


def shared_history(state):
    return Ratio2ReuseSharedHistory(state.main_packed, state.main_scales)


def shared_at(position, shape=SHAPE, variant=0):
    """A structurally valid Full-visible main prefix at ``position``."""
    rows = (position + 1) // RATIO
    packed, scales = fixture.compressed_rows(rows, shape, variant)
    return Ratio2ReuseSharedHistory(packed, scales)


def selection(position, shape=SHAPE_FULL, variant=0):
    payload = fixture.selection(position, shape, variant=variant)
    return CompressedAttentionSelection(
        payload.position, payload.visible_rows, payload.selected,
    )


def engram_rows(shape=ENGRAM_SHAPE, *, hash_ids=None, seed=0):
    values = engram_fixtures.standard_args(shape)
    _residual, ids, w_codes, scales, _wkv, _q, _k = values
    if hash_ids is not None:
        ids = tuple(hash_ids)
    elif seed:
        ids = tuple((row + seed) % shape.t for row in ids)
    return engram.EngramRows(ids, w_codes, scales)


def engram_static(shape=ENGRAM_SHAPE):
    values = engram_fixtures.standard_args(shape)
    _residual, _ids, _w_codes, _scales, wkv, q, k = values
    return EngramStaticParams(wkv, q, k)


def encoder_params(variant=0):
    key = ("encoder", variant)
    if key not in _CACHE:
        _CACHE[key] = EncoderGroupParams(
            swa0=swa_params(SWA_SHAPE, 0 if not variant else 1),
            layer1=swa_params(SWA_SHAPE, 2 if not variant else 3),
            engram1=engram_static(ENGRAM_SHAPE),
            full=tuple(full_params(SHAPE_FULL, variant + index)
                       for index in range(3)),
            reuse=tuple(reuse_params(SHAPE, variant + index)
                        for index in range(15)),
            engram14=engram_static(ENGRAM14_SHAPE),
        )
    return _CACHE[key]


def empty_encoder_state():
    return EncoderGroupState(
        (),
        (),
        tuple(empty_runtime_state(SHAPE_FULL) for _ in range(3)),
        tuple(empty_reuse_state(SHAPE) for _ in range(15)),
    )


def encoder_state(position, variant=0):
    head_dim = SWA_SHAPE[3]
    return EncoderGroupState(
        fixture.local_rows(min(position, WINDOW - 1), head_dim, variant),
        fixture.local_rows(min(position, WINDOW - 1), head_dim, variant + 1),
        tuple(runtime_state(position, SHAPE_FULL, variant + index)
              for index in range(3)),
        tuple(reuse_state(position, SHAPE, variant + index)
              for index in range(15)),
    )


def encoder_engram(variant=0):
    return EncoderGroupEngramRows(
        engram_rows(ENGRAM_SHAPE, seed=variant),
        engram_rows(ENGRAM14_SHAPE, seed=variant + 1),
    )


def run_full(residual_bf16, incoming, position, state, params, *,
             shape=SHAPE_FULL, ffn_shape=FFN_SHAPE, observe=False,
             max_precision=12288):
    return impl._evaluate(
        residual_bf16, incoming, position, state, params, observe=observe,
        shape=shape, ffn_shape=ffn_shape, max_precision=max_precision,
    )


def run_reuse(residual_bf16, incoming, position, state, shared, selected,
              params, *, shape=SHAPE, ffn_shape=FFN_SHAPE, observe=False,
              max_precision=12288):
    return impl._evaluate_reuse(
        residual_bf16, incoming, position, state, shared, selected, params,
        observe=observe, shape=shape, ffn_shape=ffn_shape,
        max_precision=max_precision,
    )


def run_encoder(residual_bf16, incoming, position, state, params, rows, *,
                shape=SHAPE_FULL, swa_shape=SWA_SHAPE,
                ffn_shape=FFN_SHAPE, engram1_shape=ENGRAM_SHAPE,
                engram14_shape=ENGRAM14_SHAPE, observe=False,
                max_precision=12288):
    return encoder_impl._evaluate(
        residual_bf16, incoming, position, state, params, rows,
        observe=observe, shape=shape, swa_shape=swa_shape,
        ffn_shape=ffn_shape, engram1_shape=engram1_shape,
        engram14_shape=engram14_shape, max_precision=max_precision,
    )


__all__ = (
    "ENCODER_OUTPUT_TYPE", "ENCODER_PARAMS_TYPE", "ENCODER_STATE_TYPE",
    "ENCODER_TRACE_TYPE", "ENGRAM14_SHAPE", "ENGRAM_SHAPE", "FFN_SHAPE",
    "FULL_OUTPUT_TYPE", "FULL_PARAMS_TYPE", "FULL_TRACE_TYPE", "H", "INCOMING",
    "INF16", "INF32", "INITIAL", "MODEL_FFN_SHAPE", "MODEL_SHAPE",
    "MODEL_SWA_SHAPE", "NAN16", "NAN32", "RATIO", "REUSE_OUTPUT_TYPE",
    "REUSE_PARAMS_TYPE", "REUSE_STATE_TYPE", "REUSE_TRACE_TYPE", "SHAPE",
    "SHAPE_FULL", "SHARED_TYPE", "SWA_SHAPE", "WINDOW", "empty_encoder_state",
    "empty_reuse_state", "empty_runtime_state", "encoder_engram",
    "encoder_params", "encoder_state", "engram_rows", "engram_static",
    "full_params", "impl", "residual", "reuse_params", "reuse_state",
    "run_encoder", "run_full", "run_reuse", "runtime_state", "selection",
    "shared_at", "shared_history", "swa_params",
)
