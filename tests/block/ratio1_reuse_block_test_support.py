#!/usr/bin/env python3
"""P0067 fixtures, assertions and test-side role plumbing.

Atoms are reused from the accepted P0066 Reuse sublayer fixtures and the
accepted FFN fixtures. Numeric truth is always rebuilt by
``ratio1_reuse_block_expected`` from those same accepted test-side
expectations; the implementation import only supplies descriptors and the
actual runner.
"""

import dataclasses
import sys
import unittest
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT, _ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn", _ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected  # noqa: E402
import ratio1_reuse_attention_sublayer_test_support as attention_support  # noqa: E402
import ratio1_reuse_block_expected as expected  # noqa: E402
import swa_block_expected as ffn_expected  # noqa: E402
import test_ffn as ffn_fixtures  # noqa: E402
from ref import ratio1_reuse_block as impl  # noqa: E402
from ref.swa_block import SwaBlockFfnParams  # noqa: E402

MODEL_SHAPE = attention_support.MODEL_SHAPE
SHAPE = attention_support.SHAPE
FFN_SHAPE = (32, 9)
H = attention_support.H
WINDOW = attention_support.WINDOW
TOPK = attention_support.TOPK
CONTEXT = attention_support.CONTEXT
STATE_FIELDS = attention_support.STATE_FIELDS
PARAMS_FIELDS = ("attention", "ffn")
OUTPUT_FIELDS = expected.OUTPUT_FIELDS
TRACE_FIELDS = expected.TRACE_FIELDS
FAULTS = attention_support.FAULTS
INF16, NAN16 = attention_support.INF16, attention_support.NAN16
INF32, NAN32 = attention_support.INF32, attention_support.NAN32

PARAMS_TYPE = impl.Ratio1ReuseBlockParams
OUTPUT_TYPE = impl.Ratio1ReuseBlockOutput
TRACE_TYPE = impl.Ratio1ReuseBlockTrace
STATE_TYPE = attention_support.STATE_TYPE
ATTENTION_PARAMS_TYPE = attention_support.PARAMS_TYPE
FFN_PARAMS_TYPE = SwaBlockFfnParams

INCOMING = attention_support.INCOMING
INITIAL = (mhc_expected.fp32(Fraction(1)), 0, 0, 0)

_PARAMS = {}
_BASELINES = {}
_RESULTS = {}


class PrematureEvaluation(AssertionError):
    pass


class PayloadAccessBeforeMetadataError(AssertionError):
    pass


class ExplodingPayload(Sequence):
    """Metadata is readable; any payload access fails loudly."""

    def __init__(self, length):
        self._length = length

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        raise PayloadAccessBeforeMetadataError("payload read before metadata")

    def __iter__(self):
        raise PayloadAccessBeforeMetadataError("payload iterated before metadata")


def ffn_params(image_token=True, bias_vl=True):
    """Build the accepted FFN parameter group from its own small fixture."""
    args, kwargs = ffn_fixtures.fixture()
    (_residual, _incoming, hc, norm, gate, bias, experts,
     shared_w1, shared_w2, shared_w3) = args
    bias_vl_bits = kwargs["bias_vl_bits"] if bias_vl else None
    return FFN_PARAMS_TYPE(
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


def params(shape=SHAPE, image_token=True, bias_vl=True):
    """Build the two frozen parameter groups from encoded fixture material."""
    key = (tuple(shape), bool(image_token), bool(bias_vl))
    if key not in _PARAMS:
        _PARAMS[key] = PARAMS_TYPE(
            attention=attention_support.params(shape),
            ffn=ffn_params(image_token=image_token, bias_vl=bias_vl),
        )
    return _PARAMS[key]


def empty_state(shape=SHAPE):
    return attention_support.empty_state(shape)


def fixture(position=3, shape=SHAPE, incoming=INCOMING, image_token=True,
            bias_vl=True, selection_variant=0):
    """Return ``(residual, incoming, position, state, shared, selection,
    params)`` for one private-shape evaluation."""
    residual, _incoming, position, state, shared, selection, _attention = (
        attention_support.fixture(
            position, shape=shape, selection_variant=selection_variant)
    )
    return (residual, incoming, position, state, shared, selection,
            params(shape, image_token=image_token, bias_vl=bias_vl))


def expected_step(residual_bf16, incoming_pre_bits, position, state, shared,
                  selection, params_value, *, shape=SHAPE,
                  ffn_shape=FFN_SHAPE, image_token=None, bias_vl_bits=None,
                  max_precision=12288, fault=None, source_swa=None):
    """Rebuild one complete Block step from accepted component expectations."""
    del ffn_shape
    return expected.chain(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params_value, shape=shape, image_token=image_token,
        bias_vl_bits=bias_vl_bits, max_precision=max_precision,
        attention_fault=fault, source_swa=source_swa,
    )


def baseline(position=3, shape=SHAPE, incoming=INCOMING, image_token=True,
             bias_vl=True, selection_variant=0):
    key = (position, tuple(shape), tuple(incoming), bool(image_token),
           bool(bias_vl), selection_variant)
    if key not in _BASELINES:
        args = fixture(position, shape=shape, incoming=incoming,
                       image_token=image_token, bias_vl=bias_vl,
                       selection_variant=selection_variant)
        _BASELINES[key] = (args, expected_step(*args, shape=shape))
    return _BASELINES[key]


def run(residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params_value, *, shape=SHAPE, ffn_shape=FFN_SHAPE, observe=False,
        max_precision=12288):
    """Call the shared private core at the requested private shapes."""
    return impl._evaluate(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params_value, observe=observe, shape=shape, ffn_shape=ffn_shape,
        max_precision=max_precision,
    )


def result(position=3, shape=SHAPE, incoming=INCOMING, image_token=True,
           bias_vl=True, selection_variant=0):
    key = (position, tuple(shape), tuple(incoming), bool(image_token),
           bool(bias_vl), selection_variant)
    if key not in _RESULTS:
        args, _ = baseline(position, shape=shape, incoming=incoming,
                           image_token=image_token, bias_vl=bias_vl,
                           selection_variant=selection_variant)
        _RESULTS[key] = run(*args, shape=shape)
    return _RESULTS[key]


def ffn_output(residual, incoming, params_value, *, image_token=None,
               bias_vl_bits=None):
    """Return only FFN formal results for an explicit Block seam."""
    ffn = params_value.ffn
    image = ffn.image_token if image_token is None else image_token
    bias_vl = ffn.bias_vl_bits if bias_vl_bits is None else bias_vl_bits
    return ffn_expected.ffn_stage(
        residual, incoming, ffn, image_token=image, bias_vl_bits=bias_vl,
    )


def _fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


def assert_frozen(test, value):
    parameters = getattr(type(value), "__dataclass_params__", None)
    test.assertIsNotNone(parameters)
    test.assertTrue(parameters.frozen)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        setattr(value, _fields(value)[0], None)


def assert_output(test, actual, wanted_value):
    test.assertIsInstance(actual, OUTPUT_TYPE)
    test.assertEqual(_fields(actual), OUTPUT_FIELDS)
    assert_frozen(test, actual)
    attention_support.assert_state(test, actual.state, wanted_value["state"])
    for name in ("residual_bf16", "next_pre_bits", "current_kv_bf16"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted_value[name], name)


def assert_trace(test, actual, wanted_value):
    test.assertIsInstance(actual, TRACE_TYPE)
    test.assertEqual(_fields(actual), TRACE_FIELDS)
    assert_frozen(test, actual)
    assert_output(test, actual.output, wanted_value)
    for name in ("attention_residual_bf16", "attention_pre_bits"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted_value[name], name)
