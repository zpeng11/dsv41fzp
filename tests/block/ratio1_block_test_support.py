#!/usr/bin/env python3
"""P0065 fixtures, assertions and test-side role plumbing.

Atoms are reused from the accepted P0064 ratio-1 sublayer fixtures and the
accepted FFN fixtures.  Numeric truth is always rebuilt by
``ratio1_block_expected`` from those same accepted test-side expectations; the
implementation import only supplies descriptors and the actual runner.
"""

import dataclasses
import sys
import unittest
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT, _ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn", _ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected  # noqa: E402
import ratio1_attention_fixture as attention_fixture  # noqa: E402
import ratio1_attention_sublayer_test_support as attention_support  # noqa: E402
import ratio1_block_expected as expected  # noqa: E402
import test_ffn as ffn_fixtures  # noqa: E402
from ref import ratio1_block as impl  # noqa: E402
from ref.swa_block import SwaBlockFfnParams  # noqa: E402

MODEL_SHAPE = attention_support.MODEL_SHAPE
SHAPE = attention_support.SHAPE
FFN_SHAPE = (32, 9)
H = attention_support.H
WINDOW = attention_support.WINDOW
TOPK = attention_support.TOPK
CONTEXT = attention_support.CONTEXT
BLOCK_SIZE = attention_support.BLOCK_SIZE
STATE_FIELDS = attention_support.STATE_FIELDS
PARAMS_FIELDS = ("attention", "ffn")
OUTPUT_FIELDS = expected.OUTPUT_FIELDS
TRACE_FIELDS = expected.TRACE_FIELDS
FAULTS = attention_support.FAULTS
INF16, NAN16 = attention_support.INF16, attention_support.NAN16
INF32, NAN32 = attention_support.INF32, attention_support.NAN32

PARAMS_TYPE = impl.Ratio1BlockParams
OUTPUT_TYPE = impl.Ratio1BlockOutput
TRACE_TYPE = impl.Ratio1BlockTrace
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


class PartialResultPublished(AssertionError):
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


class OnePassPayload(Sequence):
    """Allow one complete read; a second read returns a bool instead of a code."""

    def __init__(self, values):
        self.values = tuple(values)
        self.reads = 0

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        value = self.values[index]
        self.reads += 1
        return value if self.reads <= len(self.values) else True

    def __iter__(self):
        for index in range(len(self.values)):
            yield self[index]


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


def params(shape=SHAPE, image_token=True, bias_vl=True, mutation=False):
    """Build the two frozen parameter groups from encoded fixture material."""
    key = (tuple(shape), bool(image_token), bool(bias_vl), bool(mutation))
    if key not in _PARAMS:
        _PARAMS[key] = PARAMS_TYPE(
            attention=attention_support.params(shape, mutation=mutation),
            ffn=ffn_params(image_token=image_token, bias_vl=bias_vl),
        )
    return _PARAMS[key]


def empty_state(shape=SHAPE):
    return attention_support.empty_state(shape)


def fixture(position=3, shape=SHAPE, incoming=INCOMING, image_token=True,
            bias_vl=True, variant=0):
    """Return ``(residual, incoming, position, state, params)``."""
    residual, _incoming, position, state, _attention = attention_support.fixture(
        position, shape=shape, variant=variant)
    return (residual, incoming, position, state,
            params(shape, image_token=image_token, bias_vl=bias_vl))


def expected_step(residual_bf16, incoming_pre_bits, position, state,
                  params_value, *, shape=SHAPE, ffn_shape=FFN_SHAPE,
                  image_token=None, bias_vl_bits=None, max_precision=12288,
                  attention_residual=None, attention_pre=None,
                  ffn_normalized=None, post_fault=None):
    """Rebuild one complete Block step from accepted component expectations."""
    del ffn_shape
    return expected.chain(
        residual_bf16, incoming_pre_bits, position, state, params_value,
        shape=shape, image_token=image_token, bias_vl_bits=bias_vl_bits,
        attention_residual=attention_residual, attention_pre=attention_pre,
        ffn_normalized=ffn_normalized, post_fault=post_fault,
        max_precision=max_precision,
    )


def baseline(position=3, shape=SHAPE, incoming=INCOMING, image_token=True,
             bias_vl=True, variant=0):
    key = (position, tuple(shape), tuple(incoming), bool(image_token),
           bool(bias_vl), variant)
    if key not in _BASELINES:
        args = fixture(position, shape=shape, incoming=incoming,
                       image_token=image_token, bias_vl=bias_vl,
                       variant=variant)
        _BASELINES[key] = (args, expected_step(*args, shape=shape))
    return _BASELINES[key]


def run(residual_bf16, incoming_pre_bits, position, state, params_value, *,
        shape=SHAPE, ffn_shape=FFN_SHAPE, observe=False, max_precision=12288):
    """Call the shared private core at the requested private shapes."""
    return impl._evaluate(
        residual_bf16, incoming_pre_bits, position, state, params_value,
        observe=observe, shape=shape, ffn_shape=ffn_shape,
        max_precision=max_precision,
    )


def result(position=3, shape=SHAPE, incoming=INCOMING, image_token=True,
           bias_vl=True, variant=0):
    key = (position, tuple(shape), tuple(incoming), bool(image_token),
           bool(bias_vl), variant)
    if key not in _RESULTS:
        args, _ = baseline(position, shape=shape, incoming=incoming,
                           image_token=image_token, bias_vl=bias_vl,
                           variant=variant)
        _RESULTS[key] = run(*args, shape=shape)
    return _RESULTS[key]


def _fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


def assert_frozen(test, value):
    parameters = getattr(type(value), "__dataclass_params__", None)
    test.assertIsNotNone(parameters)
    test.assertTrue(parameters.frozen)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        setattr(value, _fields(value)[0], None)


def assert_state(test, actual, wanted_state):
    attention_support.assert_state(test, actual, wanted_state)


def assert_output(test, actual, wanted_value):
    test.assertIsInstance(actual, OUTPUT_TYPE)
    test.assertEqual(_fields(actual), OUTPUT_FIELDS)
    assert_frozen(test, actual)
    assert_state(test, actual.state, wanted_value["state"])
    for name in ("residual_bf16", "next_pre_bits", "current_kv_bf16"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted_value[name], name)
    attention_fixture._assert_selection(
        test, actual.selection, wanted_value["selection"])


def assert_trace(test, actual, wanted_value):
    test.assertIsInstance(actual, TRACE_TYPE)
    test.assertEqual(_fields(actual), TRACE_FIELDS)
    assert_frozen(test, actual)
    assert_output(test, actual.output, wanted_value)
    for name in ("attention_residual_bf16", "attention_pre_bits"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted_value[name], name)


def assert_both(test, args, wanted_value=None, **options):
    if wanted_value is None:
        wanted_value = expected_step(*args, **options)
    run_options = {key: value for key, value in options.items()
                   if key not in ("attention_residual", "attention_pre",
                                  "ffn_normalized", "post_fault")}
    ordinary = run(*args, observe=False, **run_options)
    traced = run(*args, observe=True, **run_options)
    assert_output(test, ordinary, wanted_value)
    assert_trace(test, traced, wanted_value)
    test.assertEqual(traced.output, ordinary)
    return wanted_value


def state_differs(left, right):
    return any(getattr(left, name) != getattr(right, name)
               for name in STATE_FIELDS)


def formal_diff(left, right):
    """Return the formal result names that differ between two expectations."""
    names = []
    if state_differs(left["state"], right["state"]):
        names.append("state")
    for name in ("residual_bf16", "next_pre_bits", "current_kv_bf16"):
        if left[name] != right[name]:
            names.append(name)
    if left["selection"] != right["selection"]:
        names.append("selection")
    return tuple(names)


_LEAF_ROLES = (
    "residual",
    "incoming",
    "state.main_packed",
    "state.main_scales",
    "state.index_packed",
    "state.index_scales",
    "state.swa_bf16",
    "attention.hc.fn_bits",
    "attention.hc.scale_bits",
    "attention.hc.base_bits",
    "attention.norm_weight_bf16",
    "attention.attention.kv.wkv_weight_bf16",
    "attention.attention.kv.norm_weight_bf16",
    "attention.attention.kv.wk_weight_bf16",
    "attention.attention.kv.k_norm_weight_bf16",
    "attention.attention.attention.q_norm_weight_bf16",
    "attention.attention.attention.kv_norm_weight_bf16",
    "attention.attention.attention.sink_bits",
    "attention.attention.attention.indexer.weights_proj_bf16",
    "attention.attention.attention.indexer.wq_b.w_codes",
    "attention.attention.attention.indexer.wq_b.scale_b",
    "attention.attention.attention.wq_a.w_codes",
    "attention.attention.attention.wq_a.scale_b",
    "attention.attention.attention.wq_b.w_codes",
    "attention.attention.attention.wq_b.scale_b",
    "attention.attention.attention.wkv.w_codes",
    "attention.attention.attention.wkv.scale_b",
    "attention.attention.attention.wo_b.w_codes",
    "attention.attention.attention.wo_b.scale_b",
    "attention.attention.attention.wo_a.weight_bf16",
    "ffn.hc_params.fn_bits",
    "ffn.hc_params.scale_bits",
    "ffn.hc_params.base_bits",
    "ffn.norm_weight_bf16",
    "ffn.gate.weight_bf16",
    "ffn.bias_bits",
    "ffn.bias_vl_bits",
    "ffn.shared_w1.w_codes",
    "ffn.shared_w1.scale_b",
    "ffn.shared_w2.w_codes",
    "ffn.shared_w2.scale_b",
    "ffn.shared_w3.w_codes",
    "ffn.shared_w3.scale_b",
) + tuple(
    f"ffn.experts.{expert}.{matrix}.{payload}"
    for expert in range(FFN_SHAPE[1])
    for matrix in ("w1", "w2", "w3")
    for payload in ("w_packed", "scale_b")
)

ROLE_PATHS = _LEAF_ROLES


def _with_path(owner, path, replacement):
    if not path:
        return replacement
    head, *rest = path
    if isinstance(owner, (tuple, list)):
        index = int(head)
        values = list(owner)
        values[index] = _with_path(values[index], rest, replacement)
        return tuple(values) if isinstance(owner, tuple) else values
    return dataclasses.replace(
        owner, **{head: _with_path(getattr(owner, head), rest, replacement)})


def forge_hc(hc, **changes):
    """Copy an hc description without triggering descriptor revalidation."""
    forged = object.__new__(type(hc))
    for name in ("dim", "fn_bits", "scale_bits", "base_bits"):
        object.__setattr__(forged, name, changes.get(name, getattr(hc, name)))
    return forged


def _value(owner, path):
    value = owner
    for name in path:
        if isinstance(value, (tuple, list)):
            value = value[int(name)]
        else:
            value = getattr(value, name)
    return value


def active_roles(args):
    roles = []
    for role in ROLE_PATHS:
        try:
            value = get_role(args, role)
        except (AttributeError, KeyError, IndexError):
            continue
        if value is None:
            continue
        roles.append(role)
    return tuple(roles)


def get_role(args, role):
    residual_bf16, incoming, _, state, params_value = args
    if role == "residual":
        return residual_bf16
    if role == "incoming":
        return incoming
    root, *path = role.split(".")
    if root == "state":
        return _value(state, path)
    if root == "attention":
        return _value(params_value.attention, path)
    if root == "ffn":
        return _value(params_value.ffn, path)
    raise KeyError(role)


def replace_role(args, role, values):
    residual_bf16, incoming, position, state, params_value = args
    if role == "residual":
        return (values, incoming, position, state, params_value)
    if role == "incoming":
        return (residual_bf16, values, position, state, params_value)
    root, *path = role.split(".")
    if root == "state":
        state = _with_path(state, path, values)
    elif root == "attention":
        if path[0] == "hc":
            attention = dataclasses.replace(
                params_value.attention,
                hc=forge_hc(params_value.attention.hc,
                            **{path[1]: values}))
        else:
            attention = _with_path(params_value.attention, path, values)
        params_value = dataclasses.replace(params_value, attention=attention)
    elif root == "ffn":
        if path[0] == "hc_params":
            ffn = dataclasses.replace(
                params_value.ffn,
                hc_params=forge_hc(params_value.ffn.hc_params,
                                   **{path[1]: values}))
        else:
            ffn = _with_path(params_value.ffn, path, values)
        params_value = dataclasses.replace(params_value, ffn=ffn)
    else:
        raise KeyError(role)
    return (residual_bf16, incoming, position, state, params_value)


def as_lists(args):
    variant = args
    for role in active_roles(args):
        variant = replace_role(variant, role, list(get_role(variant, role)))
    return variant


def as_tuples(args):
    variant = args
    for role in active_roles(args):
        variant = replace_role(variant, role, tuple(get_role(variant, role)))
    return variant


def payload_values(args):
    return {role: tuple(get_role(args, role)) for role in active_roles(args)}


def assert_rejected_before_eval(test, args, error, **options):
    guard = PrematureEvaluation("numeric stage reached before rejection")
    targets = (
        (impl.attention_sublayer, "_evaluate"),
        (impl.ffn_sublayer, "ffn"),
    )
    for observe in (False, True):
        with test.subTest(observe=observe):
            patches = [patch.object(target, name, side_effect=guard)
                       for target, name in targets]
            try:
                for active in patches:
                    active.start()
                with test.assertRaises(error):
                    run(*args, observe=observe, **options)
            finally:
                for active in reversed(patches):
                    active.stop()


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


make_main = attention_support.make_main


__all__ = (
    "ATTENTION_PARAMS_TYPE", "BLOCK_SIZE", "CONTEXT", "ExplodingPayload",
    "FAULTS", "FFN_PARAMS_TYPE", "FFN_SHAPE", "H", "INCOMING", "INF16",
    "INF32", "INITIAL", "MODEL_SHAPE", "NAN16", "NAN32", "OnePassPayload",
    "OUTPUT_FIELDS", "OUTPUT_TYPE", "PARAMS_FIELDS", "PARAMS_TYPE",
    "PayloadAccessBeforeMetadataError", "PrematureEvaluation",
    "PartialResultPublished", "ROLE_PATHS", "SHAPE", "STATE_FIELDS",
    "STATE_TYPE", "TOPK", "TRACE_FIELDS", "TRACE_TYPE", "WINDOW",
    "active_roles", "as_lists", "as_tuples", "assert_both", "assert_frozen", "assert_output",
    "assert_rejected_before_eval", "assert_state", "assert_trace", "baseline",
    "empty_state", "expected_step", "ffn_params", "fixture", "forge_hc",
    "formal_diff", "get_role", "impl", "iter_tests", "make_main", "params",
    "payload_values", "replace_role", "result", "run", "state_differs",
)
