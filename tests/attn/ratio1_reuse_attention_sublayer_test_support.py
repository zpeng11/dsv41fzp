#!/usr/bin/env python3
"""P0066 fixtures, independent expectation wiring and assertions.

The module encodes fixture material only.  Numeric truth is always rebuilt by
``ratio1_reuse_attention_sublayer_expected`` from the accepted test-side mHC /
RMSNorm and Reuse expectations; the composition under test is never used as its
own oracle.  Descriptor types and the private runner are borrowed from the
implementation side so a wrong result is compared with a complete independent
result.  The Reuse seam is the reviewed ``impl.runtime`` uncommitted step; the
local CLI is the accepted ``ratio1_attention_fixture.make_main``.
"""

import dataclasses
import inspect
import sys
from collections.abc import Sequence
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT, _ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected  # noqa: E402
import ratio1_attention_fixture as attention_fixture  # noqa: E402
import ratio1_attention_sublayer_test_support as sublayer_support  # noqa: E402
import ratio1_reuse_attention_fixture as reuse_fixture  # noqa: E402
import ratio1_reuse_attention_runtime_test_support as runtime_support  # noqa: E402
import ratio1_reuse_attention_sublayer_expected as expected  # noqa: E402
import test_mhc as mhc_fixtures  # noqa: E402
from ref import ratio1_reuse_attention_sublayer as impl  # noqa: E402

MODEL_SHAPE = reuse_fixture.MODEL_SHAPE
SHAPE = reuse_fixture.SHAPE
SHAPE_SINGLE = reuse_fixture.SHAPE_SINGLE
H = mhc_expected.H
D = SHAPE[0]
HEAD_DIM = SHAPE[3]
WINDOW, TOPK, CONTEXT = expected.WINDOW, expected.TOPK, expected.CONTEXT
MAX_PRECISION = 12288
STATE_FIELDS = ("next_position", "swa_bf16")
PARAMS_FIELDS = ("hc", "norm_weight_bf16", "attention")
OUTPUT_FIELDS = expected.OUTPUT_FIELDS
TRACE_FIELDS = expected.TRACE_FIELDS
FAULTS = expected.FAULTS
INF16, NAN16 = 0x7F80, 0x7FC1
INF32, NAN32 = 0x7F800000, 0x7FC00001

PARAMS_TYPE = impl.Ratio1ReuseAttentionSublayerParams
OUTPUT_TYPE = impl.Ratio1ReuseAttentionSublayerOutput
TRACE_TYPE = impl.Ratio1ReuseAttentionSublayerTrace
STATE_TYPE = runtime_support.STATE_TYPE
SHARED_TYPE = runtime_support.SHARED_TYPE
SELECTION_TYPE = reuse_fixture.SELECTION_TYPE
RUNTIME_PARAMS_TYPE = reuse_fixture.PARAMS_TYPE

ExplodingPayload = runtime_support.ExplodingPayload
OnePassPayload = sublayer_support.OnePassPayload
VirtualPayload = runtime_support.VirtualPayload

INCOMING = tuple(
    mhc_expected.fp32(value)
    for value in (mhc_expected.Fraction(1, 2), mhc_expected.Fraction(-1, 4),
                  mhc_expected.Fraction(5, 4), mhc_expected.Fraction(3, 4))
)

ROLE_PATHS = (
    "residual",
    "incoming",
    "hc.fn_bits",
    "hc.scale_bits",
    "hc.base_bits",
    "norm_weight_bf16",
    "state.swa_bf16",
    "shared.main_packed",
    "shared.main_scales",
    "selection.selected",
    "attention.wq_a.w_codes",
    "attention.wq_a.scale_b",
    "attention.wq_b.w_codes",
    "attention.wq_b.scale_b",
    "attention.wkv.w_codes",
    "attention.wkv.scale_b",
    "attention.wo_b.w_codes",
    "attention.wo_b.scale_b",
    "attention.wo_a.weight_bf16",
    "attention.q_norm_weight_bf16",
    "attention.kv_norm_weight_bf16",
    "attention.sink_bits",
)

_MATERIAL = {}
_PARAMS = {}
_BASELINES = {}
_RESULTS = {}
_UNSET = object()


def material(shape=SHAPE):
    """Return the reused residual, hc description and non-trivial norm row."""
    key = tuple(shape)
    if key not in _MATERIAL:
        residual, fn, scale, base = mhc_fixtures.mix_fixture(key[0])
        hc = mhc_fixtures.params(key[0], fn, scale, base)
        norm = attention_fixture.sequence(
            key[0], attention_fixture.NORM_ANCHORS, 1)
        _MATERIAL[key] = (residual, hc, norm)
    return _MATERIAL[key]


def residual(shape=SHAPE):
    return material(shape)[0]


def params(shape=SHAPE):
    """Build the frozen sublayer description from encoded fixture material."""
    key = tuple(shape)
    if key not in _PARAMS:
        _, hc, norm = material(key)
        _PARAMS[key] = PARAMS_TYPE(
            hc=hc, norm_weight_bf16=norm,
            attention=reuse_fixture.params(key),
        )
    return _PARAMS[key]


def empty_state(shape=SHAPE):
    del shape
    return STATE_TYPE(0, ())


def as_expected_state(state):
    if isinstance(state, expected.ExpectedState):
        return state
    return expected.ExpectedState(state.next_position, tuple(state.swa_bf16))


def runtime_state(state):
    if isinstance(state, expected.ExpectedState):
        return STATE_TYPE(state.next_position, tuple(state.swa_bf16))
    return state


def fixture(position, shape=SHAPE, selection_variant=0, zero=False,
            mutation=False, offset=0, selection_value=None):
    """Return ``(residual, incoming, position, state, shared, selection,
    params)`` for one private-shape evaluation."""
    _, _, history, selection, _ = reuse_fixture.fixture(
        position, shape=shape, selection_variant=selection_variant,
        zero=zero, mutation=mutation, offset=offset,
        selection_value=selection_value,
    )
    state = STATE_TYPE(position, tuple(history.swa_bf16))
    shared = SHARED_TYPE(history.main_packed, history.main_scales)
    config = params(shape)
    if mutation:
        config = dataclasses.replace(
            config, attention=reuse_fixture.mutation_params(shape))
    return (residual(shape), INCOMING, position, state, shared, selection,
            config)


def expected_step(residual_bf16, incoming_pre_bits, position, state, shared,
                  selection, params_value, *, shape=SHAPE,
                  max_precision=MAX_PRECISION, fault=None, source_swa=None):
    """Rebuild one step from accepted component expectations only."""
    return expected.expected_step(
        residual_bf16, incoming_pre_bits, position, as_expected_state(state),
        shared, selection, params_value, shape=shape,
        max_precision=max_precision, fault=fault, source_swa=source_swa,
    )


def baseline(position=3, shape=SHAPE, selection_variant=0, zero=False,
             mutation=False, offset=0):
    """Return one cached fixture and its complete independent expectation."""
    key = (position, tuple(shape), selection_variant, bool(zero),
           bool(mutation), offset)
    if key not in _BASELINES:
        args = fixture(
            position, shape=shape, selection_variant=selection_variant,
            zero=zero, mutation=mutation, offset=offset)
        _BASELINES[key] = (args, expected_step(*args, shape=shape))
    return _BASELINES[key]


def result(position=3, shape=SHAPE, selection_variant=0, zero=False,
           mutation=False, offset=0):
    """Return the cached correct ordinary result for one cached fixture."""
    key = (position, tuple(shape), selection_variant, bool(zero),
           bool(mutation), offset)
    if key not in _RESULTS:
        args, _ = baseline(
            position, shape=shape, selection_variant=selection_variant,
            zero=zero, mutation=mutation, offset=offset)
        _RESULTS[key] = run(*args, shape=shape)
    return _RESULTS[key]


def run(residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params_value, *, shape=SHAPE, observe=False,
        max_precision=MAX_PRECISION):
    """Call the reviewed private same-core runner at a private shape."""
    return impl._run(
        residual_bf16, incoming_pre_bits, position, runtime_state(state),
        shared, selection, params_value, shape=shape, trace=observe,
        max_precision=max_precision,
    )


def mixes(residual_bf16, params_value):
    """Return the contracted next-pre, post and comb coefficients."""
    return mhc_expected.expected_hc_mixes(
        tuple(residual_bf16), tuple(params_value.hc.fn_bits),
        tuple(params_value.hc.scale_bits), tuple(params_value.hc.base_bits),
    )["output"]


def numeric_targets():
    """Return the reviewed implementation numeric seams."""
    return ((impl, "hc_mixes"), (impl, "hc_pre"), (impl, "rms_norm"),
            (impl, "hc_post"))


def reuse_targets():
    """Return the reviewed uncommitted Reuse step seam."""
    runtime = getattr(impl, "runtime", None)
    value = getattr(runtime, "_ratio1_reuse_attention_step", None)
    if callable(value):
        return ((runtime, "_ratio1_reuse_attention_step"),)
    return ()


def rewrite_reuse_call(real, values, options, *, input_value=_UNSET,
                       state_swa=_UNSET):
    """Bind the reviewed Reuse seam and substitute only the requested material."""
    bound = inspect.signature(real).bind_partial(*values, **options)
    if input_value is not _UNSET:
        bound.arguments["input_bf16"] = input_value
    if state_swa is not _UNSET:
        state = bound.arguments["state"]
        bound.arguments["state"] = dataclasses.replace(
            state, swa_bf16=state_swa)
    return real(*bound.args, **bound.kwargs)


def corrupt_hidden(result, bits):
    """Replace the first returned hidden bit without changing other fields."""
    attention = getattr(result, "attention", None)
    if attention is not None and hasattr(attention, "hidden_bf16"):
        return dataclasses.replace(
            result, attention=dataclasses.replace(
                attention, hidden_bf16=_first_replaced(
                    attention.hidden_bf16, bits)))
    output = getattr(result, "output", None)
    if output is not None and hasattr(output, "hidden_bf16"):
        return dataclasses.replace(
            result, output=dataclasses.replace(
                output, hidden_bf16=_first_replaced(output.hidden_bf16, bits)))
    if hasattr(result, "hidden_bf16"):
        return dataclasses.replace(
            result, hidden_bf16=_first_replaced(result.hidden_bf16, bits))
    raise AssertionError("the Reuse seam result exposes no hidden_bf16")


def selected_payload(values, stride, slots, label):
    """Expose only selected main rows; any other row access fails loudly."""
    materialized = tuple(values)
    return VirtualPayload(
        len(materialized), stride, slots,
        lambda index: materialized[index], label=label)


def poison_shared(shared, rows, shape=SHAPE):
    """Return a shared history with illegal bytes in the named main rows."""
    history = reuse_fixture.HISTORY_TYPE(
        (), shared.main_packed, shared.main_scales)
    poisoned = reuse_fixture.poison_rows(history, rows, shape=shape)
    return SHARED_TYPE(poisoned.main_packed, poisoned.main_scales)


def _fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


def _first_replaced(values, replacement):
    result = list(values)
    result[0] = replacement
    return tuple(result)


def assert_frozen(test, value):
    parameters = getattr(type(value), "__dataclass_params__", None)
    test.assertIsNotNone(parameters)
    test.assertTrue(parameters.frozen)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        setattr(value, _fields(value)[0], None)


def assert_state(test, actual, wanted_state):
    test.assertIsInstance(actual, STATE_TYPE)
    test.assertEqual(_fields(actual), STATE_FIELDS)
    assert_frozen(test, actual)
    test.assertIs(type(actual.next_position), int)
    test.assertEqual(actual.next_position, wanted_state.next_position)
    test.assertIs(type(actual.swa_bf16), tuple)
    test.assertEqual(actual.swa_bf16, wanted_state.swa_bf16)


def assert_output(test, actual, wanted_result):
    """Compare one ordinary result field by field with its expectation."""
    test.assertIsInstance(actual, OUTPUT_TYPE)
    test.assertEqual(_fields(actual), OUTPUT_FIELDS)
    assert_frozen(test, actual)
    assert_state(test, actual.state, wanted_result["state"])
    for name in ("residual_bf16", "next_pre_bits", "current_kv_bf16"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted_result[name], name)


def assert_trace(test, actual, wanted_result):
    """Compare the observed seams and the shared ordinary result."""
    test.assertIsInstance(actual, TRACE_TYPE)
    test.assertEqual(_fields(actual), TRACE_FIELDS)
    assert_frozen(test, actual)
    assert_output(test, actual.output, wanted_result)
    for name in ("collapsed_bf16", "normalized_bf16",
                 "attention_hidden_bf16"):
        value = getattr(actual, name)
        test.assertIs(type(value), tuple, name)
        test.assertEqual(len(value), D, name)
        test.assertEqual(value, wanted_result[name], name)


def assert_both(test, args, wanted_value=None, **options):
    """Evaluate ordinary and trace once each against one shared expectation."""
    if wanted_value is None:
        wanted_value = expected_step(*args, **options)
    run_options = {key: value for key, value in options.items()
                   if key not in ("fault", "source_swa")}
    ordinary = run(*args, observe=False, **run_options)
    traced = run(*args, observe=True, **run_options)
    assert_output(test, ordinary, wanted_value)
    assert_trace(test, traced, wanted_value)
    test.assertEqual(traced.output, ordinary)
    return wanted_value


def formal_diff(left, right):
    return expected.formal_diff(left, right)


def forge_hc(hc, **changes):
    """Copy an hc description without triggering descriptor revalidation."""
    forged = object.__new__(type(hc))
    for name in ("dim", "fn_bits", "scale_bits", "base_bits"):
        object.__setattr__(forged, name, changes.get(name, getattr(hc, name)))
    return forged


def _blank_hc(hc, field=None, replacement=None):
    return forge_hc(hc, **{field: replacement})


def _path_value(owner, path):
    value = owner
    for name in path:
        value = getattr(value, name)
    return value


def _with_path(owner, path, replacement):
    if not path:
        return replacement
    head, *rest = path
    return dataclasses.replace(
        owner, **{head: _with_path(getattr(owner, head), rest, replacement)})


def get_role(args, role):
    residual_bf16, incoming, _, state, shared, selection, params_value = args
    if role == "residual":
        return residual_bf16
    if role == "incoming":
        return incoming
    root, *path = role.split(".")
    if root == "state":
        return _path_value(state, path)
    if root == "shared":
        return _path_value(shared, path)
    if root == "selection":
        return _path_value(selection, path)
    if root == "norm_weight_bf16":
        return params_value.norm_weight_bf16
    if root == "attention":
        return _path_value(params_value.attention, path)
    return _path_value(params_value.hc, path)


def replace_role(args, role, values):
    residual_bf16, incoming, position, state, shared, selection, params_value = args
    if role == "residual":
        return (values, incoming, position, state, shared, selection,
                params_value)
    if role == "incoming":
        return (residual_bf16, values, position, state, shared, selection,
                params_value)
    root, *path = role.split(".")
    if root == "state":
        state = _with_path(state, path, values)
    elif root == "shared":
        shared = _with_path(shared, path, values)
    elif root == "selection":
        selection = _with_path(selection, path, values)
    elif root == "norm_weight_bf16":
        params_value = dataclasses.replace(
            params_value, norm_weight_bf16=values)
    elif root == "attention":
        params_value = dataclasses.replace(
            params_value,
            attention=_with_path(params_value.attention, path, values))
    else:
        params_value = dataclasses.replace(
            params_value, hc=_blank_hc(params_value.hc, path[0], values))
    return (residual_bf16, incoming, position, state, shared, selection,
            params_value)


def as_lists(args):
    variant = args
    for role in ROLE_PATHS:
        variant = replace_role(variant, role, list(get_role(variant, role)))
    return variant


def payload_values(args):
    return {role: tuple(get_role(args, role)) for role in ROLE_PATHS}


make_main = sublayer_support.make_main

__all__ = (
    "CONTEXT", "D", "ExplodingPayload", "FAULTS", "H", "HEAD_DIM", "INCOMING",
    "INF16", "INF32", "MAX_PRECISION", "MODEL_SHAPE", "NAN16", "NAN32",
    "OnePassPayload", "OUTPUT_FIELDS", "OUTPUT_TYPE", "PARAMS_FIELDS",
    "PARAMS_TYPE", "ROLE_PATHS", "RUNTIME_PARAMS_TYPE", "SELECTION_TYPE",
    "SHAPE", "SHAPE_SINGLE", "SHARED_TYPE", "STATE_FIELDS", "STATE_TYPE",
    "TOPK", "TRACE_FIELDS", "TRACE_TYPE", "VirtualPayload", "WINDOW",
    "as_expected_state", "as_lists", "assert_both", "assert_frozen",
    "assert_output", "assert_state", "assert_trace", "baseline", "corrupt_hidden",
    "empty_state", "expected_step", "fixture", "forge_hc", "formal_diff",
    "get_role", "impl", "make_main", "material", "mixes", "numeric_targets",
    "params", "payload_values", "poison_shared", "replace_role", "residual",
    "result", "reuse_targets", "rewrite_reuse_call", "run", "runtime_state",
    "selected_payload",
)
