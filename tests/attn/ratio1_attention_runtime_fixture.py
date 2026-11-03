#!/usr/bin/env python3
"""P0061 fixtures, assertions and CLI wiring for the ratio-1 runtime step.

Fixture material is encoded only; no row, selection or attention is computed
here.  Parameter objects reuse the accepted P0057/P0058 descriptions and the
state builders reuse the accepted P0058 bit generators.  The module also
re-exports the repository's ``--suite``/``--case``/``--json``/``--summary``
entry used by the acceptance test file.
"""

import dataclasses
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ratio1_attention_fixture as attention_fixture  # noqa: E402
import ratio1_attention_runtime_expected as expected  # noqa: E402
import ratio1_kv_fixture as kv_fixture  # noqa: E402
from ref import ratio1_attention_runtime as impl  # noqa: E402

MODEL_SHAPE = attention_fixture.MODEL_SHAPE
SHAPE = (32, 32, 1, 64, 1, 32, 1, 64)
WINDOW = expected.WINDOW
PARAMS_TYPE = impl.Ratio1AttentionRuntimeParams
STATE_TYPE = impl.Ratio1AttentionRuntimeState
OUTPUT_TYPE = impl.Ratio1AttentionRuntimeOutput
TRACE_TYPE = impl.Ratio1AttentionRuntimeTrace
FAULTS = expected.FAULTS
make_main = attention_fixture.make_main
frozen_fields = attention_fixture.frozen_fields

_PARAMS = {}


def _kv_params(shape):
    hidden, _, _, head_dim, _, _, _, index_dim = shape
    _, _, params = kv_fixture.fixture(
        dim=hidden, head_dim=head_dim, index_head_dim=index_dim, position=0)
    return params


def params(shape=SHAPE, mutation=False):
    """Return the reused row and attention parameter descriptions."""
    shape = tuple(shape)
    key = (shape, bool(mutation))
    if key not in _PARAMS:
        attention = (attention_fixture.mutation_params(shape) if mutation
                     else attention_fixture.params(shape))
        _PARAMS[key] = PARAMS_TYPE(kv=_kv_params(shape), attention=attention)
    return _PARAMS[key]


def input_token(position, shape=SHAPE):
    """Return the D-wide finite BF16 token for one absolute position."""
    return attention_fixture.sequence(
        shape[0], attention_fixture.INPUT_ANCHORS, position)


def _state(position, shape, variant, early_index):
    _, _, _, head_dim, _, _, _, index_dim = shape
    rows = position
    local_rows = min(position, WINDOW - 1)
    index_pack_stride, index_scale_stride = index_dim // 2, index_dim // 32
    main_packed = tuple(
        byte for row in range(rows)
        for byte in attention_fixture._main_packed(row, head_dim, variant * 3)
    )
    main_scales = tuple(
        code for row in range(rows)
        for code in attention_fixture._main_scales(row, head_dim, variant)
    )
    if early_index:
        index_packed = (0,) * (rows * index_pack_stride)
        index_scales = (0x7F,) * (rows * index_scale_stride)
    else:
        index_packed = tuple(
            byte for row in range(rows)
            for byte in attention_fixture._index_packed(
                row, index_dim, variant * 3)
        )
        index_scales = tuple(
            code for row in range(rows)
            for code in attention_fixture._index_scales(
                row, index_dim, variant)
        )
    swa = attention_fixture.local_history(local_rows, head_dim, variant * 3)
    return expected.ExpectedState(
        position, main_packed, main_scales, index_packed, index_scales, swa)


def empty_state(shape=SHAPE):
    """Return the canonical p=0 state with every valid prefix empty."""
    return runtime_state(_state(0, tuple(shape), 0, False))


def synthetic_state(position, shape=SHAPE, variant=0, *, early_index=False):
    """Encode exactly ``position`` committed dual rows and the local window."""
    position = expected._integer(position, "position")
    if not 0 <= position < expected.CONTEXT:
        raise ValueError("position is outside the model context")
    return _state(position, tuple(shape), variant, early_index)


def runtime_state(state):
    """Convert an expected state into the implementation's passive descriptor."""
    if not isinstance(state, expected.ExpectedState):
        return state
    return STATE_TYPE(*(getattr(state, name) for name in expected.STATE_FIELDS))


def as_expected_state(state):
    if isinstance(state, expected.ExpectedState):
        return state
    return expected.ExpectedState(
        *(getattr(state, name) for name in expected.STATE_FIELDS))


def run(input_bf16, position, state, params_value, *, shape=SHAPE,
        observe=False, max_precision=12288):
    """Call the shared private step core at the requested private shape."""
    return impl._evaluate(
        input_bf16, position, runtime_state(state), params_value,
        shape=shape, observe=observe, max_precision=max_precision,
    )


def wanted(input_bf16, position, state, params_value, *, shape=SHAPE,
           observe=False, max_precision=12288, fault=None):
    """Return the independent expectation for the same step."""
    return expected.expected_step(
        input_bf16, position, as_expected_state(state), params_value,
        shape=shape, observe=observe, max_precision=max_precision, fault=fault,
    )


def _fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


def _assert_frozen(test, value):
    parameters = getattr(type(value), "__dataclass_params__", None)
    test.assertIsNotNone(parameters)
    test.assertTrue(parameters.frozen)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        setattr(value, _fields(value)[0], None)


def assert_state(test, actual, wanted_state):
    """Compare one committed descriptor field by field."""
    test.assertIsInstance(actual, STATE_TYPE)
    test.assertEqual(_fields(actual), expected.STATE_FIELDS)
    _assert_frozen(test, actual)
    test.assertIs(type(actual.next_position), int)
    test.assertEqual(actual.next_position, wanted_state.next_position)
    for name in expected.STATE_FIELDS[1:]:
        value = getattr(actual, name)
        test.assertIs(type(value), tuple, name)
        test.assertEqual(value, getattr(wanted_state, name), name)


def assert_output(test, actual, wanted_result):
    """Compare one ordinary step result against the independent expectation."""
    test.assertIsInstance(actual, OUTPUT_TYPE)
    test.assertEqual(_fields(actual), expected.OUTPUT_FIELDS)
    _assert_frozen(test, actual)
    assert_state(test, actual.state, wanted_result["state"])
    attention_fixture.assert_output(
        test, actual.attention, wanted_result["attention"])


def assert_trace(test, actual, wanted_result):
    """Compare the observed step, including its ordinary result and qr."""
    test.assertIsInstance(actual, TRACE_TYPE)
    test.assertEqual(_fields(actual), expected.TRACE_FIELDS)
    _assert_frozen(test, actual)
    assert_output(test, actual.output, wanted_result)
    test.assertIs(type(actual.qr_bf16), tuple)
    test.assertEqual(actual.qr_bf16, wanted_result["qr_bf16"])


def assert_both(test, input_bf16, position, state, params_value, **options):
    result = wanted(input_bf16, position, state, params_value, **options)
    run_options = {key: value for key, value in options.items()
                   if key != "fault"}
    ordinary = run(input_bf16, position, state, params_value, **run_options)
    assert_output(test, ordinary, result)
    traced = run(input_bf16, position, state, params_value, observe=True,
                 **run_options)
    assert_trace(test, traced, result)
    test.assertEqual(traced.output, ordinary)
    return result


__all__ = (
    "FAULTS", "MODEL_SHAPE", "OUTPUT_TYPE", "PARAMS_TYPE", "SHAPE", "STATE_TYPE",
    "TRACE_TYPE", "WINDOW", "as_expected_state", "assert_both", "assert_output",
    "assert_state", "assert_trace", "empty_state", "frozen_fields", "input_token",
    "make_main", "params", "run", "runtime_state", "synthetic_state", "wanted",
)
