#!/usr/bin/env python3
"""P0057 shared fixtures, assertions and CLI wiring for ratio-1 dual rows.

Fixtures reuse the accepted P0055 bit-material generators but wrap the four
weights in the new passive parameter description. Helpers live here so the
numeric suites and the contract/CLI entry share one import direction:
``fixture`` -> ``ref``/``expected``, never the reverse.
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

import candidate_indexer_fixture as old_fixture  # noqa: E402
import ratio1_kv_expected as expected  # noqa: E402
from ref import ratio1_kv as impl  # noqa: E402

DIM, HEAD_DIM, INDEX_HEAD_DIM = 32, 96, 64
PARAMS_TYPE = impl.Ratio1KvParams
OUTPUT_TYPE = impl.Ratio1KvOutput
TRACE_TYPE = impl.Ratio1KvTrace
FAULTS = expected.FAULTS
make_main = old_fixture.make_main
frozen_fields = old_fixture.frozen_fields


def _params(source):
    return PARAMS_TYPE(
        source.wkv_weight_bf16, source.norm_weight_bf16,
        source.wk_weight_bf16, source.k_norm_weight_bf16,
    )


def fixture(*, dim=DIM, head_dim=HEAD_DIM, index_head_dim=INDEX_HEAD_DIM,
            position=7, offset=0):
    """Return non-constant materials with a distinct main and index profile."""
    x, position, source = old_fixture.ratio1_fixture(
        dim=dim, head_dim=head_dim, index_head_dim=index_head_dim,
        position=position, offset=offset,
    )
    return x, position, _params(source)


def zero_fixture(*, dim=DIM, head_dim=HEAD_DIM, index_head_dim=INDEX_HEAD_DIM,
                 position=7):
    """Return zero projections with unit norm gains and non-zero x."""
    x, position, source = old_fixture.ratio1_zero_fixture(
        dim=dim, head_dim=head_dim, index_head_dim=index_head_dim,
        position=position,
    )
    return x, position, _params(source)


def run(x, position, params, *, observe=False, dim=DIM, head_dim=HEAD_DIM,
        index_head_dim=INDEX_HEAD_DIM, max_precision=12288):
    """Call the shared private core at the requested private dimensions."""
    return impl._ratio1_kv(
        x, position, params, dim=dim, head_dim=head_dim,
        index_head_dim=index_head_dim, observe=observe,
        max_precision=max_precision,
    )


def wanted(x, position, params, *, dim=DIM, head_dim=HEAD_DIM,
           index_head_dim=INDEX_HEAD_DIM, max_precision=12288, fault=None):
    """Return the independent expectation for the same composition."""
    return expected.expected_ratio1_kv(
        x, position, params, dim=dim, head_dim=head_dim,
        index_head_dim=index_head_dim, max_precision=max_precision,
        fault=fault,
    )


def _fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


def _assert_frozen(test, value):
    parameters = getattr(type(value), "__dataclass_params__", None)
    test.assertIsNotNone(parameters)
    test.assertTrue(parameters.frozen)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        setattr(value, _fields(value)[0], None)


def assert_output(test, actual, wanted_result):
    """Compare one ordinary result field by field against the expectation."""
    test.assertIsInstance(actual, OUTPUT_TYPE)
    test.assertEqual(_fields(actual), expected.OUTPUT_FIELDS)
    _assert_frozen(test, actual)
    wanted_output = wanted_result["output"]
    test.assertIs(type(actual.position), int)
    test.assertEqual(actual.position, wanted_output["position"])
    for name in expected.OUTPUT_FIELDS[1:]:
        value = getattr(actual, name)
        test.assertIs(type(value), tuple, name)
        test.assertEqual(value, wanted_output[name], name)


def assert_trace(test, actual, wanted_result):
    """Compare a trace, including its ordinary output, against the expectation."""
    test.assertIsInstance(actual, TRACE_TYPE)
    test.assertEqual(_fields(actual), expected.TRACE_FIELDS)
    _assert_frozen(test, actual)
    assert_output(test, actual.output, wanted_result)
    for name in expected.TRACE_FIELDS[1:]:
        value = getattr(actual, name)
        test.assertIs(type(value), tuple, name)
        test.assertEqual(value, wanted_result[name], name)


def assert_both(test, x, position, params, **options):
    result = wanted(x, position, params, **options)
    run_options = {key: value for key, value in options.items()
                   if key != "fault"}
    ordinary = run(x, position, params, **run_options)
    assert_output(test, ordinary, result)
    trace = run(x, position, params, observe=True, **run_options)
    assert_trace(test, trace, result)
    test.assertEqual(trace.output, ordinary)
    return result


__all__ = (
    "DIM", "FAULTS", "HEAD_DIM", "INDEX_HEAD_DIM", "OUTPUT_TYPE",
    "PARAMS_TYPE", "TRACE_TYPE", "assert_both", "assert_output",
    "assert_trace", "fixture", "frozen_fields", "make_main", "run",
    "wanted", "zero_fixture",
)
