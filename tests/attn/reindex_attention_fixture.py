#!/usr/bin/env python3
"""P0059 fixtures, assertions and CLI wiring for Reindex main attention.

Material is encoded only; no retrieval, selection or attention is computed
here.  The audited ratio-1 attention fixture supplies x/history/weights and the
audited Reindex-indexer fixture supplies the contract pool.  Only the passive
reference result/descriptor types are imported, and ``run`` is one thin route
to the private reference core so tests and the CLI share one builder.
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

import ratio1_attention_fixture as ratio1_fixture  # noqa: E402
import reindex_attention_expected as expected  # noqa: E402
import reindex_indexer_fixture as pool_fixture  # noqa: E402
from ref import reindex_attention as impl  # noqa: E402
from ref.candidate_indexer import CandidatePool  # noqa: E402
from ref.full_indexer import FullIndexerHistory, FullIndexerParams  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

MODEL_SHAPE = ratio1_fixture.MODEL_SHAPE
SHAPE = ratio1_fixture.SHAPE
LARGE_SHAPE = (32, 32, 1, 64, 2, 32, 1, 64)
PUBLIC_DIM, PUBLIC_Q_RANK = ratio1_fixture.PUBLIC_DIM, ratio1_fixture.PUBLIC_Q_RANK
PUBLIC_HEAD = ratio1_fixture.PUBLIC_HEAD
PUBLIC_INDEX_HEAD = ratio1_fixture.PUBLIC_INDEX_HEAD

PARAMS_TYPE = impl.ReindexAttentionParams
HISTORY_TYPE = impl.ReindexAttentionHistory
OUTPUT_TYPE = impl.ReindexAttentionOutput
TRACE_TYPE = impl.ReindexAttentionTrace
SELECTION_TYPE = impl.ReindexAttentionSelection
FAULTS = expected.FAULTS

sequence = ratio1_fixture.sequence
matrix = ratio1_fixture.matrix


def reindex_params(base):
    """Repackage an audited ratio-1 params value under the new frozen type."""
    return PARAMS_TYPE(**{
        field.name: getattr(base, field.name)
        for field in dataclasses.fields(base)
    })


def reindex_history(base):
    """Repackage an audited ratio-1 history value under the new frozen type."""
    return HISTORY_TYPE(
        base.swa_bf16, base.main_packed, base.main_scales, base.index)


def params(shape=SHAPE):
    """Return the new params type with the audited ratio-1 weights."""
    return reindex_params(ratio1_fixture.params(shape))


def zero_indexer(shape=SHAPE):
    """Return a valid, all-zero source-layer indexer for the source-misuse case."""
    hidden, q_rank, _, _, _, _, index_heads, index_dim = shape
    n = index_heads * index_dim
    return FullIndexerParams(
        FP8Matrix(n, q_rank, (0,) * (n * q_rank),
                  (127,) * ((n // 32) * (q_rank // 32))),
        (0,) * (index_heads * hidden),
    )


def make_pool(position, *, blocks=None):
    """Return the contract CandidatePool; cropped pools need explicit blocks."""
    return pool_fixture.make_pool(position, blocks=blocks)


def fixture(position, *, shape=SHAPE, zero=False, mutation=False,
            early_index=False, offset=0, blocks=None):
    """Return ``(x, position, history, pool, params)`` for one private run."""
    base_x, base_position, base_history, base_params = ratio1_fixture.fixture(
        position, shape=shape, zero=zero, mutation=mutation,
        early_index=early_index, offset=offset)
    return (base_x, base_position, reindex_history(base_history),
            make_pool(position, blocks=blocks), reindex_params(base_params))


_BASELINES = {}


def baseline(position, *, shape=SHAPE, zero=False, mutation=False,
             early_index=False, offset=0, blocks=None):
    """Return the fixture and its cached independent expectation."""
    key = (position, shape, zero, mutation, early_index, offset,
           None if blocks is None else tuple(blocks))
    if key not in _BASELINES:
        args = fixture(position, shape=shape, zero=zero, mutation=mutation,
                       early_index=early_index, offset=offset, blocks=blocks)
        _BASELINES[key] = (args, expected.expected_reindex_attention(
            *args, shape=shape))
    return _BASELINES[key]


def run(input_bf16, position, history_value, pool, params_value, *, shape=SHAPE,
        trace=False, max_precision=12288):
    return impl._reindex_attention(
        input_bf16, position, history_value, pool, params_value, shape=shape,
        max_precision=max_precision, trace=trace,
    )


def wanted(input_bf16, position, history_value, pool, params_value, *,
           shape=SHAPE, max_precision=12288, fault=None, **options):
    return expected.expected_reindex_attention(
        input_bf16, position, history_value, pool, params_value, shape=shape,
        max_precision=max_precision, fault=fault, **options,
    )


def _fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


def _assert_frozen(test, value):
    parameters = getattr(type(value), "__dataclass_params__", None)
    test.assertIsNotNone(parameters)
    test.assertTrue(parameters.frozen)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        setattr(value, _fields(value)[0], None)


_EXPECTED_NAN = -1


def is_bf16_nan(bits):
    """Classify one BF16 encoding as NaN without promising payload or sign."""
    return (isinstance(bits, int) and not isinstance(bits, bool) and
            0 <= bits <= 0xFFFF and
            (bits & 0x7F80) == 0x7F80 and (bits & 0x007F) != 0)


def assert_hidden_equal(test, actual, wanted, label="hidden_bf16"):
    """Compare hidden bitwise except for the accepted NaN classification."""
    test.assertIs(type(actual), tuple, label)
    test.assertEqual(len(actual), len(wanted), label)
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if want == _EXPECTED_NAN or is_bf16_nan(want):
            test.assertTrue(
                is_bf16_nan(got),
                f"{label}[{index}] expected NaN, got {got:#x}")
        else:
            test.assertEqual(got, want, f"{label}[{index}]")


def assert_selection(test, actual, wanted_selection):
    test.assertIsInstance(actual, SELECTION_TYPE)
    test.assertEqual(_fields(actual), expected.SELECTION_FIELDS)
    _assert_frozen(test, actual)
    test.assertIs(type(actual.position), int)
    test.assertIs(type(actual.visible_rows), int)
    test.assertIs(type(actual.selected), tuple)
    test.assertEqual(actual.position, wanted_selection["position"])
    test.assertEqual(actual.visible_rows, wanted_selection["visible_rows"])
    test.assertEqual(actual.selected, wanted_selection["selected"])


def assert_output(test, actual, wanted_result):
    """Compare one ordinary result field by field against the expectation."""
    test.assertIsInstance(actual, OUTPUT_TYPE)
    test.assertEqual(_fields(actual), expected.OUTPUT_FIELDS)
    _assert_frozen(test, actual)
    wanted_output = wanted_result["output"]
    test.assertIs(type(actual.hidden_bf16), tuple)
    test.assertIs(type(actual.current_kv_bf16), tuple)
    assert_hidden_equal(test, actual.hidden_bf16, wanted_output["hidden_bf16"])
    test.assertEqual(actual.current_kv_bf16, wanted_output["current_kv_bf16"])
    assert_selection(test, actual.selection, wanted_output["selection"])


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


def assert_both(test, input_bf16, position, history_value, pool, params_value,
                **options):
    result = wanted(input_bf16, position, history_value, pool, params_value,
                    **options)
    run_options = {key: value for key, value in options.items()
                   if key not in ("fault",)}
    ordinary = run(input_bf16, position, history_value, pool, params_value,
                   **run_options)
    assert_output(test, ordinary, result)
    traced = run(input_bf16, position, history_value, pool, params_value,
                 trace=True, **run_options)
    assert_trace(test, traced, result)
    test.assertEqual(traced.output, ordinary)
    return result


def frozen_fields(value):
    return _fields(value)


def payload_roles(args):
    """Return every externally supplied mutable payload with a stable role."""
    _, _, history_value, pool, config = args
    return (
        ("input", args[0]),
        ("swa", history_value.swa_bf16),
        ("main_packed", history_value.main_packed),
        ("main_scales", history_value.main_scales),
        ("index_packed", history_value.index.packed),
        ("index_scales", history_value.index.scales),
        ("q_norm", config.q_norm_weight_bf16),
        ("kv_norm", config.kv_norm_weight_bf16),
        ("weights_proj", config.indexer.weights_proj_bf16),
        ("sink", config.sink_bits),
        ("wq_a_codes", config.wq_a.w_codes),
        ("wq_a_scales", config.wq_a.scale_b),
        ("wq_b_codes", config.wq_b.w_codes),
        ("wq_b_scales", config.wq_b.scale_b),
        ("wkv_codes", config.wkv.w_codes),
        ("wkv_scales", config.wkv.scale_b),
        ("index_wq_b_codes", config.indexer.wq_b.w_codes),
        ("index_wq_b_scales", config.indexer.wq_b.scale_b),
        ("wo_b_codes", config.wo_b.w_codes),
        ("wo_b_scales", config.wo_b.scale_b),
        ("wo_a", config.wo_a.weight_bf16),
        ("pool_blocks", pool.blocks),
    )


def replace_role(args, role, values):
    """Return a variant with one externally supplied payload replaced."""
    x, position, history_value, pool, config = args
    if role == "input":
        x = values
    elif role == "swa":
        history_value = dataclasses.replace(history_value, swa_bf16=values)
    elif role == "main_packed":
        history_value = dataclasses.replace(history_value, main_packed=values)
    elif role == "main_scales":
        history_value = dataclasses.replace(history_value, main_scales=values)
    elif role in ("index_packed", "index_scales"):
        attribute = "packed" if role == "index_packed" else "scales"
        history_value = dataclasses.replace(
            history_value,
            index=dataclasses.replace(history_value.index, **{attribute: values}))
    elif role == "q_norm":
        config = dataclasses.replace(config, q_norm_weight_bf16=values)
    elif role == "kv_norm":
        config = dataclasses.replace(config, kv_norm_weight_bf16=values)
    elif role == "weights_proj":
        config = dataclasses.replace(
            config, indexer=dataclasses.replace(
                config.indexer, weights_proj_bf16=values))
    elif role == "sink":
        config = dataclasses.replace(config, sink_bits=values)
    elif role.endswith("_codes") or role.endswith("_scales"):
        owner, kind = role.rsplit("_", 1)
        attribute = "w_codes" if kind == "codes" else "scale_b"
        if owner == "index_wq_b":
            matrix_value = dataclasses.replace(
                config.indexer.wq_b, **{attribute: values})
            config = dataclasses.replace(
                config, indexer=dataclasses.replace(
                    config.indexer, wq_b=matrix_value))
        else:
            config = dataclasses.replace(
                config, **{owner: dataclasses.replace(
                    getattr(config, owner), **{attribute: values})})
    elif role == "wo_a":
        config = dataclasses.replace(
            config, wo_a=dataclasses.replace(
                config.wo_a, weight_bf16=values))
    elif role == "pool_blocks":
        pool = dataclasses.replace(pool, blocks=values)
    else:
        raise AssertionError(f"unknown payload role {role!r}")
    return x, position, history_value, pool, config


class RecordingResult(ratio1_fixture.RecordingResult):
    pass


def iter_tests(suite):
    return ratio1_fixture.iter_tests(suite)


def summarize(marker, result, duration):
    return ratio1_fixture.summarize(marker, result, duration)


make_main = ratio1_fixture.make_main


__all__ = (
    "FAULTS", "HISTORY_TYPE", "LARGE_SHAPE", "MODEL_SHAPE", "OUTPUT_TYPE",
    "PARAMS_TYPE", "PUBLIC_DIM", "PUBLIC_HEAD", "PUBLIC_INDEX_HEAD",
    "PUBLIC_Q_RANK", "SELECTION_TYPE", "SHAPE", "TRACE_TYPE",
    "assert_both", "assert_hidden_equal", "assert_output", "assert_selection",
    "assert_trace", "baseline", "fixture", "frozen_fields", "is_bf16_nan",
    "iter_tests", "make_main", "make_pool", "params", "payload_roles",
    "reindex_history", "reindex_params", "replace_role", "run", "sequence",
    "summarize", "wanted", "zero_indexer",
)
