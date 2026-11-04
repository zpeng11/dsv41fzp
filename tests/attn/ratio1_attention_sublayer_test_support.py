#!/usr/bin/env python3
"""P0064 fixtures, independent composition expectations and CLI wiring.

The expectation is built only from accepted test-side material: the exact
mHC/RMSNorm stages in ``tests/core/mhc_expected.py`` and the independent
ratio-1 runtime composition in ``ratio1_attention_runtime_expected``.  It never
calls the sublayer under test and never re-runs an accepted suite; the
implementation import below supplies descriptors and the separate actual runner.
Fixture functions encode parameters and state only; numeric truth is always
rebuilt from the test-side expectation modules.  The local CLI is fail-closed
for unknown suites, empty or unmatched selections and skipped tests, and emits
a summary with ``success``, ``skipped``, ``run`` and per-test ``tests`` detail.
"""

import argparse
import dataclasses
import json
import sys
import time
import unittest
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT, _ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import candidate_indexer_expected as candidate_expected  # noqa: E402
import mhc_expected  # noqa: E402
import ratio1_attention_fixture as attention_fixture  # noqa: E402
import ratio1_attention_runtime_expected as runtime_expected  # noqa: E402
import ratio1_attention_runtime_fixture as runtime_fixture  # noqa: E402
import test_mhc as mhc_fixtures  # noqa: E402
from ref import ratio1_attention_sublayer as impl  # noqa: E402

MODEL_SHAPE = runtime_fixture.MODEL_SHAPE
SHAPE = runtime_fixture.SHAPE
H = mhc_expected.H
WINDOW = runtime_expected.WINDOW
TOPK = runtime_expected.TOPK
CONTEXT = runtime_expected.CONTEXT
BLOCK_SIZE = candidate_expected.BLOCK_SIZE
STATE_FIELDS = runtime_expected.STATE_FIELDS
PARAMS_FIELDS = ("hc", "norm_weight_bf16", "attention")
OUTPUT_FIELDS = ("state", "residual_bf16", "next_pre_bits",
                 "current_kv_bf16", "selection")
TRACE_FIELDS = ("output", "collapsed_bf16", "normalized_bf16",
                "attention_hidden_bf16")
FAULTS = (
    "reinject-next-pre", "omit-residual", "bypass-normalize",
    "wrong-norm-weight", "runtime-sees-collapsed", "post-uses-normalized",
    "kv-sees-collapsed",
)
INF16, NAN16 = 0x7F80, 0x7FC1
INF32, NAN32 = 0x7F800000, 0x7FC00001

PARAMS_TYPE = impl.Ratio1AttentionSublayerParams
OUTPUT_TYPE = impl.Ratio1AttentionSublayerOutput
TRACE_TYPE = impl.Ratio1AttentionSublayerTrace
STATE_TYPE = runtime_fixture.STATE_TYPE
RUNTIME_PARAMS_TYPE = runtime_fixture.PARAMS_TYPE

INCOMING = tuple(
    mhc_expected.fp32(value)
    for value in (Fraction(1, 2), Fraction(-1, 4), Fraction(5, 4),
                  Fraction(3, 4))
)

ROLE_PATHS = (
    "residual",
    "incoming",
    "hc.fn_bits",
    "hc.scale_bits",
    "hc.base_bits",
    "norm_weight_bf16",
    "state.main_packed",
    "state.main_scales",
    "state.index_packed",
    "state.index_scales",
    "state.swa_bf16",
    "attention.kv.wkv_weight_bf16",
    "attention.kv.norm_weight_bf16",
    "attention.kv.wk_weight_bf16",
    "attention.kv.k_norm_weight_bf16",
    "attention.attention.q_norm_weight_bf16",
    "attention.attention.kv_norm_weight_bf16",
    "attention.attention.sink_bits",
    "attention.attention.indexer.weights_proj_bf16",
    "attention.attention.indexer.wq_b.w_codes",
    "attention.attention.indexer.wq_b.scale_b",
    "attention.attention.wq_a.w_codes",
    "attention.attention.wq_a.scale_b",
    "attention.attention.wq_b.w_codes",
    "attention.attention.wq_b.scale_b",
    "attention.attention.wkv.w_codes",
    "attention.attention.wkv.scale_b",
    "attention.attention.wo_b.w_codes",
    "attention.attention.wo_b.scale_b",
    "attention.attention.wo_a.weight_bf16",
)


class ExplodingPayload(Sequence):
    """Metadata is readable; any payload access fails loudly."""

    def __init__(self, length):
        self._length = length

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        raise AssertionError("payload read before metadata validation")

    def __iter__(self):
        raise AssertionError("payload iterated before metadata validation")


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


_MATERIAL = {}
_PARAMS = {}
_BASELINES = {}
_RESULTS = {}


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


def params(shape=SHAPE, mutation=False, early_index=False):
    """Build the frozen sublayer description from encoded fixture material."""
    key = (tuple(shape), bool(mutation), bool(early_index))
    if key not in _PARAMS:
        _, hc, norm = material(key[0])
        attention = runtime_fixture.params(key[0], mutation=mutation)
        if early_index:
            attention = dataclasses.replace(
                attention,
                attention=dataclasses.replace(
                    attention.attention,
                    indexer=dataclasses.replace(
                        attention.attention.indexer,
                        weights_proj_bf16=(0,) * (key[0][6] * key[0][0]),
                    ),
                ),
            )
        _PARAMS[key] = PARAMS_TYPE(
            hc=hc, norm_weight_bf16=norm, attention=attention)
    return _PARAMS[key]


def empty_state(shape=SHAPE):
    return runtime_fixture.runtime_state(
        runtime_fixture.synthetic_state(0, shape=shape))


def fixture(position, shape=SHAPE, mutation=False, early_index=False,
            variant=0):
    """Return ``(residual, incoming, position, state, params)``."""
    state = runtime_fixture.runtime_state(runtime_fixture.synthetic_state(
        position, shape=shape, variant=variant, early_index=early_index))
    return (residual(shape), INCOMING, position, state,
            params(shape, mutation=mutation, early_index=early_index))


def mixes(residual_bf16, params_value):
    """Return the contracted next-pre, post and comb coefficients."""
    return mhc_expected.expected_hc_mixes(
        tuple(residual_bf16), tuple(params_value.hc.fn_bits),
        tuple(params_value.hc.scale_bits), tuple(params_value.hc.base_bits),
    )["output"]


def expected_step(residual_bf16, incoming_pre_bits, position, state,
                  params_value, *, shape=SHAPE, max_precision=12288,
                  fault=None):
    """Rebuild one step from accepted component expectations only."""
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown sublayer expectation fault")
    shape = tuple(shape)
    state = runtime_fixture.as_expected_state(state)
    residual_bf16 = tuple(residual_bf16)
    incoming_pre_bits = tuple(incoming_pre_bits)
    next_pre, post, comb = mixes(residual_bf16, params_value)
    collapse_pre = (next_pre if fault == "reinject-next-pre"
                    else incoming_pre_bits)
    collapsed = mhc_expected.expected_hc_pre(
        residual_bf16, collapse_pre)["output"]
    weight = tuple(params_value.norm_weight_bf16)
    if fault == "wrong-norm-weight":
        weight = tuple(reversed(weight))
    if fault == "bypass-normalize":
        normalized = collapsed
    else:
        normalized = mhc_expected.expected_rms_norm(
            collapsed, weight)["output"]
    runtime_input = (collapsed if fault == "runtime-sees-collapsed"
                     else normalized)
    if fault == "kv-sees-collapsed":
        rows = runtime_expected.kv_expected.expected_ratio1_kv(
            collapsed, position, params_value.attention.kv,
            dim=shape[0], head_dim=shape[3], index_head_dim=shape[7],
            max_precision=max_precision,
        )
        history = runtime_expected._visible_history(
            state, rows, None, position, shape[3], shape[7],
        )
        attention_result = runtime_expected.attention_expected.expected_ratio1_attention(
            normalized, position, history, params_value.attention.attention,
            shape=shape, max_precision=max_precision,
        )
        produced = rows["output"]
        next_state = runtime_expected.ExpectedState(
            position + 1,
            state.main_packed + tuple(produced["main_packed"]),
            state.main_scales + tuple(produced["main_scales"]),
            state.index_packed + tuple(produced["index_packed"]),
            state.index_scales + tuple(produced["index_scales"]),
            runtime_expected._roll(
                state.swa_bf16,
                attention_result["output"]["current_kv_bf16"], position,
                shape[3],
            ),
        )
        runtime_result = {"state": next_state, "attention": attention_result}
    else:
        runtime_result = runtime_expected.expected_step(
            runtime_input, position, state, params_value.attention,
            shape=shape, max_precision=max_precision)
    output = runtime_result["attention"]["output"]
    hidden = tuple(output["hidden_bf16"])
    hidden_for_post = normalized if fault == "post-uses-normalized" else hidden
    residual_out = mhc_expected.expected_hc_post(
        hidden_for_post, residual_bf16, post, comb,
        fault="omit-residual" if fault == "omit-residual" else None,
    )["output"]
    return {
        "state": runtime_result["state"],
        "residual_bf16": residual_out,
        "next_pre_bits": tuple(next_pre),
        "current_kv_bf16": tuple(output["current_kv_bf16"]),
        "selection": output["selection"],
        "collapsed_bf16": tuple(collapsed),
        "normalized_bf16": tuple(normalized),
        "attention_hidden_bf16": hidden,
        "runtime": runtime_result,
    }


wanted = expected_step


def baseline(position=3, shape=SHAPE, mutation=False, early_index=False,
             variant=0):
    """Return one cached fixture and its complete independent expectation."""
    key = (position, tuple(shape), bool(mutation), bool(early_index), variant)
    if key not in _BASELINES:
        args = fixture(position, shape=shape, mutation=mutation,
                       early_index=early_index, variant=variant)
        _BASELINES[key] = (args, expected_step(*args, shape=shape))
    return _BASELINES[key]


def result(position=3, shape=SHAPE, mutation=False, early_index=False,
           variant=0):
    """Return the cached correct ordinary result for one cached fixture."""
    key = (position, tuple(shape), bool(mutation), bool(early_index), variant)
    if key not in _RESULTS:
        args, _ = baseline(position, shape=shape, mutation=mutation,
                           early_index=early_index, variant=variant)
        _RESULTS[key] = run(*args, shape=shape)
    return _RESULTS[key]


def runtime_state(state):
    return runtime_fixture.runtime_state(state)


def run(residual_bf16, incoming_pre_bits, position, state, params_value, *,
        shape=SHAPE, observe=False, max_precision=12288):
    """Call the shared private core at the requested private shape."""
    return impl._evaluate(
        residual_bf16, incoming_pre_bits, position, runtime_state(state),
        params_value, shape=shape, observe=observe,
        max_precision=max_precision,
    )


def _with_path(owner, path, replacement):
    if not path:
        return replacement
    head, *rest = path
    return dataclasses.replace(
        owner, **{head: _with_path(getattr(owner, head), rest, replacement)})


def forge_hc(hc, **changes):
    """Copy an hc description without triggering descriptor revalidation."""
    forged = object.__new__(type(hc))
    for name in ("dim", "fn_bits", "scale_bits", "base_bits"):
        object.__setattr__(forged, name, changes.get(name, getattr(hc, name)))
    return forged


def _blank_hc(hc, field=None, replacement=None):
    return forge_hc(hc, **{field: replacement})


def get_role(args, role):
    residual_bf16, incoming, _, state, params_value = args
    if role == "residual":
        return residual_bf16
    if role == "incoming":
        return incoming
    root, *path = role.split(".")
    if root == "state":
        return _value(state, path)
    if root == "norm_weight_bf16":
        return params_value.norm_weight_bf16
    if root == "attention":
        return _value(params_value.attention, path)
    return _value(params_value.hc, path)


def _value(owner, path):
    value = owner
    for name in path:
        value = getattr(value, name)
    return value


def replace_role(args, role, values):
    residual_bf16, incoming, position, state, params_value = args
    if role == "residual":
        return (values, incoming, position, state, params_value)
    if role == "incoming":
        return (residual_bf16, values, position, state, params_value)
    root, *path = role.split(".")
    if root == "state":
        state = _with_path(state, path, values)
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
    return (residual_bf16, incoming, position, state, params_value)


def as_lists(args):
    variant = args
    for role in ROLE_PATHS:
        variant = replace_role(variant, role, list(get_role(variant, role)))
    return variant


def payload_values(args):
    return {role: tuple(get_role(args, role)) for role in ROLE_PATHS}


def formal_diff(left, right):
    """Return the formal result names that differ between two expectations."""
    names = []
    if left["state"] != right["state"]:
        names.append("state")
    for name in ("residual_bf16", "next_pre_bits", "current_kv_bf16"):
        if left[name] != right[name]:
            names.append(name)
    if left["selection"] != right["selection"]:
        names.append("selection")
    return tuple(names)


def _fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


def assert_frozen(test, value):
    parameters = getattr(type(value), "__dataclass_params__", None)
    test.assertIsNotNone(parameters)
    test.assertTrue(parameters.frozen)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        setattr(value, _fields(value)[0], None)


def assert_state(test, actual, wanted_state):
    runtime_fixture.assert_state(test, actual, wanted_state)


def assert_output(test, actual, wanted_result):
    """Compare one ordinary result field by field with its expectation."""
    test.assertIsInstance(actual, OUTPUT_TYPE)
    test.assertEqual(_fields(actual), OUTPUT_FIELDS)
    assert_frozen(test, actual)
    assert_state(test, actual.state, wanted_result["state"])
    for name in ("residual_bf16", "next_pre_bits", "current_kv_bf16"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted_result[name], name)
    attention_fixture._assert_selection(
        test, actual.selection, wanted_result["selection"])


def assert_trace(test, actual, wanted_result):
    """Compare the observed seams and the shared ordinary result."""
    test.assertIsInstance(actual, TRACE_TYPE)
    test.assertEqual(_fields(actual), TRACE_FIELDS)
    assert_frozen(test, actual)
    assert_output(test, actual.output, wanted_result)
    for name in ("collapsed_bf16", "normalized_bf16",
                 "attention_hidden_bf16"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted_result[name], name)


def assert_both(test, args, wanted_value=None, **options):
    """Evaluate ordinary and trace once each against one shared expectation."""
    if wanted_value is None:
        wanted_value = expected_step(*args, **options)
    run_options = {key: value for key, value in options.items()
                   if key != "fault"}
    ordinary = run(*args, observe=False, **run_options)
    traced = run(*args, observe=True, **run_options)
    assert_output(test, ordinary, wanted_value)
    assert_trace(test, traced, wanted_value)
    test.assertEqual(traced.output, ordinary)
    return wanted_value


def _empty_summary(marker, suite, case, unmatched=None):
    summary = {
        "marker": marker,
        "suite": suite,
        "case": list(case),
        "run": 0,
        "cases": 0,
        "passed": 0,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
        "method_failures": 0,
        "method_errors": 0,
        "method_skipped": 0,
        "success": False,
        "duration": 0.0,
        "tests": [],
    }
    if unmatched:
        summary["unmatched"] = list(unmatched)
    return summary


def _write_summary(path, summary):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def make_main(marker, suites, description):
    """Build the fail-closed ``--suite``/``--case``/``--json``/``--summary`` entry."""

    def main(argv=None):
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("--suite", choices=tuple(suites), default="all")
        parser.add_argument("--case", action="append", default=[])
        parser.add_argument("--json", action="store_true")
        parser.add_argument("--summary", type=Path, default=None)
        arguments = parser.parse_args(argv)
        loaded = unittest.TestSuite(
            unittest.TestLoader().loadTestsFromTestCase(test_case)
            for test_case in suites[arguments.suite])
        tests = list(attention_fixture.iter_tests(loaded))
        if arguments.case:
            missing = [text for text in arguments.case
                       if not any(text in test.id() for test in tests)]
            if missing:
                print(f"{marker} 0", flush=True)
                print("unmatched case filters: " + repr(missing),
                      file=sys.stderr)
                summary = _empty_summary(
                    marker, arguments.suite, arguments.case, missing)
                if arguments.summary is not None:
                    _write_summary(arguments.summary, summary)
                if arguments.json:
                    print(f"{marker}_SUMMARY " +
                          json.dumps(summary, sort_keys=True), flush=True)
                return 2
            tests = [test for test in tests
                     if any(text in test.id() for text in arguments.case)]
        print(f"{marker} {len(tests)}", flush=True)
        if not tests:
            summary = _empty_summary(
                marker, arguments.suite, arguments.case)
            if arguments.summary is not None:
                _write_summary(arguments.summary, summary)
            if arguments.json:
                print(f"{marker}_SUMMARY " +
                      json.dumps(summary, sort_keys=True), flush=True)
            return 2
        started = time.perf_counter()
        runner = unittest.TextTestRunner(
            verbosity=2, resultclass=attention_fixture.RecordingResult)
        outcome = runner.run(unittest.TestSuite(tests))
        duration = time.perf_counter() - started
        summary = attention_fixture.summarize(marker, outcome, duration)
        summary["suite"] = arguments.suite
        summary["case"] = list(arguments.case)
        summary["run"] = len(tests)
        summary["cases"] = len(tests)
        if arguments.summary is not None:
            _write_summary(arguments.summary, summary)
        if arguments.json:
            print(f"{marker}_SUMMARY " +
                  json.dumps(summary, sort_keys=True), flush=True)
        return 0 if summary["success"] else 1

    return main


__all__ = (
    "BLOCK_SIZE", "CONTEXT", "ExplodingPayload", "FAULTS", "H", "INCOMING",
    "MODEL_SHAPE", "NAN16", "NAN32", "OUTPUT_FIELDS", "OUTPUT_TYPE",
    "PARAMS_FIELDS", "PARAMS_TYPE", "RUNTIME_PARAMS_TYPE", "SHAPE",
    "STATE_FIELDS", "STATE_TYPE", "TOPK", "TRACE_FIELDS", "TRACE_TYPE",
    "WINDOW", "OnePassPayload", "as_lists", "assert_both", "assert_frozen",
    "assert_output", "assert_state", "assert_trace", "baseline", "empty_state",
    "expected_step", "fixture", "forge_hc", "formal_diff", "get_role", "impl",
    "make_main", "material", "mixes", "params", "payload_values", "replace_role",
    "residual", "result", "run", "runtime_state", "wanted",
)
