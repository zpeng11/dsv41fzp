#!/usr/bin/env python3
"""P0058 fixtures, assertions and CLI wiring for ratio-1 Full attention.

Fixture material is encoded only; no selection, projection or attention is
computed here.  The module also owns the repository's ``--suite``/``--case``/
``--json``/``--summary`` entry used by the acceptance test file.
"""

import argparse
import dataclasses
import json
import sys
import time
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import candidate_indexer_fixture as shared  # noqa: E402
import ratio1_attention_expected as expected  # noqa: E402
from ref import ratio1_attention as impl  # noqa: E402
from ref.bf16_grouped_linear import Bf16GroupedMatrix  # noqa: E402
from ref.candidate_indexer import CandidateIndexerOutput, CandidatePool  # noqa: E402
from ref.full_indexer import FullIndexerHistory, FullIndexerParams  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128)
SHAPE = (32, 32, 2, 64, 2, 32, 2, 64)
PUBLIC_DIM, PUBLIC_Q_RANK = 5120, 1280
PUBLIC_HEAD, PUBLIC_INDEX_HEAD = 512, 128
PARAMS_TYPE = impl.Ratio1AttentionParams
HISTORY_TYPE = impl.Ratio1AttentionHistory
OUTPUT_TYPE = impl.Ratio1AttentionOutput
TRACE_TYPE = impl.Ratio1AttentionTrace
FAULTS = expected.FAULTS

VALID_CODES = tuple(code for code in range(256) if code not in (0x7F, 0xFF))
INPUT_ANCHORS = (0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81,
                 0x8000, 0x0001, 0x4123, 0xC0A0, 0x3F00, 0xBF80)
NORM_ANCHORS = (0x3F80, 0xBF40, 0x4040, 0x3F00, 0xBE80, 0x3E80,
                0x4080, 0xC000, 0x3FC0, 0x4000, 0xBF00, 0x3F20)
GROUP_ANCHORS = (0x3F80, 0xBF00, 0x3E80, 0xBE00, 0x4000, 0xBF80,
                 0x3D80, 0xBD00, 0x4080, 0xC000, 0x3F40, 0xBE80)
SINK_ANCHORS = (0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000)
MAIN_SCALE_BASE = 0x74
INDEX_SCALE_BASE = 125


def sequence(length, anchors, offset=0):
    return tuple(anchors[(index + offset) % len(anchors)]
                 for index in range(length))


def local_history(rows, head_dim, offset=0):
    return tuple(
        INPUT_ANCHORS[(channel + 7 + row * 5 + offset) % len(INPUT_ANCHORS)]
        for row in range(rows) for channel in range(head_dim)
    )


def matrix(n, k, seed, scale_base=0x7A):
    codes = tuple(
        VALID_CODES[(row * 5 + col * 3 + col // 11 + seed) % len(VALID_CODES)]
        for row in range(n) for col in range(k)
    )
    scales = tuple(
        scale_base + (band * 3 + block + seed) % 4
        for band in range(n // 32) for block in range(k // 32)
    )
    return FP8Matrix(n, k, codes, scales)


def grouped(groups, rows, width, seed=0):
    weights = tuple(
        GROUP_ANCHORS[(group * 7 + row * 5 + col * 3 + col // 9 + seed)
                      % len(GROUP_ANCHORS)]
        for group in range(groups) for row in range(rows) for col in range(width)
    )
    return Bf16GroupedMatrix(groups, rows, width, weights)


def params(shape=SHAPE):
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    return PARAMS_TYPE(
        wq_a=matrix(q_rank, hidden, 1),
        q_norm_weight_bf16=sequence(q_rank, NORM_ANCHORS, 2),
        wq_b=matrix(heads * head_dim, q_rank, 2, scale_base=0x74),
        wkv=matrix(head_dim, hidden, 7),
        kv_norm_weight_bf16=sequence(head_dim, NORM_ANCHORS, 7),
        indexer=FullIndexerParams(
            matrix(index_heads * index_dim, q_rank, 11, scale_base=0x74),
            sequence(index_heads * hidden, INPUT_ANCHORS, 3),
        ),
        wo_a=grouped(groups, o_rank, heads * head_dim // groups, 2),
        wo_b=matrix(hidden, groups * o_rank, 3),
        sink_bits=sequence(heads, SINK_ANCHORS),
    )


def mutation_params(shape=SHAPE):
    """Balanced fixture: zero main Q and a strong, asymmetric output map."""
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    zero_wq_b = FP8Matrix(
        heads * head_dim, q_rank, (0,) * (heads * head_dim * q_rank),
        (127,) * ((heads * head_dim // 32) * (q_rank // 32)),
    )
    width = heads * head_dim // groups
    wo_a_weights = tuple(
        0x3F80 if group == 0 else 0xBF80
        for group in range(groups) for _row in range(o_rank)
        for _column in range(width)
    )
    return PARAMS_TYPE(
        wq_a=matrix(q_rank, hidden, 1),
        q_norm_weight_bf16=sequence(q_rank, NORM_ANCHORS, 2),
        wq_b=zero_wq_b,
        wkv=matrix(head_dim, hidden, 7),
        kv_norm_weight_bf16=sequence(head_dim, NORM_ANCHORS, 7),
        indexer=FullIndexerParams(
            matrix(index_heads * index_dim, q_rank, 11, scale_base=0x74),
            sequence(index_heads * hidden, INPUT_ANCHORS, 3),
        ),
        wo_a=Bf16GroupedMatrix(groups, o_rank, width, wo_a_weights),
        wo_b=matrix(hidden, groups * o_rank, 5),
        sink_bits=(0x3F000000,) * heads,
    )


def _main_packed(row, head_dim, offset=0):
    return tuple(
        ((row * 53 + byte * 29 + offset) ^ (byte * 11)) & 0xFF
        for byte in range(head_dim // 2)
    )


def _main_scales(row, head_dim, offset=0):
    return tuple(
        MAIN_SCALE_BASE + ((row * 3 + 1 + offset) % 5)
        for _ in range(head_dim // 16)
    )


def _index_packed(row, index_dim, offset=0):
    return tuple(
        ((row * 37 + byte * 17 + offset) ^ (byte * 5)) & 0xFF
        for byte in range(index_dim // 2)
    )


def _index_scales(row, index_dim, offset=0):
    return tuple(
        INDEX_SCALE_BASE + ((row * 3 + 1 + offset) % 4)
        for _ in range(index_dim // 32)
    )


def history(position, *, shape=SHAPE, zero=False, early_index=False, offset=0):
    """Encode exactly N=p+1 ratio-1 rows in both histories."""
    _, _, _, head_dim, _, _, _, index_dim = shape
    local_rows = min(position, expected.WINDOW - 1)
    rows = position + 1
    per_main_packed, per_main_scales = head_dim // 2, head_dim // 16
    per_index_packed, per_index_scales = index_dim // 2, index_dim // 32
    if zero:
        swa = (0,) * (local_rows * head_dim)
        main_packed = (0,) * (rows * per_main_packed)
        main_scales = (0x38,) * (rows * per_main_scales)
        index_packed = (0,) * (rows * per_index_packed)
        index_scales = (127,) * (rows * per_index_scales)
    else:
        swa = local_history(local_rows, head_dim, offset)
        main_packed = tuple(
            byte for row in range(rows)
            for byte in _main_packed(row, head_dim, offset)
        )
        main_scales = tuple(
            code for row in range(rows)
            for code in _main_scales(row, head_dim, offset)
        )
        if early_index:
            # All-zero index rows tie numerically, so ascending slots pin the
            # first TOPK rows while the block pool still covers every block.
            index_packed = (0,) * (rows * per_index_packed)
            index_scales = (0x7F,) * (rows * per_index_scales)
        else:
            index_packed = tuple(
                byte for row in range(rows)
                for byte in _index_packed(row, index_dim, offset)
            )
            index_scales = tuple(
                code for row in range(rows)
                for code in _index_scales(row, index_dim, offset)
            )
    return HISTORY_TYPE(
        swa, main_packed, main_scales,
        FullIndexerHistory(index_packed, index_scales),
    )


def fixture(position, *, shape=SHAPE, zero=False, mutation=False,
            early_index=False, offset=0):
    """Return ``(x, position, history, params)`` for one private execution."""
    x = sequence(shape[0], INPUT_ANCHORS, offset)
    config = mutation_params(shape) if mutation else params(shape)
    return (x, position, history(position, shape=shape, zero=zero,
                                 early_index=early_index, offset=offset),
            config)


_BASELINES = {}


def baseline(position, *, shape=SHAPE, zero=False, mutation=False,
             early_index=False, offset=0):
    """Return the fixture and its cached independent expectation."""
    key = (position, shape, zero, mutation, early_index, offset)
    if key not in _BASELINES:
        args = fixture(position, shape=shape, zero=zero, mutation=mutation,
                       early_index=early_index, offset=offset)
        _BASELINES[key] = (args, expected.expected_ratio1_attention(
            *args, shape=shape))
    return _BASELINES[key]


def run(input_bf16, position, history_value, params_value, *, shape=SHAPE,
        trace=False, max_precision=12288):
    return impl._ratio1_attention(
        input_bf16, position, history_value, params_value, shape=shape,
        max_precision=max_precision, trace=trace,
    )


def wanted(input_bf16, position, history_value, params_value, *, shape=SHAPE,
           max_precision=12288, fault=None):
    return expected.expected_ratio1_attention(
        input_bf16, position, history_value, params_value, shape=shape,
        max_precision=max_precision, fault=fault,
    )


def _fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


def _assert_frozen(test, value):
    parameters = getattr(type(value), "__dataclass_params__", None)
    test.assertIsNotNone(parameters)
    test.assertTrue(parameters.frozen)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        setattr(value, _fields(value)[0], None)


def _assert_selection(test, actual, wanted_selection):
    test.assertIsInstance(actual, CandidateIndexerOutput)
    test.assertEqual(_fields(actual), expected.SELECTION_FIELDS)
    _assert_frozen(test, actual)
    test.assertIs(type(actual.selected), tuple)
    test.assertEqual(actual.selected, wanted_selection["selected"])
    test.assertIsInstance(actual.pool, CandidatePool)
    test.assertEqual(_fields(actual.pool), expected.POOL_FIELDS)
    _assert_frozen(test, actual.pool)
    test.assertIs(type(actual.pool.position), int)
    test.assertIs(type(actual.pool.visible_rows), int)
    test.assertIs(type(actual.pool.blocks), tuple)
    test.assertEqual(actual.pool.position, wanted_selection["pool"]["position"])
    test.assertEqual(actual.pool.visible_rows,
                     wanted_selection["pool"]["visible_rows"])
    test.assertEqual(actual.pool.blocks, wanted_selection["pool"]["blocks"])


_EXPECTED_NAN = -1


def is_bf16_nan(bits):
    """Classify one BF16 encoding as NaN without promising payload or sign."""
    return (isinstance(bits, int) and not isinstance(bits, bool) and
            0 <= bits <= 0xFFFF and
            (bits & 0x7F80) == 0x7F80 and (bits & 0x007F) != 0)


def assert_hidden_equal(test, actual, wanted, label="hidden_bf16"):
    """Compare hidden bitwise except that NaNs match by COMPUTE classification.

    The accepted linear expectation represents a NaN accumulation as
    ``NAN_SENTINEL`` (-1); a delivered hidden must then carry a legal BF16 NaN.
    """
    test.assertIs(type(actual), tuple, label)
    test.assertEqual(len(actual), len(wanted), label)
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if want == _EXPECTED_NAN or is_bf16_nan(want):
            test.assertTrue(
                is_bf16_nan(got),
                f"{label}[{index}] expected NaN, got {got:#x}")
        else:
            test.assertEqual(got, want, f"{label}[{index}]")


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
    _assert_selection(test, actual.selection, wanted_output["selection"])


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


def assert_both(test, input_bf16, position, history_value, params_value,
                **options):
    result = wanted(input_bf16, position, history_value, params_value,
                    **options)
    run_options = {key: value for key, value in options.items()
                   if key != "fault"}
    ordinary = run(input_bf16, position, history_value, params_value,
                   **run_options)
    assert_output(test, ordinary, result)
    traced = run(input_bf16, position, history_value, params_value,
                 trace=True, **run_options)
    assert_trace(test, traced, result)
    test.assertEqual(traced.output, ordinary)
    return result


def frozen_fields(value):
    return _fields(value)


class RecordingResult(shared.RecordingResult):
    pass


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def summarize(marker, result, duration):
    summary = shared.summarize(marker, result, duration)
    summary.pop("suite", None)
    summary.pop("case", None)
    return summary


def _empty_summary(marker, args, unmatched=None):
    summary = {
        "marker": marker,
        "suite": args.suite,
        "case": list(args.case),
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
    def main(argv=None):
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("--suite", choices=tuple(suites), default="all")
        parser.add_argument("--case", action="append", default=[])
        parser.add_argument("--json", action="store_true")
        parser.add_argument("--summary", type=Path, default=None)
        args = parser.parse_args(argv)
        loaded = unittest.TestSuite(
            unittest.TestLoader().loadTestsFromTestCase(test_case)
            for test_case in suites[args.suite])
        tests = list(iter_tests(loaded))
        if args.case:
            missing = [text for text in args.case
                       if not any(text in test.id() for test in tests)]
            if missing:
                print(f"{marker} 0", flush=True)
                print("unmatched case filters: " + repr(missing),
                      file=sys.stderr)
                summary = _empty_summary(marker, args, missing)
                if args.summary is not None:
                    _write_summary(args.summary, summary)
                if args.json:
                    print(f"{marker}_SUMMARY " +
                          json.dumps(summary, sort_keys=True), flush=True)
                return 2
            tests = [test for test in tests
                     if any(text in test.id() for text in args.case)]
        print(f"{marker} {len(tests)}", flush=True)
        if not tests:
            summary = _empty_summary(marker, args)
            if args.summary is not None:
                _write_summary(args.summary, summary)
            if args.json:
                print(f"{marker}_SUMMARY " +
                      json.dumps(summary, sort_keys=True), flush=True)
            return 2
        started = time.perf_counter()
        runner = unittest.TextTestRunner(
            verbosity=2, resultclass=RecordingResult)
        result = runner.run(unittest.TestSuite(tests))
        duration = time.perf_counter() - started
        summary = summarize(marker, result, duration)
        summary["suite"] = args.suite
        summary["case"] = list(args.case)
        if args.summary is not None:
            _write_summary(args.summary, summary)
        if args.json:
            print(f"{marker}_SUMMARY " +
                  json.dumps(summary, sort_keys=True), flush=True)
        return 0 if summary["success"] else 1

    return main


__all__ = (
    "FAULTS", "HISTORY_TYPE", "MAIN_SCALE_BASE", "MODEL_SHAPE", "OUTPUT_TYPE",
    "PARAMS_TYPE", "PUBLIC_DIM", "PUBLIC_HEAD", "PUBLIC_INDEX_HEAD",
    "PUBLIC_Q_RANK", "SHAPE", "TRACE_TYPE", "assert_both", "assert_hidden_equal",
    "assert_output", "assert_trace", "baseline", "fixture", "frozen_fields",
    "grouped", "history", "is_bf16_nan", "iter_tests", "local_history",
    "make_main", "matrix", "mutation_params", "params", "run", "sequence",
    "wanted",
)
