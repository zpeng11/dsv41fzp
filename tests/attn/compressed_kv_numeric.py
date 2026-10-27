#!/usr/bin/env python3
"""P0050 compressed-KV composition and wiring-fault numerics.

Numeric truth comes only from tests/attn/compressed_kv_expected.py.  Directed
faults make the actual core complete the wrong arithmetic through the module
aliases that the contract exposes, then require the result to equal an
independent faulty expectation and to differ from the correct baseline.

The harness, contract and environment suites live in the unified driver; this
module only exports reusable fixtures, helpers, CombinationTests and
WiringFaultTests.
"""

import dataclasses
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import compressed_kv_expected as expected  # noqa: E402
from ref import bf16_grouped_linear as grouped_ref  # noqa: E402
from ref import compressed_kv as impl  # noqa: E402
from ref import compressor as compressor_ref  # noqa: E402
from ref.dequant import (  # noqa: E402
    Tensor,
    dequantize_index_k,
    dequantize_main_kv,
)

_STEP, _INDEX_STEP, _ROPE_DIM = 96, 64, expected.ROPE_DIM
_FULL_STEP, _FULL_INDEX = 512, 128

_BLOCK_ANCHORS = (
    (0x3F80, 0xBF00, 0x3FC0, 0x0000, 0x8000, 0x3B00, 0xBB00, 0x4000,
     0xC020, 0x3F40, 0x4040, 0xC040, 0x3C40, 0xBC40, 0x4080, 0xC080),
    (0x3B00, 0x3B80, 0xBB00, 0x0001, 0x8001, 0x3E00, 0xBE00, 0x3F00,
     0xBF00, 0x3E80, 0xBE80, 0x0000, 0x8000, 0x3B40, 0xBB40, 0x3C00),
    (0x4080, 0xC080, 0x4040, 0xC040, 0x4000, 0xC000, 0x4040, 0xBF80,
     0x3F80, 0x4080, 0xC060, 0x4060, 0x3FC0, 0xBFC0, 0x4020, 0xC020),
)


def _sequence(length, offset=0):
    return tuple(
        _BLOCK_ANCHORS[(index // 16 + offset) % len(_BLOCK_ANCHORS)][index % 16]
        for index in range(length)
    )


def _latent(head_dim, offset=0):
    row = list(_sequence(head_dim, offset))
    tail = head_dim - _ROPE_DIM
    row[tail], row[tail + 1] = 0x8000, 0x0000
    row[tail + 2], row[tail + 3] = 0x8000, 0x0001
    return tuple(row)


def _class(*names):
    for name in names:
        candidate = getattr(impl, name, None)
        if candidate is not None:
            return candidate
    raise AttributeError("compressed KV result classes are unavailable")


PARAMS_TYPE = _class("CompressedKvParams", "Params")
LOCATION_TYPE = _class("CompressedKvLocation", "Location")
OUTPUT_TYPE = _class("CompressedKvOutput", "Output")
TRACE_TYPE = _class("CompressedKvTrace", "Trace")

_REAL_FACTORS = impl._factors
_REAL_ROTATE = impl._rotate
_REAL_GROUPED = impl.bf16_grouped_linear
_REAL_FP4 = impl.fp4_act_quant

FAULTS = ("current-position", "slot-position", "rotate-before-wk",
          "swap-profiles", "reverse-nibbles", "wrong-main-group",
          "truncate-projection")


def _params(wk_weight_bf16, k_norm_weight_bf16):
    return PARAMS_TYPE(tuple(wk_weight_bf16), tuple(k_norm_weight_bf16))


def _fixture(head_dim, index_head_dim, offset=0):
    latent = _latent(head_dim, offset)
    weights = _sequence(index_head_dim * head_dim, offset + 1)
    norm = _sequence(index_head_dim, offset + 2)
    return latent, _params(weights, norm)


def fixture(head_dim=96, index_head_dim=64):
    """Return one non-symmetric latent and its parameter description."""
    return _fixture(head_dim, index_head_dim)


def _sparse_weights(rows, columns):
    values = [0] * (rows * columns)
    for row in range(rows):
        base = row * columns
        for step, value in enumerate((0x3F80, 0xBF00, 0x3F40, 0xBB00, 0x4040)):
            values[base + (row * 37 + step * 101 + 11) % columns] = value
        if row % 7 == 0:
            values[base + (row * 53 + 5) % columns] = 0xC020
    return tuple(values)


def _public_fixture():
    return _latent(_FULL_STEP, 4), _params(
        _sparse_weights(_FULL_INDEX, _FULL_STEP),
        _sequence(_FULL_INDEX, 6),
    )


def run(latent, position, params, *, head_dim=_STEP, index_head_dim=_INDEX_STEP,
        observe=False, max_precision=12288):
    """Call the shared private core at the requested private dimensions."""
    return impl._compressed_kv(
        latent, position, params, head_dim=head_dim,
        index_head_dim=index_head_dim, observe=observe,
        max_precision=max_precision,
    )


def wanted(latent, position, params, *, head_dim=_STEP,
           index_head_dim=_INDEX_STEP, fault=None, max_precision=12288):
    """Return the independent expectation for the same composition."""
    return expected.expected_compressed_kv(
        latent, position, params.wk_weight_bf16,
        params.k_norm_weight_bf16, head_dim=head_dim,
        index_head_dim=index_head_dim, fault=fault,
    )


def _fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


def _assert_frozen(test, value):
    parameters = getattr(type(value), "__dataclass_params__", None)
    test.assertIsNotNone(parameters)
    test.assertTrue(parameters.frozen)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        setattr(value, _fields(value)[0], None)


def _assert_location(test, actual, wanted_location):
    test.assertIsInstance(actual, LOCATION_TYPE)
    test.assertEqual(_fields(actual), expected.LOCATION_FIELDS)
    _assert_frozen(test, actual)
    for name in expected.LOCATION_FIELDS:
        value = getattr(actual, name)
        test.assertIs(type(value), int, name)
        test.assertEqual(value, wanted_location[name], name)


def assert_output(test, actual, wanted_result):
    """Compare one ordinary result field by field against the expectation."""
    test.assertIsInstance(actual, OUTPUT_TYPE)
    test.assertEqual(_fields(actual), expected.OUTPUT_FIELDS)
    _assert_frozen(test, actual)
    _assert_location(test, actual.location, wanted_result["location"])
    for name in expected.OUTPUT_FIELDS[1:]:
        value = getattr(actual, name)
        test.assertIs(type(value), tuple, name)
        test.assertEqual(value, wanted_result[name], name)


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


def assert_both(test, latent, position, params, **options):
    result = wanted(latent, position, params, **options)
    run_options = {key: value for key, value in options.items()
                   if key != "fault"}
    ordinary = run(latent, position, params, **run_options)
    assert_output(test, ordinary, result)
    trace = run(latent, position, params, observe=True, **run_options)
    assert_trace(test, trace, result)
    test.assertEqual(trace.output, ordinary)
    return result


def _differs(left, right):
    for name in expected.OUTPUT_FIELDS[1:] + expected.TRACE_FIELDS[1:]:
        if left[name] != right[name]:
            return True
    return left["location"] != right["location"]


__all__ = (
    "CombinationTests", "WiringFaultTests", "assert_both", "assert_output",
    "assert_trace", "fixture", "run", "wanted",
)


def _factors_replacement(offset):
    def replacement(position, profile, max_precision):
        return _REAL_FACTORS(offset(position), profile, max_precision)
    return replacement


def _rotate_before_wk(head_dim, position, max_precision):
    group_start = position - 1

    def replacement(*args, **kwargs):
        values = args[0] if args else kwargs["input_bf16"]
        matrix = args[1] if len(args) > 1 else kwargs["matrix"]
        _, _, cosines, sines = _REAL_FACTORS(
            group_start, "yarn", max_precision)
        rotated, _ = _REAL_ROTATE(
            tuple(values), cosines, sines, heads=1, head_dim=head_dim,
            rope_dim=_ROPE_DIM, inverse=False,
        )
        return _REAL_GROUPED(rotated, matrix)
    return replacement


def _truncate_projection():
    def replacement(*args, **kwargs):
        values = args[0] if args else kwargs["input_bf16"]
        matrix = args[1] if len(args) > 1 else kwargs["matrix"]
        trace = grouped_ref.trace_bf16_grouped_linear(values, matrix)
        return tuple((bits >> 16) & 0xFFFF for bits in trace.accumulator_bits)
    return replacement


def _swap_packed(packed):
    return tuple((byte >> 4) | ((byte & 0xF) << 4) for byte in packed)


def _fp4_replacement(name):
    if name == "swap-profiles":
        def replacement(row, profile):
            return _REAL_FP4(
                row, "index_qk" if profile == "main_kv" else "main_kv")
    elif name == "wrong-main-group":
        def replacement(row, profile):
            return _REAL_FP4(
                row, "index_qk" if profile == "main_kv" else profile)
    else:
        def replacement(row, profile):
            packed, scales = _REAL_FP4(row, profile)
            return _swap_packed(packed), scales
    return replacement


def _fault(name, *, head_dim, position, max_precision=12288):
    if name == "current-position":
        return "_factors", _factors_replacement(lambda value: value + 1)
    if name == "slot-position":
        return "_factors", _factors_replacement(lambda value: (value + 1) // 2)
    if name == "rotate-before-wk":
        return "bf16_grouped_linear", _rotate_before_wk(
            head_dim, position, max_precision)
    if name == "truncate-projection":
        return "bf16_grouped_linear", _truncate_projection()
    return "fp4_act_quant", _fp4_replacement(name)


class CombinationTests(unittest.TestCase):
    def test_private_shape_positions_and_location(self):
        latent, params = fixture()
        for position in (1, 7, 131):
            with self.subTest(position=position):
                result = assert_both(self, latent, position, params)
                output = run(latent, position, params)
                self.assertEqual(output.location.group_start_position,
                                 position - 1)
                self.assertEqual(output.location.cache_slot, position // 2)
                self.assertEqual(len(output.main_packed), _STEP // 2)
                self.assertEqual(len(output.main_scales), _STEP // 16)
                self.assertEqual(len(output.index_packed), _INDEX_STEP // 2)
                self.assertEqual(len(output.index_scales), _INDEX_STEP // 32)
                self.assertEqual(result["main_rotated_bf16"][:_STEP - _ROPE_DIM],
                                 latent[:_STEP - _ROPE_DIM])
                self.assertEqual(len(result["index_projected_bf16"]),
                                 _INDEX_STEP)
                self.assertEqual(len(result["index_normalized_bf16"]),
                                 _INDEX_STEP)
                if position == 1:
                    tail = _STEP - _ROPE_DIM
                    self.assertEqual(result["main_rotated_bf16"][tail], 0x8000)
                    self.assertEqual(result["main_packed"][tail // 2] & 0xF, 8)
                    self.assertEqual(output.main_packed[tail // 2] & 0xF, 8)

    def test_prefixes_differ_between_the_two_paths(self):
        latent, params = _fixture(128, 96, 4)
        for position in (1, 7, 131):
            with self.subTest(position=position):
                result = assert_both(
                    self, latent, position, params, head_dim=128,
                    index_head_dim=96)
                self.assertEqual(
                    result["main_rotated_bf16"][:128 - _ROPE_DIM],
                    latent[:128 - _ROPE_DIM])
                self.assertEqual(
                    result["index_rotated_bf16"][:96 - _ROPE_DIM],
                    result["index_normalized_bf16"][:96 - _ROPE_DIM])

    def test_context_endpoint_location_and_values(self):
        latent, params = fixture()
        position = expected.CONTEXT - 1
        result = assert_both(self, latent, position, params)
        output = run(latent, position, params)
        self.assertEqual(output.location.group_start_position,
                         expected.CONTEXT - 2)
        self.assertEqual(output.location.cache_slot,
                         (expected.CONTEXT - 1) // 2)
        self.assertEqual(result["main_rotated_bf16"][:_STEP - _ROPE_DIM],
                         latent[:_STEP - _ROPE_DIM])

    def test_public_shape_sparse_real_evaluation(self):
        latent, params = _public_fixture()
        position = 7
        result = wanted(latent, position, params, head_dim=_FULL_STEP,
                        index_head_dim=_FULL_INDEX)
        output = impl.compressed_kv(latent, position, params)
        trace = impl.trace_compressed_kv(latent, position, params)
        assert_output(self, output, result)
        assert_trace(self, trace, result)
        self.assertEqual(len(output.main_packed), _FULL_STEP // 2)
        self.assertEqual(len(output.main_scales), _FULL_STEP // 16)
        self.assertEqual(len(output.index_packed), _FULL_INDEX // 2)
        self.assertEqual(len(output.index_scales), _FULL_INDEX // 32)
        self.assertTrue(any(params.wk_weight_bf16))
        self.assertTrue(any(output.main_packed))
        self.assertTrue(any(output.index_packed))

    def test_existing_dequant_reconstructs_both_rows(self):
        latent, params = fixture()
        output = run(latent, 7, params)
        fixtures = (
            ("main_kv", output.main_packed, output.main_scales, _STEP,
             dequantize_main_kv),
            ("index_qk", output.index_packed, output.index_scales, _INDEX_STEP,
             dequantize_index_k),
        )
        for profile, packed, scales, length, decoder in fixtures:
            with self.subTest(profile=profile):
                rebuilt = decoder(
                    Tensor(tuple(packed), (1, len(packed))),
                    Tensor(tuple(scales), (1, len(scales))),
                    output="bf16",
                ).data
                self.assertEqual(rebuilt,
                                 expected.expected_reconstruct(
                                     packed, scales, profile))
                self.assertEqual(len(rebuilt), length)

    def test_compressor_latent_enters_the_dual_path(self):
        dim, head_dim = 4, _STEP
        compressor_params = compressor_ref.CompressorParams(
            _sequence(head_dim * dim, 0), _sequence(head_dim * dim, 1),
            _sequence(head_dim, 2),
        )
        state = compressor_ref.CompressorState(
            0, (0,) * head_dim, (0,) * head_dim)
        latent, params = fixture()
        completed = 0
        for position in range(5):
            step = compressor_ref._compressor_step(
                _sequence(dim, position), position, state, compressor_params,
                dim=dim, head_dim=head_dim)
            state = step.state
            if step.latent_bf16 is None:
                continue
            completed += 1
            self.assertEqual(position % 2, 1)
            self.assertEqual(len(step.latent_bf16), head_dim)
            result = wanted(step.latent_bf16, position, params)
            assert_output(self, run(step.latent_bf16, position, params), result)
            assert_trace(self, run(step.latent_bf16, position, params,
                                   observe=True), result)
        self.assertEqual(completed, 2)
        self.assertEqual(state.next_position, 5)

    def test_results_are_immutable_and_repeatable(self):
        latent, params = fixture()
        snapshot = tuple(latent)
        output = run(latent, 7, params)
        trace = run(latent, 7, params, observe=True)
        assert_output(self, output, wanted(latent, 7, params))
        assert_trace(self, trace, wanted(latent, 7, params))
        self.assertEqual(latent, snapshot)
        self.assertEqual(run(latent, 7, params), output)
        self.assertEqual(trace.output, output)
        for name in expected.OUTPUT_FIELDS[1:]:
            self.assertIs(type(getattr(output, name)), tuple)


class WiringFaultTests(unittest.TestCase):
    def _check(self, name, position=7):
        head_dim, index_head_dim = (
            (128, 96) if name in ("swap-profiles", "wrong-main-group")
            else (_STEP, _INDEX_STEP))
        latent, params = _fixture(head_dim, index_head_dim, 3)
        baseline = wanted(latent, position, params, head_dim=head_dim,
                          index_head_dim=index_head_dim)
        faulty = wanted(latent, position, params, head_dim=head_dim,
                        index_head_dim=index_head_dim, fault=name)
        self.assertTrue(_differs(faulty, baseline), name)
        attribute, replacement = _fault(
            name, head_dim=head_dim, position=position)
        with patch.object(impl, attribute, replacement):
            output = run(latent, position, params, head_dim=head_dim,
                         index_head_dim=index_head_dim)
            trace = run(latent, position, params, head_dim=head_dim,
                        index_head_dim=index_head_dim, observe=True)
        assert_output(self, output, faulty)
        assert_trace(self, trace, faulty)
        assert_output(self, run(latent, position, params, head_dim=head_dim,
                                index_head_dim=index_head_dim), baseline)

    def test_injected_wiring_faults(self):
        positional = ("current-position", "slot-position", "rotate-before-wk")
        for name in FAULTS:
            positions = (7, 131) if name in positional else (7,)
            for position in positions:
                with self.subTest(fault=name, position=position):
                    self._check(name, position)


if __name__ == "__main__":
    unittest.main()
