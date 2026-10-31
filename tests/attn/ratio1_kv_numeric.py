#!/usr/bin/env python3
"""P0057 ratio-1 dual-row numerics, seam faults and runtime failure ordering.

Numeric truth comes only from ``ratio1_kv_expected``. Directed faults make the
actual core complete the wrong arithmetic through the module seams, then
require an exact field-by-field match with the independent faulty expectation.
Rejection, crash or a changed final encoding alone is never counted as
detection.
"""

import contextlib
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

import candidate_indexer_expected as old_expected  # noqa: E402
import compressed_kv_expected as kv_expected  # noqa: E402
import ratio1_kv_expected as expected  # noqa: E402
import ratio1_kv_fixture as fx  # noqa: E402
from ref import bf16_grouped_linear as grouped_ref  # noqa: E402
from ref import ratio1_index_k as old_impl  # noqa: E402
from ref import ratio1_kv as impl  # noqa: E402
from ref.dequant import (  # noqa: E402
    Tensor,
    dequantize_index_k,
    dequantize_main_kv,
)

_STEP, _INDEX_STEP, _ROPE_DIM = fx.HEAD_DIM, fx.INDEX_HEAD_DIM, expected.ROPE_DIM
_FULL_DIM, _FULL_HEAD, _FULL_INDEX = 5120, 512, 128
FAULTS = expected.FAULTS


class PrematureEvaluation(AssertionError):
    pass


class PartialResultPublished(AssertionError):
    pass


def _premature(name):
    def replacement(*args, **kwargs):
        raise PrematureEvaluation(name)
    return replacement


def _differs(left, right):
    return any(left[name] != right[name] for name in expected.TRACE_FIELDS)


def _params(wkv, norm, wk, k_norm):
    return fx.PARAMS_TYPE(tuple(wkv), tuple(norm), tuple(wk), tuple(k_norm))


def _zero_params(head_dim=_STEP, index_head_dim=_INDEX_STEP, dim=fx.DIM):
    return _params((0,) * (head_dim * dim), (0x3F80,) * head_dim,
                   (0,) * (index_head_dim * head_dim),
                   (0x3F80,) * index_head_dim)


def _fault_patches(name, *, head_dim, position, max_precision=12288):
    """Return real module seams whose replacements complete the wrong work."""
    if name in ("position-zero", "previous-position", "slot-position"):
        shift = {
            "position-zero": lambda value: 0,
            "previous-position": lambda value: max(value - 1, 0),
            "slot-position": lambda value: value // 2,
        }[name]
        real = impl._factors

        def replacement(value, profile, precision):
            return real(shift(value), profile, precision)
        return (("_factors", replacement),)
    if name == "skip-latent-norm":
        real = impl.rms_norm
        state = {"calls": 0}

        def replacement(values, weight):
            state["calls"] += 1
            if state["calls"] == 1:
                return tuple(values)
            return real(values, weight)
        return (("rms_norm", replacement),)
    if name == "rotate-before-wk":
        real = impl.bf16_grouped_linear
        state = {"calls": 0}

        def replacement(values, matrix):
            state["calls"] += 1
            if state["calls"] == 2:
                _, _, cosines, sines = impl._factors(
                    position, "yarn", max_precision)
                values, _ = impl._rotate(
                    values, cosines, sines, heads=1, head_dim=head_dim,
                    rope_dim=_ROPE_DIM, inverse=False)
            return real(values, matrix)
        return (("bf16_grouped_linear", replacement),)
    if name == "truncate-projection":
        def replacement(values, matrix):
            traced = grouped_ref.trace_bf16_grouped_linear(values, matrix)
            return tuple((bits >> 16) & 0xFFFF
                         for bits in traced.accumulator_bits)
        return (("bf16_grouped_linear", replacement),)
    if name in ("main-index-profile", "index-main-profile"):
        real = impl.fp4_act_quant

        def replacement(row, profile):
            if name == "main-index-profile" and profile == "main_kv":
                profile = "index_qk"
            elif name == "index-main-profile" and profile == "index_qk":
                profile = "main_kv"
            return real(row, profile)
        return (("fp4_act_quant", replacement),)
    if name == "reverse-nibbles":
        real = impl.fp4_act_quant

        def replacement(row, profile):
            packed, scales = real(row, profile)
            return (tuple((byte >> 4) | ((byte & 0xF) << 4)
                          for byte in packed), scales)
        return (("fp4_act_quant", replacement),)
    raise ValueError(f"unknown completed ratio-1 KV fault {name!r}")


def _nonfinite_at(stage):
    """Inject one non-finite BF16 landing so the next finite barrier rejects."""
    nonfinite = 0x7F80
    if stage in ("projected", "index_projected"):
        real = impl.bf16_grouped_linear
        state = {"calls": 0}
        target = 1 if stage == "projected" else 2

        def replacement(values, matrix):
            state["calls"] += 1
            output = list(real(values, matrix))
            if state["calls"] == target:
                output[0] = nonfinite
            return tuple(output)
        return ("bf16_grouped_linear", replacement)
    if stage in ("latent", "index_normalized"):
        real = impl.rms_norm
        state = {"calls": 0}
        target = 1 if stage == "latent" else 2

        def replacement(values, weight):
            state["calls"] += 1
            output = list(real(values, weight))
            if state["calls"] == target:
                output[0] = nonfinite
            return tuple(output)
        return ("rms_norm", replacement)
    if stage in ("index_rotated", "main_rotated"):
        real = impl._rotate
        state = {"calls": 0}
        target = 1 if stage == "index_rotated" else 2

        def replacement(values, cosines, sines, **options):
            state["calls"] += 1
            output, rotated = real(values, cosines, sines, **options)
            output = list(output)
            if state["calls"] == target:
                output[0] = nonfinite
            return tuple(output), rotated
        return ("_rotate", replacement)
    raise ValueError(f"unknown non-finite stage {stage!r}")


def _barrier_guards(stage):
    if stage == "index_normalized":
        return (("_factors", _premature("rope factors")),)
    if stage == "index_rotated":
        return (("fp4_act_quant", _premature("index quantizer")),)
    if stage == "main_rotated":
        real = impl.fp4_act_quant
        state = {"calls": 0}

        def replacement(values, profile):
            state["calls"] += 1
            if state["calls"] > 1:
                raise PrematureEvaluation("main quantizer")
            return real(values, profile)
        return (("fp4_act_quant", replacement),)
    return ()


class CombinationTests(unittest.TestCase):
    def test_private_shape_positions_and_contracted_seams(self):
        x, _, params = fx.fixture()
        for position in (0, 7, 8):
            with self.subTest(position=position):
                result = fx.assert_both(self, x, position, params)
                output = fx.run(x, position, params)
                self.assertEqual(result["output"]["position"], position)
                self.assertEqual(len(output.main_packed), _STEP // 2)
                self.assertEqual(len(output.main_scales), _STEP // 16)
                self.assertEqual(len(output.index_packed), _INDEX_STEP // 2)
                self.assertEqual(len(output.index_scales), _INDEX_STEP // 32)
                self.assertEqual(len(result["latent_bf16"]), _STEP)
                self.assertEqual(len(result["main_rotated_bf16"]), _STEP)
                self.assertEqual(len(result["index_projected_bf16"]), _INDEX_STEP)
                self.assertEqual(len(result["index_normalized_bf16"]), _INDEX_STEP)
                self.assertEqual(len(result["index_rotated_bf16"]), _INDEX_STEP)
                main_prefix = _STEP - _ROPE_DIM
                index_prefix = _INDEX_STEP - _ROPE_DIM
                self.assertEqual(result["main_rotated_bf16"][:main_prefix],
                                 result["latent_bf16"][:main_prefix])
                self.assertEqual(result["index_rotated_bf16"][:index_prefix],
                                 result["index_normalized_bf16"][:index_prefix])
                if position:
                    self.assertNotEqual(
                        result["main_rotated_bf16"][main_prefix:],
                        result["latent_bf16"][main_prefix:])
                    self.assertNotEqual(
                        result["index_rotated_bf16"][index_prefix:],
                        result["index_normalized_bf16"][index_prefix:])

    def test_nonzero_parity_and_context_endpoint(self):
        x, _, params = fx.fixture()
        for position in (1, 2, 7, 8):
            with self.subTest(position=position):
                result = fx.assert_both(self, x, position, params)
                self.assertEqual(result["output"]["position"], position)
        position = expected.CONTEXT - 1
        result = fx.assert_both(self, x, position, params)
        self.assertEqual(result["output"]["position"], position)
        self.assertEqual(result["main_rotated_bf16"][:_STEP - _ROPE_DIM],
                         result["latent_bf16"][:_STEP - _ROPE_DIM])

    def test_second_private_shape_keeps_both_tail_widths(self):
        head_dim, index_head_dim = 128, 96
        x, _, params = fx.fixture(head_dim=head_dim,
                                  index_head_dim=index_head_dim)
        result = fx.assert_both(self, x, 7, params, head_dim=head_dim,
                                index_head_dim=index_head_dim)
        self.assertEqual(len(result["output"]["main_packed"]), head_dim // 2)
        self.assertEqual(len(result["output"]["main_scales"]), head_dim // 16)
        self.assertEqual(len(result["output"]["index_packed"]),
                         index_head_dim // 2)
        self.assertEqual(len(result["output"]["index_scales"]),
                         index_head_dim // 32)
        self.assertEqual(result["main_rotated_bf16"][:head_dim - _ROPE_DIM],
                         result["latent_bf16"][:head_dim - _ROPE_DIM])
        self.assertEqual(
            result["index_rotated_bf16"][:index_head_dim - _ROPE_DIM],
            result["index_normalized_bf16"][:index_head_dim - _ROPE_DIM])

    def test_independent_encoding_and_existing_reconstruction(self):
        x, position, params = fx.fixture()
        result = fx.assert_both(self, x, position, params)
        output = fx.run(x, position, params)
        for profile, packed, scales, length, decoder in (
                ("main_kv", output.main_packed, output.main_scales, _STEP,
                 dequantize_main_kv),
                ("index_qk", output.index_packed, output.index_scales,
                 _INDEX_STEP, dequantize_index_k)):
            with self.subTest(profile=profile):
                rebuilt = decoder(
                    Tensor(tuple(packed), (len(packed),)),
                    Tensor(tuple(scales), (len(scales),)),
                    output="bf16").data
                self.assertEqual(
                    rebuilt,
                    kv_expected.expected_reconstruct(packed, scales, profile))
                self.assertEqual(len(rebuilt), length)
                self.assertEqual(packed, result["output"][
                    "main_packed" if profile == "main_kv" else "index_packed"])
                self.assertEqual(scales, result["output"][
                    "main_scales" if profile == "main_kv" else "index_scales"])

    def test_same_materials_match_the_accepted_index_row(self):
        x, position, params = fx.fixture()
        trace = fx.run(x, position, params, observe=True)
        old_params = old_impl.Ratio1IndexKParams(
            params.wkv_weight_bf16, params.norm_weight_bf16,
            params.wk_weight_bf16, params.k_norm_weight_bf16)
        old_row = old_impl._ratio1_index_k(
            x, position, old_params, dim=fx.DIM, head_dim=_STEP,
            index_head_dim=_INDEX_STEP)
        self.assertEqual((trace.output.index_packed, trace.output.index_scales),
                         (old_row.packed, old_row.scales))
        old_result = old_expected.expected_ratio1_index_k(
            x, position, old_params, dim=fx.DIM, head_dim=_STEP,
            index_head_dim=_INDEX_STEP)
        for name in ("latent_bf16", "index_projected_bf16",
                     "index_normalized_bf16", "index_rotated_bf16"):
            self.assertEqual(getattr(trace, name), old_result[name], name)
        self.assertEqual(
            (trace.output.index_packed, trace.output.index_scales),
            (old_result["output"]["packed"], old_result["output"]["scales"]))

    def test_zero_projection_preserves_signed_zero(self):
        x, position, params = fx.zero_fixture()
        result = fx.assert_both(self, x, position, params)
        for name in ("latent_bf16", "main_rotated_bf16",
                     "index_rotated_bf16"):
            self.assertTrue(all(bits & 0x7FFF == 0 for bits in result[name]))
        signed = _params(
            (0,) * (_STEP * fx.DIM), (0xBF80,) * _STEP,
            (0,) * (_INDEX_STEP * _STEP), (0xBF80,) * _INDEX_STEP,
        )
        signed_result = fx.assert_both(self, x, position, signed)
        self.assertTrue(all(bits & 0x7FFF == 0
                            for bits in signed_result["index_rotated_bf16"]))
        self.assertTrue(any(bits == 0x8000
                            for bits in signed_result["index_rotated_bf16"]))
        packed = signed_result["output"]["index_packed"]
        self.assertTrue(any(byte & 0x88 for byte in packed))
        rebuilt = dequantize_index_k(
            Tensor(tuple(packed), (len(packed),)),
            Tensor(tuple(signed_result["output"]["index_scales"]),
                   (len(signed_result["output"]["index_scales"]),)),
            output="bf16").data
        self.assertTrue(any(bits == 0x8000 for bits in rebuilt))

    def test_public_wrappers_fix_the_model_shape(self):
        sentinel = object()
        args = (object(), object(), object())
        for entry, observe in ((impl.ratio1_kv, False),
                               (impl.trace_ratio1_kv, True)):
            with patch.object(impl, "_ratio1_kv",
                              return_value=sentinel) as core:
                self.assertIs(entry(*args), sentinel)
                core.assert_called_once_with(
                    *args, dim=_FULL_DIM, head_dim=_FULL_HEAD,
                    index_head_dim=_FULL_INDEX, observe=observe)

    def test_one_latent_and_one_factor_feed_the_contracted_order(self):
        x, position, params = fx.fixture()
        baseline = fx.wanted(x, position, params)
        reference = fx.run(x, position, params, observe=True)
        for observe in (False, True):
            calls = []
            with contextlib.ExitStack() as stack:
                for name in ("bf16_grouped_linear", "rms_norm", "_factors",
                             "_rotate", "fp4_act_quant"):
                    real = getattr(impl, name)

                    def record(*values, _name=name, _real=real, **options):
                        calls.append((_name, values, options))
                        return _real(*values, **options)

                    stack.enter_context(
                        patch.object(impl, name, side_effect=record))
                result = fx.run(x, position, params, observe=observe)
            self.assertEqual(
                [item[0] for item in calls],
                ["bf16_grouped_linear", "rms_norm", "bf16_grouped_linear",
                 "rms_norm", "_factors", "_rotate", "fp4_act_quant",
                 "_rotate", "fp4_act_quant"])
            self.assertEqual(calls[4][1], (position, "yarn", 12288))
            self.assertIs(calls[5][1][1], calls[7][1][1])
            self.assertIs(calls[5][1][2], calls[7][1][2])
            self.assertEqual(calls[5][1][0], reference.index_normalized_bf16)
            self.assertEqual(calls[7][1][0], reference.latent_bf16)
            profiles = [item[1][1] for item in calls
                        if item[0] == "fp4_act_quant"]
            self.assertEqual(profiles, ["index_qk", "main_kv"])
            (fx.assert_trace if observe else fx.assert_output)(
                self, result, baseline)

    def test_results_repeat_and_materials_stay_unchanged(self):
        x, position, params = fx.fixture()
        snapshot = (x, params.wkv_weight_bf16, params.norm_weight_bf16,
                    params.wk_weight_bf16, params.k_norm_weight_bf16)
        first = fx.assert_both(self, x, position, params)
        second = fx.assert_both(self, x, position, params)
        self.assertEqual(first, second)
        self.assertEqual(snapshot,
                         (x, params.wkv_weight_bf16, params.norm_weight_bf16,
                          params.wk_weight_bf16, params.k_norm_weight_bf16))


class WiringFaultTests(unittest.TestCase):
    def _check(self, name, position=7):
        x, _, params = fx.fixture(position=position)
        baseline = fx.assert_both(self, x, position, params)
        faulty = fx.wanted(x, position, params, fault=name)
        self.assertTrue(_differs(faulty, baseline), name)
        if name == "main-index-profile":
            self.assertNotEqual(
                (faulty["output"]["main_packed"],
                 faulty["output"]["main_scales"]),
                (baseline["output"]["main_packed"],
                 baseline["output"]["main_scales"]))
        if name == "index-main-profile":
            self.assertNotEqual(
                (faulty["output"]["index_packed"],
                 faulty["output"]["index_scales"]),
                (baseline["output"]["index_packed"],
                 baseline["output"]["index_scales"]))
        for observe in (False, True):
            with contextlib.ExitStack() as stack:
                for attribute, replacement in _fault_patches(
                        name, head_dim=_STEP, position=position):
                    stack.enter_context(
                        patch.object(impl, attribute, replacement))
                actual = fx.run(x, position, params, observe=observe)
            (fx.assert_trace if observe else fx.assert_output)(
                self, actual, faulty)
        fx.assert_output(self, fx.run(x, position, params), baseline)

    def test_completed_wiring_faults(self):
        for name in FAULTS:
            with self.subTest(fault=name):
                self._check(name)


class RuntimeTests(unittest.TestCase):
    def _rejected(self, x, position, params, pattern=None, *,
                  error=ValueError, **options):
        for observe in (False, True):
            with patch.object(impl, "Ratio1KvOutput",
                              side_effect=PartialResultPublished("output")), \
                    patch.object(impl, "Ratio1KvTrace",
                                 side_effect=PartialResultPublished("trace")):
                if pattern is None:
                    with self.assertRaises(error):
                        fx.run(x, position, params, observe=observe,
                               **options)
                else:
                    with self.assertRaisesRegex(error, pattern):
                        fx.run(x, position, params, observe=observe,
                               **options)

    def test_projection_product_and_accumulator_failures_do_not_publish(self):
        wkv = [0] * (_STEP * fx.DIM)
        wkv[0] = 0x7F7F
        params = _params(wkv, (0x3F80,) * _STEP,
                         (0,) * (_INDEX_STEP * _STEP),
                         (0x3F80,) * _INDEX_STEP)
        self._rejected((0x7F7F,) + (0,) * (fx.DIM - 1), 7, params, "product")
        wkv[1] = 0x7F7F
        params = _params(wkv, (0x3F80,) * _STEP,
                         (0,) * (_INDEX_STEP * _STEP),
                         (0x3F80,) * _INDEX_STEP)
        self._rejected((0x3F80, 0x3F80) + (0,) * (fx.DIM - 2), 7, params,
                       "accumulator")

    def test_intermediate_bf16_inf_barriers(self):
        """Inject one marked non-finite landing at each contracted seam."""
        x, position, params = fx.fixture()
        for stage in ("projected", "latent", "index_projected",
                      "index_normalized", "index_rotated", "main_rotated"):
            for observe in (False, True):
                with self.subTest(stage=stage, observe=observe):
                    with contextlib.ExitStack() as stack:
                        attribute, replacement = _nonfinite_at(stage)
                        stack.enter_context(
                            patch.object(impl, attribute, replacement))
                        for name, guard in _barrier_guards(stage):
                            stack.enter_context(
                                patch.object(impl, name, guard))
                        stack.enter_context(
                            patch.object(impl, "Ratio1KvOutput",
                                         side_effect=PartialResultPublished(
                                             "output")))
                        stack.enter_context(
                            patch.object(impl, "Ratio1KvTrace",
                                         side_effect=PartialResultPublished(
                                             "trace")))
                        with self.assertRaises(ValueError):
                            fx.run(x, position, params, observe=observe)

    def test_main_rotation_failure_does_not_publish_index_row(self):
        """Substitute one marked latent tail pair and require the later failure."""
        params = _zero_params()
        tail = _STEP - _ROPE_DIM
        for pair, pattern in (((0x7F7F, 0x7F7F), "addition result"),
                              ((0x7F7E, 0x7F25), "rotated main KV")):
            latent = [0] * _STEP
            latent[tail:tail + 2] = pair
            latent = tuple(latent)
            real_norm = impl.rms_norm
            state = {"calls": 0}

            def norm(values, weight):
                state["calls"] += 1
                if state["calls"] == 1:
                    return latent
                return real_norm(values, weight)

            real_fp4 = impl.fp4_act_quant
            profiles = []

            def fp4(values, profile):
                result = real_fp4(values, profile)
                profiles.append(profile)
                return result

            for observe in (False, True):
                with self.subTest(pair=pair, observe=observe):
                    state["calls"] = 0
                    profiles.clear()
                    with patch.object(impl, "rms_norm", side_effect=norm), \
                            patch.object(impl, "fp4_act_quant",
                                         side_effect=fp4), \
                            patch.object(impl, "Ratio1KvOutput",
                                         side_effect=PartialResultPublished(
                                             "output")), \
                            patch.object(impl, "Ratio1KvTrace",
                                         side_effect=PartialResultPublished(
                                             "trace")):
                        with self.assertRaisesRegex(ValueError, pattern):
                            fx.run((0x3F80,) + (0,) * (fx.DIM - 1), 2,
                                   params, observe=observe)
                    self.assertEqual(profiles, ["index_qk"])

    def test_main_scale_domain_is_checked_after_index_quantization(self):
        """Substitute one marked latent prefix above the main-profile domain."""
        params = _zero_params()
        latent = [0] * _STEP
        latent[0] = 0x4529
        latent = tuple(latent)
        real_norm = impl.rms_norm
        state = {"calls": 0}

        def norm(values, weight):
            state["calls"] += 1
            if state["calls"] == 1:
                return latent
            return real_norm(values, weight)

        real_fp4 = impl.fp4_act_quant
        profiles = []

        def fp4(values, profile):
            result = real_fp4(values, profile)
            profiles.append(profile)
            return result

        for observe in (False, True):
            with self.subTest(observe=observe):
                state["calls"] = 0
                profiles.clear()
                with patch.object(impl, "rms_norm", side_effect=norm), \
                        patch.object(impl, "fp4_act_quant",
                                     side_effect=fp4), \
                        patch.object(impl, "Ratio1KvOutput",
                                     side_effect=PartialResultPublished(
                                         "output")), \
                        patch.object(impl, "Ratio1KvTrace",
                                     side_effect=PartialResultPublished(
                                         "trace")):
                    with self.assertRaisesRegex(
                            ValueError, "conservative scale domain"):
                        fx.run((0x3F80,) + (0,) * (fx.DIM - 1), 3, params,
                               observe=observe)
                self.assertEqual(profiles, ["index_qk"])

    def test_index_legal_encoding_reconstructs_inf(self):
        """Inject one marked rotated index row to retain the legal Inf output."""
        x, position, params = fx.fixture()
        injected = (0x7F7F,) * _INDEX_STEP
        packed, scales = kv_expected.expected_fp4_quant(injected, "index_qk")
        self.assertEqual(scales, (0xFD,) * (_INDEX_STEP // 32))
        baseline = fx.wanted(x, position, params)
        expected_result = dict(baseline)
        expected_result["index_rotated_bf16"] = injected
        expected_result["output"] = dict(baseline["output"])
        expected_result["output"]["index_packed"] = packed
        expected_result["output"]["index_scales"] = scales
        real = impl._rotate
        state = {"calls": 0}

        def rotate(values, cosines, sines, **options):
            state["calls"] += 1
            if state["calls"] == 1:
                return injected, ()
            return real(values, cosines, sines, **options)

        for observe in (False, True):
            with self.subTest(observe=observe):
                state["calls"] = 0
                with patch.object(impl, "_rotate", side_effect=rotate):
                    actual = fx.run(x, position, params, observe=observe)
                (fx.assert_trace if observe else fx.assert_output)(
                    self, actual, expected_result)
        rebuilt = dequantize_index_k(
            Tensor(packed, (len(packed),)),
            Tensor(scales, (len(scales),)), output="bf16").data
        self.assertTrue(any((bits & 0x7FFF) == 0x7F80 for bits in rebuilt))

    def test_actual_rope_certification_exhaustion_propagates(self):
        x, position, params = fx.fixture()
        self._rejected(x, position, params, None, error=ArithmeticError,
                       max_precision=1)


__all__ = ("CombinationTests", "RuntimeTests", "WiringFaultTests")
