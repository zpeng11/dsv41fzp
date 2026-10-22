#!/usr/bin/env python3
"""P0041 independent acceptance for sparse-attention rational math.

Expected encodings use a local IEEE binary32 search.  Exponential truth uses a
separate 128-way reduction and positive Fraction series; it does not call the
implementation's interval, scale, or rounding helpers.
"""

import ctypes
import decimal
import inspect
import platform
import sys
import unittest
from fractions import Fraction
from pathlib import Path


sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ref import _sparse_attention_math as impl  # noqa: E402


SIGN = 0x80000000
INF = 0x7F800000
MAX_FINITE = 0x7F7FFFFF
ONE = 0x3F800000


def power2(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def fp32_value(bits):
    exponent = (bits >> 23) & 0xFF
    fraction = bits & 0x7FFFFF
    if exponent == 0xFF:
        return None
    magnitude = (
        Fraction(fraction, 1 << 23) * power2(-126)
        if exponent == 0
        else (1 + Fraction(fraction, 1 << 23)) * power2(exponent - 127)
    )
    return -magnitude if bits & SIGN else magnitude


def nearest_fp32(value, negative_zero=False):
    """Independent exhaustive-grid binary search with explicit overflow midpoint."""
    sign = SIGN if value < 0 or (value == 0 and negative_zero) else 0
    magnitude = abs(value)
    maximum = fp32_value(MAX_FINITE)
    overflow_midpoint = maximum + power2(103)
    if magnitude >= overflow_midpoint:
        return sign | INF
    if magnitude > maximum:
        return sign | MAX_FINITE
    low, high = 0, MAX_FINITE
    while low < high:
        middle = (low + high) // 2
        if fp32_value(middle) < magnitude:
            low = middle + 1
        else:
            high = middle
    upper = low
    if upper == 0 or fp32_value(upper) == magnitude:
        return sign | upper
    lower = upper - 1
    lower_distance = magnitude - fp32_value(lower)
    upper_distance = fp32_value(upper) - magnitude
    if lower_distance < upper_distance:
        chosen = lower
    elif upper_distance < lower_distance:
        chosen = upper
    else:
        chosen = lower if lower & 1 == 0 else upper
    return sign | chosen


def floor_grid(value, precision):
    scale = 1 << precision
    return Fraction((value.numerator * scale) // value.denominator, scale)


def ceil_grid(value, precision):
    scale = 1 << precision
    return Fraction(-((-value.numerator * scale) // value.denominator), scale)


def expected_exp_interval(value, precision=320):
    """Independent exp enclosure using reduction by 128 and a positive tail."""
    if value == 0:
        return Fraction(1), Fraction(1)
    reduced = abs(value) / 128
    term_low = term_high = Fraction(1)
    sum_low = sum_high = Fraction(1)
    threshold = power2(-(precision + 16))
    for index in range(1, precision + 97):
        term_low = floor_grid(term_low * reduced / index, precision + 24)
        term_high = ceil_grid(term_high * reduced / index, precision + 24)
        sum_low = floor_grid(sum_low + term_low, precision + 24)
        sum_high = ceil_grid(sum_high + term_high, precision + 24)
        next_high = ceil_grid(term_high * reduced / (index + 1), precision + 24)
        tail = next_high / (1 - reduced / (index + 2))
        if tail <= threshold:
            low = floor_grid(sum_low, precision)
            high = ceil_grid(sum_high + tail, precision)
            break
    else:
        raise AssertionError("independent exp series did not reach its fixed tail")
    for _ in range(7):
        low = floor_grid(low * low, precision)
        high = ceil_grid(high * high, precision)
    if value < 0:
        low, high = floor_grid(1 / high, precision), ceil_grid(1 / low, precision)
    return low, high


def expected_exp_bits(bits):
    value = fp32_value(bits)
    if value is None:
        raise ValueError("finite input required")
    low, high = expected_exp_interval(value)
    low_bits, high_bits = nearest_fp32(low), nearest_fp32(high)
    if low_bits != high_bits:
        raise AssertionError(f"independent interval did not certify {bits:#x}")
    return low_bits


def floor_log2(value):
    if value <= 0:
        raise ValueError("logarithm input must be positive")
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if exponent >= 0:
        return exponent - (value.numerator < value.denominator << exponent)
    return exponent - ((value.numerator << -exponent) < value.denominator)


def atanh_positive_interval(value, precision=360):
    """Independent positive atanh series with an exact geometric tail bound."""
    if not 0 <= value <= Fraction(1, 3):
        raise ValueError("atanh proof argument must be in [0, 1/3]")
    if value == 0:
        return Fraction(0), Fraction(0)
    threshold = power2(-(precision + 12))
    square = value * value
    power = value
    total = power
    index = 0
    while True:
        index += 1
        power *= square
        first_omitted = power / (2 * index + 1)
        tail = first_omitted / (1 - square)
        if tail <= threshold:
            return total, total + tail
        total += first_omitted
        if index > precision + 64:
            raise AssertionError("independent logarithm series exceeded its fixed bound")


def ln_interval(value, precision=360):
    """Enclose ln(value) through power-of-two reduction and 2*atanh(z)."""
    exponent = floor_log2(value)
    reduced = value / power2(exponent)
    argument = (reduced - 1) / (reduced + 1)
    reduced_low, reduced_high = atanh_positive_interval(argument, precision)
    ln2_low, ln2_high = atanh_positive_interval(Fraction(1, 3), precision)
    reduced_low, reduced_high = 2 * reduced_low, 2 * reduced_high
    ln2_low, ln2_high = 2 * ln2_low, 2 * ln2_high
    if exponent >= 0:
        return (reduced_low + exponent * ln2_low,
                reduced_high + exponent * ln2_high)
    return (reduced_low + exponent * ln2_high,
            reduced_high + exponent * ln2_low)


def assert_ln_midpoint_cell(test, input_bits, output_bits):
    """Prove exp(input) lies strictly inside one binary32 RNE output cell."""
    argument = fp32_value(input_bits)
    if output_bits == 0:
        boundary_low, _boundary_high = ln_interval(power2(-150))
        test.assertLess(argument, boundary_low)
        return
    overflow_midpoint = fp32_value(MAX_FINITE) + power2(103)
    if output_bits == INF:
        _boundary_low, boundary_high = ln_interval(overflow_midpoint)
        test.assertGreater(argument, boundary_high)
        return
    lower_midpoint = (
        power2(-150)
        if output_bits == 1
        else (fp32_value(output_bits - 1) + fp32_value(output_bits)) / 2
    )
    upper_midpoint = (
        overflow_midpoint
        if output_bits == MAX_FINITE
        else (fp32_value(output_bits) + fp32_value(output_bits + 1)) / 2
    )
    _lower_low, lower_high = ln_interval(lower_midpoint)
    upper_low, _upper_high = ln_interval(upper_midpoint)
    test.assertGreater(argument, lower_high)
    test.assertLess(argument, upper_low)


def nearby_bits(value, radius=12):
    center = nearest_fp32(value)
    if center & SIGN:
        return tuple(center + offset for offset in range(-radius, radius + 1))
    return tuple(center + offset for offset in range(-radius, radius + 1))


def decimal_state(context):
    return (context.prec, context.Emin, context.Emax, context.rounding,
            context.capitals, context.clamp, dict(context.traps), dict(context.flags))


class ConstantAndScaleTests(unittest.TestCase):
    def test_initial_max_is_exact_decimal_rne(self):
        wanted = nearest_fp32(Fraction(-(10 ** 30)))
        self.assertEqual(impl.INITIAL_MAX_BITS, wanted)
        self.assertEqual(impl.INITIAL_MAX_BITS, 0xF149F2CA)
        value = fp32_value(wanted)
        neighbor = fp32_value(wanted + 1)
        self.assertLessEqual(abs(value + 10 ** 30), abs(neighbor + 10 ** 30))

    def test_scale_uses_exact_square_and_midpoint_decision(self):
        for dimension in (1, 2, 3, 7, 64, 127, 128, 512, 1024, 10 ** 9):
            with self.subTest(dimension=dimension):
                actual = impl.scale_bits(dimension)
                exact = dimension * fp32_value(actual) ** 2
                if exact == 1:
                    continue
                if exact < 1:
                    lower, upper = actual, actual + 1
                else:
                    lower, upper = actual - 1, actual
                midpoint = (fp32_value(lower) + fp32_value(upper)) / 2
                comparison = dimension * midpoint * midpoint
                wanted = lower + (comparison < 1 or (comparison == 1 and lower & 1))
                self.assertEqual(actual, wanted)

    def test_scale_matches_independent_grid_search(self):
        for dimension in (2, 5, 31, 64, 512, (1 << 300) + 1):
            low, high = 0, ONE
            while low < high:
                middle = (low + high + 1) // 2
                if dimension * fp32_value(middle) ** 2 <= 1:
                    low = middle
                else:
                    high = middle - 1
            if dimension * fp32_value(low) ** 2 == 1:
                wanted = low
            else:
                midpoint = (fp32_value(low) + fp32_value(low + 1)) / 2
                relation = dimension * midpoint * midpoint
                wanted = low + (relation < 1 or (relation == 1 and low & 1))
            self.assertEqual(impl.scale_bits(dimension), wanted)

    def test_scale_rejects_nonpositive_bool_and_noninteger(self):
        for value in (True, False, 1.0, Fraction(1), "512"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                impl.scale_bits(value)
        for value in (0, -1, -512):
            with self.subTest(value=value), self.assertRaises(ValueError):
                impl.scale_bits(value)


class ExponentialTests(unittest.TestCase):
    def test_signed_zero_is_exact_one_at_zero_budget(self):
        self.assertEqual(impl.exp_bits(0, max_precision=0), ONE)
        self.assertEqual(impl.exp_bits(SIGN, max_precision=0), ONE)

    def test_positive_negative_and_subnormal_results(self):
        arguments = (
            Fraction(-10399, 100), Fraction(-100), Fraction(-88), Fraction(-10),
            Fraction(-1), Fraction(-1, 8), Fraction(1, 8), Fraction(1),
            Fraction(10), Fraction(50), Fraction(88),
        )
        saw_subnormal = False
        for argument in arguments:
            bits = nearest_fp32(argument)
            wanted = expected_exp_bits(bits)
            with self.subTest(argument=argument, bits=hex(bits)):
                if wanted == INF:
                    with self.assertRaises(ValueError):
                        impl.exp_bits(bits)
                else:
                    actual = impl.exp_bits(bits)
                    self.assertEqual(actual, wanted)
                    saw_subnormal |= 0 < actual < 0x00800000
        self.assertTrue(saw_subnormal)

    def test_underflow_midpoint_neighbor_and_minus_104_proof(self):
        threshold = Fraction(-10397208, 100000)
        candidates = nearby_bits(threshold, 16)
        classified = [(bits, expected_exp_bits(bits)) for bits in candidates]
        zero = next((bits for bits, result in classified if result == 0), None)
        nonzero = next((bits for bits, result in classified if result != 0), None)
        self.assertIsNotNone(zero)
        self.assertIsNotNone(nonzero)
        self.assertEqual(impl.exp_bits(zero), 0)
        self.assertEqual(impl.exp_bits(nonzero), expected_exp_bits(nonzero))
        _low, upper = expected_exp_interval(Fraction(-104))
        self.assertLess(upper, power2(-150))
        self.assertEqual(impl.exp_bits(nearest_fp32(Fraction(-104)), max_precision=0), 0)

    def test_finite_to_infinity_boundary_and_89_proof(self):
        threshold = Fraction(8872284, 100000)
        candidates = nearby_bits(threshold, 16)
        classified = [(bits, expected_exp_bits(bits)) for bits in candidates]
        finite = next((item for item in classified if item[1] != INF), None)
        overflow = next((item for item in classified if item[1] == INF), None)
        self.assertIsNotNone(finite)
        self.assertIsNotNone(overflow)
        self.assertEqual(impl.exp_bits(finite[0]), finite[1])
        with self.assertRaises(ValueError):
            impl.exp_bits(overflow[0])
        lower, _upper = expected_exp_interval(Fraction(89))
        overflow_midpoint = fp32_value(MAX_FINITE) + power2(103)
        self.assertGreater(lower, overflow_midpoint)
        with self.assertRaises(ValueError):
            impl.exp_bits(nearest_fp32(Fraction(89)), max_precision=0)

    def test_public_interval_is_strict_outward_and_independently_nested(self):
        for value in (Fraction(-103), Fraction(-7, 3), Fraction(1, 3), Fraction(88)):
            with self.subTest(value=value):
                lower, upper = impl._exp_interval(value, 192)
                proof_lower, proof_upper = expected_exp_interval(value, 320)
                self.assertLess(lower, upper)
                self.assertLessEqual(lower, proof_lower)
                self.assertGreaterEqual(upper, proof_upper)
                self.assertGreater(lower, 0)

    def test_independent_logarithmic_rne_midpoint_proofs(self):
        cases = (
            (0xBF800000, expected_exp_bits(0xBF800000)),
            (0x3F800000, expected_exp_bits(0x3F800000)),
            (0xC2C80000, expected_exp_bits(0xC2C80000)),
            (0xC2CFF1A4, 0x00000001),
            (0xC2CFF1B5, 0x00000000),
            (0x42B17217, 0x7F7FFF84),
            (0x42B17218, INF),
        )
        for input_bits, output_bits in cases:
            with self.subTest(input_bits=hex(input_bits), output_bits=hex(output_bits)):
                self.assertEqual(expected_exp_bits(input_bits), output_bits)
                assert_ln_midpoint_cell(self, input_bits, output_bits)
                if output_bits == INF:
                    with self.assertRaises(ValueError):
                        impl.exp_bits(input_bits)
                else:
                    self.assertEqual(impl.exp_bits(input_bits), output_bits)

    def test_nonfinite_inputs_and_positive_nonfinite_results_are_value_errors(self):
        for bits in (INF, SIGN | INF, 0x7FC00000, 0xFFC00000):
            with self.subTest(bits=hex(bits)), self.assertRaises(ValueError):
                impl.exp_bits(bits)
        for bits in (nearest_fp32(Fraction(89)), nearest_fp32(Fraction(1000))):
            with self.subTest(bits=hex(bits)), self.assertRaises(ValueError):
                impl.exp_bits(bits)

    def test_budget_validation_exhaustion_and_cache_isolation(self):
        ordinary = nearest_fp32(Fraction(1))
        self.assertEqual(impl.exp_bits(ordinary), expected_exp_bits(ordinary))
        with self.assertRaises(ArithmeticError):
            impl.exp_bits(ordinary, max_precision=0)
        self.assertEqual(impl.exp_bits(nearest_fp32(Fraction(-104)), max_precision=0), 0)
        with self.assertRaises(ValueError):
            impl.exp_bits(nearest_fp32(Fraction(89)), max_precision=0)
        for budget in (1, 191, 193, 200, 383, 12289, -1):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                impl.exp_bits(ordinary, max_precision=budget)
        for budget in (True, 192.0, Fraction(192), "192"):
            with self.subTest(budget=budget), self.assertRaises(TypeError):
                impl.exp_bits(ordinary, max_precision=budget)
        info = impl._exp_bits_cached.cache_info()
        self.assertEqual(info.maxsize, 512)


class EnvironmentTests(unittest.TestCase):
    class Fenv(ctypes.Structure):
        _fields_ = [("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
                    ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
                    ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
                    ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                    ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                    ("selector", ctypes.c_ushort), ("reserved5", ctypes.c_ushort),
                    ("mxcsr", ctypes.c_uint)]

    def test_calls_preserve_decimal_context_and_complete_mxcsr(self):
        self.assertEqual((sys.platform, platform.machine(), platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset), (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int
        saved = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        failures = []
        try:
            with decimal.localcontext() as context:
                context.prec, context.Emin, context.Emax = 3, -3, 3
                context.rounding = decimal.ROUND_FLOOR
                context.clear_flags()
                context.flags[decimal.Inexact] = True
                for mode in (0, 0x2000, 0x4000, 0x6000):
                    for denormals in (0, 0x8000, 0x0040, 0x8040):
                        for sticky in (0, 0x3F):
                            setting = self.Fenv.from_buffer_copy(bytes(saved))
                            setting.mxcsr = 0x1F80 | mode | denormals | sticky
                            setting.control = ((setting.control & ~0xC00)
                                               | ((mode >> 3) & 0xC00) | 0x3F)
                            setting.status = (setting.status & ~0x3F) | sticky
                            if library.fesetenv(ctypes.byref(setting)):
                                failures.append((mode, denormals, sticky, "set"))
                                continue
                            before = self.Fenv()
                            library.fegetenv(ctypes.byref(before))
                            decimal_before = decimal_state(context)
                            impl._exp_bits_cached.cache_clear()
                            impl.scale_bits.cache_clear()
                            try:
                                self.assertEqual(impl.scale_bits(512), 0x3D3504F3)
                                self.assertEqual(impl.exp_bits(nearest_fp32(Fraction(-1))),
                                                 expected_exp_bits(nearest_fp32(Fraction(-1))))
                                with self.assertRaises(ArithmeticError):
                                    impl.exp_bits(nearest_fp32(Fraction(1)), max_precision=0)
                                with self.assertRaises(ValueError):
                                    impl.exp_bits(INF)
                            except Exception as error:  # pragma: no cover - aggregated report
                                failures.append((mode, denormals, sticky, type(error).__name__))
                            after = self.Fenv()
                            library.fegetenv(ctypes.byref(after))
                            if after.mxcsr != before.mxcsr:
                                failures.append((mode, denormals, sticky, "mxcsr"))
                            if decimal_state(context) != decimal_before:
                                failures.append((mode, denormals, sticky, "decimal"))
        finally:
            library.fesetenv(ctypes.byref(saved))
        self.assertEqual(failures, [])

    def test_source_has_no_host_transcendental_or_decimal_dependency(self):
        source = inspect.getsource(impl)
        self.assertNotIn("import math", source)
        self.assertNotIn("from math", source)
        self.assertNotIn("Decimal", source)
        self.assertNotIn("float(", source)
        self.assertNotIn("setcontext", source)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
