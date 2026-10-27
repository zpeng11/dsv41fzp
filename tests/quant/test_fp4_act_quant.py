"""P0048: independent fixed-profile FP4 quantization verification."""

import argparse
import ast
from dataclasses import fields, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ref import fp4_act_quant as quant
from ref.dequant import Tensor, dequantize_index_k, dequantize_main_kv


class NumericMismatch(AssertionError):
    pass


def equal(actual, expected):
    if actual != expected:
        raise NumericMismatch(f"{actual!r} != {expected!r}")


def dyadic(significand, exponent):
    return Fraction(significand << exponent) if exponent >= 0 else Fraction(significand, 1 << -exponent)


@lru_cache(maxsize=65536)
def fp32_value(bits):
    magnitude = bits & 0x7FFFFFFF
    field, fraction = magnitude >> 23, magnitude & 0x7FFFFF
    if field == 255:
        raise ValueError("nonfinite bit pattern")
    value = dyadic(fraction, -149) if field == 0 else dyadic((1 << 23) + fraction, field - 150)
    return -value if bits >> 31 else value


@lru_cache(maxsize=None)
def nearest_binary(value, width=23, negative_zero=False):
    """Locate adjacent encodings by exact ordered search, then compare distances."""
    sign = (1 << (width + 8)) if value < 0 or (not value and negative_zero) else 0
    value = abs(value)
    if not value:
        return sign
    shift = 23 - width
    max_finite = (254 << width) | ((1 << width) - 1)
    maximum = fp32_value(max_finite << shift)
    if value > maximum:
        threshold = maximum + dyadic(1, 126 - width)
        return sign | ((255 << width) if value >= threshold else max_finite)
    low, high = 0, max_finite
    while low < high:
        middle = (low + high + 1) // 2
        if fp32_value(middle << shift) <= value:
            low = middle
        else:
            high = middle - 1
    if fp32_value(low << shift) == value:
        return sign | low
    upper = low + 1
    distance_low = value - fp32_value(low << shift)
    distance_high = fp32_value(upper << shift) - value
    return sign | (low if (distance_low < distance_high or
                           (distance_low == distance_high and low % 2 == 0)) else upper)


@lru_cache(maxsize=None)
def e4_value(code):
    field, fraction = code >> 3, code & 7
    return dyadic(fraction, -9) if field == 0 else dyadic(8 + fraction, field - 10)


E4_VALUES = tuple(e4_value(code) for code in range(127))
E2_VALUES = tuple(Fraction(value, 2) for value in (0, 1, 2, 3, 4, 6, 8, 12))


@lru_cache(maxsize=None)
def nearest_small(value, format_name):
    values = E4_VALUES if format_name == 'e4' else E2_VALUES
    negative = value < 0
    magnitude = abs(value)
    code = min(range(len(values)), key=lambda candidate: (abs(values[candidate] - magnitude),
                                                        candidate % 2))
    return code | (8 if negative and format_name == 'e2' else 0)


@lru_cache(maxsize=None)
def scale_expected(amax_code, profile):
    amplitude = fp32_value(amax_code << 16)
    floor = Fraction(3, 256) if profile == 'main_kv' else dyadic(6, -126)
    bounded = max(amplitude, floor)
    if profile == 'main_kv':
        before = nearest_binary(bounded / 6)
        code = nearest_small(fp32_value(before), 'e4')
        scale = e4_value(code)
    else:
        before = nearest_binary(bounded * Fraction(11184811, 67108864))
        rounded = fp32_value(before)
        low, high = -126, 126
        while low < high:
            middle = (low + high) // 2
            if dyadic(1, middle) >= rounded:
                high = middle
            else:
                low = middle + 1
        code, scale = low + 127, dyadic(1, low)
    return (amax_code << 16, nearest_binary(bounded), before, code, scale)


@lru_cache(maxsize=None)
def element_expected(code, scale):
    value = fp32_value(code << 16)
    negative = bool(code & 0x8000)
    quotient = nearest_binary(value / scale, negative_zero=negative)
    clamped_value = max(Fraction(-6), min(Fraction(6), fp32_value(quotient)))
    clamped = nearest_binary(clamped_value, negative_zero=negative)
    encoded = nearest_small(clamped_value, 'e2')
    if not clamped_value or (encoded & 7) == 0:
        encoded = (encoded & 7) | (8 if negative else 0)
    magnitude = E2_VALUES[encoded & 7]
    product = (-magnitude if encoded & 8 else magnitude) * scale
    product_bits = nearest_binary(product, negative_zero=negative)
    if (product_bits & 0x7F800000) == 0x7F800000:
        rebuilt = (product_bits >> 16) & 0xFFFF
    else:
        rebuilt = nearest_binary(fp32_value(product_bits), 7,
                                 negative_zero=bool(product_bits >> 31))
    return quotient, clamped, encoded, rebuilt


def expected_row(row, profile):
    group = 16 if profile == 'main_kv' else 32
    packed, scales, maxima, bounded, before = [], [], [], [], []
    quotients, clamped, rebuilt = [], [], []
    for offset in range(0, len(row), group):
        part = row[offset:offset + group]
        amax = max(code & 0x7FFF for code in part)
        a, b, t, code, scale = scale_expected(amax, profile)
        maxima.append(a)
        bounded.append(b)
        before.append(t)
        scales.append(code)
        nibbles = []
        for value in part:
            quotient, clamp, nibble, output = element_expected(value, scale)
            quotients.append(quotient)
            clamped.append(clamp)
            nibbles.append(nibble)
            rebuilt.append(output)
        packed.extend(nibbles[index] + 16 * nibbles[index + 1] for index in range(0, group, 2))
    return dict(packed=tuple(packed), scales=tuple(scales), amax_bits=tuple(maxima),
                bounded_amax_bits=tuple(bounded), scale_input_bits=tuple(before),
                quotient_bits=tuple(quotients), clamped_bits=tuple(clamped)), tuple(rebuilt)


def compare(row, profile, *, reconstruct=False):
    expected, rebuilt = expected_row(row, profile)
    equal(quant.fp4_act_quant(row, profile), (expected['packed'], expected['scales']))
    trace = quant.trace_fp4_act_quant(row, profile)
    for field in fields(trace):
        equal(getattr(trace, field.name), expected[field.name])
    if reconstruct:
        decoder = dequantize_main_kv if profile == 'main_kv' else dequantize_index_k
        data = Tensor(trace.packed, (len(row) // 2,))
        scales = Tensor(trace.scales, (len(trace.scales),))
        equal(decoder(data, scales, output='bf16').data, rebuilt)
    return trace


class NumericTests(unittest.TestCase):
    def test_all_legal_absmax_scale_and_signed_endpoints(self):
        for profile, upper, group in (('main_kv', 0x4528, 16), ('index_qk', 0x7F7F, 32)):
            for start in range(0, upper + 1, 128):
                row = []
                for amplitude in range(start, min(start + 128, upper + 1)):
                    row.extend((amplitude, amplitude | 0x8000) + (0, 0x8000) * ((group - 2) // 2))
                compare(row, profile)

    def test_all_legal_bf16_codes_at_large_scale(self):
        for profile, upper, anchor, group in (('main_kv', 0x4528, 0x4528, 16),
                                              ('index_qk', 0x7F7F, 0x7F7F, 32)):
            codes = [magnitude | sign for sign in (0, 0x8000) for magnitude in range(upper + 1)]
            for start in range(0, len(codes), (group - 1) * 128):
                row = []
                chunk = codes[start:start + (group - 1) * 128]
                for offset in range(0, len(chunk), group - 1):
                    values = chunk[offset:offset + group - 1]
                    row.extend([anchor] + values + [0] * (group - 1 - len(values)))
                compare(row, profile)

    def test_main_scale_down_rounding_clamp(self):
        trace = compare([0x3C41, 0xBC41] + [0] * 14, 'main_kv', reconstruct=True)
        equal(trace.scales, (1,))
        equal(trace.quotient_bits[:2], (0x40C10000, 0xC0C10000))
        equal(trace.clamped_bits[:2], (0x40C00000, 0xC0C00000))
        equal(trace.packed[0], 0xF7)

    def test_scale_floors_and_nonzero_low_groups(self):
        for profile, group, amplitudes in (
                ('main_kv', 16, (0, 1, 0x3C3F, 0x3C40, 0x3C41, 0x3C42)),
                ('index_qk', 32, (0, 1, 0x01BF, 0x01C0, 0x01C1, 0x01C2))):
            for amplitude in amplitudes:
                compare([amplitude, amplitude | 0x8000] * (group // 2), profile, reconstruct=True)
        equal(quant.fp4_act_quant([0x3C00] * 16, 'main_kv')[0], (0x66,) * 8)
        equal(quant.fp4_act_quant([0x0180] * 32, 'index_qk')[0], (0x66,) * 16)

    def test_source_division_and_reciprocal_stages(self):
        trace = compare([0x3C42] * 16, 'main_kv')
        equal(trace.scale_input_bits, (0x3B015555,))
        trace = compare([0x01C2] * 32, 'index_qk')
        equal(trace.scale_input_bits, (0x00815556,))

    def test_e2m1_midpoints_and_neighbors(self):
        midpoints = ((Fraction(1, 4), 0, 0), (Fraction(3, 4), 2, 1),
                     (Fraction(5, 4), 2, 2), (Fraction(7, 4), 4, 3),
                     (Fraction(5, 2), 4, 4), (Fraction(7, 2), 6, 5),
                     (Fraction(5), 6, 6))
        for profile, group in (('main_kv', 16), ('index_qk', 32)):
            for midpoint, at, lower in midpoints:
                center = nearest_binary(midpoint, 7)
                row = [0x40C0, center - 1, center, center + 1,
                       (center - 1) | 0x8000, center | 0x8000, (center + 1) | 0x8000]
                trace = compare(row + [0] * (group - len(row)), profile, reconstruct=True)
                nibbles = tuple(nibble for byte in trace.packed for nibble in (byte & 15, byte >> 4))
                equal(nibbles[1:4], (lower, at, lower + 1))

    def test_signed_zero_and_fp32_underflow(self):
        for profile, group in (('main_kv', 16), ('index_qk', 32)):
            compare([0, 0x8000, 1, 0x8001] + [0] * (group - 4), profile, reconstruct=True)
        trace = compare([0x7F7F, 1, 0x8001, 0x8000] + [0] * 28, 'index_qk', reconstruct=True)
        equal(trace.quotient_bits[1:4], (0, 0x80000000, 0x80000000))
        equal(trace.packed[1], 0x88)

    def test_index_reconstruction_infinity_boundary(self):
        for amplitude in (0x7F5F, 0x7F60, 0x7F7F):
            compare([amplitude, amplitude | 0x8000] + [0] * 30, 'index_qk', reconstruct=True)
        expected, rebuilt = expected_row([0x7F60, 0xFF60] + [0] * 30, 'index_qk')
        equal(rebuilt[:2], (0x7F80, 0xFF80))
        equal(expected['scales'], (0xFD,))

    def test_multiple_groups_packing_and_chunk_invariance(self):
        for profile, group in (('main_kv', 16), ('index_qk', 32)):
            blocks = []
            for anchor in (0x3C41, 0x3F80, 0x40C0, 0x4528):
                values = [0, 0x8000, 1, 0x8001, 0x3F00, 0xBF00, 0x3F80, 0xBF80]
                blocks.append([anchor] + values + [0] * (group - len(values) - 1))
            row = sum(blocks, [])
            trace = compare(row, profile, reconstruct=True)
            separate = [quant.fp4_act_quant(block, profile) for block in blocks]
            equal(trace.packed, sum((part[0] for part in separate), ()))
            equal(trace.scales, sum((part[1] for part in separate), ()))

    def test_every_generated_scale_reconstruction(self):
        for profile, upper in (('main_kv', 0x4528), ('index_qk', 0x7F7F)):
            group = 16 if profile == 'main_kv' else 32
            representatives = {}
            for amplitude in range(upper + 1):
                scale_code = scale_expected(amplitude, profile)[3]
                representatives.setdefault(scale_code, amplitude)
            row = []
            for amplitude in representatives.values():
                row.extend([amplitude, amplitude | 0x8000, 0, 0x8000, 1, 0x8001] + [0] * (group - 6))
            compare(row, profile, reconstruct=True)
            equal(set(representatives), set(range(1, 0x7F if profile == 'main_kv' else 0xFE)))

    def test_numeric_import_boundary(self):
        tree = ast.parse((ROOT / 'ref/fp4_act_quant.py').read_text())
        imports = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        equal(imports, {'collections.abc', 'dataclasses'})
        equal([node for node in ast.walk(tree) if isinstance(node, ast.Import)], [])
        equal([node.value for node in ast.walk(tree)
               if isinstance(node, ast.Constant) and isinstance(node.value, float)], [])
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        equal(names & {'float', 'decode_bf16', 'fp32_from_bits', 'struct', 'ctypes'}, set())


class SensitivityTests(unittest.TestCase):
    def detected(self, row, profile, helper, replacement):
        compare(row, profile)
        with patch.object(quant, helper, replacement):
            with self.assertRaises(NumericMismatch):
                compare(row, profile)

    def test_scale_configuration_swap(self):
        original = quant._group_scale
        self.detected([0x40C0] * 16, 'main_kv', '_group_scale',
                      lambda group, profile: original(group, 'index_qk'))

    def test_group_shared_scale(self):
        original = quant._group_scale
        cached = original((0x40C0,) * 16, 'main_kv')
        self.detected([0x40C0] * 16 + [0x3F80] * 16, 'main_kv', '_group_scale',
                      lambda group, profile: cached)

    def test_source_scale_input_reciprocal_replacement(self):
        original = quant._group_scale
        def wrong(group, profile):
            a, b, t, code, scale = original(group, profile)
            significand, exponent = quant._finite_parts(b)
            inverse, inverse_exponent = quant._finite_parts(quant._SIXTH)
            t = quant._ratio_bits(0, significand * inverse, 1, exponent + inverse_exponent)
            code = quant._encode_e4m3fn(t)
            return a, b, t, code, quant._scale_bits(code, profile)
        self.detected([0x3C42] * 16, 'main_kv', '_group_scale', wrong)

    def test_e4_scale_tie_away(self):
        original = quant._encode_e4m3fn
        def wrong(bits):
            return 0x7D if bits == 0x43D80000 else original(bits)
        self.detected([0x4522] * 16, 'main_kv', '_encode_e4m3fn', wrong)

    def test_e2_tie_away(self):
        original = quant._encode_e2m1
        self.detected([0x40C0, 0x3E80] + [0] * 14, 'main_kv', '_encode_e2m1',
                      lambda bits: 1 if bits == 0x3E800000 else original(bits))

    def test_zero_sign_erasure(self):
        original = quant._encode_e2m1
        def wrong(bits):
            encoded = original(bits)
            return 0 if encoded == 8 else encoded
        self.detected([0x40C0, 0x8000] + [0] * 14, 'main_kv', '_encode_e2m1', wrong)

    def test_quotient_subnormal_flushing(self):
        original = quant._quotient_bits
        def wrong(code, scale):
            bits = original(code, scale)
            return bits & 0x80000000 if (bits & 0x7F800000) == 0 else bits
        self.detected([0x40C0, 1] + [0] * 30, 'index_qk', '_quotient_bits', wrong)

    def test_low_amplitude_floor_removed(self):
        self.detected([0x3C00] * 16, 'main_kv', '_MAIN_FLOOR', 0)

    def test_packed_nibble_swap(self):
        original = quant._evaluate
        def wrong(row, profile, *, observe):
            result = original(row, profile, observe=observe)
            packed = result.packed if observe else result[0]
            swapped = tuple((byte >> 4) | ((byte & 15) << 4) for byte in packed)
            return replace(result, packed=swapped) if observe else (swapped, result[1])
        self.detected([0x40C0, 0] + [0] * 14, 'main_kv', '_evaluate', wrong)

    def test_clamp_stage_omission(self):
        self.detected([0x3C41] * 16, 'main_kv', '_clamp_bits', lambda bits: bits)


class DriverTests(unittest.TestCase):
    def test_error_skip_and_no_match_fail_closed(self):
        for mode, expected in (('error', 1), ('skip', 1), ('no-match', 2)):
            selector = ['--case', 'P0048-no-such-case'] if mode == 'no-match' else ['--driver-probe', mode]
            command = [sys.executable, str(Path(__file__).resolve()), *selector]
            process = subprocess.run(command, cwd='/tmp', text=True, capture_output=True, timeout=30)
            equal(process.returncode, expected)


class StrictResult(unittest.TextTestResult):
    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.addFailure(test, (AssertionError, AssertionError('skip is not accepted'), None))


class Probe(unittest.TestCase):
    mode = None
    def test_probe(self):
        if self.mode == 'error':
            raise RuntimeError('P0048 intentional driver error')
        self.skipTest('P0048 intentional driver skip')


def all_cases():
    import fp4_act_quant_contract as contract
    loader = unittest.TestLoader()
    for cls in (NumericTests, SensitivityTests, contract.ContractTests,
                contract.EnvironmentTests, DriverTests):
        yield from loader.loadTestsFromTestCase(cls)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--suite', choices=('all', 'numeric', 'sensitivity', 'contract', 'environment'), default='all')
    parser.add_argument('--driver-probe', choices=('error', 'skip', 'no-match'), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.driver_probe:
        if args.driver_probe == 'no-match':
            return 2
        Probe.mode = args.driver_probe
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Probe)
    else:
        wanted = {'numeric': 'NumericTests', 'sensitivity': 'SensitivityTests',
                  'contract': 'ContractTests', 'environment': 'EnvironmentTests'}
        cases = [case for case in all_cases()
                 if (args.suite == 'all' or case.__class__.__name__ == wanted[args.suite])
                 and (not args.case or any(pattern in case.id() for pattern in args.case))]
        if not cases:
            parser.error('no matching P0048 tests')
        suite = unittest.TestSuite(cases)
    result = unittest.TextTestRunner(verbosity=2, resultclass=StrictResult).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == '__main__':
    raise SystemExit(main())
