#!/usr/bin/env python3
"""P0035 Single-Pass sublayer wiring acceptance (test-side orchestration only).

The wrapper follows MHC section 4: two controlled sublayers consume the hc_pre
fold plus RMSNorm, and the returned ffn_pre feeds the next block.  Expected
stages come from mhc_expected.py and never call the wrapper core or the tested
module entries; the controlled sublayers fail if their real input is not the
independently expected RMSNorm output.  No real attention/MoE entry is added.
"""

import argparse
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
sys.path.insert(0, str(ROOT / "tests" / "core"))

import mhc_expected as expected
import test_formats as fmt
from ref import mhc as impl

H = expected.H
ROWS = expected.ROWS
DEPTH = 4
WIDTH = H * DEPTH


def fp32(exact, negative_zero=False):
    return expected.fp32(exact, negative_zero)


def bf16(exact, negative_zero=False):
    return fmt.nearest_bf16_bits(fp32(exact, negative_zero))


def flat_fn(offset):
    return tuple(fp32(Fraction(((index + offset) % 7) - 3, 16)
                      + Fraction(((index * 3 + k) % 5) - 2, 32))
                 for index in range(ROWS) for k in range(WIDTH))


def base_values(offset):
    return tuple(fp32(Fraction(((index + offset) % 5) - 2, 4)) for index in range(ROWS))


SCALE = (fp32(Fraction(3, 2)), fp32(Fraction(1)), fp32(Fraction(-1)))


def block_fixture():
    hidden = tuple(bf16(Fraction((h + 1) * (d + 1) - 6, 8))
                   for h in range(H) for d in range(DEPTH))
    incoming = (fp32(Fraction(1)), fp32(Fraction(0)),
                fp32(Fraction(0)), fp32(Fraction(0)))
    attn_weight = tuple(bf16(Fraction(v)) for v in (1, Fraction(-1, 2), 2, Fraction(3, 2)))
    ffn_weight = tuple(bf16(Fraction(v)) for v in (Fraction(1, 2), -2, 1, -1))
    return hidden, incoming, attn_weight, ffn_weight


class SubLayer:
    """Controlled sublayer: records inputs, optionally verifies them, reverses."""

    def __init__(self, label):
        self.label = label
        self.inputs = []

    def strict(self, wanted):
        def run(bits):
            got = tuple(bits)
            self.inputs.append(got)
            if got != wanted:
                raise AssertionError(
                    f"{self.label} input is not the expected RMSNorm output: {got!r}")
            return tuple(reversed(got))
        return run

    def plain(self):
        def run(bits):
            got = tuple(bits)
            self.inputs.append(got)
            return tuple(reversed(got))
        return run


def transpose(comb):
    return tuple(comb[column * H + row] for row in range(H) for column in range(H))


def impl_block(hidden, incoming_pre, attn, ffn, attn_sub, ffn_sub,
               upstream="attn", residual="current", omit_residual=False,
               transpose_comb=False):
    residual_a = tuple(hidden)
    attn_pre, attn_post, attn_comb = impl.hc_mixes(
        residual_a, impl.HcParams(DEPTH, attn[0], attn[1], attn[2]))
    folded = impl.hc_pre(residual_a, incoming_pre)
    activated = attn_sub(impl.rms_norm(folded, attn[3]))
    hidden_attn = tuple(impl.hc_post(activated, residual_a, attn_post, attn_comb))

    residual_f = tuple(hidden_attn)
    ffn_pre, ffn_post, ffn_comb = impl.hc_mixes(
        residual_f, impl.HcParams(DEPTH, ffn[0], ffn[1], ffn[2]))
    upstream_pre = attn_pre if upstream == "attn" else ffn_pre
    folded_ffn = impl.hc_pre(residual_f, upstream_pre)
    activated_ffn = ffn_sub(impl.rms_norm(folded_ffn, ffn[3]))
    if residual == "stale":
        residual_ffn = residual_a
    else:
        residual_ffn = residual_f
    if omit_residual:
        residual_ffn = (bf16(Fraction(0)),) * WIDTH
    if transpose_comb:
        ffn_comb = transpose(ffn_comb)
    output = impl.hc_post(activated_ffn, residual_ffn, ffn_post, ffn_comb)
    return tuple(output), ffn_pre, residual_a


def expected_block(hidden, incoming_pre, attn, ffn, attn_sub, ffn_sub,
                   upstream="attn", residual="current", omit_residual=False,
                   transpose_comb=False):
    residual_a = tuple(hidden)
    attn_mixes = expected.expected_hc_mixes(residual_a, attn[0], attn[1], attn[2])
    attn_pre, attn_post, attn_comb = attn_mixes["output"]
    folded = expected.expected_hc_pre(residual_a, incoming_pre)["output"]
    rms_attn = expected.expected_rms_norm(folded, attn[3])["output"]
    activated = attn_sub(rms_attn)
    hidden_attn = expected.expected_hc_post(activated, residual_a,
                                            attn_post, attn_comb)["output"]

    residual_f = tuple(hidden_attn)
    ffn_mixes = expected.expected_hc_mixes(residual_f, ffn[0], ffn[1], ffn[2])
    ffn_pre, ffn_post, ffn_comb = ffn_mixes["output"]
    upstream_pre = attn_pre if upstream == "attn" else ffn_pre
    folded_ffn = expected.expected_hc_pre(residual_f, upstream_pre)["output"]
    rms_ffn = expected.expected_rms_norm(folded_ffn, ffn[3])["output"]
    activated_ffn = ffn_sub(rms_ffn)
    if residual == "stale":
        residual_ffn = residual_a
    else:
        residual_ffn = residual_f
    if omit_residual:
        residual_ffn = (bf16(Fraction(0)),) * WIDTH
    if transpose_comb:
        ffn_comb = transpose(ffn_comb)
    output = expected.expected_hc_post(activated_ffn, residual_ffn,
                                       ffn_post, ffn_comb)["output"]
    return tuple(output), ffn_pre, residual_a, rms_attn, rms_ffn


class WiringTests(unittest.TestCase):
    def test_single_pass_initial_one_hot_and_cross_layer_transfer(self):
        hidden, incoming, attn_w, ffn_w = block_fixture()
        attn = (flat_fn(0), SCALE, base_values(0), attn_w)
        ffn = (flat_fn(1), SCALE, base_values(2), ffn_w)
        dry = lambda label: SubLayer(label).plain()
        _, _, _, rms_attn, rms_ffn = expected_block(
            hidden, incoming, attn, ffn, dry("a1"), dry("f1"))

        attn_layer, ffn_layer = SubLayer("attn"), SubLayer("ffn")
        source = list(hidden)
        first, first_pre, residual_a = impl_block(
            source, incoming, attn, ffn,
            attn_layer.strict(rms_attn), ffn_layer.strict(rms_ffn))
        self.assertEqual(source, list(hidden), "wrapper mutated its input")
        self.assertEqual(residual_a, tuple(hidden))
        wanted, wanted_pre, _, _, _ = expected_block(
            hidden, incoming, attn, ffn,
            SubLayer("e1a").strict(rms_attn), SubLayer("e1f").strict(rms_ffn))
        self.assertEqual(first, wanted)
        self.assertEqual(first_pre, wanted_pre)
        self.assertNotEqual(first, tuple(hidden))
        self.assertEqual(attn_layer.inputs, [rms_attn])
        self.assertEqual(ffn_layer.inputs, [rms_ffn])

        _, _, _, rms_attn_2, rms_ffn_2 = expected_block(
            first, first_pre, attn, ffn, dry("a2"), dry("f2"))
        second, second_pre, _ = impl_block(
            first, first_pre, attn, ffn,
            attn_layer.strict(rms_attn_2), ffn_layer.strict(rms_ffn_2))
        wanted_second, wanted_second_pre, _, _, _ = expected_block(
            wanted, wanted_pre, attn, ffn,
            SubLayer("e2a").strict(rms_attn_2), SubLayer("e2f").strict(rms_ffn_2))
        self.assertEqual(second, wanted_second)
        self.assertEqual(second_pre, wanted_second_pre)
        self.assertEqual(attn_layer.inputs, [rms_attn, rms_attn_2])
        self.assertEqual(ffn_layer.inputs, [rms_ffn, rms_ffn_2])

    def test_nonuniform_matrices_and_frozen_parameters(self):
        hidden, incoming, attn_w, ffn_w = block_fixture()
        attn = (flat_fn(0), SCALE, base_values(1), attn_w)
        ffn = (flat_fn(3), SCALE, base_values(4), ffn_w)
        dry = lambda label: SubLayer(label).plain()
        _, _, _, rms_attn, rms_ffn = expected_block(
            hidden, incoming, attn, ffn, dry("a"), dry("f"))
        wanted, wanted_pre, _, _, _ = expected_block(
            hidden, incoming, attn, ffn,
            SubLayer("a").strict(rms_attn), SubLayer("f").strict(rms_ffn))
        got, got_pre, _ = impl_block(hidden, incoming, attn, ffn,
                                     SubLayer("a").plain(), SubLayer("f").plain())
        self.assertEqual(got, wanted)
        self.assertEqual(got_pre, wanted_pre)

        # HcParams snapshots its sources at construction; later caller mutation
        # cannot change a completed call.
        fn_list, scale_list, base_list = list(attn[0]), list(attn[1]), list(attn[2])
        descriptor = impl.HcParams(DEPTH, fn_list, scale_list, base_list)
        frozen_mixes = expected.expected_hc_mixes(hidden, tuple(fn_list),
                                                  tuple(scale_list),
                                                  tuple(base_list))
        fn_list[:] = [0] * len(fn_list)
        scale_list[:] = [0] * len(scale_list)
        base_list[:] = [0] * len(base_list)
        self.assertEqual(impl.hc_mixes(hidden, descriptor), frozen_mixes["output"])

    def test_minimal_attention_wrapper_differs_from_identity(self):
        hidden, incoming, attn_w, ffn_w = block_fixture()
        attn = (flat_fn(0), SCALE, base_values(0), attn_w)
        ffn = (flat_fn(1), SCALE, base_values(2), ffn_w)
        identity = (lambda bits: tuple(bits))
        reversed_sub = (lambda bits: tuple(reversed(bits)))
        plain_out, _, _ = impl_block(hidden, incoming, attn, ffn, identity, identity)
        reversed_out, _, _ = impl_block(hidden, incoming, attn, ffn,
                                        reversed_sub, reversed_sub)
        self.assertNotEqual(plain_out, reversed_out)


class WiringSensitivityTests(unittest.TestCase):
    def test_wrapper_variants_complete_with_numeric_differences(self):
        hidden, incoming, attn_w, ffn_w = block_fixture()
        attn = (flat_fn(0), SCALE, base_values(0), attn_w)
        ffn = (flat_fn(1), SCALE, base_values(2), ffn_w)
        plain = lambda: SubLayer("p").plain()
        correct, correct_pre, _ = impl_block(hidden, incoming, attn, ffn,
                                             plain(), plain())
        expected_correct, _, _, _, _ = expected_block(hidden, incoming, attn, ffn,
                                                      plain(), plain())
        self.assertEqual(correct, expected_correct)

        variants = (
            ("current-pre", dict(upstream="ffn")),
            ("stale-residual", dict(residual="stale")),
            ("omit-residual", dict(omit_residual=True)),
            ("comb-transpose", dict(transpose_comb=True)),
        )
        for label, options in variants:
            with self.subTest(variant=label):
                faulty, faulty_pre, _ = impl_block(hidden, incoming, attn, ffn,
                                                   plain(), plain(), **options)
                expected_faulty, _, _, _, _ = expected_block(hidden, incoming,
                                                             attn, ffn, plain(),
                                                             plain(), **options)
                self.assertEqual(faulty, expected_faulty)
                self.assertNotEqual(faulty, correct,
                                    f"{label} must complete with a numeric difference")


SUITES = {
    "all": (WiringTests, WiringSensitivityTests),
    "wiring": (WiringTests,),
    "sensitivity": (WiringSensitivityTests,),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main(argv=None):
    parser = argparse.ArgumentParser(description="P0035 mHC Single-Pass wiring acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args(argv)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(cls) for cls in SUITES[args.suite])
    if args.case:
        suite = unittest.TestSuite(test for test in iter_tests(suite)
                                   if any(token in test.id() for token in args.case))
    if suite.countTestCases() == 0:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    print("P0035 mHC Single-Pass wiring acceptance; standard library only", flush=True)
    sys.exit(main())
