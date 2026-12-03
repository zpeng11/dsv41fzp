#!/usr/bin/env python3
"""P0067 directed Python acceptance for the ratio-1 Reuse complete Block.

Numeric truth comes only from tests/block/ratio1_reuse_block_expected.py, which
joins the accepted P0066 Reuse sublayer and P0037 FFN expectations at the two
Block seams. ref/ratio1_reuse_block is never used as its own oracle.

Entry points:
    python3 tests/block/test_ratio1_reuse_block.py
    python3 tests/block/test_ratio1_reuse_block.py --suite reference
    python3 tests/block/test_ratio1_reuse_block.py --case <name substring>
"""

import argparse
import dataclasses
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn", ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ratio1_reuse_block_test_support as support  # noqa: E402
from ref import ratio1_reuse_block as impl  # noqa: E402

MODEL_SHAPE = support.MODEL_SHAPE
SHAPE = support.SHAPE
FFN_SHAPE = support.FFN_SHAPE
H = support.H
D = SHAPE[0]
HEAD_DIM = SHAPE[3]
WINDOW = support.WINDOW
INF16, NAN16 = support.INF16, support.NAN16
INF32, NAN32 = support.INF32, support.NAN32


def _is_finite_bf16(values):
    return all((value & 0x7F80) != 0x7F80 for value in values)


def _is_finite_fp32(values):
    return all((value & 0x7F800000) < 0x7F800000 for value in values)


class CombinationTests(unittest.TestCase):
    def test_five_step_small_chain_nondefault_pre_and_state_progress(self):
        committed = support.empty_state()
        for position in range(5):
            with self.subTest(position=position):
                incoming = support.INITIAL if position == 0 else support.INCOMING
                args = list(support.fixture(position))
                args[1] = incoming
                args[3] = committed
                args = tuple(args)
                wanted = support.expected_step(*args)
                ordinary = support.run(*args)
                support.assert_output(self, ordinary, wanted)
                if position:
                    self.assertNotEqual(tuple(incoming), wanted["next_pre_bits"])
                else:
                    self.assertEqual(tuple(incoming), support.INITIAL)
                self.assertEqual(ordinary.state.next_position, position + 1)
                self.assertEqual(
                    ordinary.state.swa_bf16[:len(committed.swa_bf16)],
                    tuple(committed.swa_bf16),
                )
                self.assertEqual(
                    len(ordinary.state.swa_bf16),
                    min(position + 1, WINDOW - 1) * HEAD_DIM,
                )
                self.assertTrue(_is_finite_bf16(ordinary.residual_bf16))
                self.assertTrue(_is_finite_fp32(ordinary.next_pre_bits))
                if position == 3:
                    traced = support.run(*args, observe=True)
                    support.assert_trace(self, traced, wanted)
                    self.assertEqual(traced.output, ordinary)
                committed = ordinary.state

    def test_ordinary_and_trace_share_one_core_and_two_sublayers(self):
        args, wanted = support.baseline(3)
        calls = {"attention": 0, "ffn": 0}
        real_attention = impl.attention_sublayer._run
        real_ffn = impl.ffn_sublayer.ffn

        def attention_core(*arguments, **options):
            calls["attention"] += 1
            self.assertFalse(options.get("trace", False))
            return real_attention(*arguments, **options)

        def ffn_core(*arguments, **options):
            calls["ffn"] += 1
            return real_ffn(*arguments, **options)

        with patch.object(impl.attention_sublayer, "_run",
                          side_effect=attention_core), \
                patch.object(impl.ffn_sublayer, "ffn", side_effect=ffn_core), \
                patch.object(
                    impl.attention_sublayer,
                    "trace_ratio1_reuse_attention_sublayer_step",
                    side_effect=AssertionError("attention trace entered")), \
                patch.object(impl.ffn_sublayer, "trace_ffn",
                             side_effect=AssertionError("ffn trace entered")):
            ordinary = support.run(*args)
            traced = support.run(*args, observe=True)
        support.assert_output(self, ordinary, wanted)
        support.assert_trace(self, traced, wanted)
        self.assertEqual(traced.output, ordinary)
        self.assertEqual(calls, {"attention": 2, "ffn": 2})
        self.assertEqual(traced.attention_residual_bf16,
                         wanted["attention_residual_bf16"])
        self.assertEqual(traced.attention_pre_bits,
                         wanted["attention_pre_bits"])
        self.assertNotEqual(traced.attention_residual_bf16, tuple(args[0]))
        self.assertNotEqual(traced.attention_pre_bits, tuple(args[1]))
        self.assertNotEqual(traced.output.next_pre_bits,
                            traced.attention_pre_bits)
        direct = support.ffn_output(
            traced.attention_residual_bf16, traced.attention_pre_bits, args[6],
        )
        self.assertEqual(traced.output.residual_bf16, direct["output_bf16"])
        self.assertEqual(traced.output.next_pre_bits, direct["next_pre_bits"])

    def test_attention_receives_explicit_materials(self):
        args, wanted = support.baseline(3)
        captured = {}
        real = impl.attention_sublayer._run

        def spy(residual, incoming, position, state, shared, selection,
                params_value, **options):
            captured["residual"] = tuple(residual)
            captured["incoming"] = tuple(incoming)
            captured["position"] = position
            captured["state"] = state
            captured["shared"] = shared
            captured["selection"] = selection
            captured["params"] = params_value
            captured["options"] = options
            return real(residual, incoming, position, state, shared, selection,
                        params_value, **options)

        with patch.object(impl.attention_sublayer, "_run", side_effect=spy):
            actual = support.run(*args)
        support.assert_output(self, actual, wanted)
        self.assertEqual(captured["residual"], tuple(args[0]))
        self.assertEqual(captured["incoming"], tuple(args[1]))
        self.assertEqual(captured["position"], args[2])
        self.assertEqual(captured["state"], args[3])
        self.assertIsInstance(captured["shared"], type(args[4]))
        self.assertEqual(captured["selection"], args[5])
        self.assertEqual(captured["params"], args[6].attention)
        self.assertFalse(captured["options"].get("trace", False))


class WiringSensitivityTests(unittest.TestCase):
    def test_wrong_ffn_seam_completes_and_differs(self):
        args, wanted = support.baseline(3)
        correct = support.result(3)
        cases = (
            ("block-residual", args[0], wanted["attention_pre_bits"]),
            ("wrong-pre", wanted["attention_residual_bf16"], support.INITIAL),
        )
        real = impl.ffn_sublayer.ffn
        for label, residual, pre in cases:
            with self.subTest(wiring=label):
                def faulty(_residual, _pre, *rest, **options):
                    return real(residual, pre, *rest, **options)

                with patch.object(impl.ffn_sublayer, "ffn",
                                  side_effect=faulty):
                    actual = support.run(*args)
                wrong = support.ffn_output(residual, pre, args[6])
                wrong_wanted = dict(wanted)
                wrong_wanted["residual_bf16"] = wrong["output_bf16"]
                wrong_wanted["next_pre_bits"] = wrong["next_pre_bits"]
                support.assert_output(self, actual, wrong_wanted)
                self.assertNotEqual(
                    (actual.residual_bf16, actual.next_pre_bits),
                    (correct.residual_bf16, correct.next_pre_bits),
                )

    def test_wrong_attention_pre_completes_and_differs(self):
        args, wanted = support.baseline(3)
        correct = support.result(3)
        wrong_incoming = tuple(reversed(tuple(args[1])))
        real = impl.attention_sublayer._run

        def faulty(residual, incoming, position, state, shared, selection,
                   params_value, **options):
            return real(residual, wrong_incoming, position, state, shared,
                        selection, params_value, **options)

        with patch.object(impl.attention_sublayer, "_run", side_effect=faulty):
            actual = support.run(*args)
        wrong_wanted = support.expected_step(
            args[0], wrong_incoming, args[2], args[3], args[4], args[5],
            args[6],
        )
        support.assert_output(self, actual, wrong_wanted)
        self.assertNotEqual(
            (actual.residual_bf16, actual.next_pre_bits,
             actual.current_kv_bf16),
            (correct.residual_bf16, correct.next_pre_bits,
             correct.current_kv_bf16),
        )
        self.assertNotEqual(tuple(args[1]), wrong_wanted["attention_pre_bits"])


class ContractTests(unittest.TestCase):
    def test_output_has_no_selection_and_is_frozen(self):
        args, wanted = support.baseline(3)
        actual = support.run(*args)
        support.assert_output(self, actual, wanted)
        names = tuple(field.name for field in dataclasses.fields(actual))
        self.assertEqual(names, support.OUTPUT_FIELDS)
        self.assertNotIn("selection", names)
        self.assertNotIn("candidate_blocks", names)
        traced = support.run(*args, observe=True)
        support.assert_trace(self, traced, wanted)
        self.assertEqual(
            tuple(field.name for field in dataclasses.fields(traced)),
            support.TRACE_FIELDS,
        )

    def test_ffn_metadata_is_checked_before_attention_evaluation(self):
        args, _ = support.baseline(3)
        bad = dataclasses.replace(
            args[6], ffn=dataclasses.replace(
                args[6].ffn, experts=tuple(args[6].ffn.experts[:-1]),
            ),
        )
        with patch.object(impl.attention_sublayer, "_run",
                          side_effect=support.PrematureEvaluation(
                              "attention ran before FFN metadata")):
            with self.assertRaises(ValueError):
                support.run(args[0], args[1], args[2], args[3], args[4],
                            args[5], bad)

    def test_ffn_metadata_rejects_before_residual_payload_read(self):
        args, _ = support.baseline(3)
        bad = dataclasses.replace(
            args[6], ffn=dataclasses.replace(
                args[6].ffn, experts=tuple(args[6].ffn.experts[:-1]),
            ),
        )
        exploding = support.ExplodingPayload(len(args[0]))
        with self.assertRaises(ValueError):
            support.run(exploding, args[1], args[2], args[3], args[4],
                        args[5], bad)

    def test_ffn_failure_returns_no_partial_result(self):
        args, _ = support.baseline(3)
        state_before = (args[3].next_position, tuple(args[3].swa_bf16))
        residual_before = tuple(args[0])
        incoming_before = tuple(args[1])
        with patch.object(impl.ffn_sublayer, "ffn",
                          side_effect=RuntimeError("FFN failed")):
            with self.assertRaises(RuntimeError):
                support.run(*args)
        self.assertEqual(
            (args[3].next_position, tuple(args[3].swa_bf16)),
            state_before,
        )
        self.assertEqual(tuple(args[0]), residual_before)
        self.assertEqual(tuple(args[1]), incoming_before)

    def test_wrong_parameter_or_state_types_rejected(self):
        args, _ = support.baseline(3)
        cases = (
            ("params", dataclasses.replace(args[6], attention=None)),
            ("ffn", dataclasses.replace(args[6], ffn=None)),
            ("state", None),
            ("shared", None),
            ("selection", None),
        )
        for label, value in cases:
            with self.subTest(field=label):
                call = list(args)
                index = {"params": 6, "ffn": 6, "state": 3,
                         "shared": 4, "selection": 5}[label]
                call[index] = value
                with self.assertRaises((TypeError, ValueError)):
                    support.run(*call)

    def test_position_mismatch_rejected(self):
        args, _ = support.baseline(3)
        state = support.attention_support.STATE_TYPE(
            args[3].next_position + 1, tuple(args[3].swa_bf16),
        )
        with self.assertRaises(ValueError):
            support.run(args[0], args[1], args[2], state, args[4], args[5],
                        args[6])


def _selected_suite(cases):
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for test in loader.loadTestsFromModule(sys.modules[__name__]):
        for case in test:
            if not cases or any(part in case.id() for part in cases):
                suite.addTest(case)
    return suite


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("all", "reference"), default="all")
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args(argv)
    suite = _selected_suite(args.case)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.testsRun and result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
