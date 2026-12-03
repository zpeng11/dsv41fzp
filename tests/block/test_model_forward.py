#!/usr/bin/env python3
"""P0078 Python acceptance for the complete single-token model forward.

The wiring suite replaces the two accepted group cores and model_io with
recorded fakes: it checks only the model-owned order, seams and continuity.
The parity suite builds the union synthetic checkpoint once, evaluates
ref/model_forward.py once for two different tokens, and replays that result
against every --exe.  The two-step chain is a golden case.
"""

import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "tools", ROOT / "tests" / "quant",
               ROOT / "tests" / "core", ROOT / "tests" / "attn",
               ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import model_forward_test_support as support  # noqa: E402
import ref_cache  # noqa: E402
from tools import ckpt_lib  # noqa: E402

from ref import model_forward as impl  # noqa: E402

EXES = ()
NO_REF_CACHE = False


def _encoder_output(row, pre, position):
    state = SimpleNamespace(
        full=[SimpleNamespace(next_position=position + 1)])
    return SimpleNamespace(
        state=state, residual_bf16=row, next_pre_bits=pre)


def _decoder_output(row, pre, position):
    state = SimpleNamespace(
        full=SimpleNamespace(next_position=position + 1))
    return SimpleNamespace(
        state=state, residual_bf16=row, next_pre_bits=pre)


def _finished(collapsed, normalized, logits, greedy):
    return SimpleNamespace(
        collapsed_bf16=collapsed, normalized_bf16=normalized,
        logits_bits=logits, greedy_token=greedy)


def _params():
    return impl.ModelParams(
        encoder=object(), decoder=object(),
        embedding_bf16=tuple(0x3F80 + index for index in range(16)),
        norm_bf16=tuple(0x3F80 + 100 + index for index in range(4)),
        head_bf16=tuple(0x3F80 + 200 + index
                        for index in range(support.VOCABULARY * 4)),
    )


class WiringTests(unittest.TestCase):
    def test_two_step_sentinels_and_model_seams(self):
        shape = support.model_shape()
        params = _params()
        dim = shape.encoder.attention[0]
        rows = (
            tuple(0x3F80 + index for index in range(dim)),
            tuple(0x3F90 + index for index in range(dim)),
        )
        engram = (object(), object())
        enc_outputs = (
            _encoder_output((0x4000,) * 8, (0x3F000000,) * 4, 0),
            _encoder_output((0x4100,) * 8, (0x3F100000,) * 4, 1),
        )
        dec_outputs = (
            _decoder_output((0x4200,) * 8, (0x3F200000,) * 4, 0),
            _decoder_output((0x4300,) * 8, (0x3F300000,) * 4, 1),
        )
        finished = (
            _finished((0x4400,) * 4, (0x4500,) * 4, (0x4600,) * 5, 2),
            _finished((0x4700,) * 4, (0x4800,) * 4, (0x4900,) * 5, 3),
        )
        state = impl.initial_state(shape)
        with mock.patch.object(
                impl.model_io, "embed", side_effect=rows) as embed, \
                mock.patch.object(
                    impl.encoder_group, "_evaluate",
                    side_effect=enc_outputs) as encoder, \
                mock.patch.object(
                    impl.decoder_group, "_evaluate",
                    side_effect=dec_outputs) as decoder, \
                mock.patch.object(
                    impl.model_io, "finish", side_effect=finished) as finish:
            state, first = impl.advance(state, impl.ModelInput(
                support.TOKENS[0], engram[0], engram[1]), params, shape)
            state, second = impl.advance(state, impl.ModelInput(
                support.TOKENS[1], engram[1], engram[0]), params, shape)

        self.assertEqual(embed.call_args_list[0].args[0], support.TOKENS[0])
        self.assertEqual(embed.call_args_list[1].args[0], support.TOKENS[1])
        for call in embed.call_args_list:
            self.assertEqual(
                call.kwargs, {"dim": dim,
                              "vocabulary": shape.vocabulary})

        first_encoder = encoder.call_args_list[0]
        self.assertEqual(first_encoder.args[0], rows[0] * support.H)
        self.assertEqual(first_encoder.args[1], (0x3F800000, 0, 0, 0))
        self.assertEqual(first_encoder.args[2], 0)
        self.assertEqual(first_encoder.args[4], params.encoder)
        self.assertEqual(first_encoder.args[5].layer1, engram[0])
        self.assertEqual(first_encoder.args[5].layer14, engram[1])
        self.assertFalse(first_encoder.kwargs["observe"])
        self.assertEqual(first_encoder.kwargs["shape"],
                         shape.encoder.attention)
        self.assertEqual(first_encoder.kwargs["swa_shape"], shape.encoder.swa)
        self.assertEqual(first_encoder.kwargs["ffn_shape"], shape.encoder.ffn)

        first_decoder = decoder.call_args_list[0]
        self.assertEqual(first_decoder.args[0], (0x4000,) * 8)
        self.assertEqual(first_decoder.args[1], (0x3F000000,) * 4)
        self.assertEqual(first_decoder.args[2], 0)
        self.assertEqual(first_decoder.args[4], params.decoder)
        self.assertFalse(first_decoder.kwargs["observe"])
        self.assertEqual(first_decoder.kwargs["shape"], shape.decoder)
        self.assertEqual(first_decoder.kwargs["ffn_shape"], shape.encoder.ffn)

        first_finish = finish.call_args_list[0]
        self.assertEqual(first_finish.args[0], (0x4200,) * 8)
        self.assertEqual(first_finish.args[1], (0x3F200000,) * 4)
        self.assertEqual(first_finish.args[2], params.norm_bf16)
        self.assertEqual(first_finish.args[3], params.head_bf16)
        self.assertEqual(first_finish.kwargs,
                         {"dim": shape.decoder[0],
                          "vocabulary": shape.vocabulary})

        self.assertEqual(first.result.logits_bits, (0x4600,) * 5)
        self.assertEqual(first.result.greedy_token, 2)
        self.assertEqual(first.observation.embedding_bf16, rows[0])
        self.assertEqual(first.observation.initial_pre_bits,
                         (0x3F800000, 0, 0, 0))
        self.assertEqual(first.observation.encoder_residual_bf16,
                         (0x4000,) * 8)
        self.assertEqual(first.observation.encoder_pre_bits,
                         (0x3F000000,) * 4)
        self.assertEqual(first.observation.decoder_residual_bf16,
                         (0x4200,) * 8)
        self.assertEqual(first.observation.decoder_pre_bits,
                         (0x3F200000,) * 4)
        self.assertEqual(first.observation.collapsed_bf16, (0x4400,) * 4)
        self.assertEqual(first.observation.normalized_bf16, (0x4500,) * 4)
        self.assertEqual(first.observation.encoder_position, 1)
        self.assertEqual(first.observation.decoder_position, 1)
        self.assertTrue(first.observation.encoder_valid)
        self.assertTrue(first.observation.decoder_valid)

        second_encoder = encoder.call_args_list[1]
        self.assertEqual(second_encoder.args[0], rows[1] * support.H)
        self.assertEqual(second_encoder.args[1], (0x3F800000, 0, 0, 0))
        self.assertEqual(second_encoder.args[2], 1)
        self.assertIs(second_encoder.args[3], enc_outputs[0].state)
        second_decoder = decoder.call_args_list[1]
        self.assertEqual(second_decoder.args[0], (0x4100,) * 8)
        self.assertEqual(second_decoder.args[1], (0x3F100000,) * 4)
        self.assertEqual(second_decoder.args[2], 1)
        self.assertIs(second_decoder.args[3], dec_outputs[0].state)
        self.assertEqual(second.result.greedy_token, 3)
        self.assertEqual(state.position, 2)
        self.assertIs(state.encoder, enc_outputs[1].state)
        self.assertIs(state.decoder, dec_outputs[1].state)

    def test_real_model_io_endpoints_are_wired(self):
        shape = support.model_shape()
        dim = shape.decoder[0]
        vocab = shape.vocabulary
        one = 0x3F80
        params = impl.ModelParams(
            encoder=object(), decoder=object(),
            embedding_bf16=(one,) * (vocab * dim),
            norm_bf16=(one,) * dim,
            head_bf16=(one,) * (vocab * dim),
        )
        residual = (one,) * (support.H * dim)
        pre = (0x3F800000, 0, 0, 0)
        state = impl.initial_state(shape)
        with mock.patch.object(
                impl.encoder_group, "_evaluate",
                return_value=_encoder_output(residual, pre, 0)), \
                mock.patch.object(
                    impl.decoder_group, "_evaluate",
                    return_value=_decoder_output(residual, pre, 0)):
            state, trace = impl.advance(state, impl.ModelInput(
                support.TOKENS[0], object(), object()), params, shape)
        self.assertEqual(trace.observation.embedding_bf16, (one,) * dim)
        self.assertEqual(trace.observation.collapsed_bf16, (one,) * dim)
        self.assertEqual(trace.observation.normalized_bf16, (one,) * dim)
        self.assertEqual(len(trace.result.logits_bits), vocab)
        self.assertEqual(trace.result.logits_bits, (0x42000000,) * vocab)
        self.assertEqual(trace.result.greedy_token, 0)
        self.assertEqual(state.position, 1)


class ParityTests(unittest.TestCase):
    def test_two_step_parity(self):
        with tempfile.TemporaryDirectory(prefix="model-forward-parity-") as root:
            work = Path(root)
            tensors, converted, paths = support.prepare(work)
            params = support.build_params(tensors, converted)
            rows = support.step_material(tensors)
            def oracle():
                _, traces = support.run_reference(params, rows)
                return support.expected_fields(traces)

            expected = ref_cache.reference(
                "model-forward", work / "ckpt",
                {"layout": support.model_layout(), "shape": support.SHAPE,
                 "vocabulary": support.VOCABULARY, "tokens": support.TOKENS,
                 "steps": support.STEPS}, oracle, disabled=NO_REF_CACHE)
            self.assertEqual(len(expected), support.STEPS)
            traces = [SimpleNamespace(observation=SimpleNamespace(**fields))
                      for fields in expected]
            checks = support.discriminability(traces, params)
            for step, check in enumerate(checks):
                with self.subTest(step=step):
                    self.assertFalse(check["encoder_pre_is_onehot"])
                    self.assertTrue(
                        check["encoder_normalized_differs"],
                        "decoder input is indistinguishable from one-hot pre")
                    self.assertFalse(check["final_pre_is_onehot"])
                    self.assertTrue(
                        check["final_collapsed_differs"],
                        "final pre is indistinguishable from one-hot")
                    self.assertTrue(
                        check["observation_collapsed_matches_pre"])
                    self.assertTrue(
                        check["observation_normalized_differs_from_onehot"])

            descriptor = work / "model.descriptor"
            inputs = work / "model.inputs"
            support.write_descriptor(descriptor, tensors, paths)
            support.write_inputs(inputs, rows)

            d = support.SHAPE[0]
            embedding = tensors["model.embed.weight"].codes()
            self.assertEqual(
                (tuple(traces[0].observation.embedding_bf16),
                 tuple(traces[1].observation.embedding_bf16)),
                (embedding[support.TOKENS[0] * d:(support.TOKENS[0] + 1) * d],
                 embedding[support.TOKENS[1] * d:(support.TOKENS[1] + 1) * d]))
            self.assertNotEqual(support.TOKENS[0], support.TOKENS[1])

            for exe in EXES:
                text = ckpt_lib.execute(str(exe), [
                    "run-model", "--descriptor", str(descriptor),
                    "--inputs", str(inputs)])
                self.assertGreater(_compare(text, expected), 0, exe)


def _head():
    d, r, a, l, g, o, h, i, ffn_i, ffn_e, c, j = support.SHAPE
    return (f"{support.PROTOCOL} response op=run-model d={d} r={r} a={a} "
            f"l={l} g={g} o={o} h={h} i={i} ffn_i={ffn_i} ffn_e={ffn_e} "
            f"c={c} j={j} vocabulary={support.VOCABULARY} "
            f"steps={support.STEPS}")


def _compare(text, expected):
    lines = text.splitlines()
    if len(lines) != support.STEPS + 1 or lines[0] != _head():
        raise ckpt_lib.CheckFailure("protocol", "response header or line count")
    total = 0
    keys = set(support.FIELD_WIDTHS) | set(support.DECIMAL_FIELDS)
    for step, (line, want) in enumerate(zip(lines[1:], expected)):
        prefix, got = ckpt_lib.parse_fields(line)
        if prefix != f"{support.PROTOCOL} step {step}":
            raise ckpt_lib.CheckFailure("protocol", f"step {step} framing")
        if set(got) != keys:
            raise ckpt_lib.CheckFailure("protocol", f"step {step} field set")
        for name, width in support.FIELD_WIDTHS.items():
            total += ckpt_lib.compare(
                f"step {step}.{name}", want[name],
                ckpt_lib.parse_hex(got[name], width, name))
        for name in support.DECIMAL_FIELDS:
            if int(got[name]) != want[name]:
                raise ckpt_lib.CheckFailure(
                    "mismatch", f"step {step}.{name}: {got[name]} != {want[name]}")
    return total


SUITES = {
    "wiring": (WiringTests,),
    "parity": (ParityTests,),
}


def main(argv=None):
    global EXES, NO_REF_CACHE
    parser = argparse.ArgumentParser(
        description="P0078 complete model forward acceptance")
    parser.add_argument("--exe", type=Path, action="append", default=[],
                        help="model_forward_exec; repeat to share one reference")
    parser.add_argument("--suite", choices=tuple(SUITES), default="wiring")
    parser.add_argument("--case", action="append", default=[],
                        help="run only test names containing this substring")
    parser.add_argument("--no-ref-cache", action="store_true")
    arguments = parser.parse_args(argv)
    NO_REF_CACHE = arguments.no_ref_cache
    if arguments.suite == "parity" and not arguments.exe:
        parser.error("--suite parity requires at least one --exe")
    EXES = tuple(arguments.exe)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in SUITES[arguments.suite]:
        if arguments.case:
            for name in loader.getTestCaseNames(case):
                if any(token in name for token in arguments.case):
                    suite.addTest(case(name))
        else:
            suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and result.testsRun else 1


if __name__ == "__main__":
    sys.exit(main())
