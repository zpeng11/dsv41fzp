#!/usr/bin/env python3
"""P0077 Python acceptance for the fixed layer.0..19 encoder group.

Numeric truth is rebuilt only from already verified lower levels: the SWA and
layer.1 Block references (their expectation path is restricted to square head
dimensions, so the fixed heads=64/L=512 SWA layers use their accepted reference)
and the ratio-2 Full/Reuse Block reference.  ref/encoder_group.py is never used
as its own oracle.  Two real small chains cover empty history for five steps and
a private position-127 pre-fill for three steps across all twenty layers; the
actual per-layer residual/pre handoff, each Full layer's pending/main/index
history, the per-layer window and the layer.14 Engram output are checked.

Entry point:
    python3 tests/block/test_encoder_group.py
"""

import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn", ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import compressed_attention_runtime_expected as runtime_expected  # noqa: E402
import ratio2_block_test_support as support  # noqa: E402
from ref import encoder_group as impl  # noqa: E402
from ref import engram, layer1_block, ratio2_block, swa_block  # noqa: E402

SHAPE_FULL = support.SHAPE_FULL
SHAPE = support.SHAPE
SWA_SHAPE = support.SWA_SHAPE
FFN_SHAPE = support.FFN_SHAPE
ENGRAM_SHAPE = support.ENGRAM_SHAPE
ENGRAM14_SHAPE = support.ENGRAM14_SHAPE
SWA_HEAD_DIM = SWA_SHAPE[3]
RATIO_HEAD_DIM = SHAPE_FULL[3]
WINDOW = support.WINDOW

_LAYER_PLAN = (
    "swa", "engram",
    "full", "reuse", "reuse", "reuse", "reuse", "reuse",
    "full", "reuse", "reuse", "reuse", "reuse", "reuse",
    "engram-full", "reuse", "reuse", "reuse", "reuse", "reuse",
)


def _layer1_params(params, rows):
    """Borrow the same explicit Engram rows and SWA weights as the group."""
    material = engram.EngramParams(
        rows, params.engram1.wkv, params.engram1.q_weight_bf16,
        params.engram1.k_weight_bf16,
    )
    return layer1_block.Layer1BlockParams(material, params.layer1)


def _roll(history, current_kv, position, head_dim):
    """Append the current row and retain the last min(p+1, W-1) rows."""
    combined = tuple(history) + tuple(current_kv)
    keep = min(position + 1, WINDOW - 1)
    return combined[len(combined) - keep * head_dim:] if keep else ()


def _swa_material(result):
    """Read the three formal SWA results on the lower-level reference."""
    return {
        "output_bf16": tuple(result.output_bf16),
        "next_pre_bits": tuple(result.next_pre_bits),
        "current_kv_bf16": tuple(result.current_kv_bf16),
    }


def _ratio2_material(trace):
    """Read one ratio-2 Full/Reuse trace on the verified Block reference."""
    output = trace.output
    material = {
        "residual_bf16": tuple(output.residual_bf16),
        "next_pre_bits": tuple(output.next_pre_bits),
        "current_kv_bf16": tuple(output.current_kv_bf16),
        "collapsed_bf16": tuple(trace.collapsed_bf16),
        "normalized_bf16": tuple(trace.normalized_bf16),
        "state": output.state,
    }
    if hasattr(output, "selection"):
        material["selection"] = output.selection
    return material


def expected_trace(residual, incoming, position, state, params, rows):
    """Rebuild all twenty layers from already verified lower-level results."""
    residual, pre = tuple(residual), tuple(incoming)
    layer_residuals = []
    layer_pres = []
    layer_current_kv = []
    layer_windows = []
    layer_selected = []
    layer_collapsed = []
    layer_normalized = []
    full_states = []
    reuse_states = []
    layer1_engram = ()
    layer14_engram = ()
    shared = None
    selection = None
    full_index = 0
    reuse_index = 0

    def record(layer, window, selected):
        nonlocal residual, pre
        residual = tuple(layer["output_bf16"]
                         if "output_bf16" in layer else layer["residual_bf16"])
        pre = tuple(layer["next_pre_bits"])
        layer_residuals.append(residual)
        layer_pres.append(pre)
        layer_current_kv.append(tuple(layer["current_kv_bf16"]))
        layer_windows.append(tuple(window))
        layer_selected.append(tuple(selected))
        layer_collapsed.append(tuple(layer.get("collapsed_bf16", ())))
        layer_normalized.append(tuple(layer.get("normalized_bf16", ())))

    swa0 = swa_block._evaluate(
        residual, pre, position, state.swa0, params.swa0,
        observe=False, shape=SWA_SHAPE, ffn_shape=FFN_SHAPE,
    )
    swa0_window = _roll(
        state.swa0, swa0.current_kv_bf16, position, SWA_HEAD_DIM)
    record(_swa_material(swa0), swa0_window, ())

    layer1_trace = layer1_block._evaluate(
        residual, pre, position, state.swa1,
        _layer1_params(params, rows.layer1), observe=True, shape=SWA_SHAPE,
        ffn_shape=FFN_SHAPE, engram_shape=ENGRAM_SHAPE,
    )
    layer1 = _swa_material(layer1_trace.output)
    layer1_engram = tuple(layer1_trace.engram_residual_bf16)
    swa1_window = _roll(
        state.swa1, layer1["current_kv_bf16"], position, SWA_HEAD_DIM)
    record(layer1, swa1_window, ())

    for kind in _LAYER_PLAN[2:]:
        if kind in ("full", "engram-full"):
            if kind == "engram-full":
                layer14_engram = tuple(engram._evaluate(
                    residual, engram.EngramParams(
                        rows.layer14, params.engram14.wkv,
                        params.engram14.q_weight_bf16,
                        params.engram14.k_weight_bf16,
                    ), shape=ENGRAM14_SHAPE, observe=False))
                residual = layer14_engram
            trace = ratio2_block._evaluate(
                residual, pre, position, state.full[full_index],
                params.full[full_index], observe=True, shape=SHAPE_FULL,
                ffn_shape=FFN_SHAPE, max_precision=12288,
            )
            layer = _ratio2_material(trace)
            full_states.append(layer["state"])
            shared = support.shared_history(layer["state"])
            selection = layer["selection"]
            full_index += 1
            record(layer, layer["state"].swa_bf16, selection.selected)
        else:
            trace = ratio2_block._evaluate_reuse(
                residual, pre, position, state.reuse[reuse_index], shared,
                selection, params.reuse[reuse_index], observe=True,
                shape=SHAPE, ffn_shape=FFN_SHAPE, max_precision=12288,
            )
            layer = _ratio2_material(trace)
            reuse_states.append(layer["state"])
            reuse_index += 1
            record(layer, layer["state"].swa_bf16, selection.selected)

    return {
        "state": {
            "swa0": tuple(swa0_window),
            "swa1": tuple(swa1_window),
            "full": tuple(full_states),
            "reuse": tuple(reuse_states),
        },
        "residual_bf16": residual,
        "next_pre_bits": pre,
        "layer_residual_bf16": tuple(layer_residuals),
        "layer_next_pre_bits": tuple(layer_pres),
        "layer_current_kv_bf16": tuple(layer_current_kv),
        "layer_state_swa_bf16": tuple(layer_windows),
        "layer_selected": tuple(layer_selected),
        "layer_collapsed_bf16": tuple(layer_collapsed),
        "layer_normalized_bf16": tuple(layer_normalized),
        "layer1_engram_residual_bf16": layer1_engram,
        "layer14_engram_residual_bf16": layer14_engram,
    }


def _state_fields(state):
    return tuple(getattr(state, name) for name in runtime_expected.STATE_FIELDS)


def _assert_state(test, actual, wanted):
    test.assertEqual(tuple(actual.swa0), tuple(wanted["swa0"]))
    test.assertEqual(tuple(actual.swa1), tuple(wanted["swa1"]))
    test.assertEqual(len(actual.full), len(wanted["full"]))
    test.assertEqual(len(actual.reuse), len(wanted["reuse"]))
    for index, (got, want) in enumerate(zip(actual.full, wanted["full"])):
        test.assertEqual(_state_fields(got), _state_fields(want),
                         f"full[{index}] state")
    for index, (got, want) in enumerate(zip(actual.reuse, wanted["reuse"])):
        test.assertEqual(got.next_position, want.next_position,
                         f"reuse[{index}].next_position")
        test.assertEqual(tuple(got.swa_bf16), tuple(want.swa_bf16),
                         f"reuse[{index}].swa_bf16")


def _assert_output(test, actual, wanted):
    test.assertIsInstance(actual, impl.EncoderGroupOutput)
    _assert_state(test, actual.state, wanted["state"])
    for name in ("residual_bf16", "next_pre_bits"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted[name], name)
    for index, (got, want) in enumerate(
            zip(actual.state.full, wanted["state"]["full"])):
        for name in ("pending_kv_bits", "pending_score_bits", "main_packed",
                     "main_scales", "index_packed", "index_scales"):
            test.assertEqual(getattr(got, name), getattr(want, name),
                             f"full[{index}].{name}")


def _assert_trace(test, actual, wanted):
    test.assertIsInstance(actual, impl.EncoderGroupTrace)
    _assert_output(test, actual.output, wanted)
    for name in ("layer_residual_bf16", "layer_next_pre_bits",
                 "layer_current_kv_bf16", "layer_state_swa_bf16",
                 "layer_selected", "layer_collapsed_bf16",
                 "layer_normalized_bf16"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted[name], name)
    test.assertIs(type(actual.layer1_engram_residual_bf16), tuple)
    test.assertIs(type(actual.layer14_engram_residual_bf16), tuple)
    test.assertEqual(actual.layer1_engram_residual_bf16,
                     wanted["layer1_engram_residual_bf16"])
    test.assertEqual(actual.layer14_engram_residual_bf16,
                     wanted["layer14_engram_residual_bf16"])
    test.assertNotEqual(actual.layer14_engram_residual_bf16, ())
    test.assertEqual(actual.layer_normalized_bf16[14],
                     wanted["layer_normalized_bf16"][14])
    test.assertEqual(len(actual.layer_residual_bf16), 20)


def _windows(state):
    return [
        tuple(state.swa0), tuple(state.swa1),
        *(tuple(layer.swa_bf16) for layer in state.full),
        *(tuple(layer.swa_bf16) for layer in state.reuse),
    ]


def _assert_windows(test, before, after, position):
    head_dims = (SWA_HEAD_DIM, SWA_HEAD_DIM) + (RATIO_HEAD_DIM,) * 18
    after_windows = _windows(after)
    test.assertEqual(len(after_windows), 20)
    for index, window in enumerate(after_windows):
        head_dim = head_dims[index]
        test.assertEqual(
            len(window), min(position + 1, WINDOW - 1) * head_dim,
            f"layer[{index}] window length")
        if position >= WINDOW - 1:
            test.assertEqual(window[:-head_dim], before[index][head_dim:],
                             f"layer[{index}] window roll")


class EncoderGroupTests(unittest.TestCase):
    def test_five_steps_from_empty_history(self):
        params = support.encoder_params()
        rows = support.encoder_engram()
        state = support.empty_encoder_state()
        residual = support.residual(0, SHAPE_FULL)
        for position in range(5):
            with self.subTest(position=position):
                incoming = (support.INITIAL if position == 0
                            else support.INCOMING)
                wanted = expected_trace(
                    residual, incoming, position, state, params, rows)
                before = _windows(state)
                traced = support.run_encoder(
                    residual, incoming, position, state, params, rows,
                    observe=True)
                _assert_trace(self, traced, wanted)
                if position == 0:
                    ordinary = support.run_encoder(
                        residual, incoming, position, state, params, rows)
                    _assert_output(self, ordinary, wanted)
                    self.assertEqual(traced.output, ordinary)
                output = traced.output
                for layer in output.state.full:
                    self.assertEqual(layer.next_position, position + 1)
                for layer in output.state.reuse:
                    self.assertEqual(layer.next_position, position + 1)
                _assert_windows(self, before, output.state, position)
                state = output.state
                residual = output.residual_bf16

    def test_three_steps_from_position_127(self):
        params = support.encoder_params()
        rows = support.encoder_engram()
        state = support.encoder_state(127)
        residual = support.residual(127, SHAPE_FULL)
        for position in (127, 128, 129):
            with self.subTest(position=position):
                wanted = expected_trace(
                    residual, support.INCOMING, position, state, params, rows)
                before = _windows(state)
                traced = support.run_encoder(
                    residual, support.INCOMING, position, state, params, rows,
                    observe=True)
                _assert_trace(self, traced, wanted)
                if position == 127:
                    ordinary = support.run_encoder(
                        residual, support.INCOMING, position, state, params,
                        rows)
                    _assert_output(self, ordinary, wanted)
                    self.assertEqual(traced.output, ordinary)
                output = traced.output
                for layer in output.state.full:
                    self.assertEqual(layer.next_position, position + 1)
                for layer in output.state.reuse:
                    self.assertEqual(layer.next_position, position + 1)
                _assert_windows(self, before, output.state, position)
                state = output.state
                residual = output.residual_bf16


if __name__ == "__main__":
    unittest.main(verbosity=2)
