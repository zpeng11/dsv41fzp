#!/usr/bin/env python3
"""P0078 shared fixtures for the complete small-model forward.

The checkpoint layout is the union of the accepted encoder_forward and
decoder_forward layouts plus the three endpoint tables.  Weight parameters are
rebuilt with those specs' own descriptor builders, so the Python reference and
the C++ executor bind the same synthetic bytes.  A missing model_io module is
replaced by a loudly failing stub only for the pure-wiring suite.
"""

import struct
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "tools", ROOT / "tests" / "quant",
               ROOT / "tests" / "core", ROOT / "tests" / "attn",
               ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ckpt_synth  # noqa: E402
from ref import decoder_group, dequant as ref_dequant, engram  # noqa: E402
from ref import mhc  # noqa: E402
from ref import model_forward as impl  # noqa: E402
from ref.mhc import _H  # noqa: E402
from tools import ckpt_lib  # noqa: E402
from tools.ckpt_specs import decoder_forward, encoder_forward  # noqa: E402

PROTOCOL = "p0078-model-forward-ckpt-v1"
INPUT_MAGIC = b"P78MDL01"
SHAPE = encoder_forward.TEST_SHAPE
DECODER_SHAPE = decoder_forward.TEST_SHAPE
VOCABULARY = 32
TOKENS = (3, VOCABULARY - 1)
STEPS = len(TOKENS)
H = _H

ENCODER_ATTENTION = SHAPE[:8]
ENCODER_SWA = encoder_forward._swa_shape(SHAPE)
ENCODER_FFN = (SHAPE[8], SHAPE[9])
ENGRAM1_SHAPE = encoder_forward._engram_shape(SHAPE, 1)
ENGRAM14_SHAPE = encoder_forward._engram_shape(SHAPE, 14)
DECODER_ATTENTION = DECODER_SHAPE[:8]

ENDPOINT_ROWS = (
    ("model_embedding_weight", "model.embed.weight"),
    ("model_norm_weight", "model.norm.weight"),
    ("model_head_weight", "model.head.weight"),
)

FIELD_WIDTHS = {
    "embedding_bf16": 2,
    "initial_pre_bits": 4,
    "encoder_residual_bf16": 2,
    "encoder_pre_bits": 4,
    "decoder_residual_bf16": 2,
    "decoder_pre_bits": 4,
    "collapsed_bf16": 2,
    "normalized_bf16": 2,
    "logits_bits": 4,
}
DECIMAL_FIELDS = (
    "encoder_position", "decoder_position", "greedy_token", "model_next",
    "encoder_valid", "decoder_valid",
)


def model_shape():
    return impl.ModelShape(
        encoder=impl.EncoderShape(
            attention=ENCODER_ATTENTION,
            swa=ENCODER_SWA,
            ffn=ENCODER_FFN,
            engram1=ENGRAM1_SHAPE,
            engram14=ENGRAM14_SHAPE,
        ),
        decoder=DECODER_ATTENTION,
        vocabulary=VOCABULARY,
    )


def model_layout():
    encoder = dict(encoder_forward.layout(SHAPE))
    decoder = dict(decoder_forward.layout(DECODER_SHAPE))
    overlap = set(encoder) & set(decoder)
    if overlap:
        raise AssertionError(f"encoder/decoder layouts overlap: {sorted(overlap)}")
    encoder.update(decoder)
    d = SHAPE[0]
    encoder["model.embed.weight"] = (("BF16",), (VOCABULARY, d))
    encoder["model.norm.weight"] = (("BF16",), (d,))
    encoder["model.head.weight"] = (("BF16",), (VOCABULARY, d))
    return encoder


def _bf16_woa(weight, scale):
    tensor = ref_dequant.dequantize_fp8_weights(
        ref_dequant.Tensor(tuple(weight.codes()), weight.shape),
        ref_dequant.Tensor(tuple(scale.codes()), scale.shape),
        output="bf16",
    )
    return tuple(tensor.data)


def prepare(workdir):
    """Write the synthetic checkpoint and the per-layer converted wo_a files."""
    workdir = Path(workdir)
    layout = model_layout()
    overrides = decoder_forward.synthetic(DECODER_SHAPE) or {}
    checkpoint = ckpt_synth.write_checkpoint(workdir / "ckpt", layout, overrides)
    tensors = ckpt_lib.bind(checkpoint, layout)

    converted, converted_paths = {}, {}
    for layer in range(decoder_forward.ALL_LAYERS[-1] + 1):
        base = f"layers.{layer}.attn.wo_a"
        values = _bf16_woa(tensors[base + ".weight"], tensors[base + ".scale"])
        path = workdir / f"layer{layer}-wo_a.bf16"
        path.write_bytes(struct.pack(f"<{len(values)}H", *values))
        converted[layer] = values
        converted_paths[layer] = path
    return tensors, converted, converted_paths


def build_params(tensors, converted):
    encoder = encoder_forward._whole_params(
        types.SimpleNamespace(tensors=tensors, shape=SHAPE), converted)
    reuse_layers, reindex_layers = decoder_forward._split(
        decoder_forward.ALL_LAYERS)
    decoder = decoder_group.DecoderGroupParams(
        full=decoder_forward._full_params(
            tensors, decoder_forward.FULL_LAYER,
            converted[decoder_forward.FULL_LAYER], DECODER_SHAPE),
        reuse=tuple(
            decoder_forward._reuse_params(tensors, layer, converted[layer],
                                          DECODER_SHAPE)
            for layer in reuse_layers),
        reindex=tuple(
            decoder_forward._reindex_params(tensors, layer, converted[layer],
                                            DECODER_SHAPE)
            for layer in reindex_layers),
    )
    return impl.ModelParams(
        encoder=encoder,
        decoder=decoder,
        embedding_bf16=tensors["model.embed.weight"].codes(),
        norm_bf16=tensors["model.norm.weight"].codes(),
        head_bf16=tensors["model.head.weight"].codes(),
    )


def step_material(tensors):
    """Two different tokens plus the explicit layer.1/14 rows for positions 0/1."""
    rows = []
    for position, token in enumerate(TOKENS):
        ids1 = encoder_forward._row_ids(SHAPE, 1, position)
        ids14 = encoder_forward._row_ids(SHAPE, 14, position)
        codes1, scales1 = encoder_forward._engram_material(
            tensors, SHAPE, 1, ids1)
        codes14, scales14 = encoder_forward._engram_material(
            tensors, SHAPE, 14, ids14)
        rows.append((token, ids1, ids14, codes1, scales1, codes14, scales14))
    return rows


def write_inputs(path, rows):
    payload = [INPUT_MAGIC, struct.pack("<II", len(rows), 0)]
    for token, ids1, ids14, codes1, scales1, codes14, scales14 in rows:
        payload.append(struct.pack("<I", token))
        payload.append(struct.pack(f"<{len(ids1)}I", *ids1))
        payload.append(struct.pack(f"<{len(ids14)}I", *ids14))
        payload.extend((codes1, scales1, codes14, scales14))
    Path(path).write_bytes(b"".join(payload))


def write_descriptor(path, tensors, converted_paths):
    d, r, a, l, g, o, h, i, ffn_i, ffn_e, c, j = SHAPE
    lines = [
        f"head {PROTOCOL} op=run-model d={d} r={r} a={a} l={l} g={g} "
        f"o={o} h={h} i={i} ffn_i={ffn_i} ffn_e={ffn_e} c={c} j={j} "
        f"vocabulary={VOCABULARY} steps={STEPS}"
    ]
    for key, name in ENDPOINT_ROWS:
        lines.append(tensors[name].row_line(key, "bf16"))
    encoder_ctx = types.SimpleNamespace(tensors=tensors, shape=SHAPE)
    lines.extend(encoder_forward._rows(
        encoder_ctx, encoder_forward.ALL_LAYERS, converted_paths, 0))
    decoder_ctx = types.SimpleNamespace(tensors=tensors, shape=DECODER_SHAPE)
    lines.extend(decoder_forward._rows(
        decoder_ctx, decoder_forward.ALL_LAYERS, converted_paths))
    Path(path).write_text("\n".join(lines) + "\n")


def run_reference(params, rows):
    shape = model_shape()
    state = impl.initial_state(shape)
    traces = []
    for token, ids1, ids14, codes1, scales1, codes14, scales14 in rows:
        state, trace = impl.advance(state, impl.ModelInput(
            token,
            engram.EngramRows(ids1, codes1, scales1),
            engram.EngramRows(ids14, codes14, scales14),
        ), params, shape)
        traces.append(trace)
    return state, traces


def expected_fields(traces):
    expected = []
    for step, trace in enumerate(traces):
        observed = trace.observation
        fields = {
            "embedding_bf16": observed.embedding_bf16,
            "initial_pre_bits": observed.initial_pre_bits,
            "encoder_residual_bf16": observed.encoder_residual_bf16,
            "encoder_pre_bits": observed.encoder_pre_bits,
            "encoder_position": observed.encoder_position,
            "decoder_residual_bf16": observed.decoder_residual_bf16,
            "decoder_pre_bits": observed.decoder_pre_bits,
            "decoder_position": observed.decoder_position,
            "collapsed_bf16": observed.collapsed_bf16,
            "normalized_bf16": observed.normalized_bf16,
            "logits_bits": trace.result.logits_bits,
            "greedy_token": trace.result.greedy_token,
            "model_next": step + 1,
            "encoder_valid": int(observed.encoder_valid),
            "decoder_valid": int(observed.decoder_valid),
        }
        expected.append(fields)
    return expected


def discriminability(traces, params):
    """Cheaply check that the observed pre fields differ from the one-hot pre.

    Reuses the already computed encoder/decoder seams and the layer.20 attention
    norm; no group chain is rerun.  A wrong one-hot wiring would change the
    observed collapsed or normalized fields, so parity can detect it.
    """
    onehot = (0x3F800000, 0, 0, 0)
    norm20 = params.decoder.full.attention.norm_weight_bf16
    checks = []
    for trace in traces:
        observed = trace.observation
        encoder_collapsed = mhc.hc_pre(
            observed.encoder_residual_bf16, observed.encoder_pre_bits)
        encoder_collapsed_onehot = mhc.hc_pre(
            observed.encoder_residual_bf16, onehot)
        encoder_normalized = mhc.rms_norm(encoder_collapsed, norm20)
        encoder_normalized_onehot = mhc.rms_norm(
            encoder_collapsed_onehot, norm20)
        final_collapsed = mhc.hc_pre(
            observed.decoder_residual_bf16, observed.decoder_pre_bits)
        final_collapsed_onehot = mhc.hc_pre(
            observed.decoder_residual_bf16, onehot)
        normalized_onehot = mhc.rms_norm(final_collapsed_onehot,
                                         params.norm_bf16)
        checks.append({
            "encoder_pre_is_onehot":
                tuple(observed.encoder_pre_bits) == onehot,
            "encoder_collapsed_differs":
                tuple(encoder_collapsed) != tuple(encoder_collapsed_onehot),
            "encoder_normalized_differs":
                tuple(encoder_normalized) != tuple(encoder_normalized_onehot),
            "final_pre_is_onehot":
                tuple(observed.decoder_pre_bits) == onehot,
            "final_collapsed_differs":
                tuple(final_collapsed) != tuple(final_collapsed_onehot),
            "observation_collapsed_matches_pre":
                tuple(observed.collapsed_bf16) == tuple(final_collapsed),
            "observation_normalized_differs_from_onehot":
                tuple(observed.normalized_bf16) != tuple(normalized_onehot),
        })
    return tuple(checks)


__all__ = (
    "DECODER_ATTENTION", "DECIMAL_FIELDS", "ENCODER_ATTENTION",
    "ENCODER_FFN", "ENCODER_SWA", "ENGRAM1_SHAPE", "ENGRAM14_SHAPE",
    "FIELD_WIDTHS", "H", "INPUT_MAGIC", "PROTOCOL", "SHAPE", "STEPS",
    "TOKENS", "VOCABULARY", "build_params", "discriminability",
    "expected_fields", "impl", "model_layout", "model_shape", "prepare",
    "run_reference", "step_material", "write_descriptor", "write_inputs",
)
