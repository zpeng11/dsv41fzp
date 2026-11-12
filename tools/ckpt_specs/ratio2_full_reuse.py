"""layer.2 ratio-2 Full 压缩注意力跨步状态与正式选择发布 → layer.3 Reuse 消费。

执行器 `df_reuse_compressed_attention_ckpt_exec`；描述符文件协议，输入为两份 `P54SEQ01` 序列文件。
"""

import hashlib
import struct

from ref import bf16_grouped_linear as ref_grouped
from ref import compressed_attention as ref_attention
from ref import compressed_attention_publish as ref_publish
from ref import compressed_attention_runtime as ref_runtime
from ref import compressed_kv as ref_kv
from ref import compressor as ref_compressor
from ref import fp8_linear as ref_fp8
from ref import full_indexer as ref_indexer
from ref import reuse_compressed_attention as ref_reuse
from tools import ckpt_lib as lib

NAME = "ratio2_full_reuse"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128)
TEST_SHAPE = (32, 32, 2, 64, 2, 32, 2, 64)
DEFAULT_STEPS = 5
PROTOCOL = "p0054-reuse-compressed-attention-ckpt-v1"
MAGIC = b"P54SEQ01"
SOURCE, REUSE = 2, 3
WINDOW, TOPK, RATIO = 128, 512, 2

DESCRIPTOR_KEYS = (("wq_a", "wqa"), ("wq_b", "wqb"), ("wkv", "wkv"))

WIDTH = {
    "pending_kv": 4, "pending_score": 4, "main_packed": 1, "main_scales": 1,
    "index_packed": 1, "index_scales": 1, "swa_bf16": 2, "hidden_bf16": 2,
    "current_kv_bf16": 2, "selected": 4, "reuse_swa_bf16": 2,
    "reuse_next_swa_bf16": 2, "reuse_hidden_bf16": 2, "reuse_current_kv_bf16": 2,
    "full_latent": 2, "reuse_rotated_q_bf16": 2, "reuse_candidates_bf16": 2,
    "reuse_indices": 4, "reuse_attention_bf16": 2, "reuse_inverse_bf16": 2,
}
FIELDS = ("pending_kv", "pending_score", "main_packed", "main_scales", "index_packed",
          "index_scales", "swa_bf16", "hidden_bf16", "current_kv_bf16", "selected",
          "reuse_swa_bf16", "reuse_next_swa_bf16", "reuse_hidden_bf16", "reuse_current_kv_bf16")
TRACE_FIELDS = ("reuse_rotated_q_bf16", "reuse_candidates_bf16", "reuse_indices",
                "reuse_attention_bf16", "reuse_inverse_bf16")
NAN_CLASS = ("hidden_bf16", "reuse_hidden_bf16")


def _prefix(layer):
    return f"layers.{layer}.attn"


def layout(shape):
    d, r, a, l, g, o, h, i = shape
    q, mid = a * l, g * o
    fp8 = {"wq_a": (r, d), "wq_b": (q, r), "wkv": (l, d), "wo_a": (mid, q // g), "wo_b": (d, mid)}
    result = {}
    for layer in (SOURCE, REUSE):
        p = _prefix(layer)
        for name, (rows, cols) in fp8.items():
            result[f"{p}.{name}.weight"] = (("F8_E4M3",), (rows, cols))
            result[f"{p}.{name}.scale"] = (("F8_E8M0",), (rows // 32, cols // 32))
        result[f"{p}.q_norm.weight"] = (("BF16",), (r,))
        result[f"{p}.kv_norm.weight"] = (("BF16",), (l,))
        result[f"{p}.attn_sink"] = (("F32",), (a,))
    p = _prefix(SOURCE)
    result[f"{p}.indexer.wq_b.weight"] = (("F8_E4M3",), (h * i, r))
    result[f"{p}.indexer.wq_b.scale"] = (("F8_E8M0",), (h * i // 32, r // 32))
    result[f"{p}.indexer.weights_proj.weight"] = (("BF16",), (h, d))
    result[f"{p}.indexer.wk.weight"] = (("BF16",), (i, l))
    result[f"{p}.indexer.k_norm.weight"] = (("BF16",), (i,))
    for name in ("wkv", "wgate"):
        result[f"{p}.compressor.{name}.weight"] = (("BF16",), (l, d))
    result[f"{p}.compressor.norm.weight"] = (("BF16",), (l,))
    return result


def _tokens(steps, dim, salt):
    rows = []
    for position in range(steps):
        row = []
        for index in range(dim):
            if salt:
                exponent = 118 + ((index * 7 + position * 5) % 7)
                fraction = (53 * index + 17 * position + 29) % 128
                sign = int((index * 3 + position) % 7 == 0)
            else:
                exponent = 118 + ((index * 5 + position * 3) % 7)
                fraction = (37 * index + 11 * position + 13) % 128
                sign = int((index + position) % 5 == 0)
            row.append((sign << 15) | (exponent << 7) | fraction)
        rows.append(tuple(row))
    return rows


def _fp8(t, layer, name, rows, cols):
    p = _prefix(layer)
    return ref_fp8.FP8Matrix(rows, cols, tuple(t[f"{p}.{name}.weight"].codes()),
                             tuple(t[f"{p}.{name}.scale"].codes()))


def _attention_parts(t, layer, wo_a, shape):
    d, r, a, l, g, o, _, _ = shape
    p, q = _prefix(layer), a * l
    return dict(
        wq_a=_fp8(t, layer, "wq_a", r, d), q_norm_weight_bf16=t[f"{p}.q_norm.weight"].codes(),
        wq_b=_fp8(t, layer, "wq_b", q, r), wkv=_fp8(t, layer, "wkv", l, d),
        kv_norm_weight_bf16=t[f"{p}.kv_norm.weight"].codes(),
        wo_a=ref_grouped.Bf16GroupedMatrix(g, o, q // g, wo_a),
        wo_b=_fp8(t, layer, "wo_b", d, g * o), sink_bits=t[f"{p}.attn_sink"].codes())


def _params(t, converted, shape):
    _, r, _, _, _, _, h, i = shape
    p = _prefix(SOURCE)
    indexer = ref_indexer.FullIndexerParams(
        ref_fp8.FP8Matrix(h * i, r, tuple(t[f"{p}.indexer.wq_b.weight"].codes()),
                          tuple(t[f"{p}.indexer.wq_b.scale"].codes())),
        t[f"{p}.indexer.weights_proj.weight"].codes())
    source = ref_runtime.CompressedAttentionRuntimeParams(
        ref_compressor.CompressorParams(t[f"{p}.compressor.wkv.weight"].codes(),
                                        t[f"{p}.compressor.wgate.weight"].codes(),
                                        t[f"{p}.compressor.norm.weight"].codes()),
        ref_kv.CompressedKvParams(t[f"{p}.indexer.wk.weight"].codes(),
                                  t[f"{p}.indexer.k_norm.weight"].codes()),
        ref_attention.CompressedAttentionParams(
            indexer=indexer, **_attention_parts(t, SOURCE, converted[SOURCE], shape)))
    reuse = ref_reuse.ReuseCompressedAttentionParams(
        **_attention_parts(t, REUSE, converted[REUSE], shape))
    return source, reuse


def _oracle(ctx, tokens, converted):
    shape = ctx.shape
    model = shape == MODEL_SHAPE
    source_params, reuse_params = _params(ctx.tensors, converted, shape)
    head_dim = shape[3]
    state = ref_runtime.CompressedAttentionRuntimeState(
        0, (0,) * head_dim, (0,) * head_dim, (), (), (), (), ())
    history, limit, records = (), (WINDOW - 1) * head_dim, []
    for position, (source, reuse) in enumerate(zip(*tokens)):
        if model:
            published = ref_publish.trace_compressed_attention_step_publish(
                source, position, state, source_params)
        else:
            published = ref_publish._evaluate(source, position, state, source_params,
                                              shape=shape, observe=True)
        full, selection = published.output.output, published.output.selection
        state = full.state
        shared = ref_reuse.ReuseCompressedAttentionHistory(
            history, tuple(state.main_packed), tuple(state.main_scales))
        if model:
            traced = ref_reuse.trace_reuse_compressed_attention(
                reuse, position, shared, selection, reuse_params)
        else:
            traced = ref_reuse._evaluate(reuse, position, shared, selection, reuse_params,
                                         shape=shape[:6], observe=True)
        out = traced.output
        next_history = (history + tuple(out.current_kv_bf16))[-limit:]
        record = {
            "next": state.next_position, "completed": position % RATIO,
            "rows": (position + 1) // RATIO, "sel_position": selection.position,
            "sel_visible": selection.visible_rows,
            "pending_kv": state.pending_kv_bits, "pending_score": state.pending_score_bits,
            "main_packed": state.main_packed, "main_scales": state.main_scales,
            "index_packed": state.index_packed, "index_scales": state.index_scales,
            "swa_bf16": state.swa_bf16, "hidden_bf16": full.hidden_bf16,
            "current_kv_bf16": full.current_kv_bf16, "selected": selection.selected,
            "reuse_swa_bf16": history, "reuse_next_swa_bf16": next_history,
            "reuse_hidden_bf16": out.hidden_bf16, "reuse_current_kv_bf16": out.current_kv_bf16,
            "reuse_rotated_q_bf16": traced.rotated_q_bf16,
            "reuse_candidates_bf16": traced.candidates_bf16,
            "reuse_indices": tuple(int(v) & 0xFFFFFFFF for v in traced.indices),
            "reuse_attention_bf16": traced.attention_bf16,
            "reuse_inverse_bf16": traced.inverse_bf16,
        }
        if published.latent_bf16 is not None:
            record["full_latent"] = published.latent_bf16
        records.append(record)
        history = next_history
    return records


def _head(op, shape, steps, trace, layer):
    d, r, a, l, g, o, h, i = shape
    return (f"head {PROTOCOL} op={op} layer={layer} d={d} r={r} a={a} l={l} g={g} o={o} "
            f"h={h} i={i} steps={steps} trace={trace}")


def _convert(ctx, layer):
    t, p = ctx.tensors, _prefix(layer)
    weight, scale = t[f"{p}.wo_a.weight"], t[f"{p}.wo_a.scale"]
    output = ctx.workdir / f"layer{layer}-wo_a.bf16"
    output.unlink(missing_ok=True)
    descriptor = ctx.workdir / f"convert-{layer}.descriptor"
    descriptor.write_text("\n".join([
        _head("convert-woa", ctx.shape, DEFAULT_STEPS, 0, layer),
        weight.row_line("woa_weight", "f8e4m3"), scale.row_line("woa_scale", "f8e8m0"),
        f"output {lib.path_hex(output)}"]) + "\n")
    lib.execute(ctx.exes[0], ["convert-woa", "--descriptor", str(descriptor)])
    return output, lib.verify_fp8_to_bf16(weight, scale, output)


def _rows(ctx, layer, key_prefix, converted_path):
    t, p = ctx.tensors, _prefix(layer)
    d, r, a, l, g, o, h, i = ctx.shape
    mid = g * o
    lines = []
    for name, key in DESCRIPTOR_KEYS:
        lines += [t[f"{p}.{name}.weight"].row_line(f"{key_prefix}{key}_weight", "f8e4m3"),
                  t[f"{p}.{name}.scale"].row_line(f"{key_prefix}{key}_scale", "f8e8m0")]
    size = converted_path.stat().st_size
    lines.append(f"row {key_prefix}woa_weight bf16 {mid},{a * l // g} "
                 f"{lib.path_hex(converted_path)} 0 {size}")
    lines += [t[f"{p}.wo_b.weight"].row_line(f"{key_prefix}wob_weight", "f8e4m3"),
              t[f"{p}.wo_b.scale"].row_line(f"{key_prefix}wob_scale", "f8e8m0"),
              t[f"{p}.q_norm.weight"].row_line(f"{key_prefix}qnorm_weight", "bf16"),
              t[f"{p}.kv_norm.weight"].row_line(f"{key_prefix}kvnorm_weight", "bf16"),
              t[f"{p}.attn_sink"].row_line(f"{key_prefix}sink", "f32")]
    if layer == SOURCE:
        lines += [t[f"{p}.indexer.wq_b.weight"].row_line("indexer_wqb_weight", "f8e4m3"),
                  t[f"{p}.indexer.wq_b.scale"].row_line("indexer_wqb_scale", "f8e8m0"),
                  t[f"{p}.indexer.weights_proj.weight"].row_line("indexer_weights_proj", "bf16"),
                  t[f"{p}.indexer.wk.weight"].row_line("indexer_wk", "bf16"),
                  t[f"{p}.indexer.k_norm.weight"].row_line("indexer_k_norm", "bf16"),
                  t[f"{p}.compressor.wkv.weight"].row_line("compressor_wkv", "bf16"),
                  t[f"{p}.compressor.wgate.weight"].row_line("compressor_wgate", "bf16"),
                  t[f"{p}.compressor.norm.weight"].row_line("compressor_norm", "bf16")]
    return lines


def _sequence(path, tokens):
    payload = MAGIC + struct.pack("<II", len(tokens), 0) + b"".join(
        struct.pack(f"<{len(row)}H", *row) for row in tokens)
    path.write_bytes(payload)
    return f"{lib.path_hex(path)} {len(payload)} {hashlib.sha256(payload).hexdigest()}"


def _counts(shape, position):
    d, _, a, l, _, _, _, i = shape
    rows = (position + 1) // RATIO
    local_in, local_out = min(position, WINDOW - 1), min(position + 1, WINDOW - 1)
    selected = min(TOPK, rows)
    return {
        "pending_kv": l, "pending_score": l, "main_packed": rows * l // 2,
        "main_scales": rows * l // 16, "index_packed": rows * i // 2,
        "index_scales": rows * i // 32, "swa_bf16": local_out * l, "hidden_bf16": d,
        "current_kv_bf16": l, "selected": selected, "reuse_swa_bf16": local_in * l,
        "reuse_next_swa_bf16": local_out * l, "reuse_hidden_bf16": d,
        "reuse_current_kv_bf16": l, "full_latent": l, "reuse_rotated_q_bf16": a * l,
        "reuse_candidates_bf16": (local_in + 1 + selected) * l,
        "reuse_indices": (1 if position == 0 else WINDOW) + selected,
        "reuse_attention_bf16": a * l, "reuse_inverse_bf16": a * l,
    }


def _compare(ctx, text, expected, trace):
    lines = text.splitlines()
    if len(lines) != ctx.steps + 1 or not lines[0].startswith(f"{PROTOCOL} response op=run "):
        raise lib.CheckFailure("protocol", "response header or line count")
    total = 0
    for position, (line, want) in enumerate(zip(lines[1:], expected)):
        prefix, got = lib.parse_fields(line)
        if prefix != f"{PROTOCOL} step {position}" or got.get("tail") != "1":
            raise lib.CheckFailure("protocol", f"step {position} framing")
        for key in ("next", "completed", "rows", "sel_position", "sel_visible"):
            if int(got[key]) != want[key]:
                raise lib.CheckFailure("mismatch", f"step {position}.{key}")
        names = list(FIELDS)
        if trace:
            names += (["full_latent"] if position % RATIO else []) + list(TRACE_FIELDS)
        counts = _counts(ctx.shape, position)
        for name in names:
            actual = lib.parse_hex(got[name], WIDTH[name], name)
            if len(actual) != counts[name]:
                raise lib.CheckFailure("protocol", f"step {position}.{name} count")
            total += lib.compare(f"trace={trace} step {position}.{name}", want[name], actual,
                                 2 if name in NAN_CLASS else None)
    return total


def check(ctx):
    if ctx.steps % 2 == 0 or not 5 <= ctx.steps <= 63:
        raise lib.CheckFailure("argument", "steps must be odd and within 5..63")
    converted_paths, converted = {}, {}
    for layer in (SOURCE, REUSE):
        converted_paths[layer], converted[layer] = _convert(ctx, layer)
    tokens = (_tokens(ctx.steps, ctx.shape[0], 0), _tokens(ctx.steps, ctx.shape[0], 1))
    expected = _oracle(ctx, tokens, converted)
    source_seq = _sequence(ctx.workdir / "source-sequence.bin", tokens[0])
    reuse_seq = _sequence(ctx.workdir / "reuse-sequence.bin", tokens[1])
    total = 0
    for trace in (0, 1):
        descriptor = ctx.workdir / f"run-{trace}.descriptor"
        descriptor.write_text("\n".join([
            _head("run", ctx.shape, ctx.steps, trace, SOURCE),
            f"sequence source {source_seq}", f"sequence reuse {reuse_seq}",
            *_rows(ctx, SOURCE, "", converted_paths[SOURCE]),
            *_rows(ctx, REUSE, "reuse_", converted_paths[REUSE])]) + "\n")
        for exe in ctx.exes:
            text = lib.execute(exe, [
                "run", "--descriptor", str(descriptor),
                "--sequence-source", str(ctx.workdir / "source-sequence.bin"),
                "--sequence-reuse", str(ctx.workdir / "reuse-sequence.bin"),
                "--trace", str(trace)])
            total += _compare(ctx, text, expected, trace)
    return total
