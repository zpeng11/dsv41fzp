"""layer.20 Full → layer.21/22/23 Reuse 连续解码组。

执行器 `df_ratio1_reuse_block_ckpt_exec`；描述符文件协议，输入为一份 `P74GRP01` 序列
文件（每步 H*D residual 与 H 个 incoming pre）。每步先由 layer.20 Full Block 发布共享
main 前缀与正式选择，随后三个 Reuse Block 顺序消费上一层真实 BF16 residual 与 FP32
pre。小尺寸另带 `P74SEED1` 预填状态，覆盖窗口滚动。
"""

import json
import struct

from ref import bf16_grouped_linear as ref_grouped
from ref import decoder_group as ref_group
from ref import expert as ref_expert
from ref import fp8_linear as ref_fp8
from ref import full_indexer as ref_indexer
from ref import mhc as ref_mhc
from ref import moe as ref_moe
from ref import ratio1_attention as ref_full
from ref import ratio1_attention_runtime as ref_runtime
from ref import ratio1_attention_sublayer as ref_full_sublayer
from ref import ratio1_block as ref_block
from ref import ratio1_kv as ref_kv
from ref import ratio1_reuse_attention as ref_reuse
from ref import ratio1_reuse_attention_runtime as ref_reuse_runtime
from ref import ratio1_reuse_attention_sublayer as ref_sublayer
from ref import ratio1_reuse_block as ref_reuse_block
from ref import router as ref_router
from ref import swa_block as ref_swa_block
from tools import ckpt_lib as lib

NAME = "ratio1_reuse_block"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128, 2304, 384)
TEST_SHAPE = (32, 32, 2, 64, 2, 32, 2, 64, 32, 8)
DEFAULT_STEPS = 1
TEST_STEPS = 3
PROTOCOL = "p0074-decoder-group-ckpt-v1"
MAGIC = b"P74GRP01"
SEED_MAGIC = b"P74SEED1"
LAYERS = (20, 21, 22, 23)
FULL = LAYERS[0]
H, MIX = ref_mhc._H, ref_mhc._MIX
PRE_BITS = (0x3F000000, 0xBE800000, 0x3FA00000, 0x3F400000)
HC_DTYPES = ("F32", "BF16")
MATRICES = ("w1", "w2", "w3")

ATTENTION_KEYS = (("wq_a", "wqa"), ("wq_b", "wqb"), ("wkv", "wkv"),
                  ("wo_b", "wob"))
FULL_EXTRA_KEYS = (
    ("indexer.wq_b.weight", "indexer_wqb_weight"),
    ("indexer.wq_b.scale", "indexer_wqb_scale"),
    ("indexer.weights_proj.weight", "indexer_weights_proj"),
    ("indexer.wk.weight", "indexer_wk"),
    ("indexer.k_norm.weight", "indexer_k_norm"),
    ("compressor.wkv.weight", "compressor_wkv"),
    ("compressor.norm.weight", "compressor_norm"))

WIDTH = {
    "main_packed": 1, "main_scales": 1, "index_packed": 1, "index_scales": 1,
    "selected": 4, "candidate_blocks": 4, "final_residual_bf16": 2,
    "final_next_pre_bits": 4,
}
LAYER_WIDTH = {
    "next": None, "swa_bf16": 2, "residual_bf16": 2, "current_kv_bf16": 2,
    "next_pre_bits": 4,
}
DTYPE_TOKEN = {"F8_E4M3": "f8e4m3", "F8_E8M0": "f8e8m0", "BF16": "bf16",
               "F32": "f32", "I8": "i8"}
WINDOW_ROWS = 127
SEED_POSITION = 127


def _attn(layer):
    return f"layers.{layer}.attn"


def _ffn(layer):
    return f"layers.{layer}.ffn"


def _key(layer, name):
    return f"l{layer}_{name}"


def _fp8_layout(name, rows, cols):
    return {f"{name}.weight": (("F8_E4M3",), (rows, cols)),
            f"{name}.scale": (("F8_E8M0",), (rows // 32, cols // 32))}


def _mat_dims(m, d, fi):
    return (d, fi) if m == "w2" else (fi, d)


def layout(shape):
    """四层全部只读张量；每层 Attention、mHC、FFN 独立绑定。"""
    d, r, a, l, g, o, h, i, fi, fe = shape
    q, mid = a * l, g * o
    fp8 = {"wq_a": (r, d), "wq_b": (q, r), "wkv": (l, d), "wo_a": (mid, q // g),
           "wo_b": (d, mid)}
    result = {}
    for layer in LAYERS:
        p = _attn(layer)
        for name, (rows, cols) in fp8.items():
            result.update(_fp8_layout(f"{p}.{name}", rows, cols))
        result[f"{p}.q_norm.weight"] = (("BF16",), (r,))
        result[f"{p}.kv_norm.weight"] = (("BF16",), (l,))
        result[f"{p}.attn_sink"] = (("F32",), (a,))
        if layer == FULL:
            result.update(_fp8_layout(f"{p}.indexer.wq_b", h * i, r))
            result[f"{p}.indexer.weights_proj.weight"] = (("BF16",), (h, d))
            result[f"{p}.indexer.wk.weight"] = (("BF16",), (i, l))
            result[f"{p}.indexer.k_norm.weight"] = (("BF16",), (i,))
            result[f"{p}.compressor.wkv.weight"] = (("BF16",), (l, d))
            result[f"{p}.compressor.norm.weight"] = (("BF16",), (l,))
        for kind, norm in (("attn", "attn_norm"), ("ffn", "ffn_norm")):
            p = f"layers.{layer}.hc_{kind}"
            result[f"{p}_fn"] = (HC_DTYPES, (MIX, H * d))
            result[f"{p}_scale"] = (HC_DTYPES, (3,))
            result[f"{p}_base"] = (HC_DTYPES, (MIX,))
            result[f"layers.{layer}.{norm}.weight"] = (("BF16",), (d,))
        f = _ffn(layer)
        result[f"{f}.gate.weight"] = (("BF16",), (fe, d))
        result[f"{f}.gate.bias"] = (("F32",), (fe,))
        result[f"{f}.gate.bias_vl"] = (("F32",), (fe,))
        for m in MATRICES:
            rows, cols = _mat_dims(m, d, fi)
            result.update(_fp8_layout(f"{f}.shared_experts.{m}", rows, cols))
            for e in range(fe):
                result[f"{f}.experts.{e}.{m}.weight"] = (("I8",), (rows, cols // 2))
                result[f"{f}.experts.{e}.{m}.scale"] = (("F8_E8M0",),
                                                        (rows, cols // 32))
    return result


def _inputs(steps, dim):
    """每步真实 H*D residual 与固定非默认 pre；不携带独立 token。"""
    rows = []
    for position in range(steps):
        residual = tuple(
            (int((column + 2 * copy + position) % 5 == 0) << 15)
            | ((120 + ((column // 32 + copy + position) % 6)) << 7)
            | ((29 * column + 17 * copy + 3 + 11 * position) % 128)
            for copy in range(H) for column in range(dim))
        rows.append((residual, PRE_BITS))
    return rows


def _seed(shape):
    """小尺寸预填：position 127，127 行窗口与同长度四路压缩前缀。"""
    d, _, _, l, _, _, _, i, _, _ = shape
    position = SEED_POSITION
    rows = min(position, WINDOW_ROWS)
    windows = tuple(
        tuple(
            (int((layer + row + column) % 2 == 0) << 15)
            | ((120 + ((layer + row // 8 + column // 8) % 4)) << 7)
            | ((31 * column + 13 * row + 7 * layer) % 128)
            for row in range(rows) for column in range(l))
        for layer in LAYERS)
    main_stride, main_scale_stride = l // 2, l // 16
    index_stride, index_scale_stride = i // 2, i // 32
    prefixes = (
        bytes((17 * row + 31 * column + 5) % 256
              for row in range(position) for column in range(main_stride)),
        bytes(120 + ((row + column) % 7)
              for row in range(position) for column in range(main_scale_stride)),
        bytes((11 * row + 29 * column + 3) % 256
              for row in range(position) for column in range(index_stride)),
        bytes(120 + ((3 * row + column) % 8)
              for row in range(position) for column in range(index_scale_stride)),
    )
    return position, rows, windows, prefixes


def _seed_rows(position, rows, windows, prefixes):
    main, main_scales, index, index_scales = prefixes
    payload = [SEED_MAGIC, struct.pack("<II", position, rows)]
    for window in windows:
        payload.append(struct.pack(f"<{len(window)}H", *window))
    payload.extend((main, main_scales, index, index_scales))
    return b"".join(payload)


def _fp8(t, name, rows, cols):
    return ref_fp8.FP8Matrix(rows, cols, tuple(t[f"{name}.weight"].codes()),
                             tuple(t[f"{name}.scale"].codes()))


def _hc_params(t, layer, kind, dim):
    p = f"layers.{layer}.hc_{kind}"
    return ref_mhc.HcParams(dim, t[f"{p}_fn"].fp32_bits(),
                            t[f"{p}_scale"].fp32_bits(),
                            t[f"{p}_base"].fp32_bits())


def _ffn_params(t, layer, shape):
    d, _, _, _, _, _, _, _, fi, fe = shape
    f = _ffn(layer)
    experts = tuple(ref_moe.FP4Expert(*(
        ref_expert.FP4Matrix(*_mat_dims(m, d, fi),
                             t[f"{f}.experts.{e}.{m}.weight"].codes(),
                             t[f"{f}.experts.{e}.{m}.scale"].codes())
        for m in MATRICES)) for e in range(fe))
    shared = tuple(_fp8(t, f"{f}.shared_experts.{m}", *_mat_dims(m, d, fi))
                   for m in MATRICES)
    return ref_swa_block.SwaBlockFfnParams(
        _hc_params(t, layer, "ffn", d),
        t[f"layers.{layer}.ffn_norm.weight"].codes(),
        ref_router.GateMatrix(fe, d, t[f"{f}.gate.weight"].codes()),
        t[f"{f}.gate.bias"].codes(), experts, *shared, False,
        t[f"{f}.gate.bias_vl"].codes())


def _full_params(t, layer, wo_a, shape):
    d, r, a, l, g, o, h, i = shape[:8]
    p, q = _attn(layer), a * l
    kv = ref_kv.Ratio1KvParams(
        t[f"{p}.compressor.wkv.weight"].codes(),
        t[f"{p}.compressor.norm.weight"].codes(),
        t[f"{p}.indexer.wk.weight"].codes(),
        t[f"{p}.indexer.k_norm.weight"].codes())
    attention = ref_full.Ratio1AttentionParams(
        wq_a=_fp8(t, f"{p}.wq_a", r, d),
        q_norm_weight_bf16=t[f"{p}.q_norm.weight"].codes(),
        wq_b=_fp8(t, f"{p}.wq_b", q, r),
        wkv=_fp8(t, f"{p}.wkv", l, d),
        kv_norm_weight_bf16=t[f"{p}.kv_norm.weight"].codes(),
        indexer=ref_indexer.FullIndexerParams(
            _fp8(t, f"{p}.indexer.wq_b", h * i, r),
            t[f"{p}.indexer.weights_proj.weight"].codes()),
        wo_a=ref_grouped.Bf16GroupedMatrix(g, o, q // g, wo_a),
        wo_b=_fp8(t, f"{p}.wo_b", d, g * o),
        sink_bits=t[f"{p}.attn_sink"].codes())
    runtime = ref_runtime.Ratio1AttentionRuntimeParams(kv, attention)
    sublayer = ref_full_sublayer.Ratio1AttentionSublayerParams(
        _hc_params(t, layer, "attn", d),
        t[f"layers.{layer}.attn_norm.weight"].codes(), runtime)
    return ref_block.Ratio1BlockParams(sublayer, _ffn_params(t, layer, shape))


def _reuse_params(t, layer, wo_a, shape):
    d, r, a, l, g, o = shape[:6]
    p, q = _attn(layer), a * l
    reuse = ref_reuse.Ratio1ReuseAttentionParams(
        wq_a=_fp8(t, f"{p}.wq_a", r, d),
        q_norm_weight_bf16=t[f"{p}.q_norm.weight"].codes(),
        wq_b=_fp8(t, f"{p}.wq_b", q, r),
        wkv=_fp8(t, f"{p}.wkv", l, d),
        kv_norm_weight_bf16=t[f"{p}.kv_norm.weight"].codes(),
        wo_a=ref_grouped.Bf16GroupedMatrix(g, o, q // g, wo_a),
        wo_b=_fp8(t, f"{p}.wo_b", d, g * o),
        sink_bits=t[f"{p}.attn_sink"].codes())
    sublayer = ref_sublayer.Ratio1ReuseAttentionSublayerParams(
        _hc_params(t, layer, "attn", d),
        t[f"layers.{layer}.attn_norm.weight"].codes(), reuse)
    return ref_reuse_block.Ratio1ReuseBlockParams(
        sublayer, _ffn_params(t, layer, shape))


def _oracle(ctx, rows, converted, seed):
    """薄组合已有 Full / Reuse Block；共享材料只在同一步内借用。"""
    shape = ctx.shape
    params = ref_group.DecoderGroupParams(
        _full_params(ctx.tensors, FULL, converted[FULL], shape),
        tuple(_reuse_params(ctx.tensors, layer, converted[layer], shape)
              for layer in LAYERS[1:]))
    position0, _, windows, prefixes = seed
    main, main_scales, index, index_scales = prefixes
    state = ref_group.DecoderGroupState(
        ref_runtime.Ratio1AttentionRuntimeState(
            position0, main, main_scales, index, index_scales, windows[0]),
        tuple(ref_reuse_runtime.Ratio1ReuseAttentionRuntimeState(
            position0, windows[index]) for index in range(1, 4)))
    records = []
    for offset, (residual, pre) in enumerate(rows):
        position = position0 + offset
        if ctx.test_shape:
            trace = ref_group._evaluate(
                residual, pre, position, state, params, observe=True,
                shape=shape[:8], ffn_shape=shape[8:])
        else:
            trace = ref_group.trace_decoder_group_step(
                residual, pre, position, state, params)
        state = trace.output.state
        record = {
            "group_next": state.full.next_position,
            "main_packed": state.full.main_packed,
            "main_scales": state.full.main_scales,
            "index_packed": state.full.index_packed,
            "index_scales": state.full.index_scales,
            "selected": tuple(int(v) & 0xFFFFFFFF for v in trace.selection.selected),
            "candidate_blocks": tuple(int(v) & 0xFFFFFFFF
                                      for v in trace.candidate_blocks),
            "final_residual_bf16": trace.layer_residual_bf16[-1],
            "final_next_pre_bits": trace.layer_next_pre_bits[-1],
        }
        layer_states = (state.full, *state.reuse)
        for index, layer in enumerate(LAYERS):
            layer_state = layer_states[index]
            record.update({
                _key(layer, "next"): layer_state.next_position,
                _key(layer, "swa_bf16"): trace.layer_state_swa_bf16[index],
                _key(layer, "residual_bf16"): trace.layer_residual_bf16[index],
                _key(layer, "current_kv_bf16"): trace.layer_current_kv_bf16[index],
                _key(layer, "next_pre_bits"): trace.layer_next_pre_bits[index],
            })
        records.append(record)
    return records


def _head(op, shape, steps, layer):
    d, r, a, l, g, o, h, i, fi, fe = shape
    return (f"head {PROTOCOL} op={op} layer={layer} d={d} r={r} a={a} l={l} "
            f"g={g} o={o} h={h} i={i} ffn_i={fi} ffn_e={fe} steps={steps}")


def _convert(ctx, layer):
    t, p = ctx.tensors, _attn(layer)
    weight, scale = t[f"{p}.wo_a.weight"], t[f"{p}.wo_a.scale"]
    output = ctx.workdir / f"layer{layer}-wo_a.bf16"
    output.unlink(missing_ok=True)
    descriptor = ctx.workdir / f"convert-{layer}.descriptor"
    descriptor.write_text("\n".join([
        _head("convert-woa", ctx.shape, 1, layer),
        weight.row_line("woa_weight", "f8e4m3"),
        scale.row_line("woa_scale", "f8e8m0"),
        f"output {lib.path_hex(output)}"]) + "\n")
    lib.execute(ctx.exes[0], ["convert-woa", "--descriptor", str(descriptor)])
    return output, lib.verify_fp8_to_bf16(weight, scale, output)


def _row(t, name, key):
    return t[name].row_line(key, DTYPE_TOKEN[t[name].dtype])


def _file_row(path, key, dims):
    return (f"row {key} bf16 {','.join(str(v) for v in dims)} "
            f"{lib.path_hex(path)} 0 {2 * dims[0] * dims[1]}")


def _rows(ctx, converted_paths):
    """执行器固定行序：每层 Attention、mHC、共享 FFN 与专家表。"""
    t, fe = ctx.tensors, ctx.shape[9]
    d, _, a, _, g, o, _, _, _, _ = ctx.shape
    q, mid = a * ctx.shape[3], g * o
    lines = []
    for layer in LAYERS:
        p = _attn(layer)
        for name, key in ATTENTION_KEYS:
            lines += [_row(t, f"{p}.{name}.weight", _key(layer, f"{key}_weight")),
                      _row(t, f"{p}.{name}.scale", _key(layer, f"{key}_scale"))]
        lines.append(_file_row(converted_paths[layer], _key(layer, "woa_bf16"),
                               (mid, q // g)))
        lines += [_row(t, f"{p}.q_norm.weight", _key(layer, "qnorm_weight")),
                  _row(t, f"{p}.kv_norm.weight", _key(layer, "kvnorm_weight")),
                  _row(t, f"{p}.attn_sink", _key(layer, "sink"))]
        if layer == FULL:
            lines += [_row(t, f"{p}.{name}", _key(layer, key))
                      for name, key in FULL_EXTRA_KEYS]
        lines += [_row(t, f"layers.{layer}.hc_attn_fn",
                       _key(layer, "hc_attn_fn")),
                  _row(t, f"layers.{layer}.hc_attn_scale",
                       _key(layer, "hc_attn_scale")),
                  _row(t, f"layers.{layer}.hc_attn_base",
                       _key(layer, "hc_attn_base")),
                  _row(t, f"layers.{layer}.attn_norm.weight",
                       _key(layer, "attn_norm"))]
        f = _ffn(layer)
        lines += [_row(t, f"{f}.gate.weight", _key(layer, "gate_weight")),
                  _row(t, f"{f}.gate.bias", _key(layer, "gate_bias")),
                  _row(t, f"{f}.gate.bias_vl", _key(layer, "gate_bias_vl")),
                  _row(t, f"layers.{layer}.hc_ffn_fn", _key(layer, "hc_ffn_fn")),
                  _row(t, f"layers.{layer}.hc_ffn_base",
                       _key(layer, "hc_ffn_base")),
                  _row(t, f"layers.{layer}.hc_ffn_scale",
                       _key(layer, "hc_ffn_scale")),
                  _row(t, f"layers.{layer}.ffn_norm.weight",
                       _key(layer, "ffn_norm"))]
        for m in MATRICES:
            lines += [_row(t, f"{f}.shared_experts.{m}.weight",
                           _key(layer, f"shared_{m}_weight")),
                      _row(t, f"{f}.shared_experts.{m}.scale",
                           _key(layer, f"shared_{m}_scale"))]
        for e in range(fe):
            for m in MATRICES:
                lines += [_row(t, f"{f}.experts.{e}.{m}.weight",
                               _key(layer, f"expert_{e}_{m}_weight")),
                          _row(t, f"{f}.experts.{e}.{m}.scale",
                               _key(layer, f"expert_{e}_{m}_scale"))]
    return lines


def _sequence(path, rows):
    payload = MAGIC + struct.pack("<II", len(rows), 0) + b"".join(
        struct.pack(f"<{len(residual)}H{len(pre)}I", *residual, *pre)
        for residual, pre in rows)
    path.write_bytes(payload)


def _compare(ctx, text, expected):
    lines = text.splitlines()
    if len(lines) != ctx.steps + 1 or not lines[0].startswith(
            f"{PROTOCOL} response op=run-group "):
        raise lib.CheckFailure("protocol", "response header or line count")
    total = 0
    for offset, (line, want) in enumerate(zip(lines[1:], expected)):
        prefix, got = lib.parse_fields(line)
        if prefix != f"{PROTOCOL} step {offset}":
            raise lib.CheckFailure("protocol", f"step {offset} framing")
        if int(got["group_next"]) != want["group_next"]:
            raise lib.CheckFailure("mismatch", f"step {offset}.group_next")
        for layer in LAYERS:
            next_key = _key(layer, "next")
            if int(got[next_key]) != want[next_key]:
                raise lib.CheckFailure("mismatch", f"step {offset}.{next_key}")
        for name, width in WIDTH.items():
            actual = lib.parse_hex(got[name], width, name)
            total += lib.compare(f"step {offset}.{name}", want[name], actual)
        for layer in LAYERS:
            for name, width in LAYER_WIDTH.items():
                if width is None:
                    continue
                field = _key(layer, name)
                actual = lib.parse_hex(got[field], width, field)
                total += lib.compare(f"step {offset}.{field}", want[field], actual)
    return total


def check(ctx):
    if not 1 <= ctx.steps <= 63:
        raise lib.CheckFailure("argument", "steps must be within 1..63")
    lib.use_bytes_backed_fp4_sequences()
    converted_paths, converted = {}, {}
    for layer in LAYERS:
        converted_paths[layer], converted[layer] = _convert(ctx, layer)
    seed = (_seed(ctx.shape) if ctx.test_shape else
            (0, 0, ((), (), (), ()), (b"", b"", b"", b"")))
    rows = _inputs(ctx.steps, ctx.shape[0])
    inputs = ctx.workdir / "inputs.bin"
    _sequence(inputs, rows)
    descriptor = ctx.workdir / "group.descriptor"
    descriptor.write_text("\n".join([_head("run-group", ctx.shape, ctx.steps, FULL),
                                     *_rows(ctx, converted_paths)]) + "\n")
    seed_args = []
    if ctx.test_shape:
        seed_path = ctx.workdir / "seed.bin"
        seed_path.write_bytes(_seed_rows(*seed))
        seed_args = ["--seed", str(seed_path)]
    outputs = []
    for index, exe in enumerate(ctx.exes):
        text = lib.execute(exe, [
            "run-group", "--descriptor", str(descriptor), "--inputs", str(inputs),
            *seed_args])
        (ctx.workdir / f"response-{index}.txt").write_text(text)
        outputs.append(text)
    expected = _oracle(ctx, rows, converted, seed)
    (ctx.workdir / "expected.json").write_text(json.dumps(expected, default=list) + "\n")
    return sum(_compare(ctx, text, expected) for text in outputs)
