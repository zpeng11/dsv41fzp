"""layer.20 ratio-1 Full 运行时 → layer.21 ratio-1 Reuse 完整 Block（Attention + FFN）。

执行器 `df_ratio1_reuse_block_ckpt_exec`；描述符文件协议，输入为一份 `P67SEQ01` 序列文件
（每步 layer.20 token、layer.21 残差与 incoming pre）。layer.20 由参照逐步计算，layer.21
借用其已提交的 main 前缀与正式选择。
"""

import struct

from ref import bf16_grouped_linear as ref_grouped
from ref import expert as ref_expert
from ref import fp8_linear as ref_fp8
from ref import full_indexer as ref_indexer
from ref import mhc as ref_mhc
from ref import moe as ref_moe
from ref import ratio1_attention as ref_full
from ref import ratio1_attention_runtime as ref_runtime
from ref import ratio1_kv as ref_kv
from ref import ratio1_reuse_attention as ref_reuse
from ref import ratio1_reuse_attention_runtime as ref_reuse_runtime
from ref import ratio1_reuse_attention_sublayer as ref_sublayer
from ref import ratio1_reuse_block as ref_block
from ref import router as ref_router
from ref import swa_block as ref_swa_block
from tools import ckpt_lib as lib

NAME = "ratio1_reuse_block"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128, 2304, 384)
TEST_SHAPE = (32, 32, 2, 64, 2, 32, 2, 64, 32, 8)
DEFAULT_STEPS = 1
TEST_STEPS = 3
PROTOCOL = "p0067-ratio1-reuse-block-ckpt-v1"
MAGIC = b"P67SEQ01"
SOURCE, REUSE = 20, 21
H, MIX = ref_mhc._H, ref_mhc._MIX
PRE_BITS = (0x3F000000, 0xBE800000, 0x3FA00000, 0x3F400000)
HC_DTYPES = ("F32", "BF16")
MATRICES = ("w1", "w2", "w3")
FFN = f"layers.{REUSE}.ffn"

ATTENTION_KEYS = (("wq_a", "wqa"), ("wq_b", "wqb"), ("wkv", "wkv"), ("wo_a", "woa"),
                  ("wo_b", "wob"))
SOURCE_EXTRA_KEYS = (
    ("indexer.wq_b.weight", "indexer_wqb_weight"),
    ("indexer.wq_b.scale", "indexer_wqb_scale"),
    ("indexer.weights_proj.weight", "indexer_weights_proj"),
    ("indexer.wk.weight", "indexer_wk"),
    ("indexer.k_norm.weight", "indexer_k_norm"),
    ("compressor.wkv.weight", "compressor_wkv"),
    ("compressor.norm.weight", "compressor_norm"))

WIDTH = {
    "main_packed": 1, "main_scales": 1, "index_packed": 1, "index_scales": 1,
    "swa_bf16": 2, "hidden_bf16": 2, "current_kv_bf16": 2, "selected": 4,
    "candidate_blocks": 4, "r_swa_bf16": 2, "r_residual_bf16": 2, "r_next_pre_bits": 4,
    "r_current_kv_bf16": 2,
}
META = ("next", "pool_position", "pool_visible", "r_next", "r_selection_position",
        "r_selection_visible")
DTYPE_TOKEN = {"F8_E4M3": "f8e4m3", "F8_E8M0": "f8e8m0", "BF16": "bf16", "F32": "f32",
               "I8": "i8"}


def _attn(layer):
    return f"layers.{layer}.attn"


def _hc(kind):
    p = f"layers.{REUSE}.hc_{kind}"
    return f"{p}_fn", f"{p}_scale", f"{p}_base"


def _fp8_layout(name, rows, cols):
    return {f"{name}.weight": (("F8_E4M3",), (rows, cols)),
            f"{name}.scale": (("F8_E8M0",), (rows // 32, cols // 32))}


def layout(shape):
    """按元素宽度降序返回：合成 checkpoint 顺序排布张量，执行器要求行偏移按 dtype 对齐。"""
    d, r, a, l, g, o, h, i, fi, fe = shape
    q, mid = a * l, g * o
    fp8 = {"wq_a": (r, d), "wq_b": (q, r), "wkv": (l, d), "wo_a": (mid, q // g),
           "wo_b": (d, mid)}
    result = {}
    for layer in (SOURCE, REUSE):
        p = _attn(layer)
        for name, (rows, cols) in fp8.items():
            result.update(_fp8_layout(f"{p}.{name}", rows, cols))
        result[f"{p}.q_norm.weight"] = (("BF16",), (r,))
        result[f"{p}.kv_norm.weight"] = (("BF16",), (l,))
        result[f"{p}.attn_sink"] = (("F32",), (a,))
    p = _attn(SOURCE)
    result.update(_fp8_layout(f"{p}.indexer.wq_b", h * i, r))
    result[f"{p}.indexer.weights_proj.weight"] = (("BF16",), (h, d))
    result[f"{p}.indexer.wk.weight"] = (("BF16",), (i, l))
    result[f"{p}.indexer.k_norm.weight"] = (("BF16",), (i,))
    result[f"{p}.compressor.wkv.weight"] = (("BF16",), (l, d))
    result[f"{p}.compressor.norm.weight"] = (("BF16",), (l,))
    for kind, norm in (("attn", "attn_norm"), ("ffn", "ffn_norm")):
        fn, scale, base = _hc(kind)
        result[fn] = (HC_DTYPES, (MIX, H * d))
        result[scale] = (HC_DTYPES, (3,))
        result[base] = (HC_DTYPES, (MIX,))
        result[f"layers.{REUSE}.{norm}.weight"] = (("BF16",), (d,))
    f = FFN
    result[f"{f}.gate.weight"] = (("BF16",), (fe, d))
    result[f"{f}.gate.bias"] = (("F32",), (fe,))
    result[f"{f}.gate.bias_vl"] = (("F32",), (fe,))
    for m in MATRICES:
        rows, cols = (d, fi) if m == "w2" else (fi, d)
        result.update(_fp8_layout(f"{f}.shared_experts.{m}", rows, cols))
        for e in range(fe):
            result[f"{f}.experts.{e}.{m}.weight"] = (("I8",), (rows, cols // 2))
            result[f"{f}.experts.{e}.{m}.scale"] = (("F8_E8M0",), (rows, cols // 32))
    return result


def _inputs(steps, dim):
    """layer.20 token 与 layer.21 残差的确定性有限 BF16 配方，pre 为固定非默认值。"""
    rows = []
    for position in range(steps):
        token = tuple(
            (int((index + position) % 5 == 0) << 15)
            | ((118 + ((index * 5 + position * 3) % 7)) << 7)
            | ((37 * index + 11 * position + 13) % 128) for index in range(dim))
        residual = tuple(
            (int((column + 2 * copy + position) % 5 == 0) << 15)
            | ((120 + ((column // 32 + copy + position) % 6)) << 7)
            | ((29 * column + 17 * copy + 3 + 11 * position) % 128)
            for copy in range(H) for column in range(dim))
        rows.append((token, residual, PRE_BITS))
    return rows


def _fp8(t, name, rows, cols):
    return ref_fp8.FP8Matrix(rows, cols, tuple(t[f"{name}.weight"].codes()),
                             tuple(t[f"{name}.scale"].codes()))


def _source_params(t, wo_a, shape):
    d, r, a, l, g, o, h, i = shape[:8]
    p, q = _attn(SOURCE), a * l
    kv = ref_kv.Ratio1KvParams(
        t[f"{p}.compressor.wkv.weight"].codes(), t[f"{p}.compressor.norm.weight"].codes(),
        t[f"{p}.indexer.wk.weight"].codes(), t[f"{p}.indexer.k_norm.weight"].codes())
    attention = ref_full.Ratio1AttentionParams(
        wq_a=_fp8(t, f"{p}.wq_a", r, d), q_norm_weight_bf16=t[f"{p}.q_norm.weight"].codes(),
        wq_b=_fp8(t, f"{p}.wq_b", q, r), wkv=_fp8(t, f"{p}.wkv", l, d),
        kv_norm_weight_bf16=t[f"{p}.kv_norm.weight"].codes(),
        indexer=ref_indexer.FullIndexerParams(
            _fp8(t, f"{p}.indexer.wq_b", h * i, r),
            t[f"{p}.indexer.weights_proj.weight"].codes()),
        wo_a=ref_grouped.Bf16GroupedMatrix(g, o, q // g, wo_a),
        wo_b=_fp8(t, f"{p}.wo_b", d, g * o), sink_bits=t[f"{p}.attn_sink"].codes())
    return ref_runtime.Ratio1AttentionRuntimeParams(kv, attention)


def _hc_params(t, kind, dim):
    fn, scale, base = _hc(kind)
    return ref_mhc.HcParams(dim, t[fn].fp32_bits(), t[scale].fp32_bits(), t[base].fp32_bits())


def _block_params(t, wo_a, shape):
    d, r, a, l, g, o, _, _, fi, fe = shape
    p, q, f = _attn(REUSE), a * l, FFN
    reuse = ref_reuse.Ratio1ReuseAttentionParams(
        wq_a=_fp8(t, f"{p}.wq_a", r, d), q_norm_weight_bf16=t[f"{p}.q_norm.weight"].codes(),
        wq_b=_fp8(t, f"{p}.wq_b", q, r), wkv=_fp8(t, f"{p}.wkv", l, d),
        kv_norm_weight_bf16=t[f"{p}.kv_norm.weight"].codes(),
        wo_a=ref_grouped.Bf16GroupedMatrix(g, o, q // g, wo_a),
        wo_b=_fp8(t, f"{p}.wo_b", d, g * o), sink_bits=t[f"{p}.attn_sink"].codes())
    attention = ref_sublayer.Ratio1ReuseAttentionSublayerParams(
        _hc_params(t, "attn", d), t[f"layers.{REUSE}.attn_norm.weight"].codes(), reuse)

    def dims(m):
        return (d, fi) if m == "w2" else (fi, d)

    experts = tuple(ref_moe.FP4Expert(*(
        ref_expert.FP4Matrix(*dims(m), t[f"{f}.experts.{e}.{m}.weight"].codes(),
                             t[f"{f}.experts.{e}.{m}.scale"].codes())
        for m in MATRICES)) for e in range(fe))
    shared = tuple(_fp8(t, f"{f}.shared_experts.{m}", *dims(m)) for m in MATRICES)
    ffn = ref_swa_block.SwaBlockFfnParams(
        _hc_params(t, "ffn", d), t[f"layers.{REUSE}.ffn_norm.weight"].codes(),
        ref_router.GateMatrix(fe, d, t[f"{f}.gate.weight"].codes()),
        t[f"{f}.gate.bias"].codes(), experts, *shared, False, t[f"{f}.gate.bias_vl"].codes())
    return ref_block.Ratio1ReuseBlockParams(attention, ffn)


def _oracle(ctx, rows, converted):
    """layer.20 Full 运行时逐步提交状态，layer.21 Block 借用其 main 前缀与正式选择。"""
    shape, model = ctx.shape, ctx.shape == MODEL_SHAPE
    source_params = _source_params(ctx.tensors, converted[SOURCE], shape)
    block_params = _block_params(ctx.tensors, converted[REUSE], shape)
    source_state = ref_runtime.Ratio1AttentionRuntimeState(0, (), (), (), (), ())
    reuse_state = ref_reuse_runtime.Ratio1ReuseAttentionRuntimeState(0, ())
    records = []
    for position, (token, residual, pre) in enumerate(rows):
        if model:
            full = ref_runtime.ratio1_attention_step(token, position, source_state,
                                                     source_params)
        else:
            full = ref_runtime._evaluate(token, position, source_state, source_params,
                                         shape=shape[:8], observe=False)
        source_state, attention = full.state, full.attention
        shared = ref_reuse_runtime.Ratio1ReuseAttentionSharedHistory(
            source_state.main_packed, source_state.main_scales)
        selection = ref_reuse.make_ratio1_reuse_selection(attention)
        if model:
            out = ref_block.ratio1_reuse_block_step(residual, pre, position, reuse_state,
                                                    shared, selection, block_params)
        else:
            out = ref_block._evaluate(residual, pre, position, reuse_state, shared, selection,
                                      block_params, shape=shape[:6], ffn_shape=shape[8:])
        reuse_state = out.state
        pool = attention.selection.pool
        records.append({
            "next": source_state.next_position, "pool_position": pool.position,
            "pool_visible": pool.visible_rows, "r_next": reuse_state.next_position,
            "r_selection_position": selection.position,
            "r_selection_visible": selection.visible_rows,
            "main_packed": source_state.main_packed, "main_scales": source_state.main_scales,
            "index_packed": source_state.index_packed,
            "index_scales": source_state.index_scales, "swa_bf16": source_state.swa_bf16,
            "hidden_bf16": attention.hidden_bf16, "current_kv_bf16": attention.current_kv_bf16,
            "selected": tuple(int(v) & 0xFFFFFFFF for v in attention.selection.selected),
            "candidate_blocks": tuple(int(v) & 0xFFFFFFFF for v in pool.blocks),
            "r_swa_bf16": reuse_state.swa_bf16, "r_residual_bf16": out.residual_bf16,
            "r_next_pre_bits": out.next_pre_bits, "r_current_kv_bf16": out.current_kv_bf16,
        })
    return records


def _head(op, shape, steps):
    d, r, a, l, g, o, h, i, fi, fe = shape
    return (f"head {PROTOCOL} op={op} source={SOURCE} reuse={REUSE} d={d} r={r} a={a} l={l} "
            f"g={g} o={o} h={h} i={i} ffn_i={fi} ffn_e={fe} steps={steps} trace=0")


def _convert(ctx, layer):
    t, p = ctx.tensors, _attn(layer)
    op = "convert-source-woa" if layer == SOURCE else "convert-reuse-woa"
    weight, scale = t[f"{p}.wo_a.weight"], t[f"{p}.wo_a.scale"]
    output = ctx.workdir / f"layer{layer}-wo_a.bf16"
    output.unlink(missing_ok=True)
    descriptor = ctx.workdir / f"convert-{layer}.descriptor"
    descriptor.write_text("\n".join([
        _head(op, ctx.shape, 1),
        weight.row_line("woa_weight", "f8e4m3"), scale.row_line("woa_scale", "f8e8m0"),
        f"output {lib.path_hex(output)}"]) + "\n")
    lib.execute(ctx.exes[0], [op, "--descriptor", str(descriptor)])
    return output, lib.verify_fp8_to_bf16(weight, scale, output)


def _row(t, name, key):
    return t[name].row_line(key, DTYPE_TOKEN[t[name].dtype])


def _rows(ctx):
    """执行器固定行序：layer.20 二十行、layer.21 十三行、Attention mHC/norm 四行、FFN 行。"""
    t, fe = ctx.tensors, ctx.shape[9]
    lines = []
    for layer, key_prefix in ((SOURCE, ""), (REUSE, "reuse_")):
        p = _attn(layer)
        for name, key in ATTENTION_KEYS:
            lines += [_row(t, f"{p}.{name}.weight", f"{key_prefix}{key}_weight"),
                      _row(t, f"{p}.{name}.scale", f"{key_prefix}{key}_scale")]
        lines += [_row(t, f"{p}.q_norm.weight", f"{key_prefix}qnorm_weight"),
                  _row(t, f"{p}.kv_norm.weight", f"{key_prefix}kvnorm_weight"),
                  _row(t, f"{p}.attn_sink", f"{key_prefix}sink")]
        if layer == SOURCE:
            lines += [_row(t, f"{p}.{name}", key) for name, key in SOURCE_EXTRA_KEYS]
    fn, scale, base = _hc("attn")
    lines += [_row(t, fn, "hc_fn"), _row(t, scale, "hc_scale"), _row(t, base, "hc_base"),
              _row(t, f"layers.{REUSE}.attn_norm.weight", "attn_norm")]
    f = FFN
    fn, scale, base = _hc("ffn")
    lines += [_row(t, f"{f}.gate.weight", "gate_weight"), _row(t, f"{f}.gate.bias", "gate_bias"),
              _row(t, f"{f}.gate.bias_vl", "gate_bias_vl"), _row(t, fn, "hc_ffn_fn"),
              _row(t, base, "hc_ffn_base"), _row(t, scale, "hc_ffn_scale"),
              _row(t, f"layers.{REUSE}.ffn_norm.weight", "ffn_norm")]
    for m in MATRICES:
        lines += [_row(t, f"{f}.shared_experts.{m}.weight", f"shared_{m}_weight"),
                  _row(t, f"{f}.shared_experts.{m}.scale", f"shared_{m}_scale")]
    for e in range(fe):
        for m in MATRICES:
            lines += [_row(t, f"{f}.experts.{e}.{m}.weight", f"expert_{e}_{m}_weight"),
                      _row(t, f"{f}.experts.{e}.{m}.scale", f"expert_{e}_{m}_scale")]
    return lines


def _sequence(path, rows):
    payload = MAGIC + struct.pack("<II", len(rows), 0) + b"".join(
        struct.pack(f"<{len(token)}H{len(residual)}H{len(pre)}I", *token, *residual, *pre)
        for token, residual, pre in rows)
    path.write_bytes(payload)


def _compare(ctx, text, expected):
    lines = text.splitlines()
    if len(lines) != ctx.steps + 1 or not lines[0].startswith(
            f"{PROTOCOL} response op=run-block "):
        raise lib.CheckFailure("protocol", "response header or line count")
    total = 0
    for position, (line, want) in enumerate(zip(lines[1:], expected)):
        prefix, got = lib.parse_fields(line)
        if prefix != f"{PROTOCOL} step {position}":
            raise lib.CheckFailure("protocol", f"step {position} framing")
        for key in META:
            if int(got[key]) != want[key]:
                raise lib.CheckFailure("mismatch", f"step {position}.{key}")
        for name, width in WIDTH.items():
            actual = lib.parse_hex(got[name], width, name)
            total += lib.compare(f"step {position}.{name}", want[name], actual)
    return total


def check(ctx):
    if not 1 <= ctx.steps <= 63:
        raise lib.CheckFailure("argument", "steps must be within 1..63")
    lib.use_bytes_backed_fp4_sequences()
    converted_paths, converted = {}, {}
    for layer in (SOURCE, REUSE):
        converted_paths[layer], converted[layer] = _convert(ctx, layer)
    rows = _inputs(ctx.steps, ctx.shape[0])
    expected = _oracle(ctx, rows, converted)
    inputs = ctx.workdir / "inputs.bin"
    _sequence(inputs, rows)
    descriptor = ctx.workdir / "block.descriptor"
    descriptor.write_text("\n".join([_head("run-block", ctx.shape, ctx.steps),
                                     *_rows(ctx)]) + "\n")
    total = 0
    for exe in ctx.exes:
        text = lib.execute(exe, [
            "run-block", "--descriptor", str(descriptor), "--inputs", str(inputs),
            "--converted-source-wo-a", str(converted_paths[SOURCE]),
            "--converted-reuse-wo-a", str(converted_paths[REUSE]), "--trace", "0"])
        total += _compare(ctx, text, expected)
    return total
