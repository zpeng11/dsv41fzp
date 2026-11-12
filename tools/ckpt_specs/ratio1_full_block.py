"""layer.20 ratio-1 Full 完整 Block：Full Attention 残差子层 + FFN 残差子层的跨步对照。

执行器 `df_ratio1_block_ckpt_exec`；描述符文件协议，输入为一份 `P65SEQ01` 序列文件
（每步人工 `H*D` BF16 残差与显式非默认 `H` FP32 pre），wo_a 转换结果经 `--converted-wo-a` 传入。
参照从规范空状态起步，每步返回的 state 直接作为下一步输入；FFN 路由来自同步 Attention 输出。
"""

import struct

from ref import bf16_grouped_linear as ref_grouped
from ref import expert as ref_expert
from ref import fp8_linear as ref_fp8
from ref import full_indexer as ref_indexer
from ref import mhc as ref_mhc
from ref import moe as ref_moe
from ref import ratio1_attention as ref_attention
from ref import ratio1_attention_runtime as ref_runtime
from ref import ratio1_block as ref_block
from ref import ratio1_kv as ref_kv
from ref import router as ref_router
from tools import ckpt_lib as lib

NAME = "ratio1_full_block"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128, 2304, 384)
TEST_SHAPE = (32, 32, 2, 64, 2, 32, 2, 64, 32, 9)
DEFAULT_STEPS = 1
TEST_STEPS = 5
PROTOCOL = "p0065-ratio1-block-ckpt-v1"
MAGIC = b"P65SEQ01"
LAYER = 20
P = f"layers.{LAYER}"
H, MIX = ref_mhc._H, ref_mhc._MIX
WINDOW, TOPK, CANDIDATE_BLOCK, CANDIDATE_BLOCKS = 128, 512, 8, 2048
PRE_BITS = (0x3F000000, 0xBE800000, 0x3FA00000, 0x3F400000)
MATRICES = ("w1", "w2", "w3")
TOKEN = {"F8_E4M3": "f8e4m3", "F8_E8M0": "f8e8m0", "BF16": "bf16", "F32": "f32", "I8": "i8"}

FIXED_ROWS = (
    ("attn.wq_a.weight", "wqa_weight"), ("attn.wq_a.scale", "wqa_scale"),
    ("attn.wq_b.weight", "wqb_weight"), ("attn.wq_b.scale", "wqb_scale"),
    ("attn.wkv.weight", "wkv_weight"), ("attn.wkv.scale", "wkv_scale"),
    ("attn.wo_a.weight", "woa_weight"), ("attn.wo_a.scale", "woa_scale"),
    ("attn.wo_b.weight", "wob_weight"), ("attn.wo_b.scale", "wob_scale"),
    ("attn.q_norm.weight", "qnorm_weight"), ("attn.kv_norm.weight", "kvnorm_weight"),
    ("attn.attn_sink", "sink"),
    ("attn.indexer.wq_b.weight", "indexer_wqb_weight"),
    ("attn.indexer.wq_b.scale", "indexer_wqb_scale"),
    ("attn.indexer.weights_proj.weight", "indexer_weights_proj"),
    ("attn.indexer.wk.weight", "indexer_wk"), ("attn.indexer.k_norm.weight", "indexer_k_norm"),
    ("attn.compressor.wkv.weight", "compressor_wkv"),
    ("attn.compressor.norm.weight", "compressor_norm"),
    ("hc_attn_fn", "hc_fn"), ("hc_attn_scale", "hc_scale"), ("hc_attn_base", "hc_base"),
    ("attn_norm.weight", "attn_norm"),
    ("ffn.gate.weight", "gate_weight"), ("ffn.gate.bias", "gate_bias"),
    ("ffn.gate.bias_vl", "gate_bias_vl"),
    ("hc_ffn_fn", "hc_ffn_fn"), ("hc_ffn_base", "hc_ffn_base"), ("hc_ffn_scale", "hc_ffn_scale"),
    ("ffn_norm.weight", "ffn_norm"),
    *((f"ffn.shared_experts.{m}.{part}", f"shared_{m}_{part}")
      for m in MATRICES for part in ("weight", "scale")),
)

WIDTH = {
    "main_packed": 1, "main_scales": 1, "index_packed": 1, "index_scales": 1, "swa_bf16": 2,
    "residual_bf16": 2, "next_pre_bits": 4, "current_kv_bf16": 2, "selected": 4,
    "candidate_blocks": 4, "attention_residual_bf16": 2, "attention_pre_bits": 4,
}
META = ("next", "pool_position", "pool_visible")
FIELDS = ("main_packed", "main_scales", "index_packed", "index_scales", "swa_bf16",
          "residual_bf16", "next_pre_bits", "current_kv_bf16", "selected", "candidate_blocks")
TRACE_FIELDS = ("attention_residual_bf16", "attention_pre_bits")


def _matrix_shape(matrix, ffn_i, d):
    return (d, ffn_i) if matrix == "w2" else (ffn_i, d)


def layout(shape):
    """按首选 dtype 宽度降序排列：合成 checkpoint 顺序落盘，执行器要求区间偏移按 dtype 对齐。"""
    d, r, a, l, g, o, h, i, ffn_i, ffn_e = shape
    q, mid = a * l, g * o
    hc = ("F32", "BF16")
    result = {}

    def fp8(name, rows, cols):
        result[f"{P}.{name}.weight"] = (("F8_E4M3",), (rows, cols))
        result[f"{P}.{name}.scale"] = (("F8_E8M0",), (rows // 32, cols // 32))

    for name, rows, cols in (("attn.wq_a", r, d), ("attn.wq_b", q, r), ("attn.wkv", l, d),
                             ("attn.wo_a", mid, q // g), ("attn.wo_b", d, mid),
                             ("attn.indexer.wq_b", h * i, r)):
        fp8(name, rows, cols)
    for name, dims in (("attn.q_norm.weight", (r,)), ("attn.kv_norm.weight", (l,)),
                       ("attn.indexer.weights_proj.weight", (h, d)),
                       ("attn.indexer.wk.weight", (i, l)), ("attn.indexer.k_norm.weight", (i,)),
                       ("attn.compressor.wkv.weight", (l, d)),
                       ("attn.compressor.norm.weight", (l,)), ("attn_norm.weight", (d,)),
                       ("ffn_norm.weight", (d,)), ("ffn.gate.weight", (ffn_e, d))):
        result[f"{P}.{name}"] = (("BF16",), dims)
    result[f"{P}.attn.attn_sink"] = (("F32",), (a,))
    result[f"{P}.ffn.gate.bias"] = (("F32",), (ffn_e,))
    result[f"{P}.ffn.gate.bias_vl"] = (("F32",), (ffn_e,))
    for part in ("attn", "ffn"):
        result[f"{P}.hc_{part}_fn"] = (hc, (MIX, H * d))
        result[f"{P}.hc_{part}_base"] = (hc, (MIX,))
        result[f"{P}.hc_{part}_scale"] = (hc, (3,))
    for matrix in MATRICES:
        fp8(f"ffn.shared_experts.{matrix}", *_matrix_shape(matrix, ffn_i, d))
    for expert in range(ffn_e):
        for matrix in MATRICES:
            rows, cols = _matrix_shape(matrix, ffn_i, d)
            name = f"{P}.ffn.experts.{expert}.{matrix}"
            result[f"{name}.weight"] = (("I8",), (rows, cols // 2))
            result[f"{name}.scale"] = (("F8_E8M0",), (rows, cols // 32))
    return result


def _rows(ffn_e):
    """运行描述符的行顺序：固定 Attention/FFN 行后接每个 routed 专家六行。"""
    rows = [(f"{P}.{name}", key) for name, key in FIXED_ROWS]
    for expert in range(ffn_e):
        for matrix in MATRICES:
            for part in ("weight", "scale"):
                rows.append((f"{P}.ffn.experts.{expert}.{matrix}.{part}",
                             f"expert_{expert}_{matrix}_{part}"))
    return rows


def _inputs(steps, d):
    """每步 H 份 copy 的确定性有限 BF16 残差（符号/指数/尾数随列、copy、位置轮转），pre 固定为 PRE_BITS。"""
    rows = []
    for position in range(steps):
        residual = tuple(
            (int((column + 2 * copy + position) % 5 == 0) << 15)
            | ((120 + ((column // 32 + copy + position) % 6)) << 7)
            | ((29 * column + 17 * copy + 3 + 11 * position) % 128)
            for copy in range(H) for column in range(d))
        rows.append((residual, PRE_BITS))
    return rows


def _params(t, wo_a, shape):
    d, r, a, l, g, o, h, i, ffn_i, ffn_e = shape
    q = a * l

    def codes(name):
        return t[f"{P}.{name}"].codes()

    def fp8(name, rows, cols):
        return ref_fp8.FP8Matrix(rows, cols, codes(f"{name}.weight"), codes(f"{name}.scale"))

    def hc(part):
        return ref_mhc.HcParams(d, *(t[f"{P}.hc_{part}_{k}"].fp32_bits()
                                     for k in ("fn", "scale", "base")))

    def fp4(expert, matrix):
        rows, cols = _matrix_shape(matrix, ffn_i, d)
        name = f"ffn.experts.{expert}.{matrix}"
        return ref_expert.FP4Matrix(rows, cols, codes(f"{name}.weight"), codes(f"{name}.scale"))

    attention = ref_attention.Ratio1AttentionParams(
        wq_a=fp8("attn.wq_a", r, d), q_norm_weight_bf16=codes("attn.q_norm.weight"),
        wq_b=fp8("attn.wq_b", q, r), wkv=fp8("attn.wkv", l, d),
        kv_norm_weight_bf16=codes("attn.kv_norm.weight"),
        indexer=ref_indexer.FullIndexerParams(fp8("attn.indexer.wq_b", h * i, r),
                                              codes("attn.indexer.weights_proj.weight")),
        wo_a=ref_grouped.Bf16GroupedMatrix(g, o, q // g, wo_a),
        wo_b=fp8("attn.wo_b", d, g * o), sink_bits=codes("attn.attn_sink"))
    kv = ref_kv.Ratio1KvParams(codes("attn.compressor.wkv.weight"),
                               codes("attn.compressor.norm.weight"),
                               codes("attn.indexer.wk.weight"),
                               codes("attn.indexer.k_norm.weight"))
    sublayer = ref_block.Ratio1AttentionSublayerParams(
        hc("attn"), codes("attn_norm.weight"),
        ref_runtime.Ratio1AttentionRuntimeParams(kv, attention))
    experts = tuple(ref_moe.FP4Expert(*(fp4(e, m) for m in MATRICES)) for e in range(ffn_e))
    shared = (fp8(f"ffn.shared_experts.{m}", *_matrix_shape(m, ffn_i, d)) for m in MATRICES)
    ffn = ref_block.SwaBlockFfnParams(
        hc("ffn"), codes("ffn_norm.weight"),
        ref_router.GateMatrix(ffn_e, d, codes("ffn.gate.weight")), codes("ffn.gate.bias"),
        experts, *shared, False, codes("ffn.gate.bias_vl"))
    return ref_block.Ratio1BlockParams(sublayer, ffn)


def _finite(position, record):
    """参照成功值域：残差允许 Inf 不允许 NaN，其余 BF16 / FP32 字段须有限。"""
    bad = [name for name in ("swa_bf16", "current_kv_bf16", "attention_residual_bf16")
           if any((v & 0x7F80) == 0x7F80 for v in record[name])]
    bad += [name for name in ("next_pre_bits", "attention_pre_bits")
            if any((v & 0x7FFFFFFF) >= 0x7F800000 for v in record[name])]
    if any((v & 0x7FFF) > 0x7F80 for v in record["residual_bf16"]):
        bad.append("residual_bf16")
    if bad:
        raise lib.CheckFailure("oracle", f"step {position}: nonfinite {','.join(bad)}")


def _oracle(ctx, inputs, wo_a):
    shape = ctx.shape
    model = shape == MODEL_SHAPE
    params = _params(ctx.tensors, wo_a, shape)
    state = ref_runtime.Ratio1AttentionRuntimeState(0, (), (), (), (), ())
    records = []
    for position, (residual, pre) in enumerate(inputs):
        if model:
            traced = ref_block.trace_ratio1_block_step(residual, pre, position, state, params)
        else:
            traced = ref_block._evaluate(residual, pre, position, state, params,
                                         shape=shape[:8], ffn_shape=shape[8:], observe=True)
        out = traced.output
        state, pool = out.state, out.selection.pool
        record = {
            "next": state.next_position, "pool_position": pool.position,
            "pool_visible": pool.visible_rows,
            "main_packed": state.main_packed, "main_scales": state.main_scales,
            "index_packed": state.index_packed, "index_scales": state.index_scales,
            "swa_bf16": state.swa_bf16, "residual_bf16": out.residual_bf16,
            "next_pre_bits": out.next_pre_bits, "current_kv_bf16": out.current_kv_bf16,
            "selected": tuple(int(v) & 0xFFFFFFFF for v in out.selection.selected),
            "candidate_blocks": tuple(int(v) & 0xFFFFFFFF for v in pool.blocks),
            "attention_residual_bf16": traced.attention_residual_bf16,
            "attention_pre_bits": traced.attention_pre_bits,
        }
        _finite(position, record)
        records.append(record)
    return records


def _fields(shape, steps, trace):
    d, r, a, l, g, o, h, i, ffn_i, ffn_e = shape
    return (f"layer={LAYER} d={d} r={r} a={a} l={l} g={g} o={o} h={h} i={i} "
            f"ffn_i={ffn_i} ffn_e={ffn_e} steps={steps} trace={trace}")


def _convert(ctx):
    weight, scale = ctx.tensors[f"{P}.attn.wo_a.weight"], ctx.tensors[f"{P}.attn.wo_a.scale"]
    output = ctx.workdir / "wo_a.bf16"
    output.unlink(missing_ok=True)
    descriptor = ctx.workdir / "convert-woa.descriptor"
    descriptor.write_text("\n".join([
        f"head {PROTOCOL} op=convert-woa {_fields(ctx.shape, 1, 0)}",
        weight.row_line("woa_weight", "f8e4m3"), scale.row_line("woa_scale", "f8e8m0"),
        f"output {lib.path_hex(output)}"]) + "\n")
    lib.execute(ctx.exes[0], ["convert-woa", "--descriptor", str(descriptor)])
    return output, lib.verify_fp8_to_bf16(weight, scale, output)


def _sequence(path, inputs):
    path.write_bytes(MAGIC + struct.pack("<II", len(inputs), 0) + b"".join(
        struct.pack(f"<{len(residual)}H{len(pre)}I", *residual, *pre)
        for residual, pre in inputs))


def _counts(shape, position):
    d, _, _, l, _, _, _, i, _, _ = shape
    rows = position + 1
    blocks = (rows + CANDIDATE_BLOCK - 1) // CANDIDATE_BLOCK
    return {
        "main_packed": rows * l // 2, "main_scales": rows * l // 16,
        "index_packed": rows * i // 2, "index_scales": rows * i // 32,
        "swa_bf16": min(rows, WINDOW - 1) * l, "residual_bf16": H * d, "next_pre_bits": H,
        "current_kv_bf16": l, "selected": min(TOPK, rows),
        "candidate_blocks": min(CANDIDATE_BLOCKS, blocks),
        "attention_residual_bf16": H * d, "attention_pre_bits": H,
    }


def _compare(ctx, text, expected, trace):
    lines = text.splitlines()
    head = f"{PROTOCOL} response op=run {_fields(ctx.shape, ctx.steps, trace)}"
    if len(lines) != ctx.steps + 1 or lines[0] != head:
        raise lib.CheckFailure("protocol", "response header or line count")
    names = FIELDS + (TRACE_FIELDS if trace else ())
    total = 0
    for position, (line, want) in enumerate(zip(lines[1:], expected)):
        prefix, got = lib.parse_fields(line)
        if prefix != f"{PROTOCOL} step {position}" or tuple(got) != META + names:
            raise lib.CheckFailure("protocol", f"step {position} framing")
        for key in META:
            if int(got[key]) != want[key]:
                raise lib.CheckFailure("mismatch", f"step {position}.{key}")
        counts = _counts(ctx.shape, position)
        for name in names:
            actual = lib.parse_hex(got[name], WIDTH[name], name)
            if len(actual) != counts[name]:
                raise lib.CheckFailure("protocol", f"step {position}.{name} count")
            total += lib.compare(f"trace={trace} step {position}.{name}", want[name], actual)
    return total


def check(ctx):
    if not 1 <= ctx.steps <= 63:
        raise lib.CheckFailure("argument", "steps must be within 1..63")
    lib.use_bytes_backed_fp4_sequences()
    converted_path, wo_a = _convert(ctx)
    inputs = _inputs(ctx.steps, ctx.shape[0])
    expected = _oracle(ctx, inputs, wo_a)
    sequence = ctx.workdir / "inputs.bin"
    _sequence(sequence, inputs)
    t = ctx.tensors
    rows = [t[name].row_line(key, TOKEN[t[name].dtype]) for name, key in _rows(ctx.shape[9])]
    total = 0
    for trace in (0, 1):
        descriptor = ctx.workdir / f"run-{trace}.descriptor"
        descriptor.write_text("\n".join([
            f"head {PROTOCOL} op=run {_fields(ctx.shape, ctx.steps, trace)}", *rows]) + "\n")
        for exe in ctx.exes:
            text = lib.execute(exe, [
                "run", "--descriptor", str(descriptor), "--inputs", str(sequence),
                "--converted-wo-a", str(converted_path), "--trace", str(trace)])
            total += _compare(ctx, text, expected, trace)
    return total
