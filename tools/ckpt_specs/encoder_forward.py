"""layer.0..19 完整编码器连续单 token 前向，含 layer.1/14 Engram。

执行器 `df_encoder_forward_ckpt_exec`；描述符文件协议，输入为一份 `P77ENC01`
序列文件（每步 H*D residual、H 个 pre、层 1/14 的 C 个当步 Engram 行号与行材料）。
小尺寸运行全部 layer.0..19：空历史连续 5 步，position 127 预填连续 3 步。真实权重
只绑定 layer.14 Engram → ratio-2 Full → layer.15 Reuse，从空历史连续 3 步。
"""

import json
import struct

from ref import bf16_grouped_linear as ref_grouped
from ref import compressed_attention as ref_attention
from ref import compressed_attention_runtime as ref_runtime
from ref import compressed_kv as ref_kv
from ref import compressor as ref_compressor
from ref import encoder_group as ref_encoder
from ref import engram as ref_engram
from ref import fp8_linear as ref_fp8
from ref import full_indexer as ref_indexer
from ref import mhc as ref_mhc
from ref import moe as ref_moe
from ref import ratio2_block as ref_ratio2
from ref import reuse_compressed_attention as ref_reuse
from ref import router as ref_router
from ref import swa_block as ref_swa
from tools import ckpt_lib as lib
from tools.ckpt_specs.ratio1_reuse_block import _ffn_params, _hc_params

NAME = "encoder_forward"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128, 2304, 384, 24, 256)
TEST_SHAPE = (32, 32, 2, 64, 2, 32, 2, 64, 32, 8, 2, 32)
DEFAULT_STEPS = 3
TEST_STEPS = 5
PROTOCOL = "p0077-encoder-forward-ckpt-v1"
MAGIC = b"P77ENC01"
SEED_MAGIC = b"P77SEED1"
SEED_POSITION = 127
SEED_STEPS = 3
WINDOW_ROWS = 127
TOPK = 512
HC_DTYPES = ("F32", "BF16")
MATRICES = ("w1", "w2", "w3")
H, MIX = ref_mhc._H, ref_mhc._MIX
PRE_BITS = (0x3F000000, 0xBE800000, 0x3FA00000, 0x3F400000)
ALL_LAYERS = tuple(range(20))
SWA_LAYERS = (0, 1)
FULL_LAYERS = (2, 8, 14)
REUSE_LAYERS = tuple(layer for layer in ALL_LAYERS
                     if layer not in SWA_LAYERS and layer not in FULL_LAYERS)
ENGRAM_LAYERS = (1, 14)
REAL_LAYERS = (14, 15)
ENGRAM_TABLE_ROWS = {1: 384_006_168, 14: 384_016_682}
# 合成小形状只绑定少量真实行区间，避免生成整张巨大表；模型形状用 §2.1 行数。
TEST_TABLE_ROWS = 64

ATTENTION_KEYS = (("wq_a", "wqa"), ("wq_b", "wqb"), ("wkv", "wkv"),
                  ("wo_b", "wob"))
FULL_KEYS = (
    ("indexer.wq_b.weight", "indexer_wqb_weight"),
    ("indexer.wq_b.scale", "indexer_wqb_scale"),
    ("indexer.weights_proj.weight", "indexer_weights_proj"),
    ("indexer.wk.weight", "indexer_wk"),
    ("indexer.k_norm.weight", "indexer_k_norm"),
    ("compressor.wkv.weight", "compressor_wkv"),
    ("compressor.wgate.weight", "compressor_wgate"),
    ("compressor.norm.weight", "compressor_norm"))
ENGRAM_KEYS = (("wkv.weight", "engram_wkv_weight"),
               ("wkv.scale", "engram_wkv_scale"),
               ("q_weight", "engram_q_weight"),
               ("k_weight", "engram_k_weight"))
DTYPE_TOKEN = {"F8_E4M3": "f8e4m3", "F8_E8M0": "f8e8m0", "BF16": "bf16",
               "F32": "f32", "I8": "i8"}
LAYER_WIDTH = {
    "swa_bf16": 2, "residual_bf16": 2, "next_pre_bits": 4,
    "engram_residual_bf16": 2, "collapsed_bf16": 2, "normalized_bf16": 2,
}
FULL_WIDTH = {
    "pending_kv": 4, "pending_score": 4, "main_packed": 1, "main_scales": 1,
    "index_packed": 1, "index_scales": 1, "selected": 4,
}


def _layers(shape):
    return ALL_LAYERS if tuple(shape) == TEST_SHAPE else REAL_LAYERS


def _layers_for_shape(shape):
    return _layers(shape)


def _is_swa(shape, layer):
    return layer in SWA_LAYERS


def _swa_shape(shape):
    """小尺寸固定 SWA a=64/L=512/g=8；模型形状三层维度与 ratio-2 相同。"""
    d, r, _, _, _, o = shape[:6]
    if tuple(shape) == MODEL_SHAPE:
        return (d, r, 64, 512, 8, o)
    return (d, r, 64, 512, 8, o)


def _attention_shape(shape, layer):
    return _swa_shape(shape) if _is_swa(shape, layer) else shape[:6]


def _layer_width(shape, layer):
    return _attention_shape(shape, layer)[3]


def _attn(layer):
    return f"layers.{layer}.attn"


def _ffn(layer):
    return f"layers.{layer}.ffn"


def _engram(layer):
    return f"layers.{layer}.engram"


def _key(layer, name):
    return f"l{layer}_{name}"


def _ints(values):
    return tuple(int(value) & 0xFFFFFFFF for value in values)


def _fp8_layout(name, rows, cols):
    return {f"{name}.weight": (("F8_E4M3",), (rows, cols)),
            f"{name}.scale": (("F8_E8M0",), (rows // 32, cols // 32))}


def _mat_dims(m, d, fi):
    return (d, fi) if m == "w2" else (fi, d)


def _attention_layout(layer, shape):
    d, r, a, l, g, o = _attention_shape(shape, layer)
    p, q, mid = _attn(layer), a * l, g * o
    fp8 = {"wq_a": (r, d), "wq_b": (q, r), "wkv": (l, d),
           "wo_a": (mid, q // g), "wo_b": (d, mid)}
    result = {}
    for name, (rows, cols) in fp8.items():
        result.update(_fp8_layout(f"{p}.{name}", rows, cols))
    result[f"{p}.q_norm.weight"] = (("BF16",), (r,))
    result[f"{p}.kv_norm.weight"] = (("BF16",), (l,))
    result[f"{p}.attn_sink"] = (("F32",), (a,))
    return result


def _ffn_layout(layer, shape):
    d, fi, fe = shape[0], shape[8], shape[9]
    result = {}
    for kind in ("attn", "ffn"):
        p = f"layers.{layer}.hc_{kind}"
        result[f"{p}_fn"] = (HC_DTYPES, (MIX, H * d))
        result[f"{p}_scale"] = (HC_DTYPES, (3,))
        result[f"{p}_base"] = (HC_DTYPES, (MIX,))
    result[f"layers.{layer}.attn_norm.weight"] = (("BF16",), (d,))
    result[f"layers.{layer}.ffn_norm.weight"] = (("BF16",), (d,))
    f = _ffn(layer)
    result[f"{f}.gate.weight"] = (("BF16",), (fe, d))
    result[f"{f}.gate.bias"] = (("F32",), (fe,))
    result[f"{f}.gate.bias_vl"] = (("F32",), (fe,))
    for m in MATRICES:
        rows, cols = _mat_dims(m, d, fi)
        result.update(_fp8_layout(f"{f}.shared_experts.{m}", rows, cols))
        for e in range(fe):
            result[f"{f}.experts.{e}.{m}.weight"] = (("I8",),
                                                     (rows, cols // 2))
            result[f"{f}.experts.{e}.{m}.scale"] = (("F8_E8M0",),
                                                    (rows, cols // 32))
    return result


def _full_layout(layer, shape):
    d, r, a, l, g, o, h, i = shape[:8]
    p = _attn(layer)
    result = _fp8_layout(f"{p}.indexer.wq_b", h * i, r)
    result[f"{p}.indexer.weights_proj.weight"] = (("BF16",), (h, d))
    result[f"{p}.indexer.wk.weight"] = (("BF16",), (i, l))
    result[f"{p}.indexer.k_norm.weight"] = (("BF16",), (i,))
    result[f"{p}.compressor.wkv.weight"] = (("BF16",), (l, d))
    result[f"{p}.compressor.wgate.weight"] = (("BF16",), (l, d))
    result[f"{p}.compressor.norm.weight"] = (("BF16",), (l,))
    return result


def _table_rows(shape, layer):
    return (ENGRAM_TABLE_ROWS[layer] if tuple(shape) == MODEL_SHAPE
            else TEST_TABLE_ROWS)


def _engram_layout(layer, shape):
    d, c, j = shape[0], shape[10], shape[11]
    n, k = (H + 1) * d, c * j
    rows = _table_rows(shape, layer)
    p = _engram(layer)
    return {f"{p}.embed.weight": (("F8_E4M3",), (rows, j)),
            f"{p}.embed.scale": (("F8_E8M0",), (rows, j // 32)),
            f"{p}.wkv.weight": (("F8_E4M3",), (n, k)),
            f"{p}.wkv.scale": (("F8_E8M0",), (n // 32, k // 32)),
            f"{p}.q_weight": (("BF16",), (H, d)),
            f"{p}.k_weight": (("BF16",), (H, d))}


def layout(shape):
    """所选层的全部只读张量；Engram 表只绑定区间，不读取整表。"""
    result = {}
    for layer in _layers_for_shape(shape):
        result.update(_attention_layout(layer, shape))
        result.update(_ffn_layout(layer, shape))
        if layer in FULL_LAYERS:
            result.update(_full_layout(layer, shape))
        if layer in ENGRAM_LAYERS:
            result.update(_engram_layout(layer, shape))
    return result


def _row(tensor, row):
    """单字节表的一行，作为同一 shard 内的子区间。"""
    import dataclasses
    width = tensor.shape[1]
    return dataclasses.replace(tensor, offset=tensor.offset + row * width,
                               length=width, shape=(width,))


def _fp8(t, name, rows, cols):
    return ref_fp8.FP8Matrix(rows, cols, tuple(t[f"{name}.weight"].codes()),
                             tuple(t[f"{name}.scale"].codes()))


def _row_line(t, name, key):
    return t[name].row_line(key, DTYPE_TOKEN[t[name].dtype])


def _file_row(path, key, dims):
    return (f"row {key} bf16 {','.join(str(v) for v in dims)} "
            f"{lib.path_hex(path)} 0 {2 * dims[0] * dims[1]}")


def _head(op, shape, steps, layer, count):
    d, r, a, l, g, o, h, i, fi, fe, c, j = shape
    return (f"head {PROTOCOL} op={op} layer={layer} layers={count} d={d} r={r} "
            f"a={a} l={l} g={g} o={o} h={h} i={i} ffn_i={fi} ffn_e={fe} "
            f"c={c} j={j} steps={steps}")


def _convert(ctx, layer, count, first):
    t, p = ctx.tensors, _attn(layer)
    weight, scale = t[f"{p}.wo_a.weight"], t[f"{p}.wo_a.scale"]
    output = (ctx.workdir / f"layer{layer}-wo_a.bf16").absolute()
    output.unlink(missing_ok=True)
    descriptor = ctx.workdir / f"convert-{layer}.descriptor"
    descriptor.write_text("\n".join([
        _head("convert-woa", ctx.shape, 1, layer, count),
        weight.row_line("woa_weight", "f8e4m3"),
        scale.row_line("woa_scale", "f8e8m0"),
        f"output {lib.path_hex(output)}"]) + "\n")
    lib.execute(ctx.exes[0], ["convert-woa", "--descriptor", str(descriptor)])
    return output, lib.verify_fp8_to_bf16(weight, scale, output)


def _rows(ctx, layers, converted_paths, first):
    """执行器固定行序：每层 Attention、mHC、Engram、压缩路径与 FFN。"""
    t, shape = ctx.tensors, ctx.shape
    d, _, _, _, _, _ = shape[:6]
    fi, fe = shape[8], shape[9]
    lines = []
    for layer in layers:
        p = _attn(layer)
        a, l, g, o = _attention_shape(shape, layer)[2:]
        q, mid = a * l, g * o
        for name, key in ATTENTION_KEYS:
            lines += [_row_line(t, f"{p}.{name}.weight",
                                _key(layer, f"{key}_weight")),
                      _row_line(t, f"{p}.{name}.scale",
                                _key(layer, f"{key}_scale"))]
        lines.append(_file_row(converted_paths[layer],
                               _key(layer, "woa_bf16"), (mid, q // g)))
        lines += [_row_line(t, f"{p}.q_norm.weight", _key(layer, "qnorm_weight")),
                  _row_line(t, f"{p}.kv_norm.weight", _key(layer, "kvnorm_weight")),
                  _row_line(t, f"{p}.attn_sink", _key(layer, "sink"))]
        if layer in FULL_LAYERS:
            lines += [_row_line(t, f"{p}.{name}", _key(layer, key))
                      for name, key in FULL_KEYS]
        if layer in ENGRAM_LAYERS:
            e = _engram(layer)
            lines += [_row_line(t, f"{e}.{name}", _key(layer, key))
                      for name, key in ENGRAM_KEYS]
        lines += [_row_line(t, f"layers.{layer}.hc_attn_fn",
                            _key(layer, "hc_attn_fn")),
                  _row_line(t, f"layers.{layer}.hc_attn_scale",
                            _key(layer, "hc_attn_scale")),
                  _row_line(t, f"layers.{layer}.hc_attn_base",
                            _key(layer, "hc_attn_base")),
                  _row_line(t, f"layers.{layer}.attn_norm.weight",
                            _key(layer, "attn_norm"))]
        f = _ffn(layer)
        lines += [_row_line(t, f"{f}.gate.weight", _key(layer, "gate_weight")),
                  _row_line(t, f"{f}.gate.bias", _key(layer, "gate_bias")),
                  _row_line(t, f"{f}.gate.bias_vl", _key(layer, "gate_bias_vl")),
                  _row_line(t, f"layers.{layer}.hc_ffn_fn",
                            _key(layer, "hc_ffn_fn")),
                  _row_line(t, f"layers.{layer}.hc_ffn_base",
                            _key(layer, "hc_ffn_base")),
                  _row_line(t, f"layers.{layer}.hc_ffn_scale",
                            _key(layer, "hc_ffn_scale")),
                  _row_line(t, f"layers.{layer}.ffn_norm.weight",
                            _key(layer, "ffn_norm"))]
        for m in MATRICES:
            lines += [_row_line(t, f"{f}.shared_experts.{m}.weight",
                                _key(layer, f"shared_{m}_weight")),
                      _row_line(t, f"{f}.shared_experts.{m}.scale",
                                _key(layer, f"shared_{m}_scale"))]
        for e in range(fe):
            for m in MATRICES:
                lines += [_row_line(t, f"{f}.experts.{e}.{m}.weight",
                                    _key(layer, f"expert_{e}_{m}_weight")),
                          _row_line(t, f"{f}.experts.{e}.{m}.scale",
                                    _key(layer, f"expert_{e}_{m}_scale"))]
    return lines


def _tokens(steps, dim, salt):
    rows = []
    for position in range(steps):
        row = []
        for index in range(dim):
            exponent = 118 + ((index * 5 + position * 3 + salt) % 7)
            fraction = (37 * index + 11 * position + 13 + salt) % 128
            sign = int((index + position + salt) % 5 == 0)
            row.append((sign << 15) | (exponent << 7) | fraction)
        rows.append(tuple(row))
    return rows


def _row_ids(shape, layer, position):
    c = shape[10]
    limit = _table_rows(shape, layer)
    if layer == 1:
        return tuple((limit - 1 - k) if k % 3 == 0 else (k * 17) % limit
                     for k in range(c))
    return tuple((limit - 1 - k) if k % 3 == 0 else (k * 29 + 5) % limit
                 for k in range(c))


def _engram_material(t, shape, layer, ids):
    """按显式行号读取该层表的当步行；未绑定的表以空材料占位。"""
    c, j = shape[10], shape[11]
    name = f"{_engram(layer)}.embed"
    if f"{name}.weight" not in t:
        return bytes(c * j), bytes(c * (j // 32))
    weight, scale = t[f"{name}.weight"], t[f"{name}.scale"]
    return (b"".join(_row(weight, row).read() for row in ids),
            b"".join(_row(scale, row).read() for row in ids))


def _inputs(ctx, steps, position0=0):
    """每步真实 H*D residual、固定 pre 与层 1/14 显式 Engram 行材料。"""
    shape = ctx.shape
    residual = _tokens(steps, H * shape[0], 0)
    rows = []
    for offset in range(steps):
        position = position0 + offset
        ids1 = _row_ids(shape, 1, position)
        ids14 = _row_ids(shape, 14, position)
        codes1, scales1 = _engram_material(ctx.tensors, shape, 1, ids1)
        codes14, scales14 = _engram_material(ctx.tensors, shape, 14, ids14)
        rows.append((residual[offset], PRE_BITS, ids1, codes1, scales1,
                     ids14, codes14, scales14))
    return rows


def _sequence(path, rows, shape):
    payload = [MAGIC, struct.pack("<II", len(rows), 0)]
    for row in rows:
        residual, pre, ids1, codes1, scales1, ids14, codes14, scales14 = row
        payload.append(struct.pack(f"<{len(residual)}H{len(pre)}I",
                                   *residual, *pre))
        payload.append(struct.pack(f"<{len(ids1)}I", *ids1))
        payload.append(struct.pack(f"<{len(ids14)}I", *ids14))
        payload.extend((codes1, scales1, codes14, scales14))
    path.write_bytes(b"".join(payload))


def _seed(shape, layers, position=SEED_POSITION):
    """小尺寸预填：position 127、各层窗口与三个 Full 的待定/压缩历史。"""
    windows = {}
    for layer in layers:
        width = _layer_width(shape, layer)
        rows = min(position, WINDOW_ROWS)
        windows[layer] = tuple(
            (int((layer + row + column) % 2 == 0) << 15)
            | ((120 + ((layer + row // 8 + column // 8) % 4)) << 7)
            | ((31 * column + 13 * row + 7 * layer) % 128)
            for row in range(rows) for column in range(width))
    full = {}
    for layer in layers:
        if layer not in FULL_LAYERS:
            continue
        _, _, _, l, _, _, _, i = shape[:8]
        rows = position // 2
        pending_kv = tuple(0x3F000000 + 17 * column + 5 * layer
                           for column in range(l))
        pending_score = tuple(0x3E800000 + 11 * column + 3 * layer
                              for column in range(l))
        full[layer] = (
            pending_kv, pending_score,
            bytes((17 * row + 31 * column + 5 + layer) % 256
                  for row in range(rows) for column in range(l // 2)),
            bytes(120 + ((row + column + layer) % 7)
                  for row in range(rows) for column in range(l // 16)),
            bytes((11 * row + 29 * column + 3 + layer) % 256
                  for row in range(rows) for column in range(i // 2)),
            bytes(120 + ((3 * row + column + layer) % 8)
                  for row in range(rows) for column in range(i // 32)),
        )
    return position, windows, full


def _seed_rows(position, layers, windows, full):
    payload = [SEED_MAGIC, struct.pack("<IIII", position, len(layers),
                                       len(full), 0)]
    for layer in layers:
        window = windows[layer]
        payload.append(struct.pack(f"<{len(window)}H", *window))
    for layer in layers:
        if layer not in FULL_LAYERS:
            continue
        pending_kv, pending_score, main, main_scales, index, index_scales = (
            full[layer])
        payload.append(struct.pack(f"<{len(pending_kv)}I", *pending_kv))
        payload.append(struct.pack(f"<{len(pending_score)}I", *pending_score))
        payload.extend((main, main_scales, index, index_scales))
    return b"".join(payload)


def _swa_params(t, layer, wo_a, shape):
    """层 0/1 的纯 SWA Block：固定 heads/head_dim，D/R/O 取私有形状。"""
    d, r, _, _, _, _ = shape[:6]
    a, l, g, o = _swa_shape(shape)[2:]
    p, q, mid = _attn(layer), a * l, g * o
    attention = ref_swa.SwaBlockAttentionParams(
        _hc_params(t, layer, "attn", d),
        t[f"layers.{layer}.attn_norm.weight"].codes(),
        _fp8(t, f"{p}.wq_a", r, d),
        t[f"{p}.q_norm.weight"].codes(),
        _fp8(t, f"{p}.wq_b", q, r),
        _fp8(t, f"{p}.wkv", l, d),
        t[f"{p}.kv_norm.weight"].codes(),
        ref_grouped.Bf16GroupedMatrix(g, o, q // g, wo_a),
        _fp8(t, f"{p}.wo_b", d, mid),
        t[f"{p}.attn_sink"].codes())
    return ref_swa.SwaBlockParams(
        attention, _ffn_params(t, layer, shape[:10]))


def _full_params(t, layer, wo_a, shape):
    """ratio-2 Full Block：Compressor、压缩 KV、Indexer 与主注意力。"""
    d, r, a, l, g, o, h, i = shape[:8]
    p, q, mid = _attn(layer), a * l, g * o
    compressor = ref_compressor.CompressorParams(
        t[f"{p}.compressor.wkv.weight"].codes(),
        t[f"{p}.compressor.wgate.weight"].codes(),
        t[f"{p}.compressor.norm.weight"].codes())
    compressed_kv = ref_kv.CompressedKvParams(
        t[f"{p}.indexer.wk.weight"].codes(),
        t[f"{p}.indexer.k_norm.weight"].codes())
    indexer = ref_indexer.FullIndexerParams(
        _fp8(t, f"{p}.indexer.wq_b", h * i, r),
        t[f"{p}.indexer.weights_proj.weight"].codes())
    attention = ref_attention.CompressedAttentionParams(
        _fp8(t, f"{p}.wq_a", r, d),
        t[f"{p}.q_norm.weight"].codes(),
        _fp8(t, f"{p}.wq_b", q, r),
        _fp8(t, f"{p}.wkv", l, d),
        t[f"{p}.kv_norm.weight"].codes(),
        indexer,
        ref_grouped.Bf16GroupedMatrix(g, o, q // g, wo_a),
        _fp8(t, f"{p}.wo_b", d, mid),
        t[f"{p}.attn_sink"].codes())
    runtime = ref_runtime.CompressedAttentionRuntimeParams(
        compressor, compressed_kv, attention)
    return ref_ratio2.Ratio2BlockParams(
        ref_ratio2.Ratio2FullAttentionParams(
            _hc_params(t, layer, "attn", d),
            t[f"layers.{layer}.attn_norm.weight"].codes(), runtime),
        _ffn_params(t, layer, shape[:10]))


def _reuse_params(t, layer, wo_a, shape):
    """ratio-2 Reuse Block：只持有本层注意力参数与 FFN。"""
    d, r, a, l, g, o = shape[:6]
    p, q, mid = _attn(layer), a * l, g * o
    attention = ref_reuse.ReuseCompressedAttentionParams(
        _fp8(t, f"{p}.wq_a", r, d),
        t[f"{p}.q_norm.weight"].codes(),
        _fp8(t, f"{p}.wq_b", q, r),
        _fp8(t, f"{p}.wkv", l, d),
        t[f"{p}.kv_norm.weight"].codes(),
        ref_grouped.Bf16GroupedMatrix(g, o, q // g, wo_a),
        _fp8(t, f"{p}.wo_b", d, mid),
        t[f"{p}.attn_sink"].codes())
    return ref_ratio2.Ratio2ReuseBlockParams(
        ref_ratio2.Ratio2ReuseAttentionParams(
            _hc_params(t, layer, "attn", d),
            t[f"layers.{layer}.attn_norm.weight"].codes(), attention),
        _ffn_params(t, layer, shape[:10]))


def _engram_static(t, layer, shape):
    d, c, j = shape[0], shape[10], shape[11]
    return ref_encoder.EngramStaticParams(
        _fp8(t, f"{_engram(layer)}.wkv", (H + 1) * d, c * j),
        t[f"{_engram(layer)}.q_weight"].codes(),
        t[f"{_engram(layer)}.k_weight"].codes())


def _engram_shape(shape, layer):
    return ref_engram._Shape(H, shape[0], shape[10], shape[11],
                             _table_rows(shape, layer))


def _whole_params(ctx, converted):
    t = ctx.tensors
    params = ref_encoder.EncoderGroupParams(
        _swa_params(t, 0, converted[0], ctx.shape),
        _swa_params(t, 1, converted[1], ctx.shape),
        _engram_static(t, 1, ctx.shape),
        tuple(_full_params(t, layer, converted[layer], ctx.shape)
              for layer in FULL_LAYERS),
        tuple(_reuse_params(t, layer, converted[layer], ctx.shape)
              for layer in REUSE_LAYERS),
        _engram_static(t, 14, ctx.shape))
    return params


def _empty_state(shape):
    l = shape[3]
    pending = (0,) * l
    full = tuple(ref_runtime.CompressedAttentionRuntimeState(
        0, pending, pending, (), (), (), (), ())
        for _ in FULL_LAYERS)
    reuse = tuple(ref_ratio2.Ratio2ReuseState(0, ()) for _ in REUSE_LAYERS)
    return ref_encoder.EncoderGroupState((), (), full, reuse)


def _seed_state(shape, position, windows, full):
    states = []
    for layer in FULL_LAYERS:
        pending_kv, pending_score, main, main_scales, index, index_scales = (
            full[layer])
        states.append(ref_runtime.CompressedAttentionRuntimeState(
            position, pending_kv, pending_score, main, main_scales, index,
            index_scales, windows[layer]))
    reuse = tuple(ref_ratio2.Ratio2ReuseState(position, windows[layer])
                  for layer in REUSE_LAYERS)
    return ref_encoder.EncoderGroupState(windows[0], windows[1], tuple(states),
                                         reuse)


def _record_whole(shape, trace, position):
    record = {
        "final_residual_bf16": trace.output.residual_bf16,
        "final_next_pre_bits": trace.output.next_pre_bits,
    }
    for index, layer in enumerate(ALL_LAYERS):
        record.update({
            _key(layer, "next"): position + 1,
            _key(layer, "swa_bf16"): trace.layer_state_swa_bf16[index],
            _key(layer, "residual_bf16"): trace.layer_residual_bf16[index],
            _key(layer, "next_pre_bits"): trace.layer_next_pre_bits[index],
            _key(layer, "current_kv_bf16"): trace.layer_current_kv_bf16[index],
        })
        if layer == 1:
            record[_key(layer, "engram_residual_bf16")] = (
                trace.layer1_engram_residual_bf16)
        elif layer == 14:
            record[_key(layer, "engram_residual_bf16")] = (
                trace.layer14_engram_residual_bf16)
            record[_key(layer, "collapsed_bf16")] = (
                trace.layer_collapsed_bf16[index])
            record[_key(layer, "normalized_bf16")] = (
                trace.layer_normalized_bf16[index])
        if layer in FULL_LAYERS:
            state = trace.output.state.full[FULL_LAYERS.index(layer)]
            record.update({
                _key(layer, "pending_kv"): state.pending_kv_bits,
                _key(layer, "pending_score"): state.pending_score_bits,
                _key(layer, "main_packed"): state.main_packed,
                _key(layer, "main_scales"): state.main_scales,
                _key(layer, "index_packed"): state.index_packed,
                _key(layer, "index_scales"): state.index_scales,
                _key(layer, "selected"): trace.layer_selected[index],
            })
    return record


def _oracle_whole(ctx, rows, converted, state, position0):
    params = _whole_params(ctx, converted)
    shape = ctx.shape
    records = []
    for offset, row in enumerate(rows):
        position = position0 + offset
        residual, pre, ids1, codes1, scales1, ids14, codes14, scales14 = row
        engram_rows = ref_encoder.EncoderGroupEngramRows(
            ref_engram.EngramRows(ids1, codes1, scales1),
            ref_engram.EngramRows(ids14, codes14, scales14))
        trace = ref_encoder._evaluate(
            residual, pre, position, state, params, engram_rows, observe=True,
            shape=shape[:8], swa_shape=_swa_shape(shape),
            ffn_shape=(shape[8], shape[9]),
            engram1_shape=_engram_shape(shape, 1),
            engram14_shape=_engram_shape(shape, 14))
        state = trace.output.state
        records.append(_record_whole(shape, trace, position))
    return records


def _oracle_pair(ctx, rows, converted):
    t, shape = ctx.tensors, ctx.shape
    params14 = _full_params(t, 14, converted[14], shape)
    params15 = _reuse_params(t, 15, converted[15], shape)
    engram_shape = _engram_shape(shape, 14)
    full_state = ref_runtime.CompressedAttentionRuntimeState(
        0, (0,) * shape[3], (0,) * shape[3], (), (), (), (), ())
    reuse_state = ref_ratio2.Ratio2ReuseState(0, ())
    records = []
    for position, row in enumerate(rows):
        residual, pre, _, _, _, ids14, codes14, scales14 = row
        engram = ref_engram._evaluate(
            residual,
            ref_engram.EngramParams(
                ref_engram.EngramRows(ids14, codes14, scales14),
                _engram_static(t, 14, shape).wkv,
                t[f"{_engram(14)}.q_weight"].codes(),
                t[f"{_engram(14)}.k_weight"].codes()),
            shape=engram_shape, observe=False)
        full_trace = ref_ratio2._evaluate(
            engram, pre, position, full_state, params14, observe=True,
            shape=shape[:8], ffn_shape=(shape[8], shape[9]))
        full = full_trace.output
        shared = ref_ratio2.Ratio2ReuseSharedHistory(
            full.state.main_packed, full.state.main_scales)
        reuse_trace = ref_ratio2._evaluate_reuse(
            full.residual_bf16, full.next_pre_bits, position, reuse_state,
            shared, full.selection, params15, observe=True, shape=shape[:6],
            ffn_shape=(shape[8], shape[9]))
        reuse = reuse_trace.output
        full_state, reuse_state = full.state, reuse.state
        record = {
            "final_residual_bf16": reuse.residual_bf16,
            "final_next_pre_bits": reuse.next_pre_bits,
        }
        for layer, state, output, collapsed, normalized, current, selected in (
                (14, full.state, full, full_trace.collapsed_bf16,
                 full_trace.normalized_bf16, full.current_kv_bf16,
                 full.selection.selected),
                (15, reuse.state, reuse, reuse_trace.collapsed_bf16,
                 reuse_trace.normalized_bf16, reuse.current_kv_bf16, ())):
            record.update({
                _key(layer, "next"): position + 1,
                _key(layer, "swa_bf16"): state.swa_bf16,
                _key(layer, "residual_bf16"): output.residual_bf16,
                _key(layer, "next_pre_bits"): output.next_pre_bits,
                _key(layer, "current_kv_bf16"): current,
            })
            if layer == 14:
                record[_key(layer, "engram_residual_bf16")] = engram
                record[_key(layer, "collapsed_bf16")] = collapsed
                record[_key(layer, "normalized_bf16")] = normalized
        record.update({
            _key(14, "pending_kv"): full.state.pending_kv_bits,
            _key(14, "pending_score"): full.state.pending_score_bits,
            _key(14, "main_packed"): full.state.main_packed,
            _key(14, "main_scales"): full.state.main_scales,
            _key(14, "index_packed"): full.state.index_packed,
            _key(14, "index_scales"): full.state.index_scales,
            _key(14, "selected"): full.selection.selected,
        })
        records.append(record)
    return records


def _counts(shape, position, layer):
    d, i = shape[0], shape[7]
    dims = _attention_shape(shape, layer)
    l = dims[3]
    next_position = position + 1
    rows = next_position // 2
    counts = {
        "swa_bf16": min(next_position, WINDOW_ROWS) * l,
        "residual_bf16": H * d, "next_pre_bits": H, "current_kv_bf16": l,
    }
    if layer in ENGRAM_LAYERS:
        counts["engram_residual_bf16"] = H * d
    if layer == 14:
        counts["collapsed_bf16"] = d
        counts["normalized_bf16"] = d
    if layer in FULL_LAYERS:
        counts.update({
            "pending_kv": l, "pending_score": l,
            "main_packed": rows * (l // 2), "main_scales": rows * (l // 16),
            "index_packed": rows * (i // 2), "index_scales": rows * (i // 32),
            "selected": min(TOPK, rows),
        })
    return counts


WIDTH = {
    "swa_bf16": 2, "residual_bf16": 2, "next_pre_bits": 4,
    "current_kv_bf16": 2, "engram_residual_bf16": 2, "collapsed_bf16": 2,
    "normalized_bf16": 2, "pending_kv": 4, "pending_score": 4,
    "main_packed": 1, "main_scales": 1, "index_packed": 1, "index_scales": 1,
    "selected": 4, "final_residual_bf16": 2, "final_next_pre_bits": 4,
}


def _expected_keys(layers):
    keys = {"final_residual_bf16", "final_next_pre_bits"}
    for layer in layers:
        for name in ("next", "swa_bf16", "residual_bf16", "next_pre_bits",
                     "current_kv_bf16"):
            keys.add(_key(layer, name))
        if layer in ENGRAM_LAYERS:
            keys.add(_key(layer, "engram_residual_bf16"))
        if layer == 14:
            keys.update({_key(layer, "collapsed_bf16"),
                         _key(layer, "normalized_bf16")})
        if layer in FULL_LAYERS:
            for name in ("pending_kv", "pending_score", "main_packed",
                         "main_scales", "index_packed", "index_scales",
                         "selected"):
                keys.add(_key(layer, name))
    return keys


def _response_head(pair, shape, steps):
    d, r, a, l, g, o, h, i, fi, fe, c, j = shape
    first, count = (14, 2) if pair else (0, 20)
    op = "run-pair" if pair else "run-encoder"
    return (f"{PROTOCOL} response op={op} layer={first} layers={count} d={d} "
            f"r={r} a={a} l={l} g={g} o={o} h={h} i={i} ffn_i={fi} "
            f"ffn_e={fe} c={c} j={j} steps={steps}")


def _compare(ctx, text, expected, layers, position0, steps, pair):
    lines = text.splitlines()
    head = _response_head(pair, ctx.shape, steps)
    if len(lines) != steps + 1 or lines[0] != head:
        raise lib.CheckFailure("protocol", "response header or line count")
    keys = _expected_keys(layers)
    total = 0
    for offset, (line, want) in enumerate(zip(lines[1:], expected)):
        prefix, got = lib.parse_fields(line)
        if prefix != f"{PROTOCOL} step {offset}":
            raise lib.CheckFailure("protocol", f"step {offset} framing")
        if set(got) != keys:
            raise lib.CheckFailure("protocol", f"step {offset} field set")
        position = position0 + offset
        for layer in layers:
            field = _key(layer, "next")
            if int(got[field]) != want[field]:
                raise lib.CheckFailure("mismatch", f"step {offset}.{field}")
            counts = _counts(ctx.shape, position, layer)
            for name in ("swa_bf16", "residual_bf16", "next_pre_bits",
                         "current_kv_bf16", "engram_residual_bf16",
                         "collapsed_bf16", "normalized_bf16",
                         "pending_kv", "pending_score", "main_packed",
                         "main_scales", "index_packed", "index_scales",
                         "selected"):
                if name not in counts:
                    continue
                field = _key(layer, name)
                actual = lib.parse_hex(got[field], WIDTH[name], field)
                if len(actual) != counts[name]:
                    raise lib.CheckFailure("protocol",
                                           f"step {offset}.{field} count")
                total += lib.compare(f"step {offset}.{field}", want[field],
                                     actual)
        for name in ("final_residual_bf16", "final_next_pre_bits"):
            total += lib.compare(f"step {offset}.{name}", want[name],
                                 lib.parse_hex(got[name], WIDTH[name], name))
    return total


TEST_SCENARIOS = ("empty", "seeded")


def check(ctx, scenario="all"):
    if scenario != "all" and (not ctx.test_shape or scenario not in TEST_SCENARIOS):
        raise lib.CheckFailure("argument", f"invalid synthetic scenario {scenario!r}")
    if not 1 <= ctx.steps <= 63:
        raise lib.CheckFailure("argument", "steps must be within 1..63")
    lib.use_bytes_backed_fp4_sequences()
    pair = tuple(ctx.shape) == MODEL_SHAPE
    layers = _layers(ctx.shape)
    converted_paths, converted = {}, {}
    for layer in layers:
        converted_paths[layer], converted[layer] = _convert(
            ctx, layer, len(layers), layers[0])

    total = 0
    if pair:
        rows = _inputs(ctx, ctx.steps)
        inputs = ctx.workdir / "inputs.bin"
        _sequence(inputs, rows, ctx.shape)
        descriptor = ctx.workdir / "pair.descriptor"
        descriptor.write_text("\n".join([
            _head("run-pair", ctx.shape, ctx.steps, 14, 2),
            *_rows(ctx, layers, converted_paths, 14)]) + "\n")
        expected = _oracle_pair(ctx, rows, converted)
        (ctx.workdir / "expected.json").write_text(
            json.dumps(expected, default=list) + "\n")
        for index, exe in enumerate(ctx.exes):
            text = lib.execute(exe, [
                "run-pair", "--descriptor", str(descriptor),
                "--inputs", str(inputs)])
            (ctx.workdir / f"response-{index}.txt").write_text(text)
            total += _compare(ctx, text, expected, layers, 0, ctx.steps, True)
        return total

    for index, (seeded, position0, steps) in enumerate((
            (False, 0, ctx.steps), (True, SEED_POSITION, SEED_STEPS))):
        if scenario not in ("all", TEST_SCENARIOS[index]):
            continue
        if seeded:
            position, windows, full = _seed(ctx.shape, layers)
            state = _seed_state(ctx.shape, position, windows, full)
            seed_path = ctx.workdir / f"seed-{index}.bin"
            seed_path.write_bytes(_seed_rows(position, layers, windows, full))
            seed_args = ["--seed", str(seed_path)]
        else:
            state, seed_args = _empty_state(ctx.shape), []
        rows = _inputs(ctx, steps, position0)
        inputs = ctx.workdir / f"inputs-{index}.bin"
        _sequence(inputs, rows, ctx.shape)
        descriptor = ctx.workdir / f"encoder-{index}.descriptor"
        descriptor.write_text("\n".join([
            _head("run-encoder", ctx.shape, steps, 0, 20),
            *_rows(ctx, layers, converted_paths, 0)]) + "\n")
        expected = _oracle_whole(ctx, rows, converted, state, position0)
        (ctx.workdir / f"expected-{index}.json").write_text(
            json.dumps(expected, default=list) + "\n")
        for exe_index, exe in enumerate(ctx.exes):
            text = lib.execute(exe, [
                "run-encoder", "--descriptor", str(descriptor),
                "--inputs", str(inputs), *seed_args])
            (ctx.workdir / f"response-{index}-{exe_index}.txt").write_text(text)
            total += _compare(ctx, text, expected, layers, position0, steps,
                              False)
    return total
