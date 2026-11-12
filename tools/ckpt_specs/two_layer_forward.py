"""layer.0 SWA Block → layer.1 Engram + SWA Block 的单 token 连续前向。

执行器 `df_two_layer_forward_ckpt_exec`；stdin 文本请求、单行 stdout 响应。两层 wo_a 先经执行器转换为
BF16 文件，run 请求以之替代 FP8 wo_a 且不发 scale；Engram 表只按 hash_ids 读取选中行。
shape 为 (D, R, A, L, G, O, I, N, C, J)：注意力、FFN（intermediate、专家数）与 Engram（C、J）维度。
"""

import dataclasses

from ref import bf16_grouped_linear as ref_grouped
from ref import engram as ref_engram
from ref import fp8_linear as ref_fp8
from ref import layer1_block as ref_layer1
from ref import swa_block as ref_block
from ref import two_layer_forward as ref_two
from ref.expert import FP4Matrix
from ref.mhc import HcParams
from ref.moe import FP4Expert
from ref.router import GateMatrix
from tools import ckpt_lib as lib

NAME = "two_layer_forward"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 2304, 384, 24, 256)
TEST_SHAPE = (32, 32, 64, 512, 64, 1, 32, 9, 3, 32)
DEFAULT_STEPS = 1
PROTOCOL = "two-layer-forward-v1"
POSITION = 65
H, WINDOW = 4, 128
MIX = (2 + H) * H
TABLE_ROWS = ref_engram._MODEL.t
MATRICES = ("w1", "w2", "w3")
INCOMING_PRE = (0x3F000000, 0xBE800000, 0x3FA00000, 0x3F400000)
HASH_PATTERN = (TABLE_ROWS - 1, 0, TABLE_ROWS - 1, 5, 5, 17, 0, 3, 3, 11, 23, 2, 2, 8, 19,
                7, 7, 13, 1, 1, 21, 6, 6, 12)
ENGRAM = "layers.1.engram"
TOKEN = {"F8_E4M3": "f8_e4m3", "F8_E8M0": "f8_e8m0", "BF16": "bf16", "F32": "f32", "I8": "i8"}

BLOCK_KEYS = (
    ("attn.wq_a.weight", "wq_a_weight"), ("attn.wq_a.scale", "wq_a_scale"),
    ("attn.wq_b.weight", "wq_b_weight"), ("attn.wq_b.scale", "wq_b_scale"),
    ("attn.wkv.weight", "wkv_weight"), ("attn.wkv.scale", "wkv_scale"),
    ("attn.q_norm.weight", "q_norm"), ("attn.kv_norm.weight", "kv_norm"),
    ("attn.attn_sink", "sink"), ("attn.wo_b.weight", "wo_b_weight"),
    ("attn.wo_b.scale", "wo_b_scale"), ("hc_attn_fn", "hc_attn_fn"),
    ("hc_attn_base", "hc_attn_base"), ("hc_attn_scale", "hc_attn_scale"),
    ("attn_norm.weight", "attn_norm"), ("ffn.gate.weight", "gate_weight"),
    ("ffn.gate.bias", "gate_bias"), ("hc_ffn_fn", "hc_ffn_fn"), ("hc_ffn_base", "hc_ffn_base"),
    ("hc_ffn_scale", "hc_ffn_scale"), ("ffn_norm.weight", "ffn_norm"),
)
WIDTH = {"output_bf16": 2, "next_pre": 4, "layer0_current_kv_bf16": 2,
         "layer1_current_kv_bf16": 2, "layer0_residual_bf16": 2, "layer0_next_pre": 4}
FIELDS = ("output_bf16", "next_pre", "layer0_current_kv_bf16", "layer1_current_kv_bf16")
TRACE_FIELDS = ("layer0_residual_bf16", "layer0_next_pre")


def _block_layout(layer, shape):
    d, r, a, l, g, o, i, n, _, _ = shape
    p, q, mid = f"layers.{layer}", a * l, g * o
    fp8 = {"attn.wq_a": (r, d), "attn.wq_b": (q, r), "attn.wkv": (l, d),
           "attn.wo_a": (mid, q // g), "attn.wo_b": (d, mid)}
    fp8.update({f"ffn.shared_experts.{m}": (d, i) if m == "w2" else (i, d) for m in MATRICES})
    result = {}
    for name, (rows, cols) in fp8.items():
        result[f"{p}.{name}.weight"] = (("F8_E4M3",), (rows, cols))
        result[f"{p}.{name}.scale"] = (("F8_E8M0",), (rows // 32, cols // 32))
    result[f"{p}.attn.q_norm.weight"] = (("BF16",), (r,))
    result[f"{p}.attn.kv_norm.weight"] = (("BF16",), (l,))
    result[f"{p}.attn.attn_sink"] = (("F32",), (a,))
    for kind in ("attn", "ffn"):
        result[f"{p}.hc_{kind}_fn"] = (("F32", "BF16"), (MIX, H * d))
        result[f"{p}.hc_{kind}_base"] = (("F32", "BF16"), (MIX,))
        result[f"{p}.hc_{kind}_scale"] = (("F32", "BF16"), (3,))
        result[f"{p}.{kind}_norm.weight"] = (("BF16",), (d,))
    result[f"{p}.ffn.gate.weight"] = (("BF16",), (n, d))
    result[f"{p}.ffn.gate.bias"] = (("F32",), (n,))
    for expert in range(n):
        for m in MATRICES:
            rows, cols = (d, i) if m == "w2" else (i, d)
            result[f"{p}.ffn.experts.{expert}.{m}.weight"] = (("I8",), (rows, cols // 2))
            result[f"{p}.ffn.experts.{expert}.{m}.scale"] = (("F8_E8M0",), (rows, cols // 32))
    return result


def layout(shape):
    d, c, j = shape[0], shape[8], shape[9]
    n, k = (H + 1) * d, c * j
    return {
        **_block_layout(0, shape),
        f"{ENGRAM}.embed.weight": (("F8_E4M3",), (TABLE_ROWS, j)),
        f"{ENGRAM}.embed.scale": (("F8_E8M0",), (TABLE_ROWS, j // 32)),
        f"{ENGRAM}.wkv.weight": (("F8_E4M3",), (n, k)),
        f"{ENGRAM}.wkv.scale": (("F8_E8M0",), (n // 32, k // 32)),
        f"{ENGRAM}.q_weight": (("BF16",), (H, d)),
        f"{ENGRAM}.k_weight": (("BF16",), (H, d)),
        **_block_layout(1, shape),
    }


def _inputs(shape):
    """人工残差与两份可区分的有限历史（layer.1 历史在行/通道上加 1 的盐）。"""
    d, l = shape[0], shape[3]
    rows = min(POSITION, WINDOW - 1)
    residual = tuple((int((column + 2 * copy) % 5 == 0) << 15)
                     | ((120 + (column // 32 + copy) % 6) << 7)
                     | ((29 * column + 17 * copy + 3) % 128)
                     for copy in range(H) for column in range(d))
    history0 = tuple((int((row + channel) % 5 == 0) << 15)
                     | ((118 + (3 * row + channel // 32) % 7) << 7)
                     | ((31 * channel + 19 * row + 5) % 128)
                     for row in range(rows) for channel in range(l))
    history1 = tuple((int((row + channel + 1) % 5 == 0) << 15)
                     | ((121 + (3 * row + channel // 32 + 1) % 7) << 7)
                     | ((17 * channel + 23 * row + 7) % 128)
                     for row in range(rows) for channel in range(l))
    return residual, history0, history1


def _row(tensor, row):
    """单字节二维表的一行，作为同一 shard 内的子区间。"""
    width = tensor.shape[1]
    return dataclasses.replace(tensor, offset=tensor.offset + row * width, length=width,
                               shape=(width,))


def _fp8(t, name):
    weight, scale = t[f"{name}.weight"], t[f"{name}.scale"]
    return ref_fp8.FP8Matrix(*weight.shape, weight.codes(), scale.codes())


def _block_params(t, layer, wo_a, shape):
    d, _, a, l, g, o, _, n, _, _ = shape
    p = f"layers.{layer}"

    def hc(kind):
        return HcParams(d, *(t[f"{p}.hc_{kind}_{part}"].fp32_bits()
                             for part in ("fn", "scale", "base")))

    def expert(index):
        matrices = []
        for m in MATRICES:
            weight = t[f"{p}.ffn.experts.{index}.{m}.weight"]
            scale = t[f"{p}.ffn.experts.{index}.{m}.scale"]
            matrices.append(FP4Matrix(weight.shape[0], 2 * weight.shape[1],
                                      weight.read(), scale.read()))
        return FP4Expert(*matrices)

    attention = ref_block.SwaBlockAttentionParams(
        hc("attn"), t[f"{p}.attn_norm.weight"].codes(), _fp8(t, f"{p}.attn.wq_a"),
        t[f"{p}.attn.q_norm.weight"].codes(), _fp8(t, f"{p}.attn.wq_b"),
        _fp8(t, f"{p}.attn.wkv"), t[f"{p}.attn.kv_norm.weight"].codes(),
        ref_grouped.Bf16GroupedMatrix(g, o, a * l // g, wo_a), _fp8(t, f"{p}.attn.wo_b"),
        t[f"{p}.attn.attn_sink"].codes())
    ffn = ref_block.SwaBlockFfnParams(
        hc("ffn"), t[f"{p}.ffn_norm.weight"].codes(),
        GateMatrix(n, d, t[f"{p}.ffn.gate.weight"].codes()), t[f"{p}.ffn.gate.bias"].codes(),
        tuple(expert(index) for index in range(n)),
        *(_fp8(t, f"{p}.ffn.shared_experts.{m}") for m in MATRICES))
    return ref_block.SwaBlockParams(attention, ffn)


def _oracle(ctx, converted, hash_ids, residual, history0, history1):
    t, shape = ctx.tensors, ctx.shape
    d, c, j = shape[0], shape[8], shape[9]
    weight, scale = t[f"{ENGRAM}.embed.weight"], t[f"{ENGRAM}.embed.scale"]
    rows = ref_engram.EngramRows(hash_ids,
                                 b"".join(_row(weight, row).read() for row in hash_ids),
                                 b"".join(_row(scale, row).read() for row in hash_ids))
    engram = ref_engram.EngramParams(rows, _fp8(t, f"{ENGRAM}.wkv"),
                                     t[f"{ENGRAM}.q_weight"].codes(),
                                     t[f"{ENGRAM}.k_weight"].codes())
    params = ref_two.TwoLayerForwardParams(
        _block_params(t, 0, converted[0][1], shape),
        ref_layer1.Layer1BlockParams(engram, _block_params(t, 1, converted[1][1], shape)))
    lib.use_bytes_backed_fp4_sequences()
    traced = ref_two._evaluate(residual, INCOMING_PRE, POSITION, history0, history1, params,
                               observe=True, shape=shape[:6], ffn_shape=shape[6:8],
                               engram_shape=ref_engram._Shape(H, d, c, j, TABLE_ROWS))
    out = traced.output
    return {"output_bf16": out.output_bf16, "next_pre": out.next_pre_bits,
            "layer0_current_kv_bf16": out.layer0_current_kv_bf16,
            "layer1_current_kv_bf16": out.layer1_current_kv_bf16,
            "layer0_residual_bf16": traced.layer0_residual_bf16,
            "layer0_next_pre": traced.layer0_next_pre_bits}


def _at(tensor):
    return tensor.path, tensor.offset, tensor.length


def _request(head, lines):
    """lines 的每个部分为字符串或 (path, offset, length)；后者按首次出现编号为 `file` 行。"""
    paths = []

    def part(item):
        if isinstance(item, str):
            return item
        path, offset, length = item
        path = str(path)
        if path not in paths:
            paths.append(path)
        return f"{paths.index(path)} {offset} {length}"

    body = [" ".join(part(item) for item in line) for line in lines]
    files = [f"file {index} {lib.path_hex(path)}" for index, path in enumerate(paths)]
    return "\n".join([head, *files, *body]) + "\n"


def _response(exe, request, context):
    text = lib.execute(exe, stdin=request)
    lines = text.splitlines()
    if len(lines) != 1 or not lines[0].startswith("ok ; "):
        raise lib.CheckFailure("executor", f"{context}: {text.strip()[:400]}")
    return lib.parse_fields(lines[0])[1]


def _convert(ctx, layer):
    p = f"layers.{layer}.attn"
    weight, scale = ctx.tensors[f"{p}.wo_a.weight"], ctx.tensors[f"{p}.wo_a.scale"]
    output = (ctx.workdir / f"layer{layer}-wo_a.bf16").absolute()
    output.unlink(missing_ok=True)
    rows, cols = weight.shape
    request = _request(
        f"head op=convert protocol={PROTOCOL} rows={rows} cols={cols} test={int(ctx.test_shape)}",
        [("wo_a_weight", "f8_e4m3", _at(weight)), ("wo_a_scale", "f8_e8m0", _at(scale)),
         ("output", lib.path_hex(output))])
    fields = _response(ctx.exes[0], request, f"convert layer{layer}")
    if fields.get("converted_bytes") != str(output.stat().st_size):
        raise lib.CheckFailure("protocol", f"layer{layer} converted byte count")
    return output, lib.verify_fp8_to_bf16(weight, scale, output)


def _block_lines(t, layer, converted):
    p, tag = f"layers.{layer}", f"layer{layer}"
    lines = [(tag, key, TOKEN[t[f"{p}.{name}"].dtype], _at(t[f"{p}.{name}"]))
             for name, key in BLOCK_KEYS]
    lines.append((tag, "wo_a_bf16", "bf16", (converted, 0, converted.stat().st_size)))
    for slot, m in enumerate(MATRICES, 1):
        for part, suffix in (("w", "weight"), ("s", "scale")):
            tensor = t[f"{p}.ffn.shared_experts.{m}.{suffix}"]
            lines.append((tag, "shared", str(slot), part, TOKEN[tensor.dtype], _at(tensor)))
    for expert in range(t[f"{p}.ffn.gate.bias"].shape[0]):
        for slot, m in enumerate(MATRICES, 1):
            for part, suffix in (("w", "weight"), ("s", "scale")):
                tensor = t[f"{p}.ffn.experts.{expert}.{m}.{suffix}"]
                lines.append((tag, "expert", str(expert), str(slot), part, TOKEN[tensor.dtype],
                              _at(tensor)))
    return lines


def _run_request(ctx, converted, hash_ids, residual, history0, history1):
    t = ctx.tensors
    d, r, a, l, g, o, i, n, c, j = ctx.shape
    weight, scale = t[f"{ENGRAM}.embed.weight"], t[f"{ENGRAM}.embed.scale"]
    lines = [("residual", lib.hex_tokens(residual, 2)),
             ("pre", lib.hex_tokens(INCOMING_PRE, 4)),
             ("history0", lib.hex_tokens(history0, 2)),
             ("history1", lib.hex_tokens(history1, 2))]
    lines += [("row", str(column), str(row), "f8_e4m3", _at(_row(weight, row)),
               "f8_e8m0", _at(_row(scale, row))) for column, row in enumerate(hash_ids)]
    lines += [("layer1", f"engram_{key}", TOKEN[t[f"{ENGRAM}.{name}"].dtype],
               _at(t[f"{ENGRAM}.{name}"]))
              for name, key in (("wkv.weight", "wkv_weight"), ("wkv.scale", "wkv_scale"),
                                ("q_weight", "q_weight"), ("k_weight", "k_weight"))]
    lines += _block_lines(t, 0, converted[0][0]) + _block_lines(t, 1, converted[1][0])
    return _request(
        f"head op=run protocol={PROTOCOL} d={d} r={r} a={a} l={l} g={g} o={o} n={n} i={i} "
        f"c={c} j={j} position={POSITION} trace=1 test={int(ctx.test_shape)}", lines)


def _compare(fields, expected):
    """ordinary 与 trace 各字段对参照逐位比较，另比较 ordinary 与 trace 的同名字段。"""
    names = [f"ordinary_{name}" for name in FIELDS]
    names += [f"trace_{name}" for name in FIELDS + TRACE_FIELDS]
    if set(fields) != set(names):
        raise lib.CheckFailure("protocol", f"response fields {sorted(fields)}")
    got = {name: lib.parse_hex(fields[name], WIDTH[name.split("_", 1)[1]], name)
           for name in names}
    total = sum(lib.compare(name, expected[name.split("_", 1)[1]], got[name]) for name in names)
    for name in FIELDS:
        total += lib.compare(f"ordinary vs trace {name}", got[f"ordinary_{name}"],
                             got[f"trace_{name}"])
    return total


def check(ctx):
    if ctx.steps != 1:
        raise lib.CheckFailure("argument", "two-layer forward is a single step")
    converted = {layer: _convert(ctx, layer) for layer in (0, 1)}
    hash_ids = tuple(HASH_PATTERN[k % len(HASH_PATTERN)] for k in range(ctx.shape[8]))
    inputs = _inputs(ctx.shape)
    expected = _oracle(ctx, converted, hash_ids, *inputs)
    request = _run_request(ctx, converted, hash_ids, *inputs)
    return sum(_compare(_response(exe, request, f"run {exe.name}"), expected)
               for exe in ctx.exes)
