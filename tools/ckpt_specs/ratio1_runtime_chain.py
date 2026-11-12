"""layer.20 ratio-1 Full 运行时 → layer.24 Reindex 运行时 → layer.25 Reuse 运行时，逐步串接。

每步 Full 提交状态并发布候选池；Reindex 借用该步已提交的 main/index 共享前缀与候选池，
Reuse 借用同一 main 前缀与 Reindex 的正式选择；三层各自推进本地窗口。
执行器 `df_ratio1_reuse_attention_runtime_ckpt_exec`；描述符文件协议，输入为一份 `P63SEQ01`
三角色序列文件；无 trace 模式。
"""

import struct

from ref import bf16_grouped_linear as ref_grouped
from ref import fp8_linear as ref_fp8
from ref import full_indexer as ref_indexer
from ref import ratio1_attention as ref_full
from ref import ratio1_attention_runtime as ref_full_runtime
from ref import ratio1_kv as ref_kv
from ref import ratio1_reuse_attention as ref_reuse
from ref import ratio1_reuse_attention_runtime as ref_reuse_runtime
from ref import reindex_attention as ref_reindex
from ref import reindex_attention_runtime as ref_reindex_runtime
from tools import ckpt_lib as lib

NAME = "ratio1_runtime_chain"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128)
TEST_SHAPE = (32, 32, 2, 64, 2, 32, 2, 64)
DEFAULT_STEPS = 1
TEST_STEPS = 3
MIN_STEPS, MAX_STEPS = 1, 63
PROTOCOL = "p0063-ratio1-reuse-attention-runtime-ckpt-v1"
MAGIC = b"P63SEQ01"
SOURCE, CONSUMER, REUSE = 20, 24, 25
WINDOW, TOPK, BLOCK, TOPK_BLOCKS = 128, 512, 8, 2048

# 每层：(行 key 前缀, 取 source 行序的前几行, wo_a 转换 op, run 的 converted 参数)
ROLES = {
    SOURCE: ("", 20, "convert-source-woa", "--converted-wo-a"),
    CONSUMER: ("c_", 16, "convert-consumer-woa", "--converted-consumer-wo-a"),
    REUSE: ("r_", 13, "convert-reuse-woa", "--converted-reuse-wo-a"),
}
DTYPE_TOKEN = {"F8_E4M3": "f8e4m3", "F8_E8M0": "f8e8m0", "BF16": "bf16", "F32": "f32"}

META = ("next", "pool_position", "pool_visible", "c_next", "c_selection_position",
        "c_selection_visible", "r_next", "r_selection_position", "r_selection_visible")
STEP_ORDER = (
    "next", "main_packed", "main_scales", "index_packed", "index_scales", "swa_bf16",
    "hidden_bf16", "current_kv_bf16", "selected", "candidate_blocks", "pool_position",
    "pool_visible", "c_next", "c_swa_bf16", "c_hidden_bf16", "c_current_kv_bf16",
    "c_selected", "c_selection_position", "c_selection_visible", "r_next", "r_swa_bf16",
    "r_hidden_bf16", "r_current_kv_bf16", "r_selection_position", "r_selection_visible",
    "r_selected")
WIDTH = {
    "main_packed": 1, "main_scales": 1, "index_packed": 1, "index_scales": 1,
    "swa_bf16": 2, "hidden_bf16": 2, "current_kv_bf16": 2, "selected": 4,
    "candidate_blocks": 4, "c_swa_bf16": 2, "c_hidden_bf16": 2, "c_current_kv_bf16": 2,
    "c_selected": 4, "r_swa_bf16": 2, "r_hidden_bf16": 2, "r_current_kv_bf16": 2,
    "r_selected": 4,
}
NAN_CLASS = ("hidden_bf16", "c_hidden_bf16", "r_hidden_bf16")


def _prefix(layer):
    return f"layers.{layer}.attn"


def _source_rows(shape):
    """layer.20 的 20 行协议序：(张量名后缀, 行 key, dtype, shape)。"""
    d, r, a, l, g, o, h, i = shape
    q, mid = a * l, g * o
    rows = []
    for name, key, (n, k) in (("wq_a", "wqa", (r, d)), ("wq_b", "wqb", (q, r)),
                              ("wkv", "wkv", (l, d)), ("wo_a", "woa", (mid, q // g)),
                              ("wo_b", "wob", (d, mid))):
        rows += [(f"{name}.weight", f"{key}_weight", "F8_E4M3", (n, k)),
                 (f"{name}.scale", f"{key}_scale", "F8_E8M0", (n // 32, k // 32))]
    return rows + [
        ("q_norm.weight", "qnorm_weight", "BF16", (r,)),
        ("kv_norm.weight", "kvnorm_weight", "BF16", (l,)),
        ("attn_sink", "sink", "F32", (a,)),
        ("indexer.wq_b.weight", "indexer_wqb_weight", "F8_E4M3", (h * i, r)),
        ("indexer.wq_b.scale", "indexer_wqb_scale", "F8_E8M0", (h * i // 32, r // 32)),
        ("indexer.weights_proj.weight", "indexer_weights_proj", "BF16", (h, d)),
        ("indexer.wk.weight", "indexer_wk", "BF16", (i, l)),
        ("indexer.k_norm.weight", "indexer_k_norm", "BF16", (i,)),
        ("compressor.wkv.weight", "compressor_wkv", "BF16", (l, d)),
        ("compressor.norm.weight", "compressor_norm", "BF16", (l,)),
    ]


def _entries(shape):
    """全部 49 行按 run 描述符顺序：(层, 张量名, 行 key, dtype, shape)。"""
    rows = _source_rows(shape)
    return [(layer, f"{_prefix(layer)}.{suffix}", key_prefix + key, dtype, dims)
            for layer, (key_prefix, count, _, _) in ROLES.items()
            for suffix, key, dtype, dims in rows[:count]]


def layout(shape):
    return {name: ((dtype,), dims) for _, name, _, dtype, dims in _entries(shape)}


def _tokens(steps, dim, layer):
    """三份独立的确定性有限 BF16 序列配方：layer.20 / layer.24 / layer.25 各一。"""
    base, (em, ep), (fm, fp, fa), (sm, sp, sd) = {
        SOURCE: (118, (5, 3), (37, 11, 13), (1, 1, 5)),
        CONSUMER: (119, (3, 11), (71, 19, 7), (5, 2, 9)),
        REUSE: (119, (5, 13), (97, 23, 11), (7, 3, 11)),
    }[layer]
    rows = []
    for position in range(steps):
        row = []
        for index in range(dim):
            exponent = base + ((index * em + position * ep) % 7)
            fraction = (fm * index + fp * position + fa) % 128
            sign = int((index * sm + position * sp) % sd == 0)
            row.append((sign << 15) | (exponent << 7) | fraction)
        rows.append(tuple(row))
    return rows


def _fp8(t, layer, name, rows, cols):
    p = _prefix(layer)
    return ref_fp8.FP8Matrix(rows, cols, tuple(t[f"{p}.{name}.weight"].codes()),
                             tuple(t[f"{p}.{name}.scale"].codes()))


def _attention_parts(t, layer, wo_a, shape):
    """三层共有的注意力参数；带 indexer 的层（Full / Reindex）另加 indexer。"""
    d, r, a, l, g, o, h, i = shape
    p, q = _prefix(layer), a * l
    parts = dict(
        wq_a=_fp8(t, layer, "wq_a", r, d), q_norm_weight_bf16=t[f"{p}.q_norm.weight"].codes(),
        wq_b=_fp8(t, layer, "wq_b", q, r), wkv=_fp8(t, layer, "wkv", l, d),
        kv_norm_weight_bf16=t[f"{p}.kv_norm.weight"].codes(),
        wo_a=ref_grouped.Bf16GroupedMatrix(g, o, q // g, wo_a),
        wo_b=_fp8(t, layer, "wo_b", d, g * o), sink_bits=t[f"{p}.attn_sink"].codes())
    if layer != REUSE:
        parts["indexer"] = ref_indexer.FullIndexerParams(
            _fp8(t, layer, "indexer.wq_b", h * i, r),
            t[f"{p}.indexer.weights_proj.weight"].codes())
    return parts


def _params(t, converted, shape):
    p = _prefix(SOURCE)
    source = ref_full_runtime.Ratio1AttentionRuntimeParams(
        ref_kv.Ratio1KvParams(t[f"{p}.compressor.wkv.weight"].codes(),
                              t[f"{p}.compressor.norm.weight"].codes(),
                              t[f"{p}.indexer.wk.weight"].codes(),
                              t[f"{p}.indexer.k_norm.weight"].codes()),
        ref_full.Ratio1AttentionParams(**_attention_parts(t, SOURCE, converted[SOURCE], shape)))
    consumer = ref_reindex.ReindexAttentionParams(
        **_attention_parts(t, CONSUMER, converted[CONSUMER], shape))
    reuse = ref_reuse.Ratio1ReuseAttentionParams(
        **_attention_parts(t, REUSE, converted[REUSE], shape))
    return source, consumer, reuse


def _mask(values):
    return tuple(int(v) & 0xFFFFFFFF for v in values)


def _oracle(ctx, tokens, converted):
    """每个位置依次调用三层运行时入口；各层只以上一步返回的 state 推进。"""
    shape = ctx.shape
    model = shape == MODEL_SHAPE
    source_params, consumer_params, reuse_params = _params(ctx.tensors, converted, shape)
    full_state = ref_full_runtime.Ratio1AttentionRuntimeState(0, (), (), (), (), ())
    reindex_state = ref_reindex_runtime.ReindexAttentionRuntimeState(0, ())
    reuse_state = ref_reuse_runtime.Ratio1ReuseAttentionRuntimeState(0, ())
    records = []
    for position, (x_full, x_reindex, x_reuse) in enumerate(zip(*tokens)):
        if model:
            out = ref_full_runtime.ratio1_attention_step(
                x_full, position, full_state, source_params)
        else:
            out = ref_full_runtime._evaluate(x_full, position, full_state, source_params,
                                             shape=shape)
        full_state, full = out.state, out.attention
        pool = full.selection.pool
        shared = ref_reindex_runtime.ReindexAttentionSharedHistory(
            full_state.main_packed, full_state.main_scales,
            ref_indexer.FullIndexerHistory(full_state.index_packed, full_state.index_scales))
        if model:
            out = ref_reindex_runtime.reindex_attention_step(
                x_reindex, position, reindex_state, shared, pool, consumer_params)
        else:
            out = ref_reindex_runtime._reindex_attention_step(
                x_reindex, position, reindex_state, shared, pool, consumer_params,
                shape=shape).output
        reindex_state, reindex = out.state, out.attention
        selection = ref_reuse.make_ratio1_reuse_selection(reindex)
        reuse_shared = ref_reuse_runtime.Ratio1ReuseAttentionSharedHistory(
            full_state.main_packed, full_state.main_scales)
        if model:
            out = ref_reuse_runtime.ratio1_reuse_attention_step(
                x_reuse, position, reuse_state, reuse_shared, selection, reuse_params)
        else:
            out = ref_reuse_runtime._ratio1_reuse_attention_step(
                x_reuse, position, reuse_state, reuse_shared, selection, reuse_params,
                shape=shape[:6])
        reuse_state, reuse = out.state, out.attention
        records.append({
            "next": full_state.next_position, "main_packed": full_state.main_packed,
            "main_scales": full_state.main_scales, "index_packed": full_state.index_packed,
            "index_scales": full_state.index_scales, "swa_bf16": full_state.swa_bf16,
            "hidden_bf16": full.hidden_bf16, "current_kv_bf16": full.current_kv_bf16,
            "selected": _mask(full.selection.selected), "candidate_blocks": _mask(pool.blocks),
            "pool_position": pool.position, "pool_visible": pool.visible_rows,
            "c_next": reindex_state.next_position, "c_swa_bf16": reindex_state.swa_bf16,
            "c_hidden_bf16": reindex.hidden_bf16, "c_current_kv_bf16": reindex.current_kv_bf16,
            "c_selected": _mask(reindex.selection.selected),
            "c_selection_position": reindex.selection.position,
            "c_selection_visible": reindex.selection.visible_rows,
            "r_next": reuse_state.next_position, "r_swa_bf16": reuse_state.swa_bf16,
            "r_hidden_bf16": reuse.hidden_bf16, "r_current_kv_bf16": reuse.current_kv_bf16,
            "r_selection_position": selection.position,
            "r_selection_visible": selection.visible_rows,
            "r_selected": _mask(selection.selected),
        })
    return records


def _head_fields(op, shape, steps):
    d, r, a, l, g, o, h, i = shape
    return (f"op={op} source={SOURCE} consumer={CONSUMER} reuse={REUSE} d={d} r={r} a={a} "
            f"l={l} g={g} o={o} h={h} i={i} steps={steps}")


def _convert(ctx, layer):
    key_prefix, _, op, _ = ROLES[layer]
    t, p = ctx.tensors, _prefix(layer)
    weight, scale = t[f"{p}.wo_a.weight"], t[f"{p}.wo_a.scale"]
    output = ctx.workdir / f"layer{layer}-wo_a.bf16"
    output.unlink(missing_ok=True)
    descriptor = ctx.workdir / f"convert-{layer}.descriptor"
    descriptor.write_text("\n".join([
        f"head {PROTOCOL} {_head_fields(op, ctx.shape, 1)}",
        weight.row_line(f"{key_prefix}woa_weight", "f8e4m3"),
        scale.row_line(f"{key_prefix}woa_scale", "f8e8m0"),
        f"output {lib.path_hex(output)}"]) + "\n")
    lib.execute(ctx.exes[0], [op, "--descriptor", str(descriptor)])
    return output, lib.verify_fp8_to_bf16(weight, scale, output)


def _counts(shape, position):
    d, _, _, l, _, _, _, i = shape
    rows = position + 1
    local = min(rows, WINDOW - 1) * l
    selected = min(TOPK, rows)
    return {
        "main_packed": rows * l // 2, "main_scales": rows * l // 16,
        "index_packed": rows * i // 2, "index_scales": rows * i // 32,
        "swa_bf16": local, "hidden_bf16": d, "current_kv_bf16": l, "selected": selected,
        "candidate_blocks": min(TOPK_BLOCKS, -(-rows // BLOCK)),
        "c_swa_bf16": local, "c_hidden_bf16": d, "c_current_kv_bf16": l,
        "c_selected": selected, "r_swa_bf16": local, "r_hidden_bf16": d,
        "r_current_kv_bf16": l, "r_selected": selected,
    }


def _compare(ctx, text, expected, head):
    lines = text.splitlines()
    if len(lines) != ctx.steps + 1 or lines[0] != f"{PROTOCOL} response {head}":
        raise lib.CheckFailure("protocol", "response header or line count")
    total = 0
    for position, (line, want) in enumerate(zip(lines[1:], expected)):
        prefix, got = lib.parse_fields(line)
        if prefix != f"{PROTOCOL} step {position}" or tuple(got) != STEP_ORDER:
            raise lib.CheckFailure("protocol", f"step {position} framing")
        for key in META:
            if not got[key].isdigit():
                raise lib.CheckFailure("protocol", f"step {position}.{key} not decimal")
            total += lib.compare(f"step {position}.{key}", (want[key],), (int(got[key]),))
        counts = _counts(ctx.shape, position)
        for name, width in WIDTH.items():
            actual = lib.parse_hex(got[name], width, name)
            if len(actual) != counts[name]:
                raise lib.CheckFailure("protocol", f"step {position}.{name} count")
            total += lib.compare(f"step {position}.{name}", want[name], actual,
                                 2 if name in NAN_CLASS else None)
    return total


def _sequence(path, tokens):
    payload = MAGIC + struct.pack("<II", len(tokens[0]), 0) + b"".join(
        struct.pack(f"<{len(row)}H", *row) for step in zip(*tokens) for row in step)
    path.write_bytes(payload)


def check(ctx):
    if not MIN_STEPS <= ctx.steps <= MAX_STEPS:
        raise lib.CheckFailure("argument", f"steps must be within {MIN_STEPS}..{MAX_STEPS}")
    converted_paths, converted = {}, {}
    for layer in ROLES:
        converted_paths[layer], converted[layer] = _convert(ctx, layer)
    tokens = tuple(_tokens(ctx.steps, ctx.shape[0], layer) for layer in ROLES)
    expected = _oracle(ctx, tokens, converted)
    inputs = ctx.workdir / "inputs.bin"
    _sequence(inputs, tokens)
    head = _head_fields("run", ctx.shape, ctx.steps)
    descriptor = ctx.workdir / "run.descriptor"
    descriptor.write_text("\n".join([f"head {PROTOCOL} {head}", *(
        ctx.tensors[name].row_line(key, DTYPE_TOKEN[dtype])
        for _, name, key, dtype, _ in _entries(ctx.shape))]) + "\n")
    args = ["run", "--descriptor", str(descriptor), "--inputs", str(inputs)]
    for layer, (_, _, _, flag) in ROLES.items():
        args += [flag, str(converted_paths[layer])]
    total = 0
    for exe in ctx.exes:
        total += _compare(ctx, lib.execute(exe, args), expected, head)
    return total
