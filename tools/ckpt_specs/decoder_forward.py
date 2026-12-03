"""layer.20..39 解码器连续前向：Full、Reindex 与 Reuse 的跨层交接。

执行器 `df_ratio1_reuse_block_ckpt_exec`（扩展线 p0076-decoder-forward-ckpt-v1）；
描述符文件协议，输入为一份 `P76DEC01` 序列文件（每步 H*D residual 与 H 个 incoming
pre）。小尺寸运行全部 layer.20..39，分别从空历史与 position 127 预填各连续 3 步；
真实权重默认只绑定 layer.20..25 六层，从空历史连续 1 步，覆盖
Full → Reuse → Reindex → Reuse。每层按顺序消费上一层实际 BF16 residual 与 FP32 pre，
Full/Reindex 发布选择，Reuse 只消费最新正式选择，候选块只由 Full 发布、Reindex 消费。
"""

import json
import struct

from ref import bf16_grouped_linear as ref_grouped
from ref import decoder_group as ref_group
from ref import full_indexer as ref_indexer
from ref import reindex_attention as ref_reindex_attention
from ref import reindex_attention_runtime as ref_reindex_runtime
from ref import reindex_block as ref_reindex_block
from ref import ratio1_attention_runtime as ref_runtime
from ref import ratio1_reuse_attention_runtime as ref_reuse_runtime
from tools import ckpt_lib as lib
from tools.ckpt_specs.ratio1_reuse_block import (
    ATTENTION_KEYS,
    FULL_EXTRA_KEYS,
    H,
    MATRICES,
    MIX,
    PRE_BITS,
    _ffn_params,
    _file_row,
    _fp8,
    _full_params,
    _hc_params,
    _inputs,
    _key,
    _reuse_params,
    _row,
)

NAME = "decoder_forward"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128, 2304, 384)
TEST_SHAPE = (32, 32, 2, 64, 2, 32, 2, 64, 32, 8)
DEFAULT_STEPS = 1
TEST_STEPS = 3
PROTOCOL = "p0076-decoder-forward-ckpt-v1"
MAGIC = b"P76DEC01"
SEED_MAGIC = b"P76SEED1"
FULL_LAYER = 20
REAL_LAYERS = tuple(range(20, 26))
ALL_LAYERS = tuple(range(20, 40))
REINDEX_LAYERS = frozenset(range(24, 40, 4))
WINDOW_ROWS = 127
SEED_POSITION = 127
REINDEX_PROBE_POSITION = 513
TOPK = 512
CANDIDATE_BLOCK = 8
CANDIDATE_BLOCKS = 2048
HC_DTYPES = ("F32", "BF16")
REINDEX_EXTRA_KEYS = (
    ("indexer.wq_b.weight", "indexer_wqb_weight"),
    ("indexer.wq_b.scale", "indexer_wqb_scale"),
    ("indexer.weights_proj.weight", "indexer_weights_proj"),
)
GROUP_WIDTH = {
    "main_packed": 1, "main_scales": 1, "index_packed": 1, "index_scales": 1,
    "selected": 4, "candidate_blocks": 4, "final_residual_bf16": 2,
    "final_next_pre_bits": 4,
}
LAYER_WIDTH = {
    "swa_bf16": 2, "residual_bf16": 2, "current_kv_bf16": 2,
    "next_pre_bits": 4, "selected": 4, "candidate_blocks": 4,
}


def _ints(values):
    return tuple(int(value) & 0xFFFFFFFF for value in values)


def _attn(layer):
    return f"layers.{layer}.attn"


def _ffn(layer):
    return f"layers.{layer}.ffn"


def _layers_for_shape(shape):
    """真实形状只绑定默认六层；小尺寸覆盖完整 layer.20..39。"""
    return REAL_LAYERS if tuple(shape) == MODEL_SHAPE else ALL_LAYERS


def _layers(ctx):
    return ALL_LAYERS if ctx.test_shape else REAL_LAYERS


def synthetic(shape):
    """小尺寸 l24 注意力 base：拉开 pre/post 分量，使 FFN 误用上一层 pre 可见。"""
    if tuple(shape) != TEST_SHAPE:
        return None
    base = ([-16.0, -4.0, 4.0, 16.0, -8.0, -2.0, 2.0, 8.0]
            + [0.0] * 16)
    return {"layers.24.hc_attn_base": struct.pack("<24f", *base)}


def _fp8_layout(name, rows, cols):
    return {f"{name}.weight": (("F8_E4M3",), (rows, cols)),
            f"{name}.scale": (("F8_E8M0",), (rows // 32, cols // 32))}


def _mat_dims(m, d, fi):
    return (d, fi) if m == "w2" else (fi, d)


def layout(shape):
    """所选层的全部只读张量；Reindex 层只有 Indexer 查询，没有 compressor。"""
    d, r, a, l, g, o, h, i, fi, fe = shape
    q, mid = a * l, g * o
    fp8 = {"wq_a": (r, d), "wq_b": (q, r), "wkv": (l, d), "wo_a": (mid, q // g),
           "wo_b": (d, mid)}
    result = {}
    for layer in _layers_for_shape(shape):
        p = _attn(layer)
        for name, (rows, cols) in fp8.items():
            result.update(_fp8_layout(f"{p}.{name}", rows, cols))
        result[f"{p}.q_norm.weight"] = (("BF16",), (r,))
        result[f"{p}.kv_norm.weight"] = (("BF16",), (l,))
        result[f"{p}.attn_sink"] = (("F32",), (a,))
        if layer == FULL_LAYER:
            result.update(_fp8_layout(f"{p}.indexer.wq_b", h * i, r))
            result[f"{p}.indexer.weights_proj.weight"] = (("BF16",), (h, d))
            result[f"{p}.indexer.wk.weight"] = (("BF16",), (i, l))
            result[f"{p}.indexer.k_norm.weight"] = (("BF16",), (i,))
            result[f"{p}.compressor.wkv.weight"] = (("BF16",), (l, d))
            result[f"{p}.compressor.norm.weight"] = (("BF16",), (l,))
        elif layer in REINDEX_LAYERS:
            result.update(_fp8_layout(f"{p}.indexer.wq_b", h * i, r))
            result[f"{p}.indexer.weights_proj.weight"] = (("BF16",), (h, d))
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


def _reindex_params(t, layer, wo_a, shape):
    d, r, a, l, g, o, h, i = shape[:8]
    p, q = _attn(layer), a * l
    attention = ref_reindex_attention.ReindexAttentionParams(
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
    sublayer = ref_reindex_block.ReindexAttentionSublayerParams(
        _hc_params(t, layer, "attn", d),
        t[f"layers.{layer}.attn_norm.weight"].codes(), attention)
    return ref_reindex_block.ReindexBlockParams(
        sublayer, _ffn_params(t, layer, shape))


def _split(layers):
    return (tuple(layer for layer in layers
                  if layer != FULL_LAYER and layer not in REINDEX_LAYERS),
            tuple(layer for layer in layers if layer in REINDEX_LAYERS))


def _state(layers, position0, windows, prefixes):
    reuse_layers, reindex_layers = _split(layers)
    main, main_scales, index, index_scales = prefixes
    full = ref_runtime.Ratio1AttentionRuntimeState(
        position0, main, main_scales, index, index_scales,
        windows[FULL_LAYER])
    reuse = tuple(ref_reuse_runtime.Ratio1ReuseAttentionRuntimeState(
        position0, windows[layer]) for layer in reuse_layers)
    reindex = tuple(ref_reindex_runtime.ReindexAttentionRuntimeState(
        position0, windows[layer]) for layer in reindex_layers)
    return ref_group.DecoderGroupState(full=full, reuse=reuse, reindex=reindex)


def _seed(shape, layers, position=SEED_POSITION):
    """小尺寸预填：指定位置、127 行窗口与同长度共享压缩前缀。"""
    d, _, _, l, _, _, _, i, _, _ = shape
    rows = min(position, WINDOW_ROWS)
    windows = {
        layer: tuple(
            (int((layer + row + column) % 2 == 0) << 15)
            | ((120 + ((layer + row // 8 + column // 8) % 4)) << 7)
            | ((31 * column + 13 * row + 7 * layer) % 128)
            for row in range(rows) for column in range(l))
        for layer in layers}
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


def _seed_rows(position, rows, layers, windows, prefixes):
    main, main_scales, index, index_scales = prefixes
    payload = [SEED_MAGIC, struct.pack("<II", position, rows)]
    for layer in layers:
        window = windows[layer]
        payload.append(struct.pack(f"<{len(window)}H", *window))
    payload.extend((main, main_scales, index, index_scales))
    return b"".join(payload)


def _empty_windows(layers):
    return {layer: () for layer in layers}


def _oracle(ctx, layers, rows, converted, position0, windows, prefixes):
    shape = ctx.shape
    reuse_layers, reindex_layers = _split(layers)
    params = ref_group.DecoderGroupParams(
        full=_full_params(ctx.tensors, FULL_LAYER, converted[FULL_LAYER], shape),
        reuse=tuple(_reuse_params(ctx.tensors, layer, converted[layer], shape)
                    for layer in reuse_layers),
        reindex=tuple(_reindex_params(ctx.tensors, layer, converted[layer], shape)
                      for layer in reindex_layers))
    state = _state(layers, position0, windows, prefixes)
    records = []
    for offset, (residual, pre) in enumerate(rows):
        position = position0 + offset
        trace = ref_group._evaluate(
            residual, pre, position, state, params, observe=True,
            shape=shape[:8], ffn_shape=shape[8:])
        state = trace.output.state
        positions = {FULL_LAYER: state.full.next_position}
        positions.update((layer, item.next_position)
                         for layer, item in zip(reuse_layers, state.reuse))
        positions.update((layer, item.next_position)
                         for layer, item in zip(reindex_layers, state.reindex))
        selected = tuple(_ints(item) for item in trace.layer_selected)
        candidates = tuple(_ints(item) for item in trace.layer_candidate_blocks)
        record = {
            "group_next": state.full.next_position,
            "main_packed": state.full.main_packed,
            "main_scales": state.full.main_scales,
            "index_packed": state.full.index_packed,
            "index_scales": state.full.index_scales,
            "selected": _ints(trace.selection.selected),
            "candidate_blocks": _ints(trace.candidate_blocks),
            "final_residual_bf16": trace.layer_residual_bf16[-1],
            "final_next_pre_bits": trace.layer_next_pre_bits[-1],
        }
        for index, layer in enumerate(layers):
            record.update({
                _key(layer, "next"): positions[layer],
                _key(layer, "swa_bf16"): trace.layer_state_swa_bf16[index],
                _key(layer, "residual_bf16"): trace.layer_residual_bf16[index],
                _key(layer, "current_kv_bf16"): trace.layer_current_kv_bf16[index],
                _key(layer, "next_pre_bits"): trace.layer_next_pre_bits[index],
                _key(layer, "selected"): selected[index],
                _key(layer, "candidate_blocks"): candidates[index],
            })
        records.append(record)
    return records


def _head(op, shape, steps, layer, count):
    d, r, a, l, g, o, h, i, fi, fe = shape
    return (f"head {PROTOCOL} op={op} layer={layer} layers={count} d={d} r={r} "
            f"a={a} l={l} g={g} o={o} h={h} i={i} ffn_i={fi} ffn_e={fe} "
            f"steps={steps}")


def _convert(ctx, layer, count):
    t, p = ctx.tensors, _attn(layer)
    weight, scale = t[f"{p}.wo_a.weight"], t[f"{p}.wo_a.scale"]
    output = ctx.workdir / f"layer{layer}-wo_a.bf16"
    output.unlink(missing_ok=True)
    descriptor = ctx.workdir / f"convert-{layer}.descriptor"
    descriptor.write_text("\n".join([
        _head("convert-woa", ctx.shape, 1, layer, count),
        weight.row_line("woa_weight", "f8e4m3"),
        scale.row_line("woa_scale", "f8e8m0"),
        f"output {lib.path_hex(output)}"]) + "\n")
    lib.execute(ctx.exes[0], ["convert-woa", "--descriptor", str(descriptor)])
    return output, lib.verify_fp8_to_bf16(weight, scale, output)


def _rows(ctx, layers, converted_paths):
    """执行器固定行序：每层 Attention、mHC、共享 FFN 与专家表。"""
    t, fe = ctx.tensors, ctx.shape[9]
    d, _, a, _, g, o, _, _, _, _ = ctx.shape
    q, mid = a * ctx.shape[3], g * o
    lines = []
    for layer in layers:
        p = _attn(layer)
        for name, key in ATTENTION_KEYS:
            lines += [_row(t, f"{p}.{name}.weight", _key(layer, f"{key}_weight")),
                      _row(t, f"{p}.{name}.scale", _key(layer, f"{key}_scale"))]
        lines.append(_file_row(converted_paths[layer], _key(layer, "woa_bf16"),
                               (mid, q // g)))
        lines += [_row(t, f"{p}.q_norm.weight", _key(layer, "qnorm_weight")),
                  _row(t, f"{p}.kv_norm.weight", _key(layer, "kvnorm_weight")),
                  _row(t, f"{p}.attn_sink", _key(layer, "sink"))]
        if layer == FULL_LAYER:
            lines += [_row(t, f"{p}.{name}", _key(layer, key))
                      for name, key in FULL_EXTRA_KEYS]
        elif layer in REINDEX_LAYERS:
            lines += [_row(t, f"{p}.{name}", _key(layer, key))
                      for name, key in REINDEX_EXTRA_KEYS]
        lines += [_row(t, f"layers.{layer}.hc_attn_fn", _key(layer, "hc_attn_fn")),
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
                  _row(t, f"layers.{layer}.hc_ffn_base", _key(layer, "hc_ffn_base")),
                  _row(t, f"layers.{layer}.hc_ffn_scale", _key(layer, "hc_ffn_scale")),
                  _row(t, f"layers.{layer}.ffn_norm.weight", _key(layer, "ffn_norm"))]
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


def _counts(shape, start, offset, layer):
    d, _, _, l, _, _, _, i, _, _ = shape
    rows = start + offset + 1
    selected = min(TOPK, rows)
    candidates = min(CANDIDATE_BLOCKS,
                     (rows + CANDIDATE_BLOCK - 1) // CANDIDATE_BLOCK)
    publishes_candidates = layer == FULL_LAYER or layer in REINDEX_LAYERS
    return {
        "main_packed": rows * l // 2, "main_scales": rows * l // 16,
        "index_packed": rows * i // 2, "index_scales": rows * i // 32,
        "selected": selected, "candidate_blocks": candidates,
        "swa_bf16": min(rows, WINDOW_ROWS) * l, "residual_bf16": H * d,
        "current_kv_bf16": l, "next_pre_bits": H,
        "layer_selected": selected,
        "layer_candidate_blocks": candidates if publishes_candidates else 0,
        "final_residual_bf16": H * d, "final_next_pre_bits": H,
    }


def _expected_keys(layers):
    keys = {"group_next", *GROUP_WIDTH}
    for layer in layers:
        keys.add(_key(layer, "next"))
        for name in LAYER_WIDTH:
            keys.add(_key(layer, name))
    return keys


def _compare(ctx, text, expected, layers, start, steps=None):
    steps = ctx.steps if steps is None else steps
    lines = text.splitlines()
    head = f"{PROTOCOL} response op=run-decoder {_fields(ctx.shape, steps, len(layers))}"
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
        if int(got["group_next"]) != want["group_next"]:
            raise lib.CheckFailure("mismatch", f"step {offset}.group_next")
        for layer in layers:
            field = _key(layer, "next")
            if int(got[field]) != want[field]:
                raise lib.CheckFailure("mismatch", f"step {offset}.{field}")
        counts = _counts(ctx.shape, start, offset, FULL_LAYER)
        for name, width in GROUP_WIDTH.items():
            actual = lib.parse_hex(got[name], width, name)
            if len(actual) != counts[name]:
                raise lib.CheckFailure("protocol", f"step {offset}.{name} count")
            total += lib.compare(f"step {offset}.{name}", want[name], actual)
        for layer in layers:
            counts = _counts(ctx.shape, start, offset, layer)
            for name, width in LAYER_WIDTH.items():
                field = _key(layer, name)
                actual = lib.parse_hex(got[field], width, field)
                key = "layer_selected" if name == "selected" else (
                    "layer_candidate_blocks" if name == "candidate_blocks"
                    else name)
                if len(actual) != counts[key]:
                    raise lib.CheckFailure("protocol",
                                           f"step {offset}.{field} count")
                total += lib.compare(f"step {offset}.{field}", want[field],
                                     actual)
    return total


def _fields(shape, steps, count):
    d, r, a, l, g, o, h, i, fi, fe = shape
    return (f"layer={FULL_LAYER} layers={count} d={d} r={r} a={a} l={l} "
            f"g={g} o={o} h={h} i={i} ffn_i={fi} ffn_e={fe} steps={steps}")


def _check_reindex_context(ctx, converted_paths, converted):
    """test_shape 定向：position 513 六层一步，覆盖 >512 的 Reindex 重选。"""
    layers = REAL_LAYERS
    steps = 1
    rows = _inputs(steps, ctx.shape[0])
    inputs = ctx.workdir / "inputs-6x513.bin"
    _sequence(inputs, rows)
    descriptor = ctx.workdir / "decoder-6x513.descriptor"
    descriptor.write_text("\n".join([
        _head("run-decoder", ctx.shape, steps, FULL_LAYER, len(layers)),
        *_rows(ctx, layers, converted_paths)]) + "\n")
    position0, seed_rows, windows, prefixes = _seed(
        ctx.shape, layers, REINDEX_PROBE_POSITION)
    seed_path = ctx.workdir / "seed-6x513.bin"
    seed_path.write_bytes(_seed_rows(position0, seed_rows, layers, windows,
                                     prefixes))
    expected = _oracle(ctx, layers, rows, converted, position0, windows,
                       prefixes)
    full_selected = tuple(expected[0]["selected"])
    reindex_selected = tuple(expected[0][_key(24, "selected")])
    if len(full_selected) != TOPK or len(reindex_selected) != TOPK:
        raise lib.CheckFailure(
            "discriminability",
            "position 513 selections are not full top-k")
    if full_selected == reindex_selected:
        raise lib.CheckFailure(
            "discriminability",
            "position 513 Full and Reindex selections are identical")
    (ctx.workdir / "expected-6x513.json").write_text(
        json.dumps(expected, default=list) + "\n")
    total = 0
    for exe_index, exe in enumerate(ctx.exes):
        text = lib.execute(exe, [
            "run-decoder", "--descriptor", str(descriptor),
            "--inputs", str(inputs), "--seed", str(seed_path)])
        (ctx.workdir / f"response-6x513-{exe_index}.txt").write_text(text)
        total += _compare(ctx, text, expected, layers, position0, steps=steps)
    return total


TEST_SCENARIOS = ("empty", "seeded", "reindex513")


def check(ctx, scenario="all"):
    if scenario != "all" and (not ctx.test_shape or scenario not in TEST_SCENARIOS):
        raise lib.CheckFailure("argument", f"invalid synthetic scenario {scenario!r}")
    if not 1 <= ctx.steps <= 63:
        raise lib.CheckFailure("argument", "steps must be within 1..63")
    lib.use_bytes_backed_fp4_sequences()
    layers = _layers(ctx)
    converted_paths, converted = {}, {}
    for layer in layers:
        converted_paths[layer], converted[layer] = _convert(
            ctx, layer, len(layers))
    if scenario == "reindex513":
        return _check_reindex_context(ctx, converted_paths, converted)
    rows = _inputs(ctx.steps, ctx.shape[0])
    inputs = ctx.workdir / "inputs.bin"
    _sequence(inputs, rows)
    descriptor = ctx.workdir / "decoder.descriptor"
    descriptor.write_text("\n".join([
        _head("run-decoder", ctx.shape, ctx.steps, FULL_LAYER, len(layers)),
        *_rows(ctx, layers, converted_paths)]) + "\n")

    scenarios = [(0, None)]
    if ctx.test_shape:
        seed = _seed(ctx.shape, layers)
        scenarios.append((seed[0], _seed_rows(seed[0], seed[1], layers,
                                               seed[2], seed[3])))
    total = 0
    for index, (position0, seed_bytes) in enumerate(scenarios):
        if scenario not in ("all", TEST_SCENARIOS[index]):
            continue
        if seed_bytes is None:
            windows, prefixes = _empty_windows(layers), (b"", b"", b"", b"")
            seed_args = []
        else:
            _, _, windows, prefixes = _seed(ctx.shape, layers)
            seed_path = ctx.workdir / f"seed-{index}.bin"
            seed_path.write_bytes(seed_bytes)
            seed_args = ["--seed", str(seed_path)]
        expected = _oracle(ctx, layers, rows, converted, position0, windows,
                           prefixes)
        (ctx.workdir / f"expected-{index}.json").write_text(
            json.dumps(expected, default=list) + "\n")
        for exe_index, exe in enumerate(ctx.exes):
            text = lib.execute(exe, [
                "run-decoder", "--descriptor", str(descriptor),
                "--inputs", str(inputs), *seed_args])
            (ctx.workdir / f"response-{index}-{exe_index}.txt").write_text(text)
            total += _compare(ctx, text, expected, layers, position0)
    if ctx.test_shape and scenario == "all":
        total += _check_reindex_context(ctx, converted_paths, converted)
    return total
