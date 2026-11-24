"""模型首尾（embedding、最终 hc_pre、RMSNorm、head）的真实权重逐位对照。

执行器 `df_model_io_ckpt_exec`；stdin 文本请求、单行 stdout 响应。真实 checkpoint 只按
行 pread：embed.weight 与 head.weight 各选 `PACKED_ROWS` 个分散行（含第 0 与最后一行）
打包，norm.weight 只有 D 个元素整体读取；不读完整 1.3 GB 表。

`shape` 为 (D, full_vocabulary)：layout 以完整词表绑定三个张量，运行核使用打包后的
词表计数 min(PACKED_ROWS, full_vocabulary)。embedding 与 head 的打包行同为
[0, full_vocabulary) 上的等距行，因此 `run_model_embedding` 的 token id 是打包索引，
不是真实词表 id；`selected_rows` 给出的真实行号写入 workdir/rows.json。head 的 argmax
只是这 `PACKED_ROWS` 行子集上的贪心结果，不宣称全词表 argmax。
"""

import json
import os

from ref import model_io as ref_model_io
from tools import ckpt_lib as lib

NAME = "model_io"
MODEL_SHAPE = (5120, 129280)
TEST_SHAPE = (32, 8)
DEFAULT_STEPS = 1
PROTOCOL = "p0078-model-io-ckpt-v1"
H = 4
PACKED_ROWS = 128
INCOMING_PRE = (0x3F000000, 0xBE800000, 0x3FA00000, 0x3F400000)


def selected_rows(vocabulary):
    """真实词表上的固定打包行号；词表不超过 PACKED_ROWS 时取全部行。"""
    count = min(PACKED_ROWS, vocabulary)
    if count == vocabulary:
        return tuple(range(vocabulary))
    return tuple((index * (vocabulary - 1)) // (count - 1) for index in range(count))


def runtime_vocabulary(shape):
    return min(PACKED_ROWS, shape[1])


def _tokens(vocabulary):
    count = vocabulary
    if count == 1:
        return (0,)
    return (0, count // 2, count - 1)


def layout(shape):
    d, vocabulary = shape
    return {"embed.weight": (("BF16",), (vocabulary, d)),
            "norm.weight": (("BF16",), (d,)),
            "head.weight": (("BF16",), (vocabulary, d))}


def _read_rows(tensor, rows):
    """按行 pread 打包二维 BF16 表，不读取完整张量。"""
    width = tensor.shape[1] * 2
    fd = os.open(tensor.path, os.O_RDONLY)
    try:
        payload = bytearray()
        for row in rows:
            chunk = os.pread(fd, width, tensor.offset + row * width)
            if len(chunk) != width:
                raise lib.CheckFailure("short_read", f"{tensor.name} row {row}")
            payload += chunk
        return bytes(payload)
    finally:
        os.close(fd)


def _pack(path, payload):
    path.write_bytes(payload)
    return (path, 0, len(payload))


def _inputs(d):
    """人工有限 [H,D] BF16 残差与 H 个 FP32 pre；四份残差按 copy 盐区分。"""
    residual = tuple((int((column + 2 * copy) % 5 == 0) << 15)
                     | ((120 + (column // 32 + copy) % 6) << 7)
                     | ((29 * column + 17 * copy + 3) % 128)
                     for copy in range(H) for column in range(d))
    return residual, INCOMING_PRE


def _finish_fields(result):
    if hasattr(result, "collapsed_bf16"):
        return (result.collapsed_bf16, result.normalized_bf16,
                result.logits_bits, result.greedy_token)
    collapsed, normalized, logits, greedy = result
    return collapsed, normalized, logits, greedy


def _expected(ctx, tokens, residual, pre, embedding_bytes, head_bytes):
    d, vocabulary = ctx.shape[0], runtime_vocabulary(ctx.shape)
    norm = ctx.tensors["norm.weight"].codes()
    embedding = tuple(memoryview(embedding_bytes).cast("H"))
    head = tuple(memoryview(head_bytes).cast("H"))
    embedded = tuple(ref_model_io.embed(token, embedding, dim=d, vocabulary=vocabulary)
                     for token in tokens)
    collapsed, normalized, logits, greedy = _finish_fields(
        ref_model_io.finish(residual, pre, norm, head, dim=d, vocabulary=vocabulary))
    return {"embedding": embedded, "collapsed_bf16": collapsed,
            "normalized_bf16": normalized, "logits_bits": logits,
            "greedy_token": greedy}


def _request(ctx, packed, tokens, residual, pre):
    d, vocabulary = ctx.shape[0], runtime_vocabulary(ctx.shape)
    paths = [item[0] for item in packed]
    lines = [f"head op=run protocol={PROTOCOL} d={d} vocabulary={vocabulary} "
             f"tokens={len(tokens)}"]
    lines += [f"file {index} {lib.path_hex(path)}" for index, path in enumerate(paths)]
    lines += [f"{key} {index} {packed[index][1]} {packed[index][2]}"
              for index, key in enumerate(("embed", "head_w", "norm"))]
    lines += [f"token {token}" for token in tokens]
    lines += [f"residual {lib.hex_tokens(residual, 2)}",
              f"pre {lib.hex_tokens(pre, 4)}"]
    return "\n".join(lines) + "\n"


def _compare(text, expected, d):
    lines = text.splitlines()
    if len(lines) != 1 or not lines[0].startswith("ok ; "):
        raise lib.CheckFailure("executor", text.strip()[:400])
    prefix, fields = lib.parse_fields(lines[0])
    if prefix != "ok":
        raise lib.CheckFailure("protocol", f"response prefix {prefix!r}")
    names = {"collapsed_bf16", "normalized_bf16", "logits_bits", "greedy",
             *(f"embed_{index}" for index in range(len(expected["embedding"])))}
    if set(fields) != names:
        raise lib.CheckFailure("protocol", f"response fields {sorted(fields)}")
    total = 0
    for name in ("collapsed_bf16", "normalized_bf16"):
        total += lib.compare(name, expected[name], lib.parse_hex(fields[name], 2, name))
    total += lib.compare("logits_bits", expected["logits_bits"],
                         lib.parse_hex(fields["logits_bits"], 4, "logits_bits"))
    if int(fields["greedy"]) != expected["greedy_token"]:
        raise lib.CheckFailure("mismatch", f"greedy {fields['greedy']} != "
                                           f"{expected['greedy_token']}")
    for index, row in enumerate(expected["embedding"]):
        got = lib.parse_hex(fields[f"embed_{index}"], 2, f"embed_{index}")
        if len(got) != H * d:
            raise lib.CheckFailure("protocol", f"embed_{index} length {len(got)}")
        for copy in range(H):
            total += lib.compare(f"embed_{index}[{copy}]", row,
                                 got[copy * d:(copy + 1) * d])
    return total


def check(ctx):
    if ctx.steps != 1:
        raise lib.CheckFailure("argument", "model_io is a single step")
    d = ctx.shape[0]
    rows = selected_rows(ctx.shape[1])
    vocabulary = runtime_vocabulary(ctx.shape)
    tokens = _tokens(vocabulary)
    embedding_bytes = _read_rows(ctx.tensors["embed.weight"], rows)
    head_bytes = _read_rows(ctx.tensors["head.weight"], rows)
    packed = [_pack(ctx.workdir / "embed.bf16", embedding_bytes),
              _pack(ctx.workdir / "head.bf16", head_bytes)]
    packed.append((ctx.tensors["norm.weight"].path, ctx.tensors["norm.weight"].offset,
                   ctx.tensors["norm.weight"].length))
    ctx.coverage = {
        "source_vocabulary": ctx.shape[1], "head_rows_evaluated": vocabulary,
        "head_rows": list(rows), "greedy_scope": "sampled_rows",
        "embedding_rows": [rows[token] for token in tokens],
    }
    (ctx.workdir / "rows.json").write_text(json.dumps(ctx.coverage, indent=2) + "\n")
    residual, pre = _inputs(d)
    expected = _expected(ctx, tokens, residual, pre, embedding_bytes, head_bytes)
    request = _request(ctx, packed, tokens, residual, pre)
    return sum(_compare(lib.execute(exe, stdin=request), expected, d) for exe in ctx.exes)
