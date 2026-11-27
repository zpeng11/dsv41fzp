"""P0080 真实 checkpoint 的全模型运行器逐位对照；P0083 扩展到多 prompt token。

执行器协议 `p0080-model-runner-v1`（每次运行一条命令，stderr 必须为空）：

    <exe> --checkpoint DIR --engram-tables FILE --tokens ID[,ID...]
          --capacity N --generate N --logits FILE

stdout 每步一行 JSON `{"position", "token_id", "greedy_token"}`；`--logits` 文件按步
顺序写入每步完整词表的 uint32 小端 logits（steps * vocabulary 个）。`--generate` 是额外
回喂贪心 token 的步数，总步数 = prompt token 数 + generate。

Python 侧真实形状只算一次首步参照：从空状态经嵌入、20 层编码器组、20 层解码器组与完整
head。后续步是执行器自身的贪心回喂，只校验位置、token 链与每步 logits 的 argmax 一致性；
其数值状态由小尺寸多步 parity 验收。小尺寸先按序消费两个 prompt token，再回喂两步，逐步
完整 logits 全部对照。层参数按需物化，组 metadata 检查会暂存整组参数；wo_a 按
ref/dequant 的 32 行分带解码为 BF16，head 按行块调用 `ref.model_io.head` 覆盖全词表。

首步参照工件 `model-runner-first-step.{json,bin}` 写入 workdir：manifest 记录
version / git_sha / dirty、形状、token、checkpoint 分片指纹、Engram 三表 sha256 与
oracle 源码摘要，命中即复用，避免重算。真实运行请显式给 `--workdir`。

    python3 -m tools.ckpt_lib model_runner --checkpoint DIR \
        --exe build/cpu-release/src/program/df_model_run \
        --workdir scratch/p0080-validation
"""

import hashlib
import json
import os
import struct
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ref import decoder_group as ref_decoder
from ref import dequant as ref_dequant
from ref import encoder_group as ref_encoder
from ref import engram as ref_engram
from ref import engram_lookup as ref_lookup
from ref import mhc as ref_mhc
from ref import model_forward as ref_model
from ref import model_io as ref_model_io
from tools import ckpt_inventory as inv
from tools import ckpt_lib as lib
from tools import gen_engram_tables as table_gen
from tools.ckpt_specs import decoder_forward, engram_lookup, encoder_forward

NAME = "model_runner"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128, 2304, 384, 24, 256, 129280)
TEST_SHAPE = (32, 32, 2, 64, 2, 32, 2, 64, 32, 8, 24, 256, 32)
DEFAULT_STEPS = 3
PROTOCOL = "p0080-model-runner-v1"
ARTIFACT = "engram_tables.bin"
REPORT_STEM = "model-runner-first-step"
LOGITS_STEM = "model-runner-logits"
PROMPT_TOKEN = 3
# P0083 small-shape coverage: two prompt tokens plus two greedy feedback steps.
# Rows selected over four steps stay reachable for every compressed id.
TEST_PROMPT_TOKENS = (3, 2)
TEST_GENERATE = 2
TEST_STEPS = len(TEST_PROMPT_TOKENS) + TEST_GENERATE
TEST_DEFAULT_STEPS = TEST_STEPS
CAPACITY = 16
HEAD_BLOCK_ROWS = 2048
ENGRAM_LAYERS = (1, 14)
ENGRAM_TABLE_ROWS = {1: engram_lookup.MODEL_SHAPE[1],
                     14: engram_lookup.MODEL_SHAPE[2]}
ENCODER_LAYERS = tuple(range(20))
DECODER_LAYERS = tuple(range(20, 40))
TOKENIZER = Path("third_party/reference/tokenizer.json")
CONFIG = Path("third_party/reference/inference/config.json")
ORACLE_TREES = ("ref", "tools")
ROOT = lib.ROOT


@dataclass(frozen=True)
class FirstStep:
    """首步参照：完整词表 logits 位模式与贪心 token。"""

    logits_bits: tuple
    greedy_token: int


def _shape(shape):
    shape = tuple(int(dim) for dim in shape)
    if len(shape) != len(MODEL_SHAPE):
        raise ValueError("model_runner shape has thirteen dimensions")
    return shape


def _table_rows(layer):
    return ENGRAM_TABLE_ROWS[layer]


def _swa_shape(shape):
    """与前向 spec 相同：SWA heads/head_dim 固定，D/R/O 取私有形状。"""
    return encoder_forward._swa_shape(shape[:12])


def _engram_shape(shape, layer):
    return ref_engram._Shape(ref_mhc._H, shape[0], shape[10], shape[11],
                             _table_rows(layer))


def _model_shape(shape):
    return ref_model.ModelShape(
        encoder=ref_model.EncoderShape(
            attention=shape[:8],
            swa=_swa_shape(shape),
            ffn=(shape[8], shape[9]),
            engram1=_engram_shape(shape, 1),
            engram14=_engram_shape(shape, 14),
        ),
        decoder=shape[:8],
        vocabulary=shape[12],
    )


def _engram_layout(shape, layer):
    """整表行数固定为模型事实；小尺寸 fixture 用稀疏文件承载同样的行区间。"""
    d, c, j = shape[0], shape[10], shape[11]
    n, k = (ref_mhc._H + 1) * d, c * j
    rows = _table_rows(layer)
    prefix = f"layers.{layer}.engram"
    return {f"{prefix}.embed.weight": (("F8_E4M3",), (rows, j)),
            f"{prefix}.embed.scale": (("F8_E8M0",), (rows, j // 32)),
            f"{prefix}.wkv.weight": (("F8_E4M3",), (n, k)),
            f"{prefix}.wkv.scale": (("F8_E8M0",), (n // 32, k // 32)),
            f"{prefix}.q_weight": (("BF16",), (ref_mhc._H, d)),
            f"{prefix}.k_weight": (("BF16",), (ref_mhc._H, d))}


def _decoder_layout(layer, shape):
    """decoder_forward.layout 的单层映射；真实形状该函数只给默认六层。"""
    d, r, a, l, g, o, h, i, fi, fe = shape
    q, mid = a * l, g * o
    prefix = f"layers.{layer}.attn"
    fp8 = {"wq_a": (r, d), "wq_b": (q, r), "wkv": (l, d),
           "wo_a": (mid, q // g), "wo_b": (d, mid)}
    result = {}
    for name, (rows, cols) in fp8.items():
        result.update(decoder_forward._fp8_layout(f"{prefix}.{name}", rows, cols))
    result[f"{prefix}.q_norm.weight"] = (("BF16",), (r,))
    result[f"{prefix}.kv_norm.weight"] = (("BF16",), (l,))
    result[f"{prefix}.attn_sink"] = (("F32",), (a,))
    if layer == decoder_forward.FULL_LAYER:
        result.update(decoder_forward._fp8_layout(
            f"{prefix}.indexer.wq_b", h * i, r))
        result[f"{prefix}.indexer.weights_proj.weight"] = (("BF16",), (h, d))
        result[f"{prefix}.indexer.wk.weight"] = (("BF16",), (i, l))
        result[f"{prefix}.indexer.k_norm.weight"] = (("BF16",), (i,))
        result[f"{prefix}.compressor.wkv.weight"] = (("BF16",), (l, d))
        result[f"{prefix}.compressor.norm.weight"] = (("BF16",), (l,))
    elif layer in decoder_forward.REINDEX_LAYERS:
        result.update(decoder_forward._fp8_layout(
            f"{prefix}.indexer.wq_b", h * i, r))
        result[f"{prefix}.indexer.weights_proj.weight"] = (("BF16",), (h, d))
    for kind, norm in (("attn", "attn_norm"), ("ffn", "ffn_norm")):
        hc = f"layers.{layer}.hc_{kind}"
        result[f"{hc}_fn"] = (decoder_forward.HC_DTYPES,
                              (decoder_forward.MIX, decoder_forward.H * d))
        result[f"{hc}_scale"] = (decoder_forward.HC_DTYPES, (3,))
        result[f"{hc}_base"] = (decoder_forward.HC_DTYPES,
                                (decoder_forward.MIX,))
        result[f"layers.{layer}.{norm}.weight"] = (("BF16",), (d,))
    ffn = f"layers.{layer}.ffn"
    result[f"{ffn}.gate.weight"] = (("BF16",), (fe, d))
    result[f"{ffn}.gate.bias"] = (("F32",), (fe,))
    result[f"{ffn}.gate.bias_vl"] = (("F32",), (fe,))
    for name in decoder_forward.MATRICES:
        rows, cols = decoder_forward._mat_dims(name, d, fi)
        result.update(decoder_forward._fp8_layout(
            f"{ffn}.shared_experts.{name}", rows, cols))
        for expert in range(fe):
            result[f"{ffn}.experts.{expert}.{name}.weight"] = (
                ("I8",), (rows, cols // 2))
            result[f"{ffn}.experts.{expert}.{name}.scale"] = (
                ("F8_E8M0",), (rows, cols // 32))
    return result


def layout(shape):
    """全部 40 层、两张 Engram 表与三个端点的只读张量；utt 与真实 checkpoint 同名。"""
    shape = _shape(shape)
    encoder_shape, decoder_shape = shape[:12], shape[:10]
    result = {}
    for layer in ENCODER_LAYERS:
        result.update(encoder_forward._attention_layout(layer, encoder_shape))
        result.update(encoder_forward._ffn_layout(layer, encoder_shape))
        if layer in encoder_forward.FULL_LAYERS:
            result.update(encoder_forward._full_layout(layer, encoder_shape))
        if layer in ENGRAM_LAYERS:
            result.update(_engram_layout(shape, layer))
    for layer in DECODER_LAYERS:
        result.update(_decoder_layout(layer, decoder_shape))
    d, vocabulary = shape[0], shape[12]
    result["embed.weight"] = (("BF16",), (vocabulary, d))
    result["norm.weight"] = (("BF16",), (d,))
    result["head.weight"] = (("BF16",), (vocabulary, d))
    return result


def _rows(tensor, start, count):
    """连续行区间的整块 pread；宽度由绑定长度与行数得出。"""
    width = tensor.length // tensor.shape[0]
    handle = os.open(tensor.path, os.O_RDONLY)
    try:
        data = os.pread(handle, count * width, tensor.offset + start * width)
    finally:
        os.close(handle)
    if len(data) != count * width:
        raise lib.CheckFailure("short_read",
                               f"{tensor.name} rows {start}+{count}")
    return data


def _bf16_row(tensor, row):
    return memoryview(_rows(tensor, row, 1)).cast("H")


def _bf16_wo_a(tensor, scale):
    """按 32 行分带复算 FP8 wo_a 的 BF16 运行时形态，与生产转换同一上级 oracle。"""
    rows, cols = tensor.shape
    band = lib.BAND
    scale_cols = cols // band
    raw, raw_scale = tensor.read(), scale.read()
    bands = []
    for row in range(0, rows, band):
        height = min(band, rows - row)
        converted = ref_dequant.dequantize_fp8_weights(
            ref_dequant.Tensor(raw[row * cols:(row + height) * cols],
                               (height, cols)),
            ref_dequant.Tensor(
                raw_scale[(row // band) * scale_cols:
                          (row // band) * scale_cols + scale_cols],
                (1, scale_cols)),
            output="bf16")
        bands.append(struct.pack(f"<{len(converted.data)}H", *converted.data))
    return b"".join(bands)


class _WeightCache:
    """按层复用的只读材料：wo_a BF16 缓存与惰性层参数构造入口。"""

    def __init__(self, ctx, progress):
        self._ctx, self._progress = ctx, progress
        self._wo_a = {}
        self._tensors = ctx.tensors
        self._shape = ctx.shape

    @property
    def tensors(self):
        return self._tensors

    @property
    def shape(self):
        return self._shape

    def wo_a(self, layer):
        if layer not in self._wo_a:
            started = time.monotonic()
            prefix = f"layers.{layer}.attn.wo_a"
            self._wo_a[layer] = _bf16_wo_a(
                self._tensors[f"{prefix}.weight"],
                self._tensors[f"{prefix}.scale"])
            self._progress(f"wo_a layer {layer} "
                           f"{time.monotonic() - started:.1f}s",
                           layer=layer)
        return memoryview(self._wo_a[layer]).cast("H")


class _LazyLayers(Sequence):
    """缓存当前层；ref 的组 metadata 遍历仍可同时持有整组参数。"""

    def __init__(self, count, build, name, progress):
        self._count, self._build = count, build
        self._name, self._progress = name, progress
        self._index, self._value = None, None

    def __len__(self):
        return self._count

    def __getitem__(self, index):
        index = int(index)
        if index < 0:
            index += self._count
        if not 0 <= index < self._count:
            raise IndexError(index)
        if index != self._index:
            self._value = None
            started = time.monotonic()
            self._value = self._build(index)
            self._progress(f"{self._name} layer params {index + 1}/"
                           f"{self._count} {time.monotonic() - started:.1f}s")
            self._index = index
        return self._value


def _encoder_params(cache, progress):
    """编码器 builder 的私有形状是前十二维；端点词表不在其中。"""
    tensors, shape = cache.tensors, cache.shape[:12]
    full_layers = encoder_forward.FULL_LAYERS
    reuse_layers = encoder_forward.REUSE_LAYERS
    return ref_encoder.EncoderGroupParams(
        encoder_forward._swa_params(tensors, 0, cache.wo_a(0), shape),
        encoder_forward._swa_params(tensors, 1, cache.wo_a(1), shape),
        encoder_forward._engram_static(tensors, 1, shape),
        _LazyLayers(len(full_layers),
                    lambda index: encoder_forward._full_params(
                        tensors, full_layers[index],
                        cache.wo_a(full_layers[index]), shape),
                    "encoder.full", progress),
        _LazyLayers(len(reuse_layers),
                    lambda index: encoder_forward._reuse_params(
                        tensors, reuse_layers[index],
                        cache.wo_a(reuse_layers[index]), shape),
                    "encoder.reuse", progress),
        encoder_forward._engram_static(tensors, 14, shape))


def _decoder_params(cache, progress):
    """解码器 builder 的私有形状是前十维；端点词表不在其中。"""
    tensors, shape = cache.tensors, cache.shape[:10]
    reuse_layers, reindex_layers = decoder_forward._split(
        decoder_forward.ALL_LAYERS)
    return ref_decoder.DecoderGroupParams(
        full=decoder_forward._full_params(
            tensors, decoder_forward.FULL_LAYER,
            cache.wo_a(decoder_forward.FULL_LAYER), shape),
        reuse=_LazyLayers(len(reuse_layers),
                          lambda index: decoder_forward._reuse_params(
                              tensors, reuse_layers[index],
                              cache.wo_a(reuse_layers[index]), shape),
                          "decoder.reuse", progress),
        reindex=_LazyLayers(len(reindex_layers),
                            lambda index: decoder_forward._reindex_params(
                                tensors, reindex_layers[index],
                                cache.wo_a(reindex_layers[index]), shape),
                            "decoder.reindex", progress))


def _engram_rows(ctx, selected):
    """按 ref 供行结果只读两层的 24 行材料，与引擎 EngramLookup 同一选择路径。"""
    rows = []
    for index, layer in enumerate(ENGRAM_LAYERS):
        ids = tuple(selected[index])
        weight = ctx.tensors[f"layers.{layer}.engram.embed.weight"]
        scale = ctx.tensors[f"layers.{layer}.engram.embed.scale"]
        if any(not 0 <= row < weight.shape[0] for row in ids):
            raise lib.CheckFailure("row", f"layer.{layer} row outside the table")
        codes = b"".join(engram_lookup._row(weight, row) for row in ids)
        scales = b"".join(engram_lookup._row(scale, row) for row in ids)
        rows.append(ref_engram.EngramRows(ids, codes, scales))
    return tuple(rows)


def _full_logits(ctx, normalized, dim, vocabulary, progress):
    """按行块调用已验证 head，块大小只影响内存，不减少行覆盖。"""
    tensor = ctx.tensors["head.weight"]
    logits = []
    for start in range(0, vocabulary, HEAD_BLOCK_ROWS):
        count = min(HEAD_BLOCK_ROWS, vocabulary - start)
        block = memoryview(_rows(tensor, start, count)).cast("H")
        logits.extend(ref_model_io.head(normalized, block, dim=dim))
        progress(f"head rows {start + count}/{vocabulary}")
    return tuple(logits)


def _token(shape):
    """首步 token 是固定的小 id；同一 token 在真实词表与小尺寸词表内都合法。"""
    if not 0 <= PROMPT_TOKEN < shape[12]:
        raise lib.CheckFailure("token", "prompt token outside the vocabulary")
    return PROMPT_TOKEN


def _prompt_tokens(ctx, steps):
    """真实形状固定单 token 首步；小尺寸先消费多 token，再留足回喂步数。"""
    if not ctx.test_shape:
        return (_token(ctx.shape),)
    tokens = TEST_PROMPT_TOKENS
    vocabulary = ctx.shape[12]
    if any(not 0 <= token < vocabulary for token in tokens):
        raise lib.CheckFailure("token", "prompt token outside the vocabulary")
    if steps != len(tokens) + TEST_GENERATE:
        raise lib.CheckFailure(
            "argument", f"the small shape runs {len(tokens)} prompt tokens "
                        f"and {TEST_GENERATE} feedback steps")
    return tokens


def _tables_path(ctx, prompt, progress):
    """真实三表与固定 tokenizer/config 的生成结果相等；小尺寸使用夹具三表。"""
    path = ctx.workdir / ARTIFACT
    tokenizer, config = ROOT / TOKENIZER, ROOT / CONFIG
    if not path.exists():
        if not tokenizer.exists() or not config.exists():
            raise lib.CheckFailure(
                "artifact", f"{path} missing and the official inputs are absent")
        progress("generating engram tables with tools/gen_engram_tables.py")
        table_gen.generate(tokenizer, path, config)
    try:
        tables = table_gen.read_tables(path)
    except table_gen.GenerationError as error:
        raise lib.CheckFailure("artifact", str(error)) from None
    if tables.pad_token_id != 2:
        raise lib.CheckFailure("artifact", "pad token differs from the model fact")
    if not ctx.test_shape and len(tables.token_map) != 129_280:
        raise lib.CheckFailure("artifact", "token map does not cover the vocabulary")
    if any(not 0 <= token < len(tables.token_map) for token in prompt):
        raise lib.CheckFailure("artifact", "token map misses a prompt token")
    if not ctx.test_shape:
        with tempfile.TemporaryDirectory(prefix="model-runner-tables-") as work:
            expected = Path(work) / ARTIFACT
            table_gen.generate(tokenizer, expected, config)
            if path.read_bytes() != expected.read_bytes():
                raise lib.CheckFailure("artifact", "Engram tables differ from fixed tokenizer/config")
    return path, tables


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_digest(ctx):
    """分片大小/时间与索引内容构成材料指纹；真实 510GB 不做内容哈希。"""
    digest = hashlib.sha256()
    for path in sorted({tensor.path for tensor in ctx.tensors.values()}):
        stat = os.stat(path)
        digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    digest.update((Path(ctx.checkpoint) / inv.INDEX_NAME).read_bytes())
    return digest.hexdigest()


def _source_digest():
    """整树摘要：ref/ 与 tools/ 下全部 .py，覆盖 oracle 依赖而不维护手工清单。"""
    digest = hashlib.sha256()
    for tree in ORACLE_TREES:
        for path in sorted((ROOT / tree).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _reference_key(ctx, token, tables_path):
    return {"spec": NAME, "shape": list(ctx.shape),
            "test_shape": bool(ctx.test_shape), "token": token,
            "engram_tables_sha256": _sha256_file(tables_path),
            "checkpoint_sha256": _checkpoint_digest(ctx),
            "oracle_source_sha256": _source_digest(),
            "head_block_rows": HEAD_BLOCK_ROWS}


def _load_artifact(ctx, key):
    report = ctx.workdir / f"{REPORT_STEM}.json"
    logits = ctx.workdir / f"{REPORT_STEM}.bin"
    if not report.exists() or not logits.exists():
        return None
    try:
        saved = json.loads(report.read_text())
    except ValueError:
        return None
    if not isinstance(saved, dict) or any(saved.get(k) != v
                                          for k, v in key.items()):
        return None
    if saved.get("logits_sha256") != _sha256_file(logits):
        return None
    data = logits.read_bytes()
    if len(data) != ctx.shape[12] * 4:
        return None
    return memoryview(data).cast("I")


def _save_artifact(ctx, key, step):
    payload = struct.pack(f"<{len(step.logits_bits)}I", *step.logits_bits)
    (ctx.workdir / f"{REPORT_STEM}.bin").write_bytes(payload)
    manifest = {**key, **lib.manifest(), "logits_sha256": hashlib.sha256(
        payload).hexdigest(), "greedy_token": step.greedy_token}
    (ctx.workdir / f"{REPORT_STEM}.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _advance(ctx, encoder_params, decoder_params, state, selected, token,
             progress):
    """空状态或已提交状态上推进一步，返回完整 logits 与下一模型状态。"""
    shape, position = ctx.shape, state.position
    row = ref_model_io.embed(0, _bf16_row(ctx.tensors["embed.weight"], token),
                             dim=shape[0], vocabulary=1)
    residual = row * ref_mhc._H
    rows1, rows14 = _engram_rows(ctx, selected)
    started = time.monotonic()
    encoder_output = ref_encoder._evaluate(
        residual, ref_model._INITIAL_PRE_BITS, position, state.encoder,
        encoder_params,
        ref_encoder.EncoderGroupEngramRows(rows1, rows14), observe=False,
        shape=shape[:8], swa_shape=_swa_shape(shape),
        ffn_shape=(shape[8], shape[9]), engram1_shape=_engram_shape(shape, 1),
        engram14_shape=_engram_shape(shape, 14))
    progress(f"position {position} encoder group "
             f"{time.monotonic() - started:.1f}s")
    started = time.monotonic()
    decoder_output = ref_decoder._evaluate(
        encoder_output.residual_bf16, encoder_output.next_pre_bits, position,
        state.decoder, decoder_params, observe=False, shape=shape[:8],
        ffn_shape=(shape[8], shape[9]))
    progress(f"position {position} decoder group "
             f"{time.monotonic() - started:.1f}s")
    started = time.monotonic()
    collapsed = ref_mhc.hc_pre(decoder_output.residual_bf16,
                               decoder_output.next_pre_bits)
    normalized = ref_mhc.rms_norm(collapsed,
                                  ctx.tensors["norm.weight"].codes())
    logits = _full_logits(ctx, normalized, shape[0], shape[12], progress)
    progress(f"position {position} final norm and head "
             f"{time.monotonic() - started:.1f}s")
    return (FirstStep(logits, ref_model_io.argmax(logits)),
            ref_model.ModelState(encoder_output.state, decoder_output.state,
                                 position + 1))


def _prepare(ctx, progress):
    state = ref_model.initial_state(_model_shape(ctx.shape))
    cache = _WeightCache(ctx, progress)
    lib.use_bytes_backed_fp4_sequences()
    return (state, _encoder_params(cache, progress),
            _decoder_params(cache, progress))


def first_step(ctx, token, tables_path, progress=None):
    """真实形状的首步参照；命中来源 manifest 一致的工件时不重算。"""
    progress = progress or (lambda message, **_kwargs: None)
    key = _reference_key(ctx, token, tables_path)
    cached = _load_artifact(ctx, key)
    if cached is not None:
        progress("reusing the first-step reference artifact")
        return FirstStep(tuple(cached), ref_model_io.argmax(cached))
    tables = table_gen.read_tables(tables_path)
    state, encoder_params, decoder_params = _prepare(ctx, progress)
    lookup = ref_lookup.LookupState(tables)
    step, _ = _advance(ctx, encoder_params, decoder_params, state,
                       lookup.step(token), token, progress)
    _save_artifact(ctx, key, step)
    progress(f"first-step reference saved (greedy token {step.greedy_token})")
    return step


def _reference_steps(ctx, tables, prompt, steps, progress):
    """小尺寸多步参照：先按序消费 prompt，再逐步回喂自己的贪心 token。"""
    state, encoder_params, decoder_params = _prepare(ctx, progress)
    lookup = ref_lookup.LookupState(tables)
    result = []
    for index in range(steps):
        token = (prompt[index] if index < len(prompt)
                 else result[-1].greedy_token)
        step, state = _advance(ctx, encoder_params, decoder_params, state,
                               lookup.step(token), token, progress)
        result.append(step)
    return result


def _parse_steps(text, prompt, steps, vocabulary):
    """stdout 每步一行 JSON；返回 (positions, tokens, greedy)。"""
    lines = text.splitlines()
    if len(lines) != steps:
        raise lib.CheckFailure("protocol", f"stdout {len(lines)} != {steps} lines")
    positions, tokens, greedy = [], [], []
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except ValueError:
            raise lib.CheckFailure("protocol", f"step {index} is not JSON") from None
        if not isinstance(record, dict) or set(record) != {
                "position", "token_id", "greedy_token"}:
            raise lib.CheckFailure("protocol", f"step {index} field set")
        for key in ("position", "token_id", "greedy_token"):
            if not isinstance(record[key], int) or isinstance(record[key], bool):
                raise lib.CheckFailure("protocol", f"step {index}.{key} not int")
        positions.append(record["position"])
        tokens.append(record["token_id"])
        greedy.append(record["greedy_token"])
    if positions != list(range(1, steps + 1)):
        raise lib.CheckFailure("mismatch", "step positions")
    if tuple(tokens[:len(prompt)]) != tuple(prompt):
        raise lib.CheckFailure(
            "mismatch", f"prompt tokens {tokens[:len(prompt)]} != {list(prompt)}")
    for step in range(len(prompt), steps):
        if tokens[step] != greedy[step - 1]:
            raise lib.CheckFailure(
                "mismatch", f"step {step} token does not feed back the "
                            f"previous greedy token")
    if any(not 0 <= token < vocabulary for token in greedy):
        raise lib.CheckFailure("mismatch", "greedy token outside the vocabulary")
    return positions, tokens, greedy


def _logits_rows(path, steps, vocabulary):
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise lib.CheckFailure("protocol", f"{path}: {error}") from None
    if len(data) != steps * vocabulary * 4:
        raise lib.CheckFailure(
            "protocol", f"{path}: {len(data)} bytes != "
                        f"{steps * vocabulary * 4}")
    return memoryview(data).cast("I")


def _compare_runner(ctx, text, logits_path, expected, prompt, steps):
    vocabulary = ctx.shape[12]
    _, _, greedy = _parse_steps(text, prompt, steps, vocabulary)
    seen = _logits_rows(logits_path, steps, vocabulary)
    total = 0
    for step, want in enumerate(expected):
        row = seen[step * vocabulary:(step + 1) * vocabulary]
        total += lib.compare(f"step {step} logits", want.logits_bits, row)
        total += lib.compare(f"step {step} greedy", (want.greedy_token,),
                             (greedy[step],))
    for step in range(len(expected), steps):
        row = seen[step * vocabulary:(step + 1) * vocabulary]
        if ref_model_io.argmax(row) != greedy[step]:
            raise lib.CheckFailure(
                "mismatch", f"step {step} greedy token is not the logits argmax")
        total += 1
    return total


def check(ctx):
    shape = _shape(ctx.shape)
    steps = int(ctx.steps)
    if not 1 <= steps <= CAPACITY:
        raise lib.CheckFailure("argument", f"steps must be within 1..{CAPACITY}")
    prompt = _prompt_tokens(ctx, steps)
    if len(prompt) > steps:
        raise lib.CheckFailure("argument", "prompt exceeds the step count")
    progress = lambda message, **_kwargs: print(  # noqa: E731
        f"[model_runner] {message}", file=sys.stderr, flush=True)
    tables_path, tables = _tables_path(ctx, prompt, progress)
    if ctx.test_shape:
        expected = _reference_steps(ctx, tables, prompt, steps, progress)
    else:
        expected = [first_step(ctx, prompt[0], tables_path, progress)]
    generate = steps - len(prompt)
    tokens_arg = ",".join(str(token) for token in prompt)
    total = 0
    for index, exe in enumerate(ctx.exes):
        logits_path = ctx.workdir / f"{LOGITS_STEM}-{index}.bin"
        logits_path.unlink(missing_ok=True)
        text = lib.execute(exe, [
            "--checkpoint", str(ctx.checkpoint),
            "--engram-tables", str(tables_path),
            "--tokens", tokens_arg, "--capacity", str(CAPACITY),
            "--generate", str(generate), "--logits", str(logits_path)])
        (ctx.workdir / f"{LOGITS_STEM}-{index}.stdout").write_text(text)
        total += _compare_runner(ctx, text, logits_path, expected, prompt, steps)
    ctx.coverage = {
        "tokens": list(prompt), "generate": generate, "steps": steps,
        "reference_steps": len(expected),
        "vocabulary": shape[12], "capacity": CAPACITY,
        "head_block_rows": HEAD_BLOCK_ROWS,
        "engram_table_rows": {str(layer): rows
                              for layer, rows in ENGRAM_TABLE_ROWS.items()},
        "engram_tables_sha256": _sha256_file(tables_path),
        "checkpoint_sha256": _checkpoint_digest(ctx),
        "reference_greedy": [step.greedy_token for step in expected],
        "reference_artifact": str(ctx.workdir / f"{REPORT_STEM}.json"),
    }
    return total
