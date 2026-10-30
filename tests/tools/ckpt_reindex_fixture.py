#!/usr/bin/env python3
"""P0056 layer.20 -> layer.24 Reindex checkpoint fixture and expectation.

This helper owns three independent pieces used by
``tests/tools/test_ckpt_reindex_indexer.py``:

* a synthetic safetensors checkpoint containing exactly the ten layer.20 source
  tensors plus the six layer.24 consumer tensors, written from local bytes;
* one composed expectation built only from the already accepted ``ref/``
  entries (source ratio-1 row, source qr, ordinary candidate pool, consumer qr,
  pooled reindex), never from the tool under test;
* the locked ``reindex-indexer-ckpt-v1`` request/response codec and a raw
  child-process seal.

No module here imports ``tools.ckpt_reindex_indexer``.  The test child loads
that tool source-only after its own reference-preload gate.
"""

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ref import candidate_indexer as ref_candidate  # noqa: E402
from ref import fp8_linear as ref_fp8  # noqa: E402
from ref import full_indexer as ref_full  # noqa: E402
from ref import mhc as ref_mhc  # noqa: E402
from ref import ratio1_index_k as ref_ratio1  # noqa: E402
from ref import reindex_indexer as ref_reindex  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

PLAN = "P0056"
PROTOCOL = "reindex-indexer-ckpt-v1"
SOURCE_LAYER = 20
CONSUMER_LAYER = 24
MODEL_SHAPE = (5120, 512, 128, 1280, 32)
SHAPE = (32, 64, 64, 32, 2)
ALT_SHAPE = (32, 64, 96, 32, 2)
STEPS = 5
MULTI_STEPS = 9
MIN_STEPS, MAX_STEPS = 5, 63

TOPK = 512
BLOCK_SIZE = 8
TOPK_BLOCKS = 2048

WKV = "layers.20.attn.compressor.wkv.weight"
NORM = "layers.20.attn.compressor.norm.weight"
WK = "layers.20.attn.indexer.wk.weight"
KNORM = "layers.20.attn.indexer.k_norm.weight"
WQA = "layers.20.attn.wq_a.weight"
WQA_SCALE = "layers.20.attn.wq_a.scale"
QNORM = "layers.20.attn.q_norm.weight"
WQB = "layers.20.attn.indexer.wq_b.weight"
WQB_SCALE = "layers.20.attn.indexer.wq_b.scale"
WPROJ = "layers.20.attn.indexer.weights_proj.weight"

CWQA = "layers.24.attn.wq_a.weight"
CWQA_SCALE = "layers.24.attn.wq_a.scale"
CQNORM = "layers.24.attn.q_norm.weight"
CWQB = "layers.24.attn.indexer.wq_b.weight"
CWQB_SCALE = "layers.24.attn.indexer.wq_b.scale"
CWPROJ = "layers.24.attn.indexer.weights_proj.weight"

SOURCE_ORDER = (WKV, NORM, WK, KNORM, WQA, WQA_SCALE, QNORM,
                WQB, WQB_SCALE, WPROJ)
CONSUMER_ORDER = (CWQA, CWQA_SCALE, CQNORM, CWQB, CWQB_SCALE, CWPROJ)
TENSOR_ORDER = SOURCE_ORDER + CONSUMER_ORDER

SHORT = {
    WKV: "wkv", NORM: "norm", WK: "wk", KNORM: "knorm",
    WQA: "wqa_weight", WQA_SCALE: "wqa_scale", QNORM: "qnorm",
    WQB: "wqb_weight", WQB_SCALE: "wqb_scale", WPROJ: "wproj",
    CWQA: "c_wqa_weight", CWQA_SCALE: "c_wqa_scale", CQNORM: "c_qnorm",
    CWQB: "c_wqb_weight", CWQB_SCALE: "c_wqb_scale", CWPROJ: "c_wproj",
}
SHORT_ORDER = tuple(SHORT[name] for name in TENSOR_ORDER)

STORAGE = {
    WKV: "BF16", NORM: "BF16", WK: "BF16", KNORM: "BF16",
    WQA: "F8_E4M3", WQA_SCALE: "F8_E8M0", QNORM: "BF16",
    WQB: "F8_E4M3", WQB_SCALE: "F8_E8M0", WPROJ: "BF16",
    CWQA: "F8_E4M3", CWQA_SCALE: "F8_E8M0", CQNORM: "BF16",
    CWQB: "F8_E4M3", CWQB_SCALE: "F8_E8M0", CWPROJ: "BF16",
}
WIRE = {"BF16": "bf16", "F8_E4M3": "f8_e4m3", "F8_E8M0": "f8_e8m0"}
SEED = {name: 101 + 53 * index for index, name in enumerate(SOURCE_ORDER)}
SEED.update({name: 701 + 53 * index for index, name in enumerate(CONSUMER_ORDER)})

VALID_BF16 = (
    0x3F80, 0xBF80, 0x3F33, 0xBF33, 0x3E99, 0xBE99,
    0x3F00, 0xBF00, 0x3D80, 0xBD80, 0x3FC0, 0xBFC0,
    0x0000, 0x8000, 0x4000, 0xC000,
)
FP8_CODES = (0x00, 0x20, 0x28, 0x30, 0x38, 0x3C, 0x40, 0x48,
             0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xBC, 0xC0, 0xC8)
E8M0_CODES = (125, 126, 127, 128)

FORMAL_FIELDS = (
    "index_packed", "index_scales", "qr_bf16", "history_packed",
    "history_scales", "selected", "blocks", "c_qr_bf16", "c_selected",
)
SOURCE_TRACE_FIELDS = (
    "row_projected_bf16", "row_latent_bf16", "row_index_projected_bf16",
    "row_index_normalized_bf16", "row_index_rotated_bf16",
    "q_projected_bf16", "q_rotated_bf16", "q_packed", "q_scales",
    "weights_projected_bf16", "weights_scaled_bf16", "score_bf16",
    "block_score_bf16",
)
CONSUMER_TRACE_FIELDS = (
    "c_q_projected_bf16", "c_q_rotated_bf16", "c_q_packed", "c_q_scales",
    "c_weights_projected_bf16", "c_weights_scaled_bf16",
    "c_pool_slots", "c_pool_score_bf16",
)
TRACE_FIELDS = SOURCE_TRACE_FIELDS + CONSUMER_TRACE_FIELDS
FIELD_WIDTH = {
    "index_packed": 1, "index_scales": 1, "qr_bf16": 2,
    "history_packed": 1, "history_scales": 1, "selected": 4, "blocks": 4,
    "c_qr_bf16": 2, "c_selected": 4,
    "row_projected_bf16": 2, "row_latent_bf16": 2,
    "row_index_projected_bf16": 2, "row_index_normalized_bf16": 2,
    "row_index_rotated_bf16": 2, "q_projected_bf16": 2,
    "q_rotated_bf16": 2, "q_packed": 1, "q_scales": 1,
    "weights_projected_bf16": 2, "weights_scaled_bf16": 2,
    "score_bf16": 2, "block_score_bf16": 2,
    "c_q_projected_bf16": 2, "c_q_rotated_bf16": 2, "c_q_packed": 1,
    "c_q_scales": 1, "c_weights_projected_bf16": 2,
    "c_weights_scaled_bf16": 2, "c_pool_slots": 4, "c_pool_score_bf16": 2,
}
SOURCE_ROW_ATTRS = (
    "projected_bf16", "latent_bf16", "index_projected_bf16",
    "index_normalized_bf16", "index_rotated_bf16",
)
SOURCE_CANDIDATE_ATTRS = (
    "q_projected_bf16", "q_rotated_bf16", "q_packed", "q_scales",
    "weights_projected_bf16", "weights_scaled_bf16", "score_bf16",
    "block_score_bf16",
)
CONSUMER_ATTRS = (
    "q_projected_bf16", "q_rotated_bf16", "q_packed", "q_scales",
    "weights_projected_bf16", "weights_scaled_bf16", "pool_slots",
    "pool_score_bf16",
)

_HEX = re.compile(r"[0-9a-f]*")
_HEAD = re.compile(
    rf"{re.escape(PROTOCOL)} response op=run source=(\d+) consumer=(\d+) "
    rf"test=([01]) d=(\d+) l=(\d+) i=(\d+) r=(\d+) h=(\d+) "
    rf"steps=(\d+) trace=([01])")
_ECHO = re.compile(
    rf"{re.escape(PROTOCOL)} tensor key=(\S+) name=(\S+) "
    rf"dtype=(bf16|f8_e4m3|f8_e8m0) file=(\d+) offset=(\d+) length=(\d+)")
_STEP = re.compile(
    rf"{re.escape(PROTOCOL)} step=(\d+) row_position=(\d+) "
    rf"visible_rows=(\d+) block_count=(\d+) c_position=(\d+) "
    rf"c_visible_rows=(\d+)(.*)")


# --------------------------------------------------------------- raw process
SERIAL = 0
ARTIFACTS = None


def configure(artifacts=None):
    global ARTIFACTS
    ARTIFACTS = None if artifacts is None else Path(artifacts)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def process(argv, *, payload=None, timeout=600, cwd="/tmp", env=None):
    """Run one child and seal raw stdin/stdout/stderr/return code."""
    global SERIAL
    SERIAL += 1
    started = time.time_ns()
    if isinstance(payload, (bytes, bytearray, str)):
        raw = payload if isinstance(payload, bytes) else str(payload).encode()
    else:
        raw = None if payload is None else json.dumps(payload).encode()
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    environment.pop("LD_PRELOAD", None)
    environment.pop("ASAN_OPTIONS", None)
    environment.pop("UBSAN_OPTIONS", None)
    if env:
        environment.update(env)
    timed_out = False
    launch_error = None
    available = {"stdout_bytes": 0, "stderr_bytes": 0}
    try:
        completed = subprocess.run(
            [str(item) for item in argv], input=raw, capture_output=True,
            cwd=cwd, env=environment, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        timed_out = True
        stdout = error.stdout or b""
        stderr = error.stderr or b""
        available = {"stdout_bytes": len(stdout),
                     "stderr_bytes": len(stderr)}
        completed = subprocess.CompletedProcess(argv, -1, stdout, stderr)
    except OSError as error:
        launch_error = f"{type(error).__name__}: {error}"
        completed = subprocess.CompletedProcess(
            argv, None, b"", launch_error.encode("utf-8", "replace"))
    stdin = b"" if raw is None else raw
    if ARTIFACTS is not None:
        prefix = ARTIFACTS / f"{SERIAL:04d}"
        prefix.with_suffix(".stdout").write_bytes(completed.stdout)
        prefix.with_suffix(".stderr").write_bytes(completed.stderr)
        if raw is not None:
            prefix.with_suffix(".request").write_bytes(raw)
        prefix.with_suffix(".json").write_text(json.dumps({
            "argv": [str(item) for item in argv], "cwd": str(cwd),
            "start_ns": started, "end_ns": time.time_ns(),
            "returncode": completed.returncode, "timed_out": timed_out,
            "error": launch_error, "available_bytes": available,
            "stdin_bytes": len(stdin), "stdin_sha256": _sha(stdin),
            "stdout_sha256": _sha(completed.stdout),
            "stderr_sha256": _sha(completed.stderr),
            "environment": {name: environment.get(name) for name in
                            ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS")}},
            indent=2) + "\n")
    return {"argv": [str(item) for item in argv],
            "returncode": completed.returncode,
            "stdout": completed.stdout, "stderr": completed.stderr,
            "stdin": stdin, "error": launch_error,
            "timed_out": timed_out, "available_bytes": available,
            "stdin_sha256": _sha(stdin),
            "stdout_sha256": _sha(completed.stdout),
            "stderr_sha256": _sha(completed.stderr)}


# --------------------------------------------------------------- checkpoint
def _product(shape):
    return math.prod(shape)


product = _product


def _values(payload):
    return tuple(int.from_bytes(payload[index:index + 2], "little")
                 for index in range(0, len(payload), 2))


def widened(payload):
    return b"".join((value << 16).to_bytes(4, "little")
                    for value in _values(payload))


def layout(shape=SHAPE):
    dim, head, index, rank, heads = shape
    q_rows = heads * index
    return {
        WKV: (STORAGE[WKV], (head, dim)),
        NORM: (STORAGE[NORM], (head,)),
        WK: (STORAGE[WK], (index, head)),
        KNORM: (STORAGE[KNORM], (index,)),
        WQA: (STORAGE[WQA], (rank, dim)),
        WQA_SCALE: (STORAGE[WQA_SCALE], (rank // 32, dim // 32)),
        QNORM: (STORAGE[QNORM], (rank,)),
        WQB: (STORAGE[WQB], (q_rows, rank)),
        WQB_SCALE: (STORAGE[WQB_SCALE], (q_rows // 32, rank // 32)),
        WPROJ: (STORAGE[WPROJ], (heads, dim)),
        CWQA: (STORAGE[CWQA], (rank, dim)),
        CWQA_SCALE: (STORAGE[CWQA_SCALE], (rank // 32, dim // 32)),
        CQNORM: (STORAGE[CQNORM], (rank,)),
        CWQB: (STORAGE[CWQB], (q_rows, rank)),
        CWQB_SCALE: (STORAGE[CWQB_SCALE], (q_rows // 32, rank // 32)),
        CWPROJ: (STORAGE[CWPROJ], (heads, dim)),
    }


def _bf16_payload(shape, seed):
    return b"".join(
        VALID_BF16[(seed + 5 * index + index // 7) % len(VALID_BF16)]
        .to_bytes(2, "little") for index in range(_product(shape)))


def _fp8_payload(shape, seed):
    return bytes(FP8_CODES[(seed + 7 * index + index // 11) % len(FP8_CODES)]
                 for index in range(_product(shape)))


def _scale_payload(shape, seed):
    return bytes(E8M0_CODES[(seed + 3 * index) % len(E8M0_CODES)]
                 for index in range(_product(shape)))


def payload_for(storage, shape, seed):
    if storage == "BF16":
        return _bf16_payload(shape, seed)
    if storage == "F8_E4M3":
        return _fp8_payload(shape, seed)
    if storage == "F8_E8M0":
        return _scale_payload(shape, seed)
    raise AssertionError(f"unknown storage {storage}")


def tokens_for(steps, shape=SHAPE, offset=0):
    """The accepted artificial finite BF16 recipe, independently generated."""
    dim = shape[0]
    rows = []
    for position in range(steps):
        row = []
        for index in range(dim):
            exponent = 118 + ((index * 5 + position * 3 + offset) % 7)
            fraction = (37 * index + 11 * position + 13 + offset) % 128
            sign = int((index + position + offset) % 5 == 0)
            row.append((sign << 15) | (exponent << 7) | fraction)
        rows.append(tuple(row))
    return tuple(rows)


def _config(shape):
    dim, head, index, rank, heads = shape
    ratios = [0, 0] + [2] * 18 + [1] * 5
    return {
        "vocab_size": 16, "dim": dim, "head_dim": head, "n_layers": 25,
        "n_mtp_layers": 0, "n_heads": 2, "n_routed_experts": 2,
        "n_shared_experts": 1, "n_activated_experts": 1, "moe_inter_dim": 8,
        "q_lora_rank": rank, "rope_head_dim": 64, "o_groups": 2,
        "o_lora_rank": 8, "kv_source_layers": [2, 8, 14, 20],
        "index_source_layers": [2, 8, 14, 20], "compress_ratios": ratios,
        "hc_mult": 1, "index_n_heads": heads, "index_head_dim": index,
        "engram_layer_ids": [], "engram_num_embeddings": [],
        "engram_max_ngram_size": 1, "engram_n_heads": 1, "engram_head_dim": 1,
        "dspark_block_size": 0, "dspark_target_layer_ids": [],
        "dspark_markov_rank": 1, "dspark_n_routed_experts": 0,
        "vision_n_layers": 0, "vision_dim": 1, "vision_inter_dim": 1,
        "vision_patch_size": 1, "vision_downsample_ratio": 1,
        "dtype": "bf16", "expert_dtype": "bf16",
    }


def build_checkpoint(root, shape=SHAPE, mutate=None, truncate_role=None,
                     index_mutate=None, extras=(), alias_offsets=False,
                     sparse=False):
    """Write exactly the sixteen selected tensors plus caller decoys."""
    root = Path(root)
    reference = root / "reference"
    checkpoint = root / "ckpt"
    config = json.dumps(_config(shape))
    for base in (reference, checkpoint):
        (base / "inference").mkdir(parents=True, exist_ok=True)
        (base / "config.json").write_text(config)
        (base / "inference" / "config.json").write_text(config)

    def make_payload(storage, dims, seed):
        if sparse:
            width = 2 if storage == "BF16" else 1
            return b"\0" * (_product(dims) * width)
        return payload_for(storage, dims, seed)

    tensors = layout(shape)
    entries = {}
    for name, storage, dims, seed in extras:
        if name in tensors:
            raise AssertionError(f"decoy reuses a selected name: {name}")
        entries[name] = {"dtype": storage, "shape": dims,
                         "payload": make_payload(storage, dims, seed)}
    for name in TENSOR_ORDER:
        storage, dims = tensors[name]
        entries[name] = {"dtype": storage, "shape": dims,
                         "payload": make_payload(storage, dims, SEED[name])}
    if mutate is not None:
        entries = mutate(entries)
        if entries is None:
            raise AssertionError("fixture mutation must return entries")

    ordered = [name for name in entries if name not in TENSOR_ORDER]
    ordered += [name for name in TENSOR_ORDER if name in entries]
    shards = [[], [], []]
    for index, name in enumerate(ordered):
        shards[index % 3].append(name)
    truth = {}
    for file_index, names in enumerate(shards):
        if not names:
            continue
        path = checkpoint / f"model-{file_index + 1:05d}-of-00003.safetensors"
        header, blocks, begin = {}, [], 0
        for name in names:
            entry = entries[name]
            data = entry["payload"]
            offsets = tuple(entry.get("header_offsets",
                                      (begin, begin + len(data))))
            if entry.get("short_header"):
                offsets = (begin, begin + len(data) - 1)
            if alias_offsets and name in (WKV, CWQB):
                offsets = (0, len(data))
            header[name] = {"dtype": entry["dtype"],
                            "shape": list(entry["shape"]),
                            "data_offsets": list(offsets)}
            blocks.append(data)
            begin += len(data)
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * ((-len(raw)) % 8)
        prefix = len(raw).to_bytes(8, "little") + raw
        if sparse:
            with path.open("wb") as output:
                output.write(prefix)
                output.truncate(8 + len(raw) + sum(
                    len(entries[name]["payload"]) for name in names))
        else:
            path.write_bytes(prefix + b"".join(blocks))
        data_start = 8 + len(raw)
        begin = 0
        for name in names:
            data = entries[name]["payload"]
            truth[name] = {"name": name, "shard": path, "file": file_index,
                           "offset": data_start + begin, "length": len(data),
                           "dtype": entries[name]["dtype"],
                           "shape": tuple(entries[name]["shape"]),
                           "payload": data}
            begin += len(data)

    weight_map = {name: truth[name]["shard"].name
                  for name in entries if name in truth}
    if index_mutate is not None:
        index_mutate(weight_map)
    total = sum(len(entry["payload"]) for entry in entries.values())
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}))

    if truncate_role is not None:
        path = truth[truncate_role]["shard"]
        raw = path.read_bytes()
        header_length = int.from_bytes(raw[:8], "little")
        path.write_bytes(raw[:8 + header_length])
    return checkpoint, reference, truth


def raw_offsets(checkpoint, name):
    index = json.loads(
        (Path(checkpoint) / "model.safetensors.index.json").read_text())
    shard = Path(checkpoint) / index["weight_map"][name]
    blob = shard.read_bytes()
    header_length = int.from_bytes(blob[:8], "little")
    entry = json.loads(blob[8:8 + header_length])[name]
    begin, end = entry["data_offsets"]
    return (str(shard.absolute()), 8 + header_length + begin, end - begin)


# ----------------------------------------------------------- expectation
def pool_size(position):
    rows = position + 1
    blocks = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    selected = min(TOPK_BLOCKS, blocks)
    latest = (rows - 1) // BLOCK_SIZE
    return (selected - 1) * BLOCK_SIZE + (rows - latest * BLOCK_SIZE)


def pool_slots(blocks, rows):
    return tuple(
        slot for block in blocks
        for slot in range(block * BLOCK_SIZE,
                          min((block + 1) * BLOCK_SIZE, rows)))


def field_count(name, shape, visible, pool_count):
    dim, head, index, rank, heads = shape
    q_rows = heads * index
    blocks = (visible + BLOCK_SIZE - 1) // BLOCK_SIZE
    return {
        "index_packed": index // 2,
        "index_scales": index // 32,
        "qr_bf16": rank,
        "history_packed": visible * (index // 2),
        "history_scales": visible * (index // 32),
        "selected": min(TOPK, visible),
        "blocks": min(TOPK_BLOCKS, blocks),
        "c_qr_bf16": rank,
        "c_selected": min(TOPK, pool_count),
        "row_projected_bf16": head,
        "row_latent_bf16": head,
        "row_index_projected_bf16": index,
        "row_index_normalized_bf16": index,
        "row_index_rotated_bf16": index,
        "q_projected_bf16": q_rows,
        "q_rotated_bf16": q_rows,
        "q_packed": q_rows // 2,
        "q_scales": q_rows // 32,
        "weights_projected_bf16": heads,
        "weights_scaled_bf16": heads,
        "score_bf16": visible,
        "block_score_bf16": blocks,
        "c_q_projected_bf16": q_rows,
        "c_q_rotated_bf16": q_rows,
        "c_q_packed": q_rows // 2,
        "c_q_scales": q_rows // 32,
        "c_weights_projected_bf16": heads,
        "c_weights_scaled_bf16": heads,
        "c_pool_slots": pool_count,
        "c_pool_score_bf16": pool_count,
    }[name]


def _row_params(truth):
    return ref_ratio1.Ratio1IndexKParams(
        _values(truth[WKV]["payload"]),
        _values(truth[NORM]["payload"]),
        _values(truth[WK]["payload"]),
        _values(truth[KNORM]["payload"]))


def _candidate_params(truth, shape):
    _, _, index, rank, heads = shape
    return ref_full.FullIndexerParams(
        FP8Matrix(heads * index, rank, tuple(truth[WQB]["payload"]),
                  tuple(truth[WQB_SCALE]["payload"])),
        _values(truth[WPROJ]["payload"]))


def _consumer_params(truth, shape):
    _, _, index, rank, heads = shape
    return ref_full.FullIndexerParams(
        FP8Matrix(heads * index, rank, tuple(truth[CWQB]["payload"]),
                  tuple(truth[CWQB_SCALE]["payload"])),
        _values(truth[CWPROJ]["payload"]))


def _query(token, truth, weight, scale, norm, shape):
    dim, _, _, rank, _ = shape
    wq = FP8Matrix(rank, dim, tuple(truth[weight]["payload"]),
                   tuple(truth[scale]["payload"]))
    projected = ref_fp8.fp8_linear(tuple(token), wq)
    if len(projected) != rank:
        raise AssertionError("wq_a projection width does not match R")
    return tuple(ref_mhc.rms_norm(tuple(projected),
                                  _values(truth[norm]["payload"])))


def reference_composition(source_tokens, consumer_tokens, truth, shape=SHAPE):
    """One fresh source-row -> pool -> consumer-reindex composition."""
    dim, _, index, rank, heads = shape
    if len(source_tokens) != len(consumer_tokens):
        raise AssertionError("source and consumer inputs must have equal steps")
    row_params = _row_params(truth)
    source_params = _candidate_params(truth, shape)
    consumer_params = _consumer_params(truth, shape)
    history_packed, history_scales = [], []
    records = []
    for position, (source, consumer) in enumerate(
            zip(source_tokens, consumer_tokens)):
        row_trace = ref_ratio1._ratio1_index_k(
            source, position, row_params, dim=dim, head_dim=shape[1],
            index_head_dim=index, observe=True)
        row = row_trace.output
        if row.position != position:
            raise AssertionError("reference row position differs")
        source_qr = _query(source, truth, WQA, WQA_SCALE, QNORM, shape)
        history_packed.extend(row.packed)
        history_scales.extend(row.scales)
        history = ref_full.FullIndexerHistory(
            tuple(history_packed), tuple(history_scales))
        candidate_trace = ref_candidate._candidate_indexer(
            source, source_qr, position, history, source_params, dim=dim,
            q_rank=rank, heads=heads, index_head_dim=index, observe=True)
        output = candidate_trace.output
        if (output.pool.position != position
                or output.pool.visible_rows != position + 1):
            raise AssertionError("candidate pool metadata mismatch")
        consumer_qr = _query(consumer, truth, CWQA, CWQA_SCALE, CQNORM, shape)
        reindex_trace = ref_reindex._reindex_indexer(
            consumer, consumer_qr, position, history, output.pool,
            consumer_params, dim=dim, q_rank=rank, heads=heads,
            index_head_dim=index, observe=True)
        visible = position + 1
        slots = pool_slots(output.pool.blocks, visible)
        selected = tuple(reindex_trace.output)
        if tuple(reindex_trace.pool_slots) != slots:
            raise AssertionError("reindex pool slots differ from expansion")
        if not set(selected).issubset(set(slots)):
            raise AssertionError("consumer selection is outside the source pool")
        record = {
            "position": position, "row_position": position,
            "visible_rows": visible,
            "block_count": (visible + BLOCK_SIZE - 1) // BLOCK_SIZE,
            "c_position": position, "c_visible_rows": visible,
            "index_packed": tuple(row.packed),
            "index_scales": tuple(row.scales),
            "qr_bf16": tuple(source_qr),
            "history_packed": tuple(history_packed),
            "history_scales": tuple(history_scales),
            "selected": tuple(output.selected),
            "blocks": tuple(output.pool.blocks),
            "c_qr_bf16": tuple(consumer_qr),
            "c_selected": selected,
        }
        for name, attribute in zip(SOURCE_TRACE_FIELDS,
                                   SOURCE_ROW_ATTRS + SOURCE_CANDIDATE_ATTRS):
            if attribute in SOURCE_ROW_ATTRS:
                record[name] = tuple(getattr(row_trace, attribute))
            else:
                record[name] = tuple(getattr(candidate_trace, attribute))
        for name, attribute in zip(CONSUMER_TRACE_FIELDS, CONSUMER_ATTRS):
            record[name] = tuple(getattr(reindex_trace, attribute))
        for name in FORMAL_FIELDS + TRACE_FIELDS:
            wanted = field_count(name, shape, visible, len(slots))
            if len(record[name]) != wanted:
                raise AssertionError(
                    f"{name} length {len(record[name])} != {wanted}")
        records.append(record)
    return records


# --------------------------------------------------------------- protocol
def build_request(checkpoint, truth, source_tokens, consumer_tokens, steps,
                  trace, test_shape):
    dim, head, index, rank, heads = SHAPE
    if len(source_tokens) != steps or len(consumer_tokens) != steps:
        raise AssertionError("input line count differs from steps")
    lines = [f"{PROTOCOL} head op=run source={SOURCE_LAYER} consumer={CONSUMER_LAYER} "
             f"test={int(bool(test_shape))} d={dim} l={head} i={index} "
             f"r={rank} h={heads} steps={steps} trace={int(trace)}"]
    for number, name in enumerate(TENSOR_ORDER):
        lines.append(f"file {number} "
                     f"{os.fsencode(truth[name]['shard'].absolute()).hex()}")
    for number, name in enumerate(TENSOR_ORDER):
        tensor = truth[name]
        lines.append(f"{SHORT[name]} {WIRE[STORAGE[name]]} {name} {number} "
                     f"{tensor['offset']} {tensor['length']}")
    for position in range(steps):
        lines.append(f"input source {position} "
                     + " ".join(f"{code:04x}" for code in source_tokens[position]))
        lines.append(f"input consumer {position} "
                     + " ".join(f"{code:04x}"
                                for code in consumer_tokens[position]))
    return "\n".join(lines) + "\n"


def _pairs(tokens, context):
    fields = {}
    for token in tokens:
        if (not token or token != token.strip() or " " in token
                or "\t" in token or token.count("=") != 1):
            raise AssertionError(f"{context}: malformed field {token!r}")
        name, value = token.split("=", 1)
        if not name or name in fields:
            raise AssertionError(f"{context}: duplicate or empty field {name!r}")
        fields[name] = value
    return fields


def _canonical(value, name):
    if value != "0" and value.startswith("0"):
        raise AssertionError(f"{name}: non-canonical decimal {value!r}")
    return int(value)


def _decode(value, name, count, context):
    digits = FIELD_WIDTH[name] * 2
    if len(value) != count * digits or _HEX.fullmatch(value) is None:
        raise AssertionError(
            f"{context}.{name}: expected {count} {digits}-digit hex values")
    return tuple(int(value[index:index + digits], 16)
                 for index in range(0, len(value), digits))


def parse_response(text, truth, steps, trace, shape=SHAPE, test_shape=True):
    """Parse the locked protocol locally; never call the tool parser."""
    dim, head, index, rank, heads = shape
    if (not text.endswith("\n") or text.endswith("\n\n") or "\r" in text):
        raise AssertionError("response must end with exactly one LF")
    lines = text[:-1].split("\n")
    if any(not line or line != line.strip() for line in lines):
        raise AssertionError("response has an empty or padded line")
    if len(lines) != 17 + steps:
        raise AssertionError(f"response line count {len(lines)} != {17 + steps}")
    header = _HEAD.fullmatch(lines[0])
    if header is None:
        raise AssertionError(f"bad response header: {lines[0]!r}")
    got = tuple(_canonical(value, "header") for value in header.groups())
    wanted = (SOURCE_LAYER, CONSUMER_LAYER, int(bool(test_shape)), dim, head,
              index, rank, heads, steps, int(bool(trace)))
    if got != wanted:
        raise AssertionError(f"response header mismatch: {lines[0]!r}")

    echoes = {}
    for line in lines[1:17]:
        match = _ECHO.fullmatch(line)
        if match is None:
            raise AssertionError(f"bad tensor echo: {line!r}")
        key, name, dtype, file, offset, length = match.groups()
        if key in echoes:
            raise AssertionError(f"duplicate tensor echo: {key}")
        echoes[key] = {"name": name, "dtype": dtype,
                       "file": _canonical(file, "file"),
                       "offset": _canonical(offset, "offset"),
                       "length": _canonical(length, "length")}
    if tuple(echoes) != SHORT_ORDER:
        raise AssertionError(f"tensor echo order {tuple(echoes)}")
    for number, name in enumerate(TENSOR_ORDER):
        echo = echoes[SHORT[name]]
        if (echo["name"] != name or echo["dtype"] != WIRE[STORAGE[name]]
                or echo["file"] != number
                or echo["offset"] != truth[name]["offset"]
                or echo["length"] != truth[name]["length"]):
            raise AssertionError(f"tensor echo differs: {name}")

    records = []
    for position, line in enumerate(lines[17:]):
        match = _STEP.fullmatch(line)
        if match is None:
            raise AssertionError(f"bad step line: {line!r}")
        (step, row_position, visible, blocks, c_position, c_visible,
         rest) = match.groups()
        step = _canonical(step, "step")
        row_position = _canonical(row_position, "row_position")
        visible = _canonical(visible, "visible_rows")
        blocks = _canonical(blocks, "block_count")
        c_position = _canonical(c_position, "c_position")
        c_visible = _canonical(c_visible, "c_visible_rows")
        expected_blocks = (position + 1 + BLOCK_SIZE - 1) // BLOCK_SIZE
        if (step, row_position, visible, blocks, c_position,
                c_visible) != (position, position, position + 1,
                               expected_blocks, position, position + 1):
            raise AssertionError(f"step {position}: progression mismatch")
        if not rest.startswith(" ; ") or rest.endswith(" "):
            raise AssertionError(f"step {position}: bad segment separator")
        names = list(FORMAL_FIELDS) + (list(TRACE_FIELDS) if trace else [])
        parts = rest.split(" ; ")
        if parts[0] or any(not part for part in parts[1:]):
            raise AssertionError(f"step {position}: empty segment")
        fields = _pairs(parts[1:], f"step{position}")
        if tuple(fields) != tuple(names):
            raise AssertionError(
                f"step {position}: fields {tuple(fields)} != {tuple(names)}")
        pool_count = pool_size(position)
        record = {"position": position, "row_position": row_position,
                  "visible_rows": visible, "block_count": blocks,
                  "c_position": c_position, "c_visible_rows": c_visible}
        for name in names:
            record[name] = _decode(
                fields[name], name,
                field_count(name, shape, visible, pool_count),
                f"step{position}")
        slots = pool_slots(record["blocks"], visible)
        if len(slots) != pool_count:
            raise AssertionError(f"step {position}: source pool size mismatch")
        if any(record["blocks"][i] >= record["blocks"][i + 1]
               for i in range(len(record["blocks"]) - 1)):
            raise AssertionError(f"step {position}: blocks are not ascending")
        if record["blocks"][-1] != (visible - 1) // BLOCK_SIZE:
            raise AssertionError(f"step {position}: latest block is absent")
        if record["c_selected"] != tuple(sorted(set(record["c_selected"]))):
            raise AssertionError(f"step {position}: c_selected is not sorted")
        if not set(record["c_selected"]).issubset(set(slots)):
            raise AssertionError(
                f"step {position}: c_selected is outside the source pool")
        if trace:
            if tuple(record["c_pool_slots"]) != slots:
                raise AssertionError(
                    f"step {position}: c_pool_slots differ from expansion")
        records.append(record)
    return {"header": {"test": got[2], "trace": got[9]},
            "echoes": echoes, "steps": records}


# --------------------------------------------------------------- harness
class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []
        self._started = {}
        self.subtest_status = {}

    def addSubTest(self, test, subtest, err):
        if err is not None:
            status = ("fail" if isinstance(err[1], test.failureException)
                      else "error")
            if self.subtest_status.get(test.id()) != "error":
                self.subtest_status[test.id()] = status
        super().addSubTest(test, subtest, err)

    def startTest(self, test):
        self._started[test.id()] = time.perf_counter()
        super().startTest(test)

    def stopTest(self, test):
        self.records.append(
            (test.id(), time.perf_counter() - self._started.pop(test.id())))
        super().stopTest(test)


def _file_info(path):
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "missing": True}
    return {"path": str(path), "sha256": _sha(path.read_bytes()),
            "bytes": path.stat().st_size}


def summarize(marker, result, script, tool, exec_source, executables,
              artifacts=None):
    failures = {test.id() for test, _ in result.failures}
    errors = {test.id() for test, _ in result.errors}
    skipped = {test.id() for test, _ in result.skipped}
    subtest = getattr(result, "subtest_status", {})
    tests = []
    for identifier, elapsed in result.records:
        status = ("error" if identifier in errors or
                  subtest.get(identifier) == "error" else
                  "fail" if identifier in failures or
                  subtest.get(identifier) == "fail" else
                  "skip" if identifier in skipped else "pass")
        tests.append({"id": identifier, "status": status,
                      "duration": round(elapsed, 6)})
    passed = sum(1 for item in tests if item["status"] == "pass")
    success = (not result.failures and not result.errors and not result.skipped
               and all(item["status"] == "pass" for item in tests))
    sources = {
        "test": _file_info(script),
        "tool": _file_info(tool),
        "executor_source": _file_info(exec_source),
        "reference": [_file_info(path) for path in (
            ROOT / "ref" / "reindex_indexer.py",
            ROOT / "ref" / "ratio1_index_k.py",
            ROOT / "ref" / "candidate_indexer.py",
            ROOT / "ref" / "full_indexer.py",
            ROOT / "ref" / "fp8_linear.py",
            ROOT / "ref" / "mhc.py")],
    }
    return {
        "marker": marker,
        "cases": len(tests),
        "passed": passed,
        "success": bool(success),
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "tests": tests,
        "executables": [_file_info(path) for path in executables],
        "artifacts": None if artifacts is None else {
            "path": str(artifacts), "files": sorted(
                item.name for item in artifacts.iterdir() if item.is_file())
            if artifacts.is_dir() else []},
        "sources": sources,
    }


__all__ = (
    "ALT_SHAPE", "ARTIFACTS", "BLOCK_SIZE", "CONSUMER_LAYER",
    "CONSUMER_ORDER", "CONSUMER_TRACE_FIELDS", "CWPROJ", "CWQA",
    "CWQA_SCALE", "CWQB", "CWQB_SCALE", "CQNORM", "FIELD_WIDTH",
    "FORMAL_FIELDS", "FP8_CODES", "MODEL_SHAPE", "MULTI_STEPS", "PLAN",
    "PROTOCOL", "RecordingResult", "SEED", "SHAPE", "SHORT", "SHORT_ORDER",
    "SOURCE_LAYER", "SOURCE_ORDER", "SOURCE_TRACE_FIELDS", "STEPS", "STORAGE",
    "TENSOR_ORDER", "TOPK", "TOPK_BLOCKS", "TRACE_FIELDS", "VALID_BF16",
    "WIRE", "WKV", "WK", "WPROJ", "WQA", "WQA_SCALE", "WQB", "WQB_SCALE",
    "build_checkpoint", "build_request", "configure", "field_count", "layout",
    "parse_response", "payload_for", "pool_size", "pool_slots", "process",
    "product", "raw_offsets", "reference_composition", "summarize",
    "tokens_for", "widened", "_values", "_sha",
)
