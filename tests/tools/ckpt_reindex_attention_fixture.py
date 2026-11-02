#!/usr/bin/env python3
"""P0059 layer.20 -> layer.24 reindex-attention checkpoint fixture.

The fixture owns four independent pieces:

* a synthetic safetensors checkpoint containing exactly the twenty layer.20
  source tensors from the accepted P0058 binding plus the sixteen layer.24
  consumer tensors (thirteen main-attention and three retrieval tensors).  Raw
  ``wo_a`` weights and scales stay raw in the checkpoint; neither layer's
  ``wgate``/compressor production weights nor the consumer index-K weights are
  selected or read;
* the frozen ``P59INP01`` interleaved source/consumer input stream, the run and
  conversion descriptors, and both raw ``wo_a`` conversion expectations;
* one expectation built only from accepted ``ref/`` entries: the ordinary
  ``ref/ratio1_kv.py`` row is appended to the shared two-way history first, the
  actual source ``ref/ratio1_attention.py`` trace produces the formal pool, and
  the consumer's own ``ref/reindex_attention.py`` trace consumes that unchanged
  pool on the consumer token and the consumer's own local SWA history;
* a local response codec and raw child-process seal.

No function here imports ``tools.ckpt_reindex_attention``.  Expected values and
geometry are produced from local encodings and ``ref/``; the tool's binding
selector, oracle, parser or report is never used as truth.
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

from ref import dequant as ref_dequant  # noqa: E402
from ref import ratio1_attention as ref_attention  # noqa: E402
from ref import ratio1_kv as ref_ratio1_kv  # noqa: E402
from ref import reindex_attention as ref_reindex_attention  # noqa: E402
from ref.bf16_grouped_linear import Bf16GroupedMatrix  # noqa: E402
from ref.full_indexer import FullIndexerHistory, FullIndexerParams  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

PLAN = "P0059"
PROTOCOL = "reindex-attention-ckpt-v1"
MAGIC = b"P59INP01"
SOURCE_LAYER = 20
CONSUMER_LAYER = 24
LAYER = SOURCE_LAYER

# D, R, A, L, G, O, index heads, index row width.
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128)
SHAPE = (32, 32, 2, 64, 2, 32, 2, 64)
WIDE_SHAPE = (32, 32, 2, 96, 2, 32, 2, 96)
SMALL_SHAPES = (SHAPE, WIDE_SHAPE)
STEPS = 9
MIN_STEPS, MAX_STEPS = 1, 63
WINDOW = 128
TOPK = 512
BLOCK_SIZE = 8
TOPK_BLOCKS = 2048

SOURCE_PREFIX = f"layers.{SOURCE_LAYER}.attn"
CONSUMER_PREFIX = f"layers.{CONSUMER_LAYER}.attn"
SOURCE_INDEXER = f"{SOURCE_PREFIX}.indexer"
SOURCE_COMPRESSOR = f"{SOURCE_PREFIX}.compressor"
CONSUMER_INDEXER = f"{CONSUMER_PREFIX}.indexer"

WQA = f"{SOURCE_PREFIX}.wq_a.weight"
WQA_SCALE = f"{SOURCE_PREFIX}.wq_a.scale"
WQB = f"{SOURCE_PREFIX}.wq_b.weight"
WQB_SCALE = f"{SOURCE_PREFIX}.wq_b.scale"
WKV = f"{SOURCE_PREFIX}.wkv.weight"
WKV_SCALE = f"{SOURCE_PREFIX}.wkv.scale"
WOA = f"{SOURCE_PREFIX}.wo_a.weight"
WOA_SCALE = f"{SOURCE_PREFIX}.wo_a.scale"
WOB = f"{SOURCE_PREFIX}.wo_b.weight"
WOB_SCALE = f"{SOURCE_PREFIX}.wo_b.scale"
QNORM = f"{SOURCE_PREFIX}.q_norm.weight"
KVNORM = f"{SOURCE_PREFIX}.kv_norm.weight"
SINK = f"{SOURCE_PREFIX}.attn_sink"
IWQB = f"{SOURCE_INDEXER}.wq_b.weight"
IWQB_SCALE = f"{SOURCE_INDEXER}.wq_b.scale"
IWPROJ = f"{SOURCE_INDEXER}.weights_proj.weight"
IWK = f"{SOURCE_INDEXER}.wk.weight"
IKNORM = f"{SOURCE_INDEXER}.k_norm.weight"
CWKV = f"{SOURCE_COMPRESSOR}.wkv.weight"
CNORM = f"{SOURCE_COMPRESSOR}.norm.weight"
CWGATE = f"{SOURCE_COMPRESSOR}.wgate.weight"

# The accepted P0058 source order is frozen verbatim.
SOURCE_ORDER = (
    WQA, WQA_SCALE, WQB, WQB_SCALE, WKV, WKV_SCALE, WOA, WOA_SCALE,
    WOB, WOB_SCALE, QNORM, KVNORM, SINK, IWQB, IWQB_SCALE, IWPROJ,
    IWK, IKNORM, CWKV, CNORM,
)
# Consumer = the first sixteen source names with layer 20 replaced by 24.
CONSUMER_ORDER = tuple(
    name.replace(f"layers.{SOURCE_LAYER}.", f"layers.{CONSUMER_LAYER}.", 1)
    for name in SOURCE_ORDER[:16]
)
TENSOR_ORDER = SOURCE_ORDER + CONSUMER_ORDER
SOURCE_MAIN_ORDER = SOURCE_ORDER[:13]
SOURCE_RETRIEVAL_ORDER = SOURCE_ORDER[13:16]
SOURCE_UPSTREAM_ORDER = SOURCE_ORDER[16:]
TENSOR_MAIN_ORDER = TENSOR_ORDER[:13]
TENSOR_RETRIEVAL_ORDER = TENSOR_ORDER[13:16]

SHORT = {
    WQA: "wqa_weight", WQA_SCALE: "wqa_scale",
    WQB: "wqb_weight", WQB_SCALE: "wqb_scale",
    WKV: "wkv_weight", WKV_SCALE: "wkv_scale",
    WOA: "woa_weight", WOA_SCALE: "woa_scale",
    WOB: "wob_weight", WOB_SCALE: "wob_scale",
    QNORM: "qnorm_weight", KVNORM: "kvnorm_weight", SINK: "sink",
    IWQB: "indexer_wqb_weight", IWQB_SCALE: "indexer_wqb_scale",
    IWPROJ: "indexer_weights_proj", IWK: "indexer_wk",
    IKNORM: "indexer_k_norm", CWKV: "compressor_wkv",
    CNORM: "compressor_norm",
}
for _source, _consumer in zip(SOURCE_ORDER[:16], CONSUMER_ORDER):
    SHORT[_consumer] = "c_" + SHORT[_source]
SHORT_ORDER = tuple(SHORT[name] for name in TENSOR_ORDER)
SHORT_TO_NAME = {SHORT[name]: name for name in TENSOR_ORDER}

STORAGE = {
    WQA: "F8_E4M3", WQA_SCALE: "F8_E8M0",
    WQB: "F8_E4M3", WQB_SCALE: "F8_E8M0",
    WKV: "F8_E4M3", WKV_SCALE: "F8_E8M0",
    WOA: "F8_E4M3", WOA_SCALE: "F8_E8M0",
    WOB: "F8_E4M3", WOB_SCALE: "F8_E8M0",
    QNORM: "BF16", KVNORM: "BF16", SINK: "F32",
    IWQB: "F8_E4M3", IWQB_SCALE: "F8_E8M0", IWPROJ: "BF16",
    IWK: "BF16", IKNORM: "BF16", CWKV: "BF16", CNORM: "BF16",
}
for _source, _consumer in zip(SOURCE_ORDER[:16], CONSUMER_ORDER):
    STORAGE[_consumer] = STORAGE[_source]
DTYPE_TOKEN = {
    "BF16": "bf16", "F8_E4M3": "f8e4m3", "F8_E8M0": "f8e8m0", "F32": "f32",
}
WIRE = {name: DTYPE_TOKEN[STORAGE[name]] for name in TENSOR_ORDER}
ELEMENT_BYTES = {"BF16": 2, "F8_E4M3": 1, "F8_E8M0": 1, "F32": 4}
SEED = {name: 101 + 53 * index for index, name in enumerate(SOURCE_ORDER)}
SEED.update({name: 901 + 67 * index for index, name in enumerate(CONSUMER_ORDER)})

META_FIELDS = (
    "position", "n", "rows", "selected_rows", "blocks", "pool_blocks",
    "kv_position", "history_main_fnv", "history_index_fnv", "history_swa_fnv",
)
UPSTREAM_FIELDS = (
    "kv_main_packed", "kv_main_scales", "kv_index_packed", "kv_index_scales",
)
SOURCE_FORMAL_FIELDS = UPSTREAM_FIELDS + (
    "hidden_bf16", "current_kv_bf16", "selected", "pool_position",
    "pool_visible", "candidate_blocks",
)
SOURCE_TRACE_FIELDS = (
    "qr_bf16", "rotated_q_bf16", "candidates_bf16", "indices",
    "attention_bf16", "inverse_bf16",
)
CONSUMER_STEP_ORDER = (
    "c_history_main_fnv", "c_history_index_fnv", "c_history_swa_fnv",
    "c_pool_position", "c_pool_visible", "c_pool_fnv",
    "c_hidden_bf16", "c_current_kv_bf16",
    "c_selection_position", "c_selection_visible", "c_selected",
)
CONSUMER_TRACE_FIELDS = (
    "c_qr_bf16", "c_rotated_q_bf16", "c_candidates_bf16", "c_indices",
    "c_attention_bf16", "c_inverse_bf16",
)
SOURCE_STEP_ORDER = META_FIELDS + UPSTREAM_FIELDS + (
    "hidden_bf16", "current_kv_bf16", "selected", "pool_position",
    "pool_visible", "candidate_blocks",
)
STEP_ORDER = SOURCE_STEP_ORDER + CONSUMER_STEP_ORDER
TRACE_FIELDS = SOURCE_TRACE_FIELDS + CONSUMER_TRACE_FIELDS
RECORD_FIELDS = STEP_ORDER + TRACE_FIELDS
SCALAR_FIELDS = frozenset((
    "position", "n", "rows", "selected_rows", "blocks", "pool_blocks",
    "kv_position", "pool_position", "pool_visible", "c_pool_position",
    "c_pool_visible", "c_selection_position", "c_selection_visible",
))
HASH_FIELDS = frozenset((
    "history_main_fnv", "history_index_fnv", "history_swa_fnv",
    "c_history_main_fnv", "c_history_index_fnv", "c_history_swa_fnv",
    "c_pool_fnv",
))
FIELD_WIDTH = {
    "kv_main_packed": 1, "kv_main_scales": 1,
    "kv_index_packed": 1, "kv_index_scales": 1,
    "hidden_bf16": 2, "current_kv_bf16": 2, "selected": 4,
    "candidate_blocks": 4,
    "c_hidden_bf16": 2, "c_current_kv_bf16": 2, "c_selected": 4,
    "qr_bf16": 2, "rotated_q_bf16": 2, "candidates_bf16": 2,
    "indices": 4, "attention_bf16": 2, "inverse_bf16": 2,
    "c_qr_bf16": 2, "c_rotated_q_bf16": 2, "c_candidates_bf16": 2,
    "c_indices": 4, "c_attention_bf16": 2, "c_inverse_bf16": 2,
}
NAN_CLASS_FIELDS = frozenset(("hidden_bf16", "c_hidden_bf16"))
HEADER_FIELDS = ("op", "source", "consumer", "d", "r", "a", "l", "g", "o",
                 "h", "i", "steps", "trace")
DESCRIPTOR_HEAD = HEADER_FIELDS

VALID_BF16 = (
    0x3F80, 0xBF80, 0x3F33, 0xBF33, 0x3E99, 0xBE99, 0x3F00, 0xBF00,
    0x3D80, 0xBD80, 0x3FC0, 0xBFC0, 0x4000, 0xC000, 0x3F40, 0xBF40,
    0x0000, 0x8000, 0x0001, 0x8001,
)
FP8_CODES = (0x00, 0x20, 0x28, 0x30, 0x38, 0x3C, 0x40, 0x48,
             0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xBC, 0xC0, 0xC8)
E8M0_CODES = (125, 126, 127, 128)
SINK_BITS = (0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000,
             0xBE800000, 0x3E800000, 0x40000000, 0xC0000000)

_HEX = re.compile(r"[0-9a-f]*")
_DECIMAL = re.compile(r"0|[1-9][0-9]*")

SERIAL = 0
ARTIFACTS = None
_EXPECTATION_CACHE = {}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def configure(artifacts=None):
    global ARTIFACTS
    ARTIFACTS = None if artifacts is None else Path(artifacts)


def process(argv, *, payload=None, timeout=600, cwd="/tmp", env=None):
    """Run one child and preserve raw stdin/stdout/stderr/return-code evidence."""
    global SERIAL
    SERIAL += 1
    started = time.time_ns()
    if isinstance(payload, (bytes, bytearray, str)):
        raw = payload if isinstance(payload, bytes) else str(payload).encode()
    else:
        raw = None if payload is None else json.dumps(payload).encode()
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for name in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS"):
        environment.pop(name, None)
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
            "stdin": stdin, "error": launch_error, "timed_out": timed_out,
            "available_bytes": available, "stdin_sha256": _sha(stdin),
            "stdout_sha256": _sha(completed.stdout),
            "stderr_sha256": _sha(completed.stderr)}


def _product(values):
    return math.prod(values)


product = _product


def _shape(shape):
    try:
        dims = tuple(shape)
    except TypeError as error:
        raise AssertionError("shape must contain D,R,A,L,G,O,IH,I") from error
    if len(dims) != 8:
        raise AssertionError("shape must contain D,R,A,L,G,O,IH,I")
    labels = ("D", "R", "A", "L", "G", "O", "IH", "I")
    for label, value in zip(labels, dims):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise AssertionError(f"{label} must be a positive integer")
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = dims
    for label, value in (("D", dim), ("R", q_rank), ("L", head_dim),
                         ("I", index_dim)):
        if value % 32:
            raise AssertionError(f"{label} must be a multiple of 32")
    if head_dim < 64 or head_dim % 16:
        raise AssertionError("L must be at least 64 and a multiple of 16")
    if index_dim < 64 or index_dim % 32:
        raise AssertionError("I must be at least 64 and a multiple of 32")
    q_rows = heads * head_dim
    middle = groups * o_rank
    if q_rows % groups or (q_rows // groups) % 32:
        raise AssertionError("A*L must split into 32-aligned output groups")
    if middle % 32 or (index_heads * index_dim) % 32:
        raise AssertionError("O groups and index rows must be 32-aligned")
    return dims


def layout(shape=MODEL_SHAPE):
    """Independent checkpoint layout: runtime, shape, storage, raw bytes."""
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    q_rows = heads * head_dim
    middle = groups * o_rank
    width = q_rows // groups
    source = {
        WQA: ((q_rank, dim), WQA),
        WQA_SCALE: ((q_rank // 32, dim // 32), WQA_SCALE),
        WQB: ((q_rows, q_rank), WQB),
        WQB_SCALE: ((q_rows // 32, q_rank // 32), WQB_SCALE),
        WKV: ((head_dim, dim), WKV),
        WKV_SCALE: ((head_dim // 32, dim // 32), WKV_SCALE),
        WOA: ((middle, width), WOA),
        WOA_SCALE: ((middle // 32, width // 32), WOA_SCALE),
        WOB: ((dim, middle), WOB),
        WOB_SCALE: ((dim // 32, middle // 32), WOB_SCALE),
        QNORM: ((q_rank,), QNORM),
        KVNORM: ((head_dim,), KVNORM),
        SINK: ((heads,), SINK),
        IWQB: ((index_heads * index_dim, q_rank), IWQB),
        IWQB_SCALE: ((index_heads * index_dim // 32, q_rank // 32),
                     IWQB_SCALE),
        IWPROJ: ((index_heads, dim), IWPROJ),
        IWK: ((index_dim, head_dim), IWK),
        IKNORM: ((index_dim,), IKNORM),
        CWKV: ((head_dim, dim), CWKV),
        CNORM: ((head_dim,), CNORM),
    }
    entries = dict(source)
    for name, counterpart in zip(CONSUMER_ORDER, SOURCE_ORDER[:16]):
        entries[name] = (source[counterpart][0], name)
    result = {}
    for name in TENSOR_ORDER:
        dims, _ = entries[name]
        storage = STORAGE[name]
        result[name] = ("bfloat16" if storage == "BF16" else
                        "float32" if storage == "F32" else
                        "float8_e4m3fn" if storage == "F8_E4M3" else
                        "float8_e8m0fnu",
                        dims, storage, _product(dims) * ELEMENT_BYTES[storage])
    return result


def conversion_layout(shape=MODEL_SHAPE):
    """Raw ``wo_a`` -> BF16 conversion artifact geometry for either layer."""
    dim, q_rank, heads, head_dim, groups, o_rank, _, _ = _shape(shape)
    del dim, q_rank
    width = heads * head_dim // groups
    middle = groups * o_rank
    return {"groups": groups, "rows": o_rank, "width": width,
            "middle": middle, "elements": middle * width,
            "bytes": middle * width * 2}


def _bf16_payload(dims, seed):
    return b"".join(
        VALID_BF16[(seed + 5 * index + index // 7) % len(VALID_BF16)]
        .to_bytes(2, "little") for index in range(_product(dims)))


def _fp8_payload(dims, seed):
    return bytes(FP8_CODES[(seed + 7 * index + index // 11) % len(FP8_CODES)]
                 for index in range(_product(dims)))


def _scale_payload(dims, seed):
    return bytes(E8M0_CODES[(seed + 3 * index) % len(E8M0_CODES)]
                 for index in range(_product(dims)))


def _sink_payload(dims, seed):
    return b"".join(
        SINK_BITS[(seed + index) % len(SINK_BITS)].to_bytes(4, "little")
        for index in range(_product(dims)))


def payload_for(storage, dims, seed):
    if storage == "BF16":
        return _bf16_payload(dims, seed)
    if storage == "F8_E4M3":
        return _fp8_payload(dims, seed)
    if storage == "F8_E8M0":
        return _scale_payload(dims, seed)
    if storage == "F32":
        return _sink_payload(dims, seed)
    raise AssertionError(f"unknown storage {storage}")


def _config(shape):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    ratios = [0, 0] + [2] * 18 + [1] * 5
    return {
        "vocab_size": 16, "dim": dim, "head_dim": head_dim, "n_layers": 25,
        "n_mtp_layers": 0, "n_heads": heads, "n_routed_experts": 2,
        "n_shared_experts": 1, "n_activated_experts": 1, "moe_inter_dim": 8,
        "q_lora_rank": q_rank, "rope_head_dim": 64, "o_groups": groups,
        "o_lora_rank": o_rank, "kv_source_layers": [2, 8, 14, 20],
        "index_source_layers": [2, 8, 14, 20], "compress_ratios": ratios,
        "hc_mult": 1, "index_n_heads": index_heads,
        "index_head_dim": index_dim, "engram_layer_ids": [],
        "engram_num_embeddings": [], "engram_max_ngram_size": 1,
        "engram_n_heads": 1, "engram_head_dim": 1,
        "dspark_block_size": 0, "dspark_target_layer_ids": [],
        "dspark_markov_rank": 1, "dspark_n_routed_experts": 0,
        "vision_n_layers": 0, "vision_dim": 1, "vision_inter_dim": 1,
        "vision_patch_size": 1, "vision_downsample_ratio": 1,
        "dtype": "bf16", "expert_dtype": "bf16",
    }


def _decoy_specs(shape):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    q_rows = heads * head_dim
    middle = groups * o_rank
    width = q_rows // groups
    return (
        ("layers.19.attn.wq_a.weight", "F8_E4M3", (q_rank, dim), 17),
        ("layers.19.attn.wq_b.weight", "F8_E4M3", (q_rows, q_rank), 19),
        ("layers.19.attn.wo_a.weight", "F8_E4M3", (middle, width), 23),
        ("layers.19.attn.attn_sink", "F32", (heads,), 29),
        ("layers.19.attn.indexer.wq_b.weight", "F8_E4M3",
         (index_heads * index_dim, q_rank), 31),
        ("layers.19.attn.indexer.wk.weight", "BF16",
         (index_dim, head_dim), 37),
        ("layers.19.attn.compressor.wkv.weight", "BF16",
         (head_dim, dim), 41),
        (CWGATE, "BF16", (head_dim, dim), 43),
        (f"{CONSUMER_PREFIX}.compressor.wkv.weight", "BF16",
         (head_dim, dim), 47),
        (f"{CONSUMER_PREFIX}.compressor.norm.weight", "BF16",
         (head_dim,), 53),
        (f"{CONSUMER_PREFIX}.compressor.wgate.weight", "BF16",
         (head_dim, dim), 59),
        (f"{CONSUMER_INDEXER}.wk.weight", "BF16", (index_dim, head_dim), 61),
        (f"{CONSUMER_INDEXER}.k_norm.weight", "BF16", (index_dim,), 67),
        (f"{WQA}.bak", "F8_E4M3", (q_rank, dim), 71),
        (f"{SOURCE_PREFIX}.wq_a.bias", "BF16", (q_rank,), 73),
        (f"{SOURCE_INDEXER}.weights_proj.bias", "BF16", (index_heads,), 79),
        (f"{CWKV}.extra", "BF16", (head_dim, dim), 83),
    )


def build_checkpoint(root, shape=SHAPE, mutate=None, truncate_name=None,
                     index_mutate=None, extras=(), alias_offsets=False,
                     sparse=False):
    """Write the thirty-six selected raw tensors plus caller decoys."""
    root = Path(root)
    reference = root / "reference"
    checkpoint = root / "ckpt"
    config = json.dumps(_config(shape))
    for base in (reference, checkpoint):
        (base / "inference").mkdir(parents=True, exist_ok=True)
        (base / "config.json").write_text(config)
        (base / "inference" / "config.json").write_text(config)

    tensors = layout(shape)
    entries = {}
    for name, storage, dims, seed in _decoy_specs(shape):
        entries[name] = {"dtype": storage, "shape": tuple(dims),
                         "payload": payload_for(storage, dims, seed)}
    for name in TENSOR_ORDER:
        _, dims, storage, nbytes = tensors[name]
        payload = (b"\0" * nbytes if sparse
                   else payload_for(storage, dims, SEED[name]))
        if len(payload) != nbytes:
            raise AssertionError(f"{name}: payload length mismatch")
        entries[name] = {"dtype": storage, "shape": tuple(dims),
                         "payload": payload}
    for name, storage, dims, seed in extras:
        if name in entries:
            raise AssertionError(f"decoy reuses a name: {name}")
        entries[name] = {"dtype": storage, "shape": tuple(dims),
                         "payload": payload_for(storage, dims, seed)}
    if mutate is not None:
        entries = mutate(entries)
        if entries is None:
            raise AssertionError("fixture mutation must return entries")

    ordered = [name for name in entries if name not in TENSOR_ORDER]
    ordered += [name for name in entries if name in TENSOR_ORDER]
    shards = [[], [], []]
    for index, name in enumerate(ordered):
        shards[index % 3].append(name)
    ranks = {"F32": 0, "BF16": 1, "F8_E4M3": 2, "F8_E8M0": 2}
    for shard in shards:
        shard.sort(key=lambda name: ranks.get(entries[name]["dtype"], 3))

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
            if alias_offsets and len(names) > 1 and name == names[-1]:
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

    if truncate_name is not None:
        path = truth[truncate_name]["shard"]
        blob = path.read_bytes()
        header_length = int.from_bytes(blob[:8], "little")
        path.write_bytes(blob[:8 + header_length])
    return checkpoint, reference, truth


def raw_offsets(checkpoint, name):
    """Independent index/header parse for one selected raw row."""
    index = json.loads(
        (Path(checkpoint) / "model.safetensors.index.json").read_text())
    shard = Path(checkpoint) / index["weight_map"][name]
    blob = shard.read_bytes()
    header_length = int.from_bytes(blob[:8], "little")
    entry = json.loads(blob[8:8 + header_length])[name]
    begin, end = entry["data_offsets"]
    return (str(shard.absolute()), 8 + header_length + begin, end - begin,
            entry["dtype"], tuple(entry["shape"]))


def _values(payload, width=2):
    return tuple(int.from_bytes(payload[index:index + width], "little")
                 for index in range(0, len(payload), width))


def widened(payload):
    return b"".join((value << 16).to_bytes(4, "little")
                    for value in _values(payload, 2))


def tokens_for(steps, shape=SHAPE, offset=0):
    """Accepted source recipe; artificial finite BF16 rows, never prior output."""
    dim = _shape(shape)[0]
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


source_tokens = tokens_for


def consumer_tokens(steps, shape=SHAPE):
    """Accepted P0056 consumer recipe, independent of the source sequence."""
    dim = _shape(shape)[0]
    rows = []
    for position in range(steps):
        row = []
        for index in range(dim):
            exponent = 119 + ((index * 3 + position * 11) % 7)
            fraction = (71 * index + 19 * position + 7) % 128
            sign = int((index * 5 + position * 2) % 9 == 0)
            row.append((sign << 15) | (exponent << 7) | fraction)
        rows.append(tuple(row))
    return tuple(rows)


def inputs_bytes(source, consumer, steps=None):
    """Frozen P59INP01: magic, u32 steps, u32 zero, interleaved source/consumer."""
    if steps is None:
        steps = len(source)
    if len(source) != steps or len(consumer) != steps:
        raise AssertionError("token count differs from steps")
    width = len(source[0]) if source else 0
    if any(len(row) != width for row in (*source, *consumer)):
        raise AssertionError("token width differs between roles")
    header = MAGIC + int(steps).to_bytes(4, "little") + b"\0\0\0\0"
    body = bytearray()
    for source_row, consumer_row in zip(source, consumer):
        for code in source_row:
            body += int(code).to_bytes(2, "little")
        for code in consumer_row:
            body += int(code).to_bytes(2, "little")
    expected = 16 + steps * width * 4
    if len(header) + len(body) != expected:
        raise AssertionError("input stream length differs from protocol")
    return bytes(header) + bytes(body)


def write_inputs(path, source, consumer):
    data = inputs_bytes(source, consumer)
    Path(path).write_bytes(data)
    return {"path": str(Path(path).absolute()), "bytes": len(data),
            "sha256": _sha(data), "steps": len(source)}


def convert_wo_a_bytes(truth, shape=SHAPE, role="source"):
    """Independent raw FP8 ``wo_a`` -> BF16 conversion through accepted dequant."""
    _, _, heads, head_dim, groups, o_rank, _, _ = _shape(shape)
    width = heads * head_dim // groups
    middle = groups * o_rank
    weight_name = WOA if role == "source" else CONSUMER_ORDER[6]
    scale_name = WOA_SCALE if role == "source" else CONSUMER_ORDER[7]
    if weight_name not in truth or scale_name not in truth:
        raise AssertionError(f"unknown conversion role: {role}")
    weight = truth[weight_name]["payload"]
    scale = truth[scale_name]["payload"]
    scale_columns = width // 32
    converted = bytearray()
    for row in range(0, middle, 32):
        weight_raw = weight[row * width:(row + 32) * width]
        scale_raw = scale[(row // 32) * scale_columns:
                          (row // 32 + 1) * scale_columns]
        block = ref_dequant.dequantize_fp8_weights(
            ref_dequant.Tensor(tuple(weight_raw), (32, width)),
            ref_dequant.Tensor(tuple(scale_raw), (1, scale_columns)),
            output="bf16").data
        converted.extend(b"".join(value.to_bytes(2, "little") for value in block))
    return bytes(converted)


def write_converted_wo_a(path, truth, shape=SHAPE, role="source"):
    data = convert_wo_a_bytes(truth, shape, role)
    Path(path).write_bytes(data)
    return {"path": str(Path(path).absolute()), "bytes": len(data),
            "sha256": _sha(data), "role": role}


def _path_hex(path):
    return os.fsencode(str(Path(path).absolute())).hex()


def _head_line(op, shape, steps, trace):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    return (f"head {PROTOCOL} op={op} source={SOURCE_LAYER} "
            f"consumer={CONSUMER_LAYER} d={dim} r={q_rank} a={heads} "
            f"l={head_dim} g={groups} o={o_rank} h={index_heads} "
            f"i={index_dim} steps={steps} trace={int(trace)}")


def _row_line(key, dtype, dims, path, offset, length):
    shape = ",".join(str(value) for value in dims)
    return (f"row {key} {dtype} {shape} {_path_hex(path)} "
            f"{offset} {length}")


def build_descriptor(truth, shape=SHAPE, steps=STEPS, trace=0):
    """Frozen run descriptor: HEAD plus the thirty-six raw checkpoint rows."""
    lines = [_head_line("run", shape, steps, trace)]
    for name in TENSOR_ORDER:
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], WIRE[name], row["shape"], row["shard"],
            row["offset"], row["length"]))
    return "\n".join(lines) + "\n"


def conversion_descriptor(truth, output, shape=SHAPE, role="source"):
    """Frozen convert descriptor: HEAD plus that layer's two raw wo_a rows."""
    op = "convert-source-woa" if role == "source" else "convert-consumer-woa"
    if role == "source":
        names = (WOA, WOA_SCALE)
    else:
        names = (CONSUMER_ORDER[6], CONSUMER_ORDER[7])
    lines = [_head_line(op, shape, 1, 0)]
    for name in names:
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], WIRE[name], row["shape"], row["shard"],
            row["offset"], row["length"]))
    lines.append(f"output {_path_hex(output)}")
    return "\n".join(lines) + "\n"


def descriptor_bytes(truth, shape=SHAPE, steps=STEPS, trace=0):
    text = build_descriptor(truth, shape, steps, trace)
    return text.encode(), text


def write_descriptor(path, text):
    target = Path(path).absolute()
    data = text.encode("utf-8")
    target.write_bytes(data)
    return {"path": str(target), "bytes": len(data), "sha256": _sha(data)}


def conversion_expectation(truth, shape=SHAPE, role="source"):
    data = convert_wo_a_bytes(truth, shape, role)
    geometry = conversion_layout(shape)
    weight_name = WOA if role == "source" else CONSUMER_ORDER[6]
    scale_name = WOA_SCALE if role == "source" else CONSUMER_ORDER[7]
    return {
        "role": role,
        "raw_weight_name": weight_name,
        "raw_scale_name": scale_name,
        "raw_weight_sha256": _sha(truth[weight_name]["payload"]),
        "raw_scale_sha256": _sha(truth[scale_name]["payload"]),
        "converted_sha256": _sha(data), "bytes": len(data),
        "elements": geometry["elements"], "pass": True, "data": data,
    }


# --------------------------------------------------------------- expectation #
def _fnv1a64(data):
    value = 0xCBF29CE484222325
    for byte in data:
        value ^= byte
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def _bytes_bf16(values):
    return b"".join(int(value).to_bytes(2, "little") for value in values)


def _bytes_u8(values):
    return bytes(int(value) for value in values)


def _bytes_u32(values):
    return b"".join((int(value) & 0xFFFFFFFF).to_bytes(4, "little")
                    for value in values)


def geometry(position):
    if not isinstance(position, int) or isinstance(position, bool) or position < 0:
        raise AssertionError("position must be a nonnegative integer")
    rows = position + 1
    local_rows = min(position, WINDOW - 1)
    blocks = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    return {
        "position": position, "n": local_rows + 1, "rows": rows,
        "selected_rows": min(TOPK, rows), "blocks": blocks,
        "pool_blocks": min(TOPK_BLOCKS, blocks), "kv_position": position,
        "local_rows": local_rows, "source_rows": local_rows + 1,
        "slots": (1 if position == 0 else WINDOW) + min(TOPK, rows),
    }


def _field_counts(shape, position):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    del groups, o_rank, index_heads
    geo = geometry(position)
    return {
        "kv_main_packed": head_dim // 2,
        "kv_main_scales": head_dim // 16,
        "kv_index_packed": index_dim // 2,
        "kv_index_scales": index_dim // 32,
        "hidden_bf16": dim,
        "current_kv_bf16": head_dim,
        "selected": geo["selected_rows"],
        "candidate_blocks": geo["pool_blocks"],
        "c_hidden_bf16": dim,
        "c_current_kv_bf16": head_dim,
        "c_selected": geo["selected_rows"],
        "qr_bf16": q_rank,
        "rotated_q_bf16": heads * head_dim,
        "candidates_bf16": (geo["source_rows"] + geo["selected_rows"])
        * head_dim,
        "indices": geo["slots"],
        "attention_bf16": heads * head_dim,
        "inverse_bf16": heads * head_dim,
        "c_qr_bf16": q_rank,
        "c_rotated_q_bf16": heads * head_dim,
        "c_candidates_bf16": (geo["source_rows"] + geo["selected_rows"])
        * head_dim,
        "c_indices": geo["slots"],
        "c_attention_bf16": heads * head_dim,
        "c_inverse_bf16": heads * head_dim,
    }


field_count = _field_counts


def _source_attention_params(truth, shape):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    q_rows = heads * head_dim
    middle = groups * o_rank
    converted = _values(convert_wo_a_bytes(truth, shape, "source"))
    return ref_attention.Ratio1AttentionParams(
        wq_a=ref_shared_fp8(WQA, q_rank, dim, truth),
        q_norm_weight_bf16=_values(truth[QNORM]["payload"]),
        wq_b=ref_shared_fp8(WQB, q_rows, q_rank, truth),
        wkv=ref_shared_fp8(WKV, head_dim, dim, truth),
        kv_norm_weight_bf16=_values(truth[KVNORM]["payload"]),
        indexer=FullIndexerParams(
            ref_shared_fp8(IWQB, index_heads * index_dim, q_rank, truth),
            _values(truth[IWPROJ]["payload"])),
        wo_a=Bf16GroupedMatrix(groups, o_rank, q_rows // groups, converted),
        wo_b=ref_shared_fp8(WOB, dim, middle, truth),
        sink_bits=_values(truth[SINK]["payload"], 4),
    )


def _consumer_attention_params(truth, shape):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    q_rows = heads * head_dim
    middle = groups * o_rank
    names = CONSUMER_ORDER
    cp = dict(zip(SOURCE_ORDER[:16], names))
    converted = _values(convert_wo_a_bytes(truth, shape, "consumer"))
    return ref_reindex_attention.ReindexAttentionParams(
        wq_a=ref_shared_fp8(cp[WQA], q_rank, dim, truth),
        q_norm_weight_bf16=_values(truth[cp[QNORM]]["payload"]),
        wq_b=ref_shared_fp8(cp[WQB], q_rows, q_rank, truth),
        wkv=ref_shared_fp8(cp[WKV], head_dim, dim, truth),
        kv_norm_weight_bf16=_values(truth[cp[KVNORM]]["payload"]),
        indexer=FullIndexerParams(
            ref_shared_fp8(cp[IWQB], index_heads * index_dim, q_rank, truth),
            _values(truth[cp[IWPROJ]]["payload"])),
        wo_a=Bf16GroupedMatrix(groups, o_rank, q_rows // groups, converted),
        wo_b=ref_shared_fp8(cp[WOB], dim, middle, truth),
        sink_bits=_values(truth[cp[SINK]]["payload"], 4),
    )


def ref_shared_fp8(name, n, k, truth):
    """Construct one component matrix from a raw selected name."""
    pair = {
        WQA: WQA_SCALE, WQB: WQB_SCALE, WKV: WKV_SCALE, WOA: WOA_SCALE,
        WOB: WOB_SCALE, IWQB: IWQB_SCALE,
    }
    source = name.replace(f"layers.{CONSUMER_LAYER}.",
                          f"layers.{SOURCE_LAYER}.", 1)
    scale_name = pair[source]
    if name.startswith(f"layers.{CONSUMER_LAYER}."):
        scale_name = scale_name.replace(f"layers.{SOURCE_LAYER}.",
                                        f"layers.{CONSUMER_LAYER}.", 1)
    return FP8Matrix(n, k, tuple(truth[name]["payload"]),
                     tuple(truth[scale_name]["payload"]))


def _cache_key(source, consumer, truth, shape):
    names = tuple(sorted(truth))
    digests = tuple((name, _sha(truth[name]["payload"])) for name in names)
    return (tuple(shape), tuple(tuple(row) for row in source),
            tuple(tuple(row) for row in consumer), digests)


def reference_steps(source, consumer, truth, shape=SHAPE, cache=True):
    """One new source-row -> source pool -> consumer reindex composition."""
    key = _cache_key(source, consumer, truth, shape) if cache else None
    if cache and key in _EXPECTATION_CACHE:
        return _EXPECTATION_CACHE[key]
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    if not source or len(source) != len(consumer):
        raise AssertionError("source and consumer must have equal steps")
    if len(source) != len({tuple(row) for row in source}):
        raise AssertionError("source input rows must be independent")
    if len(consumer) != len({tuple(row) for row in consumer}):
        raise AssertionError("consumer input rows must be independent")
    kv_params = ref_ratio1_kv.Ratio1KvParams(
        _values(truth[CWKV]["payload"]), _values(truth[CNORM]["payload"]),
        _values(truth[IWK]["payload"]), _values(truth[IKNORM]["payload"]))
    source_params = _source_attention_params(truth, shape)
    consumer_params = _consumer_attention_params(truth, shape)
    source_swa, consumer_swa = [], []
    main_rows, index_rows, records = [], [], []
    for position, (source_token, consumer_token) in enumerate(
            zip(source, consumer)):
        if len(source_token) != dim or len(consumer_token) != dim:
            raise AssertionError("token width differs from D")
        upstream = ref_ratio1_kv._ratio1_kv(
            tuple(source_token), position, kv_params, dim=dim,
            head_dim=head_dim, index_head_dim=index_dim, observe=False)
        main_rows.append((tuple(upstream.main_packed),
                          tuple(upstream.main_scales)))
        index_rows.append((tuple(upstream.index_packed),
                           tuple(upstream.index_scales)))
        main_packed = tuple(value for row in main_rows for value in row[0])
        main_scales = tuple(value for row in main_rows for value in row[1])
        index_packed = tuple(value for row in index_rows for value in row[0])
        index_scales = tuple(value for row in index_rows for value in row[1])
        source_history = ref_attention.Ratio1AttentionHistory(
            tuple(source_swa), main_packed, main_scales,
            FullIndexerHistory(index_packed, index_scales))
        source_trace = ref_attention._ratio1_attention(
            tuple(source_token), position, source_history, source_params,
            shape=shape, trace=True)
        source_output = source_trace.output
        pool = source_output.selection.pool
        if pool.position != position or pool.visible_rows != position + 1:
            raise AssertionError("source formal pool metadata differs")
        consumer_history = ref_reindex_attention.ReindexAttentionHistory(
            tuple(consumer_swa), main_packed, main_scales,
            FullIndexerHistory(index_packed, index_scales))
        consumer_trace = ref_reindex_attention._reindex_attention(
            tuple(consumer_token), position, consumer_history, pool,
            consumer_params, shape=shape, trace=True)
        consumer_output = consumer_trace.output
        if (consumer_output.selection.position != position
                or consumer_output.selection.visible_rows != position + 1):
            raise AssertionError("consumer selection metadata differs")
        geo = geometry(position)
        record = {
            "position": position, "n": geo["n"], "rows": geo["rows"],
            "selected_rows": geo["selected_rows"], "blocks": geo["blocks"],
            "pool_blocks": geo["pool_blocks"],
            "kv_position": geo["kv_position"],
            "history_main_fnv": _fnv1a64(
                _bytes_u8(main_packed) + _bytes_u8(main_scales)),
            "history_index_fnv": _fnv1a64(
                _bytes_u8(index_packed) + _bytes_u8(index_scales)),
            "history_swa_fnv": _fnv1a64(_bytes_bf16(source_swa)),
            "kv_main_packed": tuple(upstream.main_packed),
            "kv_main_scales": tuple(upstream.main_scales),
            "kv_index_packed": tuple(upstream.index_packed),
            "kv_index_scales": tuple(upstream.index_scales),
            "hidden_bf16": tuple(source_output.hidden_bf16),
            "current_kv_bf16": tuple(source_output.current_kv_bf16),
            "selected": tuple(value & 0xFFFFFFFF
                              for value in source_output.selection.selected),
            "pool_position": pool.position,
            "pool_visible": pool.visible_rows,
            "candidate_blocks": tuple(value & 0xFFFFFFFF
                                      for value in pool.blocks),
            "qr_bf16": tuple(source_trace.qr_bf16),
            "rotated_q_bf16": tuple(source_trace.rotated_q_bf16),
            "candidates_bf16": tuple(source_trace.candidates_bf16),
            "indices": tuple(value & 0xFFFFFFFF
                             for value in source_trace.indices),
            "attention_bf16": tuple(source_trace.attention_bf16),
            "inverse_bf16": tuple(source_trace.inverse_bf16),
            "c_history_main_fnv": _fnv1a64(
                _bytes_u8(main_packed) + _bytes_u8(main_scales)),
            "c_history_index_fnv": _fnv1a64(
                _bytes_u8(index_packed) + _bytes_u8(index_scales)),
            "c_history_swa_fnv": _fnv1a64(_bytes_bf16(consumer_swa)),
            "c_pool_position": pool.position,
            "c_pool_visible": pool.visible_rows,
            "c_pool_fnv": _fnv1a64(_bytes_u32(pool.blocks)),
            "c_hidden_bf16": tuple(consumer_output.hidden_bf16),
            "c_current_kv_bf16": tuple(consumer_output.current_kv_bf16),
            "c_selection_position": consumer_output.selection.position,
            "c_selection_visible": consumer_output.selection.visible_rows,
            "c_selected": tuple(value & 0xFFFFFFFF
                                for value in consumer_output.selection.selected),
            "c_qr_bf16": tuple(consumer_trace.qr_bf16),
            "c_rotated_q_bf16": tuple(consumer_trace.rotated_q_bf16),
            "c_candidates_bf16": tuple(consumer_trace.candidates_bf16),
            "c_indices": tuple(value & 0xFFFFFFFF
                               for value in consumer_trace.indices),
            "c_attention_bf16": tuple(consumer_trace.attention_bf16),
            "c_inverse_bf16": tuple(consumer_trace.inverse_bf16),
        }
        counts = _field_counts(shape, position)
        for name in STEP_ORDER + TRACE_FIELDS:
            if name in SCALAR_FIELDS or name in HASH_FIELDS:
                continue
            if len(record[name]) != counts[name]:
                raise AssertionError(
                    f"{name} length {len(record[name])} != {counts[name]}")
        if record["n"] != geo["source_rows"]:
            raise AssertionError("local source prefix differs")
        if record["rows"] != position + 1:
            raise AssertionError("visible history row count differs")
        if record["pool_visible"] != position + 1:
            raise AssertionError("pool visible rows differ")
        if record["pool_position"] != position:
            raise AssertionError("pool position differs")
        if record["c_pool_visible"] != position + 1:
            raise AssertionError("consumer pool visible rows differ")
        if record["c_pool_position"] != position:
            raise AssertionError("consumer pool position differs")
        if tuple(record["c_selected"]) != tuple(sorted(set(record["c_selected"]))):
            raise AssertionError("consumer selected is not sorted unique")
        if any(value >= position + 1 or value < 0
               for value in record["c_selected"]):
            raise AssertionError("consumer selected is outside visible slots")
        source_swa.extend(source_output.current_kv_bf16)
        consumer_swa.extend(consumer_output.current_kv_bf16)
        for rows in (source_swa, consumer_swa):
            keep = (WINDOW - 1) * head_dim
            if len(rows) > keep:
                del rows[:len(rows) - keep]
        records.append(record)
    if cache:
        _EXPECTATION_CACHE[key] = records
    return records


# ------------------------------------------------------------ wire decoding #
def _decimal(text, name):
    if _DECIMAL.fullmatch(text) is None:
        raise AssertionError(f"{name}: non-canonical decimal {text!r}")
    return int(text)


def _decode(value, name, count, context):
    if count == 0:
        if value:
            raise AssertionError(f"{context}.{name}: expected empty list")
        return ()
    tokens = value.split(" ")
    digits = FIELD_WIDTH[name] * 2
    if len(tokens) != count:
        raise AssertionError(
            f"{context}.{name}: expected {count} values, got {len(tokens)}")
    if any(len(token) != digits or _HEX.fullmatch(token) is None
           for token in tokens):
        raise AssertionError(f"{context}.{name}: wrong width or encoding")
    return tuple(int(token, 16) for token in tokens)


def _pairs(tokens, names, context):
    if len(tokens) != len(names):
        raise AssertionError(f"{context}: field count {len(tokens)}")
    fields = {}
    for token, name in zip(tokens, names):
        prefix = name + "="
        if not token.startswith(prefix):
            raise AssertionError(f"{context}: field order at {name}")
        if name in fields:
            raise AssertionError(f"{context}: duplicate {name}")
        fields[name] = token[len(prefix):]
    return fields


def _header(text, steps, trace, shape):
    words = text.split(" ")
    if len(words) != 15 or words[:2] != [PROTOCOL, "response"]:
        raise AssertionError(f"bad response header: {text!r}")
    fields = _pairs(words[2:], HEADER_FIELDS, "header")
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    wanted = {
        "op": "run", "source": SOURCE_LAYER, "consumer": CONSUMER_LAYER,
        "d": dim, "r": q_rank, "a": heads, "l": head_dim, "g": groups,
        "o": o_rank, "h": index_heads, "i": index_dim, "steps": steps,
        "trace": int(trace),
    }
    for name in HEADER_FIELDS:
        observed = fields[name]
        if name == "op":
            if observed != wanted[name]:
                raise AssertionError("response op mismatch")
        elif _decimal(observed, name) != wanted[name]:
            raise AssertionError(f"response header {name} mismatch")
    return {"op": "run", "source": SOURCE_LAYER,
            "consumer": CONSUMER_LAYER, "trace": int(trace)}


def parse_response(text, truth=None, steps=STEPS, trace=0, test_shape=False,
                   shape=SHAPE):
    """Parse the frozen response with local code; never call the tool parser."""
    del truth, test_shape
    if not text.endswith("\n") or text.endswith("\n\n") or "\r" in text:
        raise AssertionError("response must end with exactly one LF")
    lines = text[:-1].split("\n")
    if any(not line or line != line.strip() for line in lines):
        raise AssertionError("response has an empty or padded line")
    if len(lines) != steps + 1:
        raise AssertionError(
            f"response line count {len(lines)} != {steps + 1}")
    header = _header(lines[0], steps, trace, shape)
    names = list(STEP_ORDER) + (list(TRACE_FIELDS) if trace else [])
    records = []
    for position in range(steps):
        line = lines[position + 1]
        parts = line.split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 3 or words[:2] != [PROTOCOL, "step"]:
            raise AssertionError(f"bad step line: {line!r}")
        if _decimal(words[2], "step") != position:
            raise AssertionError(f"step {position}: step number mismatch")
        fields = _pairs(parts[1:], names, f"step{position}")
        counts = _field_counts(shape, position)
        geo = geometry(position)
        record = {"position": position}
        for name in META_FIELDS:
            value = fields[name]
            if name in HASH_FIELDS:
                if len(value) != 16 or _HEX.fullmatch(value) is None:
                    raise AssertionError(f"step {position}: {name} encoding")
                record[name] = value
            else:
                record[name] = _decimal(value, name)
        expected_meta = {
            "n": geo["n"], "rows": geo["rows"],
            "selected_rows": geo["selected_rows"], "blocks": geo["blocks"],
            "pool_blocks": geo["pool_blocks"], "kv_position": position,
        }
        for name, expected in expected_meta.items():
            if record[name] != expected:
                raise AssertionError(f"step {position}: {name} mismatch")
        for name in UPSTREAM_FIELDS + (
                "hidden_bf16", "current_kv_bf16", "selected",
                "candidate_blocks"):
            record[name] = _decode(fields[name], name, counts[name],
                                   f"step{position}")
        record["pool_position"] = _decimal(fields["pool_position"],
                                           "pool_position")
        record["pool_visible"] = _decimal(fields["pool_visible"],
                                          "pool_visible")
        if record["pool_position"] != position:
            raise AssertionError(f"step {position}: pool position differs")
        if record["pool_visible"] != position + 1:
            raise AssertionError(f"step {position}: pool visible differs")
        for name in CONSUMER_STEP_ORDER:
            value = fields[name]
            if name in HASH_FIELDS:
                if len(value) != 16 or _HEX.fullmatch(value) is None:
                    raise AssertionError(f"step {position}: {name} encoding")
                record[name] = value
            elif name in SCALAR_FIELDS:
                record[name] = _decimal(value, name)
            else:
                record[name] = _decode(value, name, counts[name],
                                       f"step{position}")
        if record["c_pool_position"] != position:
            raise AssertionError(f"step {position}: c_pool_position differs")
        if record["c_pool_visible"] != position + 1:
            raise AssertionError(f"step {position}: c_pool_visible differs")
        if record["c_selection_position"] != position:
            raise AssertionError(
                f"step {position}: c_selection_position differs")
        if record["c_selection_visible"] != position + 1:
            raise AssertionError(
                f"step {position}: c_selection_visible differs")
        if tuple(record["c_selected"]) != tuple(sorted(set(
                record["c_selected"]))):
            raise AssertionError(f"step {position}: c_selected not sorted")
        if any(value >= position + 1 for value in record["c_selected"]):
            raise AssertionError(f"step {position}: c_selected out of range")
        if trace:
            for name in TRACE_FIELDS:
                record[name] = _decode(fields[name], name, counts[name],
                                       f"step{position}")
        records.append(record)
    return {"header": header, "steps": records}


def _is_nan_bf16(value):
    return (value & 0x7FFF) > 0x7F80


def _is_inf_bf16(value):
    return (value & 0x7FFF) == 0x7F80


def _valid_bits(name, value):
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return 0 <= value < (1 << (8 * FIELD_WIDTH[name]))


def _same(name, left, right):
    if left == right:
        return True
    if name in NAN_CLASS_FIELDS:
        return _is_nan_bf16(left) and _is_nan_bf16(right)
    return False


def compare_records(parsed, expected, trace=0, shape=SHAPE):
    """Compare formal products, dual local histories and trace seams.

    Only the two final ``hidden`` products compare NaN by class.  Current KV
    rows, shared history rows, selections and every trace seam remain finite and
    bit-exact; an actual non-finite value is a mismatch, never an accepted NaN.
    """
    records = parsed["steps"] if isinstance(parsed, dict) else parsed
    if len(records) != len(expected):
        raise AssertionError("comparison step count mismatch")
    total, fields = 0, {}
    for got, want in zip(records, expected):
        if got["position"] != want["position"]:
            raise AssertionError("position differs")
        stage = {}
        names = list(STEP_ORDER)
        if trace:
            names += list(TRACE_FIELDS)
        for name in names:
            if isinstance(want[name], (list, tuple)):
                if (len(got[name]) != len(want[name])
                        or not all(_valid_bits(name, value)
                                   for value in (*got[name], *want[name]))):
                    raise AssertionError(
                        f"step {want['position']}.{name} differs")
                if name not in NAN_CLASS_FIELDS:
                    for value in (*got[name], *want[name]):
                        if FIELD_WIDTH[name] == 2 and (
                                _is_nan_bf16(value) or _is_inf_bf16(value)):
                            raise AssertionError(
                                f"step {want['position']}.{name} is not finite")
                if not all(_same(name, left, right)
                           for left, right in zip(got[name], want[name])):
                    raise AssertionError(
                        f"step {want['position']}.{name} differs")
                elements = len(want[name])
            else:
                if str(got[name]) != str(want[name]):
                    raise AssertionError(
                        f"step {want['position']}.{name} differs")
                elements = 1
            stage[name] = {"elements": elements, "equal": True}
        total += sum(item["elements"] for item in stage.values())
        fields[str(want["position"])] = stage
    return total, fields


# --------------------------------------------------------------- harness #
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
    return {
        "marker": marker, "cases": len(tests), "passed": passed,
        "success": bool(success), "failures": len(result.failures),
        "errors": len(result.errors), "skipped": len(result.skipped),
        "tests": tests,
        "executables": [_file_info(path) for path in executables],
        "artifacts": None if artifacts is None else {
            "path": str(artifacts), "files": sorted(
                item.name for item in artifacts.iterdir() if item.is_file())
            if artifacts.is_dir() else []},
        "sources": {
            "test": _file_info(script), "tool": _file_info(tool),
            "executor_source": _file_info(exec_source),
            "reference": [_file_info(path) for path in (
                ROOT / "ref" / "reindex_attention.py",
                ROOT / "ref" / "ratio1_attention.py",
                ROOT / "ref" / "ratio1_kv.py",
                ROOT / "ref" / "reindex_indexer.py",
                ROOT / "ref" / "candidate_indexer.py",
                ROOT / "ref" / "dequant.py",
                ROOT / "ref" / "fp8_linear.py",
                ROOT / "ref" / "bf16_grouped_linear.py",
                ROOT / "ref" / "full_indexer.py",
                ROOT / "ref" / "rope.py")],
        },
    }


__all__ = (
    "BLOCK_SIZE", "CNORM", "CONSUMER_INDEXER", "CONSUMER_LAYER",
    "CONSUMER_ORDER", "CONSUMER_PREFIX", "CONSUMER_STEP_ORDER",
    "CONSUMER_TRACE_FIELDS", "CWGATE", "CWKV", "DESCRIPTOR_HEAD",
    "DTYPE_TOKEN", "ELEMENT_BYTES", "FIELD_WIDTH", "FP8_CODES",
    "HASH_FIELDS", "HEADER_FIELDS", "IKNORM", "IWK", "IWPROJ", "IWQB",
    "IWQB_SCALE", "KVNORM", "LAYER", "MAGIC", "MAX_STEPS", "META_FIELDS",
    "MIN_STEPS", "MODEL_SHAPE", "NAN_CLASS_FIELDS", "PLAN", "PROTOCOL",
    "QNORM", "RECORD_FIELDS", "SCALAR_FIELDS", "SEED", "SHAPE", "SHORT",
    "SHORT_ORDER", "SHORT_TO_NAME", "SINK", "SMALL_SHAPES", "SOURCE_LAYER",
    "SOURCE_MAIN_ORDER", "SOURCE_ORDER", "SOURCE_PREFIX",
    "SOURCE_RETRIEVAL_ORDER", "SOURCE_STEP_ORDER", "SOURCE_TRACE_FIELDS",
    "SOURCE_UPSTREAM_ORDER", "STEP_ORDER", "STORAGE", "STEPS", "TOPK",
    "TOPK_BLOCKS", "TRACE_FIELDS", "TENSOR_MAIN_ORDER", "TENSOR_ORDER",
    "TENSOR_RETRIEVAL_ORDER", "UPSTREAM_FIELDS", "VALID_BF16", "WIDE_SHAPE",
    "WINDOW", "WIRE", "WOA", "WOA_SCALE", "WOB", "WOB_SCALE", "WQA",
    "WQA_SCALE", "WQB", "WQB_SCALE", "WKV", "WKV_SCALE", "build_checkpoint",
    "build_descriptor", "compare_records", "configure", "consumer_tokens",
    "conversion_descriptor", "conversion_expectation", "conversion_layout",
    "convert_wo_a_bytes", "descriptor_bytes", "field_count", "geometry",
    "inputs_bytes", "layout", "parse_response", "payload_for", "process",
    "product", "raw_offsets", "reference_steps", "ref_shared_fp8",
    "source_tokens", "summarize", "tokens_for", "widened",
    "write_converted_wo_a", "write_descriptor", "write_inputs", "_sha",
    "_shape", "_values",
)
