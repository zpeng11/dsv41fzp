#!/usr/bin/env python3
"""P0054 deterministic small-shape payloads for Reuse and Full-publish tests.

The module is pure standard library: it imports neither ``ref`` nor another
test module.  Every payload is a passive ``SimpleNamespace`` of immutable
tuples, so the concrete reference dataclasses and the independent expectation
can consume exactly the same material without either owning the other.

Sizes stay inside the private same-core intersection: D=R=32, A=G=O=1,
L=64 (the certified rotary width) and the Full index row is 64 wide.  The
public full-model shape is only routed, never evaluated with dense weights.
"""

from types import SimpleNamespace

MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024)
MODEL_SHAPE_FULL = (5120, 1280, 64, 512, 8, 1024, 32, 128)
SHAPE_FULL = (32, 32, 1, 64, 1, 32, 1, 64)
SHAPE = SHAPE_FULL[:6]

WINDOW = 128
TOPK = 512
RATIO = 2
CONTEXT = 1_048_576
ROPE_DIM = 64

INF16 = 0x7F80
NAN16 = 0x7FC1
INF32 = 0x7F800000

INPUT_ANCHORS = (0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81,
                 0x8000, 0x0001, 0x4123, 0xC0A0, 0x3F00, 0xBF80)
NORM_ANCHORS = (0x3F80, 0xBF40, 0x4040, 0x3F00, 0xBE80, 0x3E80,
                0x4080, 0xC000, 0x3FC0, 0x4000, 0xBF00, 0x3F20)
GROUP_ANCHORS = (0x3F80, 0xBF00, 0x3E80, 0xBE00, 0x4000, 0xBF80,
                 0x3D80, 0xBD00, 0x4080, 0xC000, 0x3F40, 0xBE80)
SINK_ANCHORS = (0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000)
VALID_CODES = tuple(code for code in range(256) if code not in (0x7F, 0xFF))


def sequence(length, anchors=INPUT_ANCHORS, offset=0):
    return tuple(anchors[(index + offset) % len(anchors)]
                 for index in range(length))


def input_token(position, shape=SHAPE, variant=0):
    return sequence(shape[0], INPUT_ANCHORS, position + variant * 3)


def local_rows(count, head_dim, variant=0):
    return tuple(
        INPUT_ANCHORS[(channel + 7 + row * 5 + variant * 3) % len(INPUT_ANCHORS)]
        for row in range(count) for channel in range(head_dim)
    )


def _matrix(n, k, seed, scale_base=0x7A):
    codes = tuple(
        VALID_CODES[(row * 5 + col * 3 + col // 11 + seed) % len(VALID_CODES)]
        for row in range(n) for col in range(k)
    )
    scales = tuple(
        scale_base + (band * 3 + block + seed) % 4
        for band in range(n // 32) for block in range(k // 32)
    )
    return SimpleNamespace(n=n, k=k, w_codes=codes, scale_b=scales)


def _zero_matrix(n, k):
    return SimpleNamespace(
        n=n, k=k,
        w_codes=(0,) * (n * k),
        scale_b=(127,) * ((n // 32) * (k // 32)),
    )


def _grouped(groups, rows, width, seed=0):
    weights = tuple(
        GROUP_ANCHORS[(group * 7 + row * 5 + col * 3 + col // 9 + seed)
                      % len(GROUP_ANCHORS)]
        for group in range(groups) for row in range(rows)
        for col in range(width)
    )
    return SimpleNamespace(g=groups, n=rows, k=width, weight_bf16=weights)


def attention_payload(shape=SHAPE, *, seed=20, mutation=False, indexer=None):
    """Reuse-layer attention materials; the optional Full indexer stays separate."""
    hidden, q_rank, heads, head_dim, groups, o_rank = shape
    if mutation:
        wq_b = _zero_matrix(heads * head_dim, q_rank)
        width = heads * head_dim // groups
        wo_a = SimpleNamespace(
            g=groups, n=o_rank, k=width,
            weight_bf16=tuple(
                0x3F80 if group == 0 else 0xBF80
                for group in range(groups) for _row in range(o_rank)
                for _column in range(width)
            ),
        )
    else:
        wq_b = _matrix(heads * head_dim, q_rank, seed + 1, scale_base=0x74)
        wo_a = _grouped(groups, o_rank, heads * head_dim // groups, seed + 2)
    payload = SimpleNamespace(
        wq_a=_matrix(q_rank, hidden, seed),
        q_norm_weight_bf16=sequence(q_rank, NORM_ANCHORS, seed),
        wq_b=wq_b,
        wkv=_matrix(head_dim, hidden, seed + 7),
        kv_norm_weight_bf16=sequence(head_dim, NORM_ANCHORS, seed + 7),
        wo_a=wo_a,
        wo_b=_matrix(hidden, groups * o_rank, seed + 3),
        sink_bits=sequence(heads, SINK_ANCHORS, seed),
    )
    if indexer is not None:
        payload.indexer = indexer
    return payload


def reuse_params(shape=SHAPE, *, mutation=False):
    """Layer.3 materials: the reuse contract has no indexer field."""
    return attention_payload(shape, seed=20, mutation=mutation)


def runtime_params(shape=SHAPE_FULL, *, mutation=False):
    """Layer.2 Full runtime materials including Compressor and Indexer."""
    shape6 = shape[:6]
    hidden, q_rank, heads, head_dim, groups, o_rank = shape6
    index_heads, index_dim = shape[6], shape[7]
    indexer = SimpleNamespace(
        wq_b=_matrix(index_heads * index_dim, q_rank, 11, scale_base=0x74),
        weights_proj_bf16=sequence(index_heads * hidden, INPUT_ANCHORS, 3),
    )
    return SimpleNamespace(
        compressor=SimpleNamespace(
            wkv_weight_bf16=sequence(head_dim * hidden, INPUT_ANCHORS, 1),
            wgate_weight_bf16=sequence(head_dim * hidden, INPUT_ANCHORS, 5),
            norm_weight_bf16=sequence(head_dim, NORM_ANCHORS, 7),
        ),
        compressed_kv=SimpleNamespace(
            wk_weight_bf16=sequence(index_dim * head_dim, INPUT_ANCHORS, 4),
            k_norm_weight_bf16=sequence(index_dim, NORM_ANCHORS, 7),
        ),
        attention=attention_payload(shape6, seed=1, mutation=mutation,
                                    indexer=indexer),
    )


def compressed_rows(count, shape=SHAPE, variant=0):
    """A committed main-KV prefix with strictly positive finite scales."""
    head_dim = shape[3]
    packed = tuple(
        ((row * 53 + byte * 29 + variant * 7) ^ (byte * 11)) & 0xFF
        for row in range(count) for byte in range(head_dim // 2)
    )
    scales = tuple(
        118 + ((row * 3 + 1 + variant) % 5)
        for row in range(count) for _ in range(head_dim // 16)
    )
    return packed, scales


def index_rows(count, index_dim, variant=0):
    packed = tuple(
        ((row * 37 + byte * 17 + variant * 5) ^ (byte * 5)) & 0xFF
        for row in range(count) for byte in range(index_dim // 2)
    )
    scales = tuple(
        125 + ((row * 3 + 1 + variant) % 4)
        for row in range(count) for _ in range(index_dim // 32)
    )
    return packed, scales


def history(position, shape=SHAPE, *, variant=0, local=None):
    """Caller-owned Reuse history: N committed shared rows plus the local window."""
    head_dim = shape[3]
    rows = (position + 1) // RATIO
    count = min(position, WINDOW - 1)
    main_packed, main_scales = compressed_rows(rows, shape, variant)
    swa = local_rows(count, head_dim, variant) if local is None else tuple(local)
    return SimpleNamespace(
        swa_bf16=swa, main_packed=main_packed, main_scales=main_scales,
    )


def selection(position, shape=SHAPE, *, variant=0):
    """A structurally valid external selection; variant selects a different set."""
    del shape
    rows = (position + 1) // RATIO
    count = min(TOPK, rows)
    if rows <= TOPK:
        chosen = tuple(range(rows))
    elif variant:
        chosen = tuple(range(rows - count, rows))
    else:
        chosen = tuple(range(count))
    return SimpleNamespace(position=position, visible_rows=rows, selected=chosen)


def runtime_state(position, shape=SHAPE_FULL, *, variant=0):
    """A committed Full runtime state before the step at ``position``."""
    shape6 = shape[:6]
    head_dim, index_dim = shape6[3], shape[7]
    rows = position // RATIO
    main_packed, main_scales = compressed_rows(rows, shape6, variant)
    index_packed, index_scales = index_rows(rows, index_dim, variant)
    if position % RATIO:
        pending_kv = tuple(
            0x3F800000 if index % 3 == 0 else (
                0xBF000000 if index % 3 == 1 else 0x3F000000)
            for index in range(head_dim)
        )
        pending_score = tuple(
            0xBF000000 if index % 2 else 0x3F800000
            for index in range(head_dim)
        )
    else:
        pending_kv = (0,) * head_dim
        pending_score = (0,) * head_dim
    return SimpleNamespace(
        next_position=position,
        pending_kv_bits=pending_kv,
        pending_score_bits=pending_score,
        main_packed=main_packed,
        main_scales=main_scales,
        index_packed=index_packed,
        index_scales=index_scales,
        swa_bf16=local_rows(min(position, WINDOW - 1), head_dim, variant),
    )


__all__ = (
    "CONTEXT", "INF16", "INF32", "MODEL_SHAPE", "MODEL_SHAPE_FULL", "NAN16",
    "RATIO", "ROPE_DIM", "SHAPE", "SHAPE_FULL", "TOPK", "WINDOW",
    "attention_payload", "compressed_rows", "history", "index_rows",
    "input_token", "local_rows", "reuse_params", "runtime_params",
    "runtime_state", "selection", "sequence",
)
