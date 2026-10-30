#!/usr/bin/env python3
"""P0056 shared fixtures for the explicit-pool ratio-1 Reindex entry.

Fixtures build encoded material and the contracted block-ID pool only; they do
not score or select.  The already-audited P0055 fixtures supply x/qr/history/
params, and only the passive ``CandidatePool`` descriptor type is taken from the
reference.  ``run`` is a thin route to the private reference core so tests and
the CLI share one material builder.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import candidate_indexer_fixture as shared  # noqa: E402
from ref import reindex_indexer as impl  # noqa: E402
from ref.candidate_indexer import CandidatePool  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402
from ref.full_indexer import FullIndexerParams  # noqa: E402

DIM, Q_RANK, HEADS, INDEX_DIM = 32, 32, 2, 64
BLOCK_SIZE = 8
TOPK_BLOCKS = 2048


def make_pool(position, *, blocks=None):
    """Return the contract pool for ``position``; cropped pools need blocks."""
    if not isinstance(position, int) or isinstance(position, bool):
        raise TypeError("position must be an integer")
    if position < 0:
        raise ValueError("position must be nonnegative")
    rows = position + 1
    count = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    expected = min(TOPK_BLOCKS, count)
    if blocks is None:
        if expected != count:
            raise ValueError("explicit blocks are required for a cropped pool")
        blocks = tuple(range(count))
    else:
        blocks = tuple(blocks)
    if len(blocks) != expected:
        raise ValueError("blocks does not contain the derived block count")
    if any(not isinstance(block, int) or isinstance(block, bool) or
           block < 0 or block >= count for block in blocks):
        raise ValueError("block id is outside the visible range")
    if any(blocks[index] >= blocks[index + 1]
           for index in range(len(blocks) - 1)):
        raise ValueError("blocks must be strictly ascending and unique")
    if blocks[-1] != (rows - 1) // BLOCK_SIZE:
        raise ValueError("the latest block must be present and last")
    return CandidatePool(position, rows, tuple(blocks))


def _zero_materials(dim, q_rank, heads, index_head_dim, position):
    n = heads * index_head_dim
    params = FullIndexerParams(
        FP8Matrix(n, q_rank, (0,) * (n * q_rank),
                  (127,) * ((n // 32) * (q_rank // 32))),
        (0,) * (heads * dim),
    )
    history = shared.history_fixture(
        position + 1, index_head_dim, zero=True)
    return ((0x3F80,) * dim, (0x3F80,) * q_rank, position, history, params)


def make_fixture(position=7, index_head_dim=64, heads=2, zero=False, *,
                 blocks=None):
    """Return ``(x, qr, position, history, pool, params)``.

    Non-zero material reuses the accepted candidate fixture; a cropped pool must
    pass explicit ``blocks``.  The zero variant keeps zero Q strength and zero
    mixing weights so every pool score is exactly zero.
    """
    if not isinstance(zero, bool):
        raise TypeError("zero must be bool")
    if not isinstance(position, int) or isinstance(position, bool):
        raise TypeError("position must be an integer")
    if position < 0:
        raise ValueError("position must be nonnegative")
    if zero:
        x, qr, position, history, params = _zero_materials(
            DIM, Q_RANK, heads, index_head_dim, position)
    else:
        x, qr, position, history, params = shared.candidate_fixture(
            dim=DIM, q_rank=Q_RANK, heads=heads,
            index_head_dim=index_head_dim, position=position)
    return x, qr, position, history, make_pool(position, blocks=blocks), params


def run(x, qr, p, history, pool, params, observe=False, dim=DIM,
        q_rank=Q_RANK, heads=HEADS, index_head_dim=INDEX_DIM,
        max_precision=12288):
    """Route one call to the private Reindex core with optional observation."""
    return impl._reindex_indexer(
        x, qr, p, history, pool, params, dim=dim, q_rank=q_rank,
        heads=heads, index_head_dim=index_head_dim, observe=observe,
        max_precision=max_precision)


__all__ = (
    "BLOCK_SIZE", "DIM", "HEADS", "INDEX_DIM", "Q_RANK", "TOPK_BLOCKS",
    "make_fixture", "make_pool", "run",
)
