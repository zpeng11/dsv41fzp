"""P0079 integer Engram row selection.

Slow reference for the token -> compressed id -> n-gram hash -> table row path
of docs/MODEL.md §2.6.  It consumes the three pre-generated tables as plain
integers and never reads files, so the same data can come from a packed
artifact or a hand-written fixture.  ``history`` holds the compressed ids of
the preceding tokens (oldest first); ``-1`` marks a DEAD token, which blocks
every n-gram that spans it.  Rows are emitted layer-major, then n-gram size
ascending (2-gram, 3-gram, 4-gram), then head ascending.
"""

from collections.abc import Sequence
from dataclasses import dataclass

DEAD = -1

N_LAYERS = 2
N_HEADS = 8
MAX_NGRAM_SIZE = 4
N_COLUMNS = (MAX_NGRAM_SIZE - 1) * N_HEADS


@dataclass(frozen=True)
class Tables:
    """Immutable selection tables: full token map, multipliers and bucket primes."""

    token_map: Sequence[int]
    multipliers: Sequence[Sequence[int]]  # [layer][lookback 0..3]
    primes: Sequence[Sequence[int]]  # [layer][column 0..23]

    pad_token_id: int = 2

    @property
    def pad_id(self) -> int:
        """Compressed id of the pad token, used wherever a look-back is blocked."""
        return self.token_map[self.pad_token_id]

    @property
    def compressed_vocab_size(self) -> int:
        return max(self.token_map) + 1


def compress(tables: Tables, token_id: int) -> int:
    """Raw token id -> compressed id."""
    return tables.token_map[token_id]


def select(tables: Tables, history: Sequence[int], token_id: int, active: bool = True):
    """Row numbers for the token following ``history``; shape [2][24]."""
    assert len(tables.multipliers) == N_LAYERS == len(tables.primes)
    mapped = tables.token_map[token_id] if active else DEAD
    sequence = tuple(history) + (mapped,)
    pad = tables.pad_id
    position = len(sequence) - 1

    layers = []
    for multipliers, primes in zip(tables.multipliers, tables.primes):
        assert len(multipliers) == MAX_NGRAM_SIZE and len(primes) == N_COLUMNS
        rows = []
        for ngram in range(2, MAX_NGRAM_SIZE + 1):
            rolling = 0
            blocked = False
            for shift in range(ngram):
                index = position - shift
                blocked = blocked or index < 0 or sequence[index] == DEAD
                rolling ^= (pad if blocked else sequence[index]) * multipliers[shift]
            base = (ngram - 2) * N_HEADS
            for head in range(N_HEADS):
                column = base + head
                rows.append(rolling % primes[column] + sum(primes[:column]))
        layers.append(tuple(rows))
    return tuple(layers)


class LookupState:
    """Consecutive-token selection state: previous compressed ids plus a ``-1`` for DEAD."""

    def __init__(self, tables: Tables):
        self._tables = tables
        self._history = []

    @property
    def tables(self) -> Tables:
        return self._tables

    @property
    def history(self) -> tuple[int, ...]:
        return tuple(self._history)

    def step(self, token_id: int, active: bool = True):
        """Select the current token's rows, then append its compressed id."""
        rows = select(self._tables, self._history, token_id, active)
        self._history.append(self._tables.token_map[token_id] if active else DEAD)
        return rows

    def reset(self) -> None:
        self._history.clear()
