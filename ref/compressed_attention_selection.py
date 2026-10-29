"""P0054: read-only Full compressed-attention selection descriptor.

The producer (ref.compressed_attention_publish) publishes the same-step raw
compressed slots; consumers only ever read this passive value.
"""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CompressedAttentionSelection:
    """Position, visible compressed rows and strictly ascending selected slots."""

    position: int
    visible_rows: int
    selected: Sequence[int]
