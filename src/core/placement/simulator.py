"""Tiered VRAM/NUMA-RAM/NVMe expert placement and Engram row-level cache simulators."""

from collections import OrderedDict
from typing import Iterable, Mapping, Sequence

from .specs import (
    DEFAULT_NON_EXPERT_GB,
    DEFAULT_NUMA_RAM_GB,
    ENGRAM_LAYERS,
    ENGRAM_ROW_BYTES,
    EXPERT_BYTES,
    TOTAL_BACKBONE_EXPERTS,
    VRAM_BUDGETS_GB,
)
from .trace_io import TraceStep


class LRUCache:
    """O(1) LRU cache simulator tracking hits, misses, and per-layer stats."""

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("cache capacity must be non-negative")
        self.capacity = int(capacity)
        self._entries: OrderedDict[tuple[int, int], None] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.layer_hits: dict[int, int] = {}
        self.layer_misses: dict[int, int] = {}

    def access(self, key: tuple[int, int]) -> bool:
        layer = key[0]
        if self.capacity == 0:
            self.misses += 1
            self.layer_misses[layer] = self.layer_misses.get(layer, 0) + 1
            return False
        if key in self._entries:
            self._entries.move_to_end(key)
            self.hits += 1
            self.layer_hits[layer] = self.layer_hits.get(layer, 0) + 1
            return True
        if len(self._entries) >= self.capacity:
            self._entries.popitem(last=False)
        self._entries[key] = None
        self.misses += 1
        self.layer_misses[layer] = self.layer_misses.get(layer, 0) + 1
        return False


class LFUCache:
    """O(1) LFU cache simulator with LRU eviction tie-breaking."""

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("cache capacity must be non-negative")
        self.capacity = int(capacity)
        self._key_freq: dict[tuple[int, int], int] = {}
        self._buckets: dict[int, OrderedDict[tuple[int, int], None]] = {}
        self._min_freq = 0
        self.hits = 0
        self.misses = 0
        self.layer_hits: dict[int, int] = {}
        self.layer_misses: dict[int, int] = {}

    def access(self, key: tuple[int, int]) -> bool:
        layer = key[0]
        if self.capacity == 0:
            self.misses += 1
            self.layer_misses[layer] = self.layer_misses.get(layer, 0) + 1
            return False
        if key in self._key_freq:
            freq = self._key_freq[key]
            bucket = self._buckets[freq]
            del bucket[key]
            if not bucket:
                del self._buckets[freq]
                if self._min_freq == freq:
                    self._min_freq = freq + 1
            next_freq = freq + 1
            self._key_freq[key] = next_freq
            self._buckets.setdefault(next_freq, OrderedDict())[key] = None
            self.hits += 1
            self.layer_hits[layer] = self.layer_hits.get(layer, 0) + 1
            return True

        if len(self._key_freq) >= self.capacity:
            evict_bucket = self._buckets[self._min_freq]
            evict_key, _ = evict_bucket.popitem(last=False)
            if not evict_bucket:
                del self._buckets[self._min_freq]
            del self._key_freq[evict_key]

        self._key_freq[key] = 1
        self._buckets.setdefault(1, OrderedDict())[key] = None
        self._min_freq = 1
        self.misses += 1
        self.layer_misses[layer] = self.layer_misses.get(layer, 0) + 1
        return False


def simulate_expert_placement(
    expert_counts: Mapping[tuple[int, int], int],
    *,
    vram_budgets_gb: Sequence[float] = VRAM_BUDGETS_GB,
    non_expert_gb: float = DEFAULT_NON_EXPERT_GB,
    numa_ram_gb: tuple[float, float] = DEFAULT_NUMA_RAM_GB,
    expert_bytes: int = EXPERT_BYTES,
    total_experts: int = TOTAL_BACKBONE_EXPERTS,
) -> list[dict]:
    """Simulate static frequency-ordered VRAM -> Dual-NUMA RAM -> NVMe placement."""
    if expert_bytes <= 0:
        raise ValueError("expert_bytes must be positive")
    if total_experts < 0:
        raise ValueError("total_experts must be non-negative")
    if non_expert_gb < 0 or any(v < 0 for v in vram_budgets_gb):
        raise ValueError("VRAM budgets must be non-negative")
    if numa_ram_gb[0] < 0 or numa_ram_gb[1] < 0:
        raise ValueError("NUMA RAM budgets must be non-negative")

    ranked = sorted(
        ((int(count), int(layer), int(expert))
         for (layer, expert), count in expert_counts.items()
         if count > 0),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    total_accesses = sum(item[0] for item in ranked)
    numa0_cap = int((numa_ram_gb[0] * 1_000_000_000) // expert_bytes)
    numa1_cap = int((numa_ram_gb[1] * 1_000_000_000) // expert_bytes)

    results = []
    for vram_gb in vram_budgets_gb:
        usable_vram_bytes = max(0, int((vram_gb - non_expert_gb) * 1_000_000_000))
        vram_cap = min(total_experts, usable_vram_bytes // expert_bytes)

        vram_hits = 0
        numa0_hits = 0
        numa1_hits = 0
        nvme_hits = 0
        vram_placed = 0
        numa0_placed = 0
        numa1_placed = 0
        nvme_placed = 0

        for count, _layer, _expert in ranked:
            if vram_placed < vram_cap:
                vram_placed += 1
                vram_hits += count
            elif numa0_placed < numa0_cap or numa1_placed < numa1_cap:
                if numa0_placed >= numa0_cap:
                    numa1_placed += 1
                    numa1_hits += count
                elif numa1_placed >= numa1_cap:
                    numa0_placed += 1
                    numa0_hits += count
                elif numa0_hits <= numa1_hits:
                    numa0_placed += 1
                    numa0_hits += count
                else:
                    numa1_placed += 1
                    numa1_hits += count
            else:
                nvme_placed += 1
                nvme_hits += count

        ram_hits = numa0_hits + numa1_hits
        max_numa = max(numa0_hits, numa1_hits)
        min_numa = min(numa0_hits, numa1_hits)
        balance = (min_numa / max_numa) if max_numa > 0 else 1.0

        def rate(hits: int) -> float:
            return (hits / total_accesses) if total_accesses > 0 else 0.0

        results.append({
            "vram_gb": vram_gb,
            "non_expert_gb": non_expert_gb,
            "numa_ram_gb": list(numa_ram_gb),
            "expert_bytes": expert_bytes,
            "vram_capacity_experts": vram_cap,
            "numa0_capacity_experts": numa0_cap,
            "numa1_capacity_experts": numa1_cap,
            "total_experts": total_experts,
            "observed_unique_experts": len(ranked),
            "total_accesses": total_accesses,
            "vram_placed": vram_placed,
            "numa0_placed": numa0_placed,
            "numa1_placed": numa1_placed,
            "nvme_placed": nvme_placed,
            "vram_hits": vram_hits,
            "numa0_hits": numa0_hits,
            "numa1_hits": numa1_hits,
            "ram_hits": ram_hits,
            "nvme_hits": nvme_hits,
            "vram_hit_rate": rate(vram_hits),
            "numa0_hit_rate": rate(numa0_hits),
            "numa1_hit_rate": rate(numa1_hits),
            "ram_hit_rate": rate(ram_hits),
            "nvme_hit_rate": rate(nvme_hits),
            "dram_or_vram_hit_rate": rate(vram_hits + ram_hits),
            "numa_balance_ratio": balance,
        })
    return results


def _iter_engram_keys(steps: Iterable[TraceStep]) -> list[tuple[int, int]]:
    keys: list[tuple[int, int]] = []
    for step in steps:
        if not step.engram:
            continue
        for layer in ENGRAM_LAYERS:
            for row_id in step.engram.get(layer, ()):
                keys.append((layer, int(row_id)))
    return keys


def simulate_engram_cache(
    accesses: Sequence[tuple[int, int]] | Sequence[TraceStep],
    *,
    capacities_rows: Sequence[int] | None = None,
    capacities_gb: Sequence[float] = (1.0, 4.0, 16.0, 64.0),
    row_bytes: int = ENGRAM_ROW_BYTES,
) -> dict:
    """Simulate Engram row-level LRU and LFU caches across row or byte budgets."""
    if row_bytes <= 0:
        raise ValueError("row_bytes must be positive")
    if accesses and isinstance(accesses[0], TraceStep):
        stream = _iter_engram_keys(accesses)  # type: ignore[arg-type]
    else:
        stream = [(int(layer), int(row)) for layer, row in accesses]  # type: ignore[misc]

    unique_rows = len(set(stream))
    layer_totals: dict[int, int] = {layer: 0 for layer in ENGRAM_LAYERS}
    layer_unique: dict[int, set[int]] = {layer: set() for layer in ENGRAM_LAYERS}
    for layer, row in stream:
        layer_totals[layer] = layer_totals.get(layer, 0) + 1
        layer_unique.setdefault(layer, set()).add(row)

    budgets: list[tuple[int, float | None]] = []
    if capacities_rows is not None:
        for rows in capacities_rows:
            if rows < 0:
                raise ValueError("capacities_rows entries must be non-negative")
            budgets.append((int(rows), None))
    else:
        for gb in capacities_gb:
            if gb < 0:
                raise ValueError("capacities_gb entries must be non-negative")
            rows = int((gb * 1_000_000_000) // row_bytes)
            budgets.append((rows, float(gb)))

    entries = []
    for cap_rows, cap_gb in budgets:
        lru = LRUCache(cap_rows)
        lfu = LFUCache(cap_rows)
        for key in stream:
            lru.access(key)
            lfu.access(key)

        def summarize(cache: LRUCache | LFUCache) -> dict:
            total = cache.hits + cache.misses
            per_layer = {}
            for layer in sorted(layer_totals):
                lh = cache.layer_hits.get(layer, 0)
                lm = cache.layer_misses.get(layer, 0)
                lt = lh + lm
                per_layer[str(layer)] = {
                    "accesses": lt,
                    "hits": lh,
                    "misses": lm,
                    "hit_rate": (lh / lt) if lt > 0 else 0.0,
                }
            return {
                "hits": cache.hits,
                "misses": cache.misses,
                "hit_rate": (cache.hits / total) if total > 0 else 0.0,
                "per_layer": per_layer,
            }

        item = {
            "capacity_rows": cap_rows,
            "capacity_bytes": cap_rows * row_bytes,
            "lru": summarize(lru),
            "lfu": summarize(lfu),
        }
        if cap_gb is not None:
            item["capacity_gb"] = cap_gb
        entries.append(item)

    return {
        "row_bytes": row_bytes,
        "total_accesses": len(stream),
        "unique_rows": unique_rows,
        "compulsory_miss_ceiling_hit_rate": (
            (len(stream) - unique_rows) / len(stream) if stream else 0.0
        ),
        "per_layer_unique_rows": {
            str(layer): len(rows) for layer, rows in sorted(layer_unique.items())
        },
        "budgets": entries,
    }
