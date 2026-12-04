"""Per-layer routing frequency/Zipf skew analysis and full trace report orchestration."""

from collections import Counter
import math
from typing import Sequence

from .simulator import simulate_engram_cache, simulate_expert_placement
from .specs import (
    BACKBONE_LAYERS,
    DEFAULT_NON_EXPERT_GB,
    DEFAULT_NUMA_RAM_GB,
    ENGRAM_ROW_BYTES,
    EXPERT_BYTES,
    EXPERTS_PER_LAYER,
    VRAM_BUDGETS_GB,
)
from .trace_io import TraceDataset, TraceStep


def fit_zipf_exponent(counts: Sequence[int]) -> tuple[float, float]:
    """Fit Zipf exponent s in freq(rank) ~ rank^-s via log-log OLS on positive counts."""
    positive = sorted((int(c) for c in counts if c > 0), reverse=True)
    n = len(positive)
    if n < 2:
        return 0.0, (1.0 if n == 1 else 0.0)
    xs = [math.log(rank) for rank in range(1, n + 1)]
    ys = [math.log(c) for c in positive]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    slope = sxy / sxx
    alpha = -slope
    if syy <= 0.0:
        r2 = 1.0 if abs(slope) < 1e-12 else 0.0
    else:
        r2 = min(1.0, max(0.0, (sxy * sxy) / (sxx * syy)))
    return alpha, r2


def gini_coefficient(counts: Sequence[int], total_slots: int | None = None) -> float:
    """Compute Gini inequality coefficient across total_slots (padding zeros if needed)."""
    vals = [int(c) for c in counts if c > 0]
    slots = len(counts) if total_slots is None else int(total_slots)
    if slots <= 0:
        return 0.0
    if len(vals) > slots:
        raise ValueError("non-zero counts exceed total_slots")
    total = sum(vals)
    if total == 0:
        return 0.0
    padded = [0] * (slots - len(vals)) + sorted(vals)
    weighted = sum((idx + 1) * val for idx, val in enumerate(padded))
    return (2.0 * weighted) / (slots * total) - (slots + 1) / slots


def normalized_entropy(counts: Sequence[int], total_slots: int) -> float:
    """Compute Shannon entropy normalized by log2(total_slots) in [0, 1]."""
    if total_slots <= 1:
        return 0.0
    total = sum(int(c) for c in counts if c > 0)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            entropy -= p * math.log2(p)
    return entropy / math.log2(total_slots)


def topk_coverage(
    counts: Sequence[int],
    ks: Sequence[int] = (1, 6, 16, 32, 64, 128, 192, 256),
) -> dict[int, float]:
    """Return fraction of selections covered by the top-k most frequent experts."""
    ordered = sorted((int(c) for c in counts if c > 0), reverse=True)
    total = sum(ordered)
    if total == 0:
        return {int(k): 0.0 for k in ks}
    prefix = [0]
    for c in ordered:
        prefix.append(prefix[-1] + c)
    out = {}
    for k in ks:
        idx = min(max(0, int(k)), len(ordered))
        out[int(k)] = prefix[idx] / total
    return out


def analyze_routing_skew(
    steps: Sequence[TraceStep],
    *,
    layers: int = BACKBONE_LAYERS,
    experts_per_layer: int = EXPERTS_PER_LAYER,
    topk_ks: Sequence[int] = (1, 6, 16, 32, 64, 128, 192, 256),
) -> tuple[dict, dict[tuple[int, int], int]]:
    """Compute per-layer frequency, Zipf skew, Gini, entropy, and top-K coverage."""
    layer_counters: list[Counter[int]] = [Counter() for _ in range(layers)]
    global_counts: dict[tuple[int, int], int] = {}

    for step in steps:
        if not step.routing:
            continue
        for lr in step.routing:
            if lr.layer < 0 or lr.layer >= layers:
                raise ValueError(f"routing layer {lr.layer} out of [0, {layers})")
            counter = layer_counters[lr.layer]
            for eid in lr.experts:
                counter[eid] += 1
                key = (lr.layer, eid)
                global_counts[key] = global_counts.get(key, 0) + 1

    per_layer = []
    alphas = []
    mean_topk_acc: dict[int, float] = {int(k): 0.0 for k in topk_ks}
    active_layers = 0

    for layer in range(layers):
        counter = layer_counters[layer]
        counts = list(counter.values())
        selections = sum(counts)
        alpha, r2 = fit_zipf_exponent(counts)
        gini = gini_coefficient(counts, total_slots=experts_per_layer)
        norm_ent = normalized_entropy(counts, total_slots=experts_per_layer)
        cov = topk_coverage(counts, topk_ks)
        if selections > 0:
            alphas.append(alpha)
            active_layers += 1
            for k, val in cov.items():
                mean_topk_acc[k] += val
        top_experts = [
            {
                "expert": eid,
                "count": cnt,
                "fraction": (cnt / selections) if selections > 0 else 0.0,
            }
            for eid, cnt in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        ]
        per_layer.append({
            "layer": layer,
            "selections": selections,
            "unique_experts": len(counter),
            "active_fraction": len(counter) / experts_per_layer if experts_per_layer else 0.0,
            "zipf_alpha": alpha,
            "zipf_r2": r2,
            "gini": gini,
            "normalized_entropy": norm_ent,
            "topk_coverage": {str(k): v for k, v in cov.items()},
            "top_experts": top_experts,
        })

    sorted_alphas = sorted(alphas)
    if not sorted_alphas:
        mean_alpha = 0.0
        median_alpha = 0.0
    else:
        mean_alpha = sum(sorted_alphas) / len(sorted_alphas)
        mid = len(sorted_alphas) // 2
        median_alpha = (
            sorted_alphas[mid]
            if len(sorted_alphas) % 2 == 1
            else 0.5 * (sorted_alphas[mid - 1] + sorted_alphas[mid])
        )

    total_selections = sum(global_counts.values())
    summary = {
        "layers": layers,
        "experts_per_layer": experts_per_layer,
        "total_experts": layers * experts_per_layer,
        "active_layers": active_layers,
        "total_selections": total_selections,
        "unique_layer_experts": len(global_counts),
        "mean_zipf_alpha": mean_alpha,
        "median_zipf_alpha": median_alpha,
        "global_gini": gini_coefficient(
            list(global_counts.values()), total_slots=layers * experts_per_layer
        ),
        "mean_topk_coverage": {
            str(k): (v / active_layers) if active_layers > 0 else 0.0
            for k, v in mean_topk_acc.items()
        },
        "per_layer": per_layer,
    }
    return summary, global_counts


def analyze_trace(
    dataset: TraceDataset,
    *,
    vram_budgets_gb: Sequence[float] = VRAM_BUDGETS_GB,
    non_expert_gb: float = DEFAULT_NON_EXPERT_GB,
    numa_ram_gb: tuple[float, float] = DEFAULT_NUMA_RAM_GB,
    expert_bytes: int = EXPERT_BYTES,
    topk_ks: Sequence[int] = (1, 6, 16, 32, 64, 128, 192, 256),
    engram_cache_gb: Sequence[float] = (1.0, 4.0, 16.0, 64.0),
    engram_cache_rows: Sequence[int] | None = None,
) -> dict:
    """Run complete routing skew, tiered placement, and Engram cache analysis."""
    steps = dataset.steps
    routing_steps = sum(1 for s in steps if s.routing is not None)
    engram_steps = sum(1 for s in steps if s.engram is not None)

    routing_summary, global_counts = analyze_routing_skew(
        steps, topk_ks=topk_ks
    )
    placement = simulate_expert_placement(
        global_counts,
        vram_budgets_gb=vram_budgets_gb,
        non_expert_gb=non_expert_gb,
        numa_ram_gb=numa_ram_gb,
        expert_bytes=expert_bytes,
    )
    engram = simulate_engram_cache(
        steps,
        capacities_rows=engram_cache_rows,
        capacities_gb=engram_cache_gb,
        row_bytes=ENGRAM_ROW_BYTES,
    )

    return {
        "schema": "df_trace_analysis/1",
        "trace_headers": [
            {
                "schema": h.schema,
                "version": h.version,
                "git_sha": h.git_sha,
                "dirty": h.dirty,
                "layers": h.layers,
                "topk": h.topk,
                "engram_layers": list(h.engram_layers),
                "engram_columns": h.engram_columns,
            }
            for h in dataset.headers
        ],
        "steps": {
            "total": len(steps),
            "prompt": sum(1 for s in steps if s.phase == "prompt"),
            "generation": sum(1 for s in steps if s.phase == "generation"),
            "with_routing": routing_steps,
            "with_engram": engram_steps,
        },
        "routing": routing_summary,
        "placement": placement,
        "engram_cache": engram,
    }
