#!/usr/bin/env python3
"""Unit and CLI tests for src/core/placement/ and tools/trace_analyze.py."""

import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.placement import (  # noqa: E402
    BACKBONE_LAYERS,
    ENGRAM_COLUMNS,
    ENGRAM_ROW_BYTES,
    EXPERT_BYTES,
    EXPERTS_PER_LAYER,
    LFUCache,
    LRUCache,
    analyze_trace,
    fit_zipf_exponent,
    gini_coefficient,
    load_trace,
    normalized_entropy,
    simulate_engram_cache,
    simulate_expert_placement,
    topk_coverage,
)


def _write_synthetic_trace(
    path: Path,
    *,
    num_steps: int,
    routing_fn,
    engram_fn,
) -> None:
    header = {
        "schema": "df_model_run.trace/1",
        "version": "0.1.89",
        "git_sha": "0" * 40,
        "dirty": False,
        "layers": BACKBONE_LAYERS,
        "topk": 6,
        "engram_layers": [1, 14],
        "engram_columns": ENGRAM_COLUMNS,
    }
    lines = [json.dumps(header, separators=(",", ":"))]
    for idx in range(num_steps):
        step = {
            "position": idx + 1,
            "phase": "prompt" if idx < 2 else "generation",
            "token_id": idx % 128,
            "routing": [
                {
                    "layer": layer,
                    "experts": routing_fn(idx, layer),
                    "weights_hex": ["3e2aaaab"] * 6,
                }
                for layer in range(BACKBONE_LAYERS)
            ],
            "engram": {
                "1": engram_fn(idx, 1),
                "14": engram_fn(idx, 14),
            },
        }
        lines.append(json.dumps(step, separators=(",", ":")))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class PlacementAnalyzerTests(unittest.TestCase):
    def test_zipf_vs_uniform_skew_metrics(self):
        # Exact power-law counts: freq(r) ~ r^(-1.2).
        zipf_counts = [max(1, round(10_000 / (rank ** 1.2))) for rank in range(1, 65)]
        alpha, r2 = fit_zipf_exponent(zipf_counts)
        self.assertAlmostEqual(alpha, 1.2, delta=0.05)
        self.assertGreater(r2, 0.99)
        cov = topk_coverage(zipf_counts, (1, 6, 16, 64))
        self.assertGreater(cov[6], 0.60)
        self.assertAlmostEqual(cov[64], 1.0)
        self.assertGreater(gini_coefficient(zipf_counts, EXPERTS_PER_LAYER), 0.80)
        self.assertLess(normalized_entropy(zipf_counts, EXPERTS_PER_LAYER), 0.65)

        # Uniform distribution across all 384 experts -> alpha == 0, gini == 0, entropy == 1.
        uniform_counts = [50] * EXPERTS_PER_LAYER
        u_alpha, u_r2 = fit_zipf_exponent(uniform_counts)
        self.assertAlmostEqual(u_alpha, 0.0, delta=1e-9)
        self.assertAlmostEqual(u_r2, 1.0, delta=1e-9)
        self.assertAlmostEqual(gini_coefficient(uniform_counts, EXPERTS_PER_LAYER), 0.0, delta=1e-9)
        self.assertAlmostEqual(normalized_entropy(uniform_counts, EXPERTS_PER_LAYER), 1.0, delta=1e-9)
        u_cov = topk_coverage(uniform_counts, (6, 192, 384))
        self.assertAlmostEqual(u_cov[6], 6 / 384, delta=1e-9)
        self.assertAlmostEqual(u_cov[192], 0.5, delta=1e-9)
        self.assertAlmostEqual(u_cov[384], 1.0, delta=1e-9)

    def test_tiered_vram_dual_numa_nvme_placement(self):
        # Construct deterministic skewed counts across all 15,360 experts.
        counts = {}
        for layer in range(BACKBONE_LAYERS):
            for exp in range(EXPERTS_PER_LAYER):
                # Sharp decay: top experts get very high weight.
                counts[(layer, exp)] = 1000 if exp < 192 else (100 if exp < 300 else 1)

        # Test standard 160/192/320/384 GB budgets with full dual-NUMA (240+240 GB).
        tiers = simulate_expert_placement(counts)
        by_vram = {row["vram_gb"]: row for row in tiers}
        self.assertEqual(by_vram[160]["nvme_placed"], 0)
        self.assertGreater(by_vram[160]["vram_hit_rate"], 0.85)
        self.assertGreater(by_vram[192]["vram_hit_rate"], by_vram[160]["vram_hit_rate"])
        self.assertAlmostEqual(by_vram[320]["vram_hit_rate"], 1.0)
        self.assertAlmostEqual(by_vram[384]["vram_hit_rate"], 1.0)
        self.assertGreater(by_vram[160]["numa_balance_ratio"], 0.99)
        for row in tiers:
            self.assertAlmostEqual(
                row["vram_hit_rate"] + row["ram_hit_rate"] + row["nvme_hit_rate"],
                1.0,
                places=12,
            )

        # Test three-tier spill into NVMe when NUMA RAM budget is constrained.
        constrained = simulate_expert_placement(
            counts,
            vram_budgets_gb=(160,),
            non_expert_gb=12.0,
            numa_ram_gb=(40.0, 40.0),
        )[0]
        self.assertGreater(constrained["vram_hits"], 0)
        self.assertGreater(constrained["ram_hits"], 0)
        self.assertGreater(constrained["nvme_hits"], 0)
        self.assertGreater(constrained["numa0_hits"], 0)
        self.assertGreater(constrained["numa1_hits"], 0)
        self.assertGreater(constrained["numa_balance_ratio"], 0.99)
        self.assertEqual(
            constrained["vram_hits"] + constrained["ram_hits"] + constrained["nvme_hits"],
            constrained["total_accesses"],
        )

    def test_engram_lru_and_lfu_caches(self):
        # Hand-traced sequence where LFU retains hot items over a scan while LRU evicts them.
        # Hot keys: (1, 1), (1, 2) accessed 5x each; then scan of (1, 10), (1, 11), (1, 12);
        # then re-access (1, 1), (1, 2).
        # At capacity=2:
        #   - LRU evicts both (1, 1) and (1, 2) during the 3-item scan -> (8, 7).
        #   - LFU evicts (1, 1) on (1, 10), retains (1, 2) (freq=5) and evicts cold items -> (9, 6).
        # At capacity=3:
        #   - LRU fills slot 3 with (1,10), then evicts (1,1) on (1,11) and (1,2) on (1,12) -> (8, 7).
        #   - LFU retains both (1, 1) and (1, 2) (freq=5) -> (10, 5).
        seq = (
            [(1, 1), (1, 2)] * 5
            + [(1, 10), (1, 11), (1, 12)]
            + [(1, 1), (1, 2)]
        )
        lru = LRUCache(2)
        lfu = LFUCache(2)
        for k in seq:
            lru.access(k)
            lfu.access(k)
        self.assertEqual((lru.hits, lru.misses), (8, 7))
        self.assertEqual((lfu.hits, lfu.misses), (9, 6))

        lru3 = LRUCache(3)
        lfu3 = LFUCache(3)
        for k in seq:
            lru3.access(k)
            lfu3.access(k)
        self.assertEqual((lru3.hits, lru3.misses), (8, 7))
        self.assertEqual((lfu3.hits, lfu3.misses), (10, 5))

        # Zero-capacity cache always misses.
        res = simulate_engram_cache(seq, capacities_rows=[0, 2, 16])
        self.assertEqual(res["total_accesses"], len(seq))
        self.assertEqual(res["unique_rows"], 5)
        self.assertEqual(res["budgets"][0]["lru"]["hits"], 0)
        self.assertEqual(res["budgets"][0]["lfu"]["hits"], 0)
        self.assertGreater(res["budgets"][1]["lfu"]["hit_rate"], res["budgets"][1]["lru"]["hit_rate"])
        # Capacity >= unique_rows hits compulsory miss ceiling (10/15).
        self.assertAlmostEqual(
            res["budgets"][2]["lru"]["hit_rate"],
            res["compulsory_miss_ceiling_hit_rate"],
        )
        self.assertAlmostEqual(
            res["budgets"][2]["lfu"]["hit_rate"],
            res["compulsory_miss_ceiling_hit_rate"],
        )

    def test_cli_trace_analyze_synthetic_zipf_and_uniform(self):
        rng = random.Random(20261204)
        # Prebuild Zipf weights over 64 experts for fast deterministic sampling.
        weights = [1.0 / ((r + 1) ** 1.1) for r in range(64)]
        cdf = []
        acc = 0.0
        for w in weights:
            acc += w
            cdf.append(acc)
        cdf = [c / acc for c in cdf]

        def sample_zipf():
            u = rng.random()
            for idx, c in enumerate(cdf):
                if u <= c:
                    return idx
            return 63

        with tempfile.TemporaryDirectory(prefix="df-trace-analyze-") as scratch:
            work = Path(scratch)
            zipf_trace = work / "zipf.ndjson"
            uni_trace = work / "uniform.ndjson"
            out_json = work / "analysis.json"

            _write_synthetic_trace(
                zipf_trace,
                num_steps=40,
                routing_fn=lambda _s, _l: [sample_zipf() for _ in range(6)],
                engram_fn=lambda s, layer: [(layer * 100 + (s % 4) * 24 + c) for c in range(24)],
            )
            _write_synthetic_trace(
                uni_trace,
                num_steps=64,
                routing_fn=lambda s, l: [((s * 6 + l + k) % EXPERTS_PER_LAYER) for k in range(6)],
                engram_fn=lambda s, layer: [(layer * 10000 + s * 24 + c) for c in range(24)],
            )

            subprocess.run([
                sys.executable, str(ROOT / "tools" / "trace_analyze.py"),
                "--trace", str(zipf_trace),
                "--engram-cache-rows", "0,48,192",
                "--output", str(out_json),
            ], capture_output=True, text=True, check=True)
            z_report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(z_report["schema"], "df_trace_analysis/1")
            self.assertEqual(z_report["steps"]["total"], 40)
            self.assertGreater(z_report["routing"]["mean_zipf_alpha"], 0.6)
            self.assertGreater(z_report["routing"]["mean_topk_coverage"]["16"], 0.6)
            # With 4 unique step patterns * 48 rows = 192 unique rows, capacity=192 hits 90%.
            self.assertAlmostEqual(
                z_report["engram_cache"]["budgets"][2]["lru"]["hit_rate"], 0.9, places=6
            )

            u_report = analyze_trace(
                load_trace(uni_trace),
                engram_cache_rows=[64],
            )
            self.assertAlmostEqual(u_report["routing"]["mean_zipf_alpha"], 0.0, delta=0.05)
            self.assertAlmostEqual(u_report["engram_cache"]["budgets"][0]["lru"]["hit_rate"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
