#!/usr/bin/env python3
"""Offline analyzer for df_model_run.trace/1: routing Zipf skew, tiered placement, and Engram cache."""

import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.placement import (  # noqa: E402
    DEFAULT_NON_EXPERT_GB,
    DEFAULT_NUMA_RAM_GB,
    VRAM_BUDGETS_GB,
    analyze_trace,
    load_traces,
)


def _parse_floats(text: str) -> list[float]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("expected non-empty comma-separated floats")
    return [float(p) for p in parts]


def _parse_ints(text: str) -> list[int]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("expected non-empty comma-separated ints")
    return [int(p) for p in parts]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze df_model_run.trace/1 routing skew, VRAM/NUMA/NVMe placement, and Engram cache hit rates."
    )
    parser.add_argument(
        "--trace",
        required=True,
        nargs="+",
        type=Path,
        help="One or more df_model_run.trace/1 NDJSON files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON file path (writes stdout when omitted).",
    )
    parser.add_argument(
        "--vram-gb",
        type=_parse_floats,
        default=list(VRAM_BUDGETS_GB),
        help="Comma-separated VRAM budgets in GB (default: 160,192,320,384).",
    )
    parser.add_argument(
        "--non-expert-gb",
        type=float,
        default=DEFAULT_NON_EXPERT_GB,
        help="VRAM reserved for non-expert resident weights and KV/workspace in GB (default: 12.0).",
    )
    parser.add_argument(
        "--numa-ram-gb",
        type=_parse_floats,
        default=list(DEFAULT_NUMA_RAM_GB),
        help="Two comma-separated per-NUMA RAM capacities in GB (default: 240,240).",
    )
    parser.add_argument(
        "--topk",
        type=_parse_ints,
        default=[1, 6, 16, 32, 64, 128, 192, 256],
        help="Comma-separated Top-K expert coverage cutoffs.",
    )
    parser.add_argument(
        "--engram-cache-gb",
        type=_parse_floats,
        default=[1.0, 4.0, 16.0, 64.0],
        help="Comma-separated Engram row cache budgets in GB (default: 1,4,16,64).",
    )
    parser.add_argument(
        "--engram-cache-rows",
        type=_parse_ints,
        default=None,
        help="Optional comma-separated Engram row cache capacities in rows (overrides --engram-cache-gb).",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact single-line JSON instead of indented JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if len(args.numa_ram_gb) != 2:
        parser.error("--numa-ram-gb requires exactly two values (NUMA0,NUMA1)")

    dataset = load_traces(args.trace)
    report = analyze_trace(
        dataset,
        vram_budgets_gb=args.vram_gb,
        non_expert_gb=args.non_expert_gb,
        numa_ram_gb=(args.numa_ram_gb[0], args.numa_ram_gb[1]),
        topk_ks=args.topk,
        engram_cache_gb=args.engram_cache_gb,
        engram_cache_rows=args.engram_cache_rows,
    )
    text = json.dumps(
        report,
        separators=(",", ":") if args.compact else (", ", ": "),
        indent=None if args.compact else 2,
    ) + "\n"

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
