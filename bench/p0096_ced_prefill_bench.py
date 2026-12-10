#!/usr/bin/env python3
"""P0096 real-checkpoint CED prefill AB/BA benchmark and D0062 Tier B2 quality gate."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import quality_gate as qg  # noqa: E402
from serve.runner_client import RunnerClient  # noqa: E402
from tools import text_codec as codec  # noqa: E402

CHECKPOINT = Path(
    "/mnt/pfs/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/"
    "snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027"
)
TABLES = Path("/root/dsv41fzp/scratch/p0079-validation/engram_tables.bin")
TOKENIZER = ROOT / "third_party/reference/tokenizer.json"
RUNNER = ROOT / "build/cpu-release/src/program/df_model_run"
LOCKS = ("/tmp/dsv41fzp-benchmark.lock", "/tmp/dsv41fzp-cpu-work.lock")
COMMON_ENV = {
    "DF_CPU_THREADPOOL": "1",
    "DF_CPU_THREADS": "58",
    "DF_CPU_AFFINITY": "physical",
    "DF_EXPERT_PRODUCT_LOOKUP": "1",
    "DF_CPU_SIMD": "1",
    "DF_EXPERT_ROW_PARALLEL": "1",
    "DF_PROJECTION_ROW_PARALLEL": "1",
    "DF_HEAD_PARALLEL": "1",
    "DF_ATTENTION_PARALLEL": "1",
    "DF_SHARED_EXPERT_PARALLEL": "1",
    "DF_ENGRAM_PARALLEL": "1",
    "DF_ROUTER_PARALLEL": "1",
    "DF_ARTIFACT_LOAD_PARALLEL": "1",
    "DF_SESSION_INIT_PARALLEL": "1",
}


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _acquire_locks():
    handles = []
    for lock_path in LOCKS:
        fh = open(lock_path, "w", encoding="utf-8")
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        handles.append(fh)
    return handles


def _run_abba(runner: str, checkpoint: str, engram_tables: str,
              tokenizer_path: str, prompt_id: str, max_prompt_tokens: int | None,
              max_new_tokens: int, replay_window: int, chunk_size: int,
              output_dir: Path) -> dict:
    tokenizer = codec.load_tokenizer(tokenizer_path)
    _, cases = qg.load_and_verify_manifest(
        ROOT / "bench/prompts/manifest.json",
        tokenizer,
        categories=[],
        prompt_ids_filter=[prompt_id],
        max_prompt_tokens=max_prompt_tokens,
    )
    case = cases[0]
    capacity = len(case.prompt_ids) + max_new_tokens
    eos_id = tokenizer.token_to_id(codec.EOS_TOKEN)
    stop_ids = [eos_id] if eos_id is not None else []

    schedule = [
        ("off1", False),
        ("on1", True),
        ("on2", True),
        ("off2", False),
    ]
    runs = []
    for label, enabled in schedule:
        env = os.environ.copy()
        env.update(COMMON_ENV)
        env["DF_CED_PREFILL"] = "1" if enabled else "0"
        env["DF_CED_REPLAY_WINDOW"] = str(replay_window)
        env["DF_CED_CHUNK_SIZE"] = str(chunk_size)

        t0 = time.monotonic()
        client = RunnerClient(runner, checkpoint, engram_tables, capacity, env=env)
        try:
            done = None
            out_ids = []
            for ev in client.generate_stream(
                f"p0096-{label}",
                case.prompt_ids,
                max_new_tokens,
                sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
                stop_token_ids=stop_ids,
                reset=True,
                include_prompt_steps=False,
            ):
                if ev["type"] == "token" and "generated_index" in ev:
                    out_ids.append(int(ev["output_token_id"]))
                elif ev["type"] == "done":
                    done = ev
        finally:
            client.close()
        wall_s = time.monotonic() - t0
        metrics = (done or {}).get("metrics", {})
        runs.append({
            "label": label,
            "ced_enabled": enabled,
            "wall_seconds": wall_s,
            "prompt_seconds": metrics.get("prompt_seconds"),
            "generation_seconds": metrics.get("generation_seconds"),
            "model_seconds": metrics.get("model_seconds"),
            "lookup_seconds": metrics.get("lookup_seconds"),
            "ced_prefill": metrics.get("ced_prefill"),
            "peak_rss_kib": metrics.get("peak_rss_kib"),
            "output_token_ids": out_ids,
        })

    off_prompt = statistics.median(r["prompt_seconds"] for r in runs if not r["ced_enabled"])
    on_prompt = statistics.median(r["prompt_seconds"] for r in runs if r["ced_enabled"])
    off_gen = statistics.median(r["generation_seconds"] for r in runs if not r["ced_enabled"])
    on_gen = statistics.median(r["generation_seconds"] for r in runs if r["ced_enabled"])
    report = {
        "schema": "df.p0096.ced_prefill.abba/1",
        "repo": qg._repo_metadata(),
        "hardware": qg._hardware_info(),
        "runner": str(runner),
        "runner_sha256": _digest(Path(runner)),
        "prompt_id": prompt_id,
        "prompt_tokens": len(case.prompt_ids),
        "max_new_tokens": max_new_tokens,
        "replay_window": replay_window,
        "chunk_size": chunk_size,
        "summary": {
            "off_prompt_median_s": off_prompt,
            "on_prompt_median_s": on_prompt,
            "prompt_speedup": (off_prompt / on_prompt) if on_prompt else None,
            "off_generation_median_s": off_gen,
            "on_generation_median_s": on_gen,
        },
        "runs": runs,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "abba.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("abba", "quality_gate", "all"), default="all")
    ap.add_argument("--runner", default=str(RUNNER))
    ap.add_argument("--checkpoint", default=str(CHECKPOINT))
    ap.add_argument("--engram-tables", default=str(TABLES))
    ap.add_argument("--tokenizer", default=str(TOKENIZER))
    ap.add_argument("--prompt-id", default="long_context_needle_4k")
    ap.add_argument("--max-prompt-tokens", type=int)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--replay-window", type=int, default=128)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--continuation-nll-tokens", type=int, default=64)
    ap.add_argument("--no-locks", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)

    out_dir = Path(args.output)
    locks = [] if args.no_locks else _acquire_locks()
    try:
        if args.mode in ("abba", "all"):
            abba = _run_abba(
                args.runner, args.checkpoint, args.engram_tables,
                args.tokenizer, args.prompt_id, args.max_prompt_tokens,
                args.max_new_tokens, args.replay_window, args.chunk_size,
                out_dir,
            )
            print(json.dumps(abba["summary"], ensure_ascii=False))

        if args.mode in ("quality_gate", "all"):
            base_env = dict(COMMON_ENV)
            base_env["DF_CED_PREFILL"] = "0"
            cand_env = dict(COMMON_ENV)
            cand_env.update({
                "DF_CED_PREFILL": "1",
                "DF_CED_REPLAY_WINDOW": str(args.replay_window),
                "DF_CED_CHUNK_SIZE": str(args.chunk_size),
            })
            # Short prompts (L <= W) must match bit-exact; long prompts use D0069 Tier B2.
            rc_short = qg.main([
                "--runner", args.runner,
                "--checkpoint", args.checkpoint,
                "--engram-tables", args.engram_tables,
                "--tokenizer", args.tokenizer,
                "--prompt-ids", "short_text_hello,short_text_zh,chat_multi_turn",
                "--max-new-tokens", str(args.max_new_tokens),
                "--baseline-env", json.dumps(base_env),
                "--candidate-env", json.dumps(cand_env),
                "--thresholds", json.dumps({
                    "min_greedy_agreement": 1.0,
                    "min_top1_agreement": 1.0,
                    "max_abs_error": 0.0,
                    "max_rel_error": 0.0,
                    "min_cosine_similarity": 1.0,
                    "max_nll_delta": 0.0,
                    "max_ppl_rel_delta": 0.0,
                }),
                "--output", str(out_dir / "quality_gate_short"),
            ])
            rc_long = qg.main([
                "--runner", args.runner,
                "--checkpoint", args.checkpoint,
                "--engram-tables", args.engram_tables,
                "--tokenizer", args.tokenizer,
                "--prompt-ids", "code_cpp_algorithm,chat_dsml_tools,long_context_needle_4k",
                "--max-new-tokens", str(args.max_new_tokens),
                "--continuation-nll-tokens", str(args.continuation_nll_tokens),
                "--baseline-env", json.dumps(base_env),
                "--candidate-env", json.dumps(cand_env),
                "--thresholds", json.dumps({
                    "min_greedy_agreement": 0.0,
                    "min_top1_agreement": 0.0,
                    "max_abs_error": 100.0,
                    "max_rel_error": 100.0,
                    "min_cosine_similarity": 0.99,
                    "max_nll_delta": 0.05,
                    "max_ppl_rel_delta": 0.05,
                    "min_needle_retention": 1.0,
                    "min_dsml_retention": 1.0,
                }),
                "--output", str(out_dir / "quality_gate_long"),
            ])
            if rc_short != 0 or rc_long != 0:
                return 1
        return 0
    finally:
        for fh in locks:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            fh.close()


if __name__ == "__main__":
    sys.exit(main())
