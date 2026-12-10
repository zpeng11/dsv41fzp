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


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    print(f"[{ts}] {msg}", flush=True)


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


def _serialize_gate_entry(entry: dict) -> dict:
    out = dict(entry)
    if isinstance(out.get("logits_path"), Path):
        out["logits_path"] = str(out["logits_path"])
    return out


def _load_resume_state(state_path: Path, signature: dict) -> dict:
    if not state_path.is_file():
        return {"signature": signature, "runs": {}, "gate_cache": {}}
    try:
        saved = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"signature": signature, "runs": {}, "gate_cache": {}}
    if saved.get("signature") != signature:
        return {"signature": signature, "runs": {}, "gate_cache": {}}
    return saved


def _save_abba_progress(
    output_dir: Path,
    state_path: Path,
    state: dict,
    *,
    repo: dict,
    hardware: dict,
    runner: str,
    runner_sha: str,
    prompt_id: str,
    prompt_tokens: int,
    max_new_tokens: int,
    replay_window: int,
    chunk_size: int,
    schedule: list[tuple[str, bool]],
) -> dict:
    ordered_runs = [state["runs"][label] for label, _ in schedule if label in state["runs"]]
    off_runs = [r for r in ordered_runs if not r["ced_enabled"] and r.get("prompt_seconds")]
    on_runs = [r for r in ordered_runs if r["ced_enabled"] and r.get("prompt_seconds")]
    off_prompt = statistics.median(r["prompt_seconds"] for r in off_runs) if off_runs else None
    on_prompt = statistics.median(r["prompt_seconds"] for r in on_runs) if on_runs else None
    off_gen = statistics.median(r["generation_seconds"] for r in off_runs) if off_runs else None
    on_gen = statistics.median(r["generation_seconds"] for r in on_runs) if on_runs else None
    report = {
        "schema": "df.p0096.ced_prefill.abba/1",
        "version": repo["version"],
        "git_sha": repo["git_sha"],
        "dirty": repo["dirty"],
        "repo": repo,
        "hardware": hardware,
        "runner": str(runner),
        "runner_sha256": runner_sha,
        "prompt_id": prompt_id,
        "prompt_tokens": prompt_tokens,
        "max_new_tokens": max_new_tokens,
        "replay_window": replay_window,
        "chunk_size": chunk_size,
        "completed": len(ordered_runs) == len(schedule),
        "summary": {
            "off_prompt_median_s": off_prompt,
            "on_prompt_median_s": on_prompt,
            "prompt_speedup": (off_prompt / on_prompt) if (off_prompt and on_prompt) else None,
            "off_generation_median_s": off_gen,
            "on_generation_median_s": on_gen,
        },
        "runs": ordered_runs,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "abba.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def _run_abba(
    runner: str,
    checkpoint: str,
    engram_tables: str,
    tokenizer_path: str,
    prompt_id: str,
    max_prompt_tokens: int | None,
    max_new_tokens: int,
    replay_window: int,
    chunk_size: int,
    output_dir: Path,
    work_dir: Path,
    *,
    capture_for_gate: bool,
    continuation_nll_tokens: int,
    resume: bool,
) -> tuple[dict, dict[str, dict], dict[str, dict]]:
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
    runner_sha = _digest(Path(runner))
    repo = qg._repo_metadata()
    hardware = qg._hardware_info()

    schedule = [
        ("off1", False),
        ("on1", True),
        ("on2", True),
        ("off2", False),
    ]
    signature = {
        "runner_sha256": runner_sha,
        "prompt_id": prompt_id,
        "prompt_tokens": len(case.prompt_ids),
        "max_new_tokens": max_new_tokens,
        "replay_window": replay_window,
        "chunk_size": chunk_size,
        "capture_for_gate": capture_for_gate,
        "continuation_nll_tokens": continuation_nll_tokens if capture_for_gate else 0,
        "common_env": COMMON_ENV,
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    state_path = work_dir / "abba_state.json"
    state = _load_resume_state(state_path, signature) if resume else {
        "signature": signature,
        "runs": {},
        "gate_cache": {},
    }

    for label, enabled in schedule:
        need_gate_capture = capture_for_gate and label in ("off1", "on1")
        gate_key = "baseline" if not enabled else "candidate"
        if label in state["runs"]:
            if not need_gate_capture:
                _log(f"AB/BA {label}: reusing cached run")
                continue
            cached_gate = state["gate_cache"].get(gate_key)
            cached_path = Path(cached_gate["logits_path"]) if cached_gate and cached_gate.get("logits_path") else None
            if cached_gate and cached_path and cached_path.is_file():
                _log(f"AB/BA {label}: reusing cached run + logits ({cached_path.name})")
                continue

        env = os.environ.copy()
        env.update(COMMON_ENV)
        env["DF_CED_PREFILL"] = "1" if enabled else "0"
        env["DF_CED_REPLAY_WINDOW"] = str(replay_window)
        env["DF_CED_CHUNK_SIZE"] = str(chunk_size)

        logits_path = (work_dir / f"abba_{label}_{prompt_id}.logits.bin") if need_gate_capture else None
        if logits_path is not None and logits_path.exists():
            logits_path.unlink()
        req_ext = {"logits": {"path": str(logits_path)}} if logits_path is not None else None

        _log(
            f"AB/BA START {label} (ced={int(enabled)}, tokens={len(case.prompt_ids)}, "
            f"max_new={max_new_tokens}, capture_logits={need_gate_capture})"
        )
        t0 = time.monotonic()
        client = RunnerClient(runner, checkpoint, engram_tables, capacity, env=env)
        try:
            ready = client.ready or {}
            runner_vocab = int(ready.get("vocabulary", tokenizer.get_vocab_size()))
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
                extensions=req_ext,
            ):
                if ev["type"] == "token" and "generated_index" in ev:
                    out_ids.append(int(ev["output_token_id"]))
                elif ev["type"] == "done":
                    done = ev
            wall_s = time.monotonic() - t0
            metrics = (done or {}).get("metrics", {})
            state["runs"][label] = {
                "label": label,
                "ced_enabled": enabled,
                "captured_logits": need_gate_capture,
                "wall_seconds": wall_s,
                "prompt_seconds": metrics.get("prompt_seconds"),
                "generation_seconds": metrics.get("generation_seconds"),
                "model_seconds": metrics.get("model_seconds"),
                "lookup_seconds": metrics.get("lookup_seconds"),
                "ced_prefill": metrics.get("ced_prefill"),
                "peak_rss_kib": metrics.get("peak_rss_kib"),
                "output_token_ids": out_ids,
            }
            _log(
                f"AB/BA DONE {label}: wall={wall_s:.2f}s prompt={metrics.get('prompt_seconds', 0.0):.2f}s "
                f"gen={metrics.get('generation_seconds', 0.0):.2f}s out_len={len(out_ids)}"
            )

            # Compute continuation NLL strictly after AB/BA timing finishes.
            if need_gate_capture and logits_path is not None and logits_path.is_file():
                ext_logits = (metrics.get("extensions") or {}).get("logits") or {}
                logits_start_step = int(ext_logits.get("start_step", 0))
                ced_meta = metrics.get("ced_prefill") or {}
                ced_win = int(ced_meta.get("replay_window", 0))
                _log(
                    f"AB/BA {label}: computing continuation_nll "
                    f"(k={continuation_nll_tokens}, start_step={logits_start_step})"
                )
                nll_t0 = time.monotonic()
                cont_sum, cont_cnt, cont_nf = qg._compute_continuation_nll(
                    client,
                    side_name=f"abba_{label}",
                    idx=0,
                    pid=prompt_id,
                    prompt_ids=case.prompt_ids,
                    continuation_nll_tokens=continuation_nll_tokens,
                    logits_start_step=logits_start_step,
                    replay_window=ced_win,
                    inline_logits=None,
                    logits_path=logits_path,
                    runner_vocab=runner_vocab,
                    work_dir=work_dir,
                )
                _log(
                    f"AB/BA {label}: continuation_nll done in {time.monotonic() - nll_t0:.2f}s "
                    f"(tokens={cont_cnt}, mean_nll={(cont_sum / cont_cnt) if cont_cnt else 0.0:.4f})"
                )
                state["gate_cache"][gate_key] = _serialize_gate_entry({
                    "ready": ready,
                    "output_token_ids": out_ids,
                    "finish_reason": (done or {}).get("finish_reason", "unknown"),
                    "metrics": metrics,
                    "logits_path": logits_path,
                    "inline_logits": None,
                    "logits_start_step": logits_start_step,
                    "continuation_nll_sum": cont_sum,
                    "continuation_nll_count": cont_cnt,
                    "continuation_non_finite": cont_nf,
                })
        finally:
            client.close()

        report = _save_abba_progress(
            output_dir, state_path, state,
            repo=repo, hardware=hardware, runner=runner, runner_sha=runner_sha,
            prompt_id=prompt_id, prompt_tokens=len(case.prompt_ids),
            max_new_tokens=max_new_tokens, replay_window=replay_window,
            chunk_size=chunk_size, schedule=schedule,
        )

    report = _save_abba_progress(
        output_dir, state_path, state,
        repo=repo, hardware=hardware, runner=runner, runner_sha=runner_sha,
        prompt_id=prompt_id, prompt_tokens=len(case.prompt_ids),
        max_new_tokens=max_new_tokens, replay_window=replay_window,
        chunk_size=chunk_size, schedule=schedule,
    )
    pre_base: dict[str, dict] = {}
    pre_cand: dict[str, dict] = {}
    if capture_for_gate:
        if "baseline" in state["gate_cache"]:
            pre_base[prompt_id] = state["gate_cache"]["baseline"]
        if "candidate" in state["gate_cache"]:
            pre_cand[prompt_id] = state["gate_cache"]["candidate"]
    return report, pre_base, pre_cand


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("abba", "quality_gate", "all"), default="all")
    ap.add_argument("--runner", default=str(RUNNER))
    ap.add_argument("--checkpoint", default=str(CHECKPOINT))
    ap.add_argument("--engram-tables", default=str(TABLES))
    ap.add_argument("--tokenizer", default=str(TOKENIZER))
    ap.add_argument("--prompt-id", default="long_context_needle_4k")
    ap.add_argument("--short-prompt-ids", default="short_text_hello,short_text_zh,chat_multi_turn")
    ap.add_argument("--long-prompt-ids", default="code_cpp_algorithm,chat_dsml_tools,long_context_needle_4k")
    ap.add_argument("--max-prompt-tokens", type=int)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--replay-window", type=int, default=128)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--continuation-nll-tokens", type=int, default=64)
    ap.add_argument("--long-min-cosine", type=float, default=0.99)
    ap.add_argument("--long-max-nll-delta", type=float, default=0.05)
    ap.add_argument("--long-max-ppl-rel-delta", type=float, default=0.05)
    ap.add_argument("--workdir", type=Path)
    ap.add_argument("--no-reuse-abba-for-gate", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-locks", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)

    out_dir = Path(args.output).resolve()
    work_dir = args.workdir.resolve() if args.workdir else (out_dir / ".work")
    long_ids_list = [x.strip() for x in args.long_prompt_ids.split(",") if x.strip()]
    reuse_for_gate = (
        args.mode == "all"
        and (not args.no_reuse_abba_for_gate)
        and (args.prompt_id in long_ids_list)
    )

    locks = [] if args.no_locks else _acquire_locks()
    try:
        base_env = dict(COMMON_ENV)
        base_env["DF_CED_PREFILL"] = "0"
        cand_env = dict(COMMON_ENV)
        cand_env.update({
            "DF_CED_PREFILL": "1",
            "DF_CED_REPLAY_WINDOW": str(args.replay_window),
            "DF_CED_CHUNK_SIZE": str(args.chunk_size),
        })

        rc_short = 0
        if args.mode in ("quality_gate", "all"):
            short_report = out_dir / "quality_gate_short" / "report.json"
            if args.resume and short_report.is_file():
                saved_short = json.loads(short_report.read_text(encoding="utf-8"))
                if saved_short.get("summary", {}).get("verdict") == "PASS":
                    _log("quality_gate_short: reusing PASS report from disk")
                    rc_short = 0
                else:
                    _log("quality_gate_short: previous report not PASS, re-running")
                    rc_short = -1
            else:
                rc_short = -1
            if rc_short == -1:
                _log(f"START quality_gate_short ({args.short_prompt_ids})")
                rc_short = qg.main([
                    "--runner", args.runner,
                    "--checkpoint", args.checkpoint,
                    "--engram-tables", args.engram_tables,
                    "--tokenizer", args.tokenizer,
                    "--prompt-ids", args.short_prompt_ids,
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
                _log(f"DONE quality_gate_short rc={rc_short}")

        pre_base: dict[str, dict] = {}
        pre_cand: dict[str, dict] = {}
        if args.mode in ("abba", "all"):
            abba, pre_base, pre_cand = _run_abba(
                args.runner, args.checkpoint, args.engram_tables,
                args.tokenizer, args.prompt_id, args.max_prompt_tokens,
                args.max_new_tokens, args.replay_window, args.chunk_size,
                out_dir, work_dir,
                capture_for_gate=reuse_for_gate,
                continuation_nll_tokens=args.continuation_nll_tokens,
                resume=args.resume,
            )
            _log("AB/BA SUMMARY: " + json.dumps(abba["summary"], ensure_ascii=False))

        rc_long = 0
        if args.mode in ("quality_gate", "all"):
            _log(
                f"START quality_gate_long ({args.long_prompt_ids}; "
                f"reused_base={sorted(pre_base)}, reused_cand={sorted(pre_cand)})"
            )
            long_argv = [
                "--runner", args.runner,
                "--checkpoint", args.checkpoint,
                "--engram-tables", args.engram_tables,
                "--tokenizer", args.tokenizer,
                "--prompt-ids", args.long_prompt_ids,
                "--max-new-tokens", str(args.max_new_tokens),
                "--continuation-nll-tokens", str(args.continuation_nll_tokens),
                "--baseline-env", json.dumps(base_env),
                "--candidate-env", json.dumps(cand_env),
                "--thresholds", json.dumps({
                    "min_greedy_agreement": 0.0,
                    "min_top1_agreement": 0.0,
                    "max_abs_error": 100.0,
                    "max_rel_error": 100.0,
                    "min_cosine_similarity": args.long_min_cosine,
                    "max_nll_delta": args.long_max_nll_delta,
                    "max_ppl_rel_delta": args.long_max_ppl_rel_delta,
                    "min_needle_retention": 1.0,
                    "min_dsml_retention": 1.0,
                }),
                "--output", str(out_dir / "quality_gate_long"),
            ]
            if args.max_prompt_tokens is not None:
                long_argv.extend(["--max-prompt-tokens", str(args.max_prompt_tokens)])
            rc_long = qg.main(
                long_argv,
                precomputed_baseline=pre_base or None,
                precomputed_candidate=pre_cand or None,
            )
            _log(f"DONE quality_gate_long rc={rc_long}")
            if rc_short != 0 or rc_long != 0:
                return 1
        return 0
    finally:
        for fh in locks:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            fh.close()


if __name__ == "__main__":
    sys.exit(main())
