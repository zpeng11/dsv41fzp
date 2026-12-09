#!/usr/bin/env python3
"""P0095 real-checkpoint ENV-A benchmark: parallel session_init AB/BA, <10ms reset, and DF_ARTIFACT_PREFETCH."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path(
    "/mnt/pfs/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/"
    "snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027"
)
TABLES = Path("/root/dsv41fzp/scratch/p0079-validation/engram_tables.bin")
RUNNER = ROOT / "build/cpu-release/src/program/df_model_run"
LOCKS = ("/tmp/dsv41fzp-benchmark.lock", "/tmp/dsv41fzp-cpu-work.lock")
CPUS = "0-114:2"


def capture(command):
    return subprocess.check_output(command, text=True).strip()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def expected_logits_bytes():
    model = (ROOT / "docs/MODEL.md").read_text()
    vocabulary = int(re.search(r"词汇表\s+(\d+)", model).group(1))
    config = json.loads((CHECKPOINT / "config.json").read_text())
    if vocabulary != config["text_config"]["vocab_size"]:
        raise ValueError("MODEL vocabulary disagrees with checkpoint config")
    return vocabulary * 4


def base_env(workers, *, init_parallel, prefetch="0"):
    env = {k: v for k, v in os.environ.items() if not k.startswith("DF_")}
    env.update(
        DF_ARTIFACT_LOAD_PARALLEL="1",
        DF_SESSION_INIT_PARALLEL="1" if init_parallel else "0",
        DF_ARTIFACT_PREFETCH=prefetch,
        DF_CPU_THREADPOOL="1",
        DF_CPU_THREADS=str(workers),
        DF_CPU_AFFINITY="physical",
        DF_CPU_SIMD="1",
        DF_EXPERT_PRODUCT_LOOKUP="1",
        DF_EXPERT_ROW_PARALLEL="1",
        DF_PROJECTION_ROW_PARALLEL="1",
        DF_HEAD_PARALLEL="1",
        DF_ATTENTION_PARALLEL="1",
        DF_SHARED_EXPERT_PARALLEL="1",
        DF_ENGRAM_PARALLEL="1",
    )
    return env


def run_oneshot(output, label, env, logits_bytes):
    logits_path = output / f"{label}.logits.bin"
    metrics_path = output / f"{label}.metrics.json"
    command = [
        "taskset", "-c", CPUS,
        str(RUNNER),
        "--checkpoint", str(CHECKPOINT),
        "--engram-tables", str(TABLES),
        "--tokens", "3",
        "--capacity", "1",
        "--generate", "0",
        "--metrics", str(metrics_path),
        "--logits", str(logits_path),
    ]
    print("START", label, CPUS, time.strftime("%H:%M:%S"), flush=True)
    start = time.monotonic()
    with (output / f"{label}.stdout").open("x") as stdout, \
         (output / f"{label}.stderr").open("x") as stderr:
        proc = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr)
        _, status, usage = os.wait4(proc.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
    wall = time.monotonic() - start
    if rc != 0:
        raise RuntimeError(f"{label} failed rc={rc}: {(output / f'{label}.stderr').read_text()}")
    if logits_path.stat().st_size != logits_bytes:
        raise ValueError(f"{label} logits size mismatch")
    metrics = json.loads(metrics_path.read_text())
    steps = [json.loads(line) for line in (output / f"{label}.stdout").read_text().splitlines() if line.strip()]
    load = metrics["load"]
    row = {
        "label": label,
        "environment": {k: v for k, v in env.items() if k.startswith("DF_")},
        "wall_seconds": wall,
        "maxrss_kib": usage.ru_maxrss,
        "artifact_seconds": load["artifact_seconds"],
        "lookup_init_seconds": load["lookup_init_seconds"],
        "session_init_seconds": load["session_init_seconds"],
        "load_seconds": load["load_seconds"],
        "model_seconds": metrics["summary"]["model_seconds"],
        "total_seconds": metrics["summary"]["total_seconds"],
        "peak_rss_kib": metrics["summary"]["peak_rss_kib"],
        "logits_sha256": digest(logits_path),
        "steps": steps,
    }
    print(
        "DONE", label,
        f"artifact={row['artifact_seconds']:.3f}s",
        f"session_init={row['session_init_seconds']:.3f}s",
        f"model={row['model_seconds']:.3f}s",
        f"wall={wall:.3f}s",
        flush=True,
    )
    return row, logits_path


def run_stdio_reset(output, workers, logits_bytes, ref_logits_bytes):
    env = base_env(workers, init_parallel=True, prefetch="0")
    cmd = [
        "taskset", "-c", CPUS,
        str(RUNNER), "--serve-stdio",
        "--checkpoint", str(CHECKPOINT),
        "--engram-tables", str(TABLES),
        "--capacity", "4",
    ]
    print("START stdio-reset", CPUS, time.strftime("%H:%M:%S"), flush=True)
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1, env=env,
    )
    try:
        ready = json.loads(proc.stdout.readline())
        assert ready["type"] == "ready"

        def send(obj):
            proc.stdin.write(json.dumps(obj, separators=(",", ":")) + "\n")
            proc.stdin.flush()

        def read_until_done(req_id):
            tokens = []
            while True:
                ev = json.loads(proc.stdout.readline())
                assert ev["id"] == req_id
                if ev["type"] == "token":
                    tokens.append(ev)
                elif ev["type"] == "done":
                    return tokens, ev
                else:
                    raise RuntimeError(f"unexpected stdio event: {ev}")

        req1_logits = output / "reset-req1.logits.bin"
        send({
            "id": "r1", "op": "generate", "reset": True,
            "tokens": [3], "max_new_tokens": 1,
            "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
            "stop_token_ids": [],
            "extensions": {"logits": {"path": str(req1_logits)}},
        })
        t1, d1 = read_until_done("r1")

        # Measure explicit reset from dirty position=1 -> 0.
        send({"id": "rst-explicit", "op": "reset"})
        r_exp = json.loads(proc.stdout.readline())
        assert r_exp["id"] == "rst-explicit" and r_exp["type"] == "ok" and r_exp["position"] == 0

        # Dirty session with token 4, then measure implicit reset: true on repeat token 3.
        req2_logits = output / "reset-req2.logits.bin"
        send({
            "id": "r2", "op": "generate", "reset": True,
            "tokens": [4], "max_new_tokens": 1,
            "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
            "stop_token_ids": [],
            "extensions": {"logits": {"path": str(req2_logits)}},
        })
        t2, d2 = read_until_done("r2")

        req3_logits = output / "reset-req3.logits.bin"
        send({
            "id": "r3", "op": "generate", "reset": True,
            "tokens": [3], "max_new_tokens": 1,
            "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
            "stop_token_ids": [],
            "extensions": {"logits": {"path": str(req3_logits)}},
        })
        t3, d3 = read_until_done("r3")

        send({"id": "bye", "op": "shutdown"})
        bye = json.loads(proc.stdout.readline())
        assert bye["type"] == "bye"
        rc = proc.wait(timeout=10)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    assert req1_logits.stat().st_size == logits_bytes
    assert req3_logits.stat().st_size == logits_bytes
    b1 = req1_logits.read_bytes()
    b3 = req3_logits.read_bytes()
    result = {
        "ready_load": ready["load"],
        "explicit_reset_seconds": r_exp["reset_seconds"],
        "implicit_reset_after_req2_seconds": d3["metrics"]["reset_seconds"],
        "req1_logits_sha256": digest(req1_logits),
        "req3_logits_sha256": digest(req3_logits),
        "req1_equals_ref": b1 == ref_logits_bytes,
        "req3_equals_ref": b3 == ref_logits_bytes,
        "req1_output_token": t1[0]["output_token_id"],
        "req2_output_token": t2[0]["output_token_id"],
        "req3_output_token": t3[0]["output_token_id"],
        "req3_done_metrics": d3["metrics"],
    }
    print(
        "DONE stdio-reset",
        f"explicit={result['explicit_reset_seconds']*1000:.3f}ms",
        f"implicit={result['implicit_reset_after_req2_seconds']*1000:.3f}ms",
        f"equal={result['req1_equals_ref'] and result['req3_equals_ref']}",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=58)
    args = parser.parse_args()

    locks = []
    for name in LOCKS:
        handle = open(name, "a")
        fcntl.flock(handle, fcntl.LOCK_EX)
        locks.append(handle)

    try:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)

        dirty = bool(capture(["git", "-C", str(ROOT), "status", "--porcelain"]))
        version = (ROOT / "VERSION").read_text().strip() + ("+dirty" if dirty else "")
        sha = capture(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
        names = capture(["git", "-C", str(ROOT), "ls-files", "-co", "--exclude-standard"]).splitlines()
        sources = {
            name: digest(ROOT / name)
            for name in sorted(set(names))
            if name.startswith(("src/", "include/", "cmake/"))
            or name in ("CMakeLists.txt", "bench/p0095_session_reset_init_bench.py", "docs/MODEL.md")
        }
        logits_bytes = expected_logits_bytes()
        manifest = {
            "plan": "P0095",
            "workers": args.workers,
            "cpus": CPUS,
            "version": version,
            "git_sha": sha,
            "dirty": dirty,
            "git_status": capture(["git", "-C", str(ROOT), "status", "--short"]),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "locks": list(LOCKS),
            "lock_pid": os.getpid(),
            "expected_logits_bytes": logits_bytes,
            "lscpu": capture(["lscpu"]),
            "allowed_cpus": sorted(os.sched_getaffinity(0)),
            "compiler": capture(["/usr/bin/c++", "--version"]),
            "runner": str(RUNNER),
            "runner_sha256": digest(RUNNER),
            "sources_sha256": sources,
            "checkpoint": str(CHECKPOINT),
            "checkpoint_config_sha256": digest(CHECKPOINT / "config.json"),
            "checkpoint_index_sha256": digest(CHECKPOINT / "model.safetensors.index.json"),
            "tables": str(TABLES),
            "tables_sha256": digest(TABLES),
            "abba_runs": [],
            "prefetch_runs": [],
            "status": "running",
        }
        save(output / "manifest.json", manifest)

        ref_bytes = None
        for label, init_par in (("off1", False), ("on1", True), ("on2", True), ("off2", False)):
            row, lp = run_oneshot(
                output, label, base_env(args.workers, init_parallel=init_par), logits_bytes
            )
            row["init_parallel"] = init_par
            manifest["abba_runs"].append(row)
            if ref_bytes is None:
                ref_bytes = lp.read_bytes()
            save(output / "manifest.json", manifest)

        abba_equal = all(
            (output / f"{r['label']}.logits.bin").read_bytes() == ref_bytes
            for r in manifest["abba_runs"]
        ) and all(r["steps"] == manifest["abba_runs"][0]["steps"] for r in manifest["abba_runs"][1:])
        off_med = statistics.median(
            r["session_init_seconds"] for r in manifest["abba_runs"] if not r["init_parallel"]
        )
        on_med = statistics.median(
            r["session_init_seconds"] for r in manifest["abba_runs"] if r["init_parallel"]
        )
        manifest["abba_summary"] = {
            "raw_logits_equal": abba_equal,
            "off_session_init_median": off_med,
            "on_session_init_median": on_med,
            "session_init_speedup": off_med / on_med,
            "off_load_median": statistics.median(
                r["load_seconds"] for r in manifest["abba_runs"] if not r["init_parallel"]
            ),
            "on_load_median": statistics.median(
                r["load_seconds"] for r in manifest["abba_runs"] if r["init_parallel"]
            ),
        }
        save(output / "manifest.json", manifest)

        manifest["stdio_reset"] = run_stdio_reset(output, args.workers, logits_bytes, ref_bytes)
        save(output / "manifest.json", manifest)

        for mode in ("off", "sequential", "willneed"):
            label = f"prefetch-{mode}"
            row, lp = run_oneshot(
                output, label,
                base_env(args.workers, init_parallel=True,
                         prefetch="0" if mode == "off" else mode),
                logits_bytes,
            )
            row["prefetch_mode"] = mode
            row["raw_logits_equal_ref"] = lp.read_bytes() == ref_bytes
            manifest["prefetch_runs"].append(row)
            save(output / "manifest.json", manifest)

        assert manifest["runner_sha256"] == digest(RUNNER)
        assert sources == {name: digest(ROOT / name) for name in sources}
        manifest["fingerprints_unchanged"] = True
        manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        passed = (
            abba_equal
            and manifest["abba_summary"]["session_init_speedup"] >= 3.0
            and manifest["stdio_reset"]["req1_equals_ref"]
            and manifest["stdio_reset"]["req3_equals_ref"]
            and manifest["stdio_reset"]["explicit_reset_seconds"] < 0.010
            and manifest["stdio_reset"]["implicit_reset_after_req2_seconds"] < 0.010
            and all(r["raw_logits_equal_ref"] for r in manifest["prefetch_runs"])
        )
        manifest["status"] = "passed" if passed else "failed"
        save(output / "manifest.json", manifest)
        return 0 if passed else 1
    finally:
        for handle in reversed(locks):
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
