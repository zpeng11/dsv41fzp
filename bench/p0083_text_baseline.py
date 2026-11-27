#!/usr/bin/env python3
"""P0083/P0084 fixed-text CPU comparison of row dispatch or product lookup."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def capture(command):
    return subprocess.check_output(command, text=True).strip()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def environment():
    return {
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "loadavg": Path("/proc/loadavg").read_text().strip(),
        "meminfo": Path("/proc/meminfo").read_text(),
        "processes": capture(["ps", "-eo", "pid,comm,pcpu,pmem", "--sort=-pcpu"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True,
                        help="Release build directory for freshness and version checks")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--engram-tables", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="new directory for raw results and manifest")
    parser.add_argument("--cpus", default="0,2,4")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--comparison", choices=("row", "product-lookup"), default="row",
                        help="P0083 row dispatch or P0084 lookup at fixed row workers")
    parser.add_argument("--text", default="Hello world")
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--generate", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.workers <= 256:
        parser.error("--workers must be in [1,256]")
    args.output = args.output.resolve()
    args.runner = args.runner.resolve(strict=True)
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.engram_tables = args.engram_tables.resolve(strict=True)
    args.tokenizer = args.tokenizer.resolve(strict=True)
    args.build_dir = args.build_dir.resolve(strict=True)
    cache = (args.build_dir / "CMakeCache.txt").read_text()
    cache_values = dict(re.findall(r"^([A-Za-z_][A-Za-z_0-9]*):[^=\n]*=(.*)$", cache, re.M))
    if (cache_values.get("CMAKE_BUILD_TYPE") != "Release" or
            Path(cache_values.get("CMAKE_HOME_DIRECTORY", "")).resolve() != ROOT):
        parser.error("--build-dir must be this worktree's Release build")
    if args.runner != args.build_dir / "src/program/df_model_run":
        parser.error("--runner must be df_model_run in --build-dir")
    subprocess.run(["cmake", "--build", str(args.build_dir), "--target",
                    "df_version_info", "df_model_run", "-j", "4"], check=True)
    args.output.mkdir(parents=True, exist_ok=False)
    status = capture(["git", "-C", str(ROOT), "status", "--porcelain",
                      "--untracked-files=normal"])
    version = (ROOT / "VERSION").read_text().strip()
    sha = capture(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    build_version = (args.build_dir / "generated/df/version_info.h").read_text()
    expected = {"DF_VERSION_BASE": f'"{version}"', "DF_GIT_SHA": f'"{sha}"',
                "DF_GIT_DIRTY": str(int(bool(status)))}
    for key, value in expected.items():
        if not re.search(rf"^#define {key} {re.escape(value)}$", build_version, re.M):
            parser.error(f"build/runtime metadata mismatch: {key}")
    lookup_comparison = args.comparison == "product-lookup"
    modes = ("scalar", "lookup") if lookup_comparison else ("serial", "parallel")
    mode_environment = {
        mode: {"DF_EXPERT_ROW_PARALLEL": "1" if lookup_comparison or mode == "parallel" else "0",
               "DF_EXPERT_ROW_WORKERS": str(args.workers),
               "DF_EXPERT_PRODUCT_LOOKUP": "1" if mode == "lookup" else "0"}
        for mode in modes
    }
    manifest = {
        "plan": "P0084" if lookup_comparison else "P0083",
        "comparison": args.comparison, "version": version + ("+dirty" if status else ""),
        "git_sha": sha, "build_dir": str(args.build_dir),
        "build_version": build_version,
        "dirty": bool(status), "git_status": status,
        "platform": platform.platform(), "python": sys.version,
        "lscpu": capture(["lscpu"]),
        "cpu_topology": capture(["lscpu", "-p=CPU,CORE,SOCKET,NODE"]),
        "affinity": args.cpus, "workers": args.workers,
        "checkpoint": str(args.checkpoint),
        "checkpoint_index_sha256": digest(args.checkpoint / "model.safetensors.index.json"),
        "tokenizer": str(args.tokenizer), "tokenizer_sha256": digest(args.tokenizer),
        "engram_tables": str(args.engram_tables),
        "engram_tables_sha256": digest(args.engram_tables),
        "runner": str(args.runner), "runner_sha256": digest(args.runner),
        "compiler_path": cache_values["CMAKE_CXX_COMPILER"],
        "compiler": capture([cache_values["CMAKE_CXX_COMPILER"], "--version"]),
        "cmake": capture(["cmake", "--version"]),
        "mode_environment": mode_environment,
        "sources_sha256": {name: digest(ROOT / name) for name in (
            "tools/text_generate.py", "tools/text_codec.py",
            "src/program/model_runner.cpp", "src/quant/expert.cpp", "src/quant/compute.cpp",
            "bench/p0083_text_baseline.py")},
        "text": args.text, "capacity": args.capacity, "generate": args.generate,
        "cache_policy": "Fresh process per mode; shared filesystem/page cache uncontrolled; "
                        f"no cache eviction or warmup. {modes[0]} precedes {modes[1]}.",
        "oracle": "No reference computation in timed runs.",
        "before": environment(), "runs": [],
    }
    write_json(args.output / "input.json", manifest)
    outputs = []
    for mode in modes:
        command = ["taskset", "-c", args.cpus, sys.executable,
                   str(ROOT / "tools/text_generate.py"),
                   "--runner", str(args.runner), "--checkpoint", str(args.checkpoint),
                   "--engram-tables", str(args.engram_tables),
                   "--tokenizer", str(args.tokenizer), f"--text={args.text}",
                   "--capacity", str(args.capacity), "--generate", str(args.generate),
                   "--metrics", str(args.output / f"{mode}.metrics.json"),
                   "--logits", str(args.output / f"{mode}.logits.bin")]
        env = os.environ.copy()
        env.update(mode_environment[mode])
        before = environment()
        start = time.perf_counter()
        with (args.output / f"{mode}.json").open("x") as stdout, \
                (args.output / f"{mode}.stderr").open("x") as stderr:
            result = subprocess.run(command, env=env, stdout=stdout, stderr=stderr)
        run = {"mode": mode, "command": command, "returncode": result.returncode,
               "wall_seconds": time.perf_counter() - start,
               "before": before, "after": environment()}
        manifest["runs"].append(run)
        if result.returncode:
            write_json(args.output / f"{mode}.run.json", run)
            write_json(args.output / "failed.json", manifest)
            return result.returncode
        outputs.append(json.loads((args.output / f"{mode}.json").read_text()))
        run["metrics"] = json.loads((args.output / f"{mode}.metrics.json").read_text())
        run["logits_sha256"] = digest(args.output / f"{mode}.logits.bin")
        write_json(args.output / f"{mode}.run.json", run)
        print(f"{mode}: {run['wall_seconds']:.3f} s", flush=True)
    manifest["matching_tokens"] = all(
        outputs[0][key] == outputs[1][key]
        for key in ("prompt_token_ids", "generated_token_ids", "generated_text", "steps"))
    manifest["matching_logits"] = (manifest["runs"][0]["logits_sha256"] ==
                                   manifest["runs"][1]["logits_sha256"])
    manifest["after"] = environment()
    write_json(args.output / "manifest.json", manifest)
    if not manifest["matching_tokens"] or not manifest["matching_logits"]:
        print(f"{args.comparison} modes produced different outputs", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
