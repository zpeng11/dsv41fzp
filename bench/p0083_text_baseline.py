#!/usr/bin/env python3
"""P0083/P0084/P0085 fixed-text CPU comparison and P0085 profile run."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_LOCK = Path("/tmp/dsv41fzp-benchmark.lock")
FIXED_P0085_ENVIRONMENT = {
    "DF_EXPERT_ROW_PARALLEL": "1",
    "DF_EXPERT_ROW_WORKERS": "3",
    "DF_EXPERT_PRODUCT_LOOKUP": "1",
    "DF_MODEL_PROFILE": "0",
}
P0085_TEXT = "Hello world"
P0085_CAPACITY = 4
P0085_GENERATE = 3
P0085_STEPS = 4
SOURCE_SUFFIXES = frozenset((".c", ".cc", ".cpp", ".cxx",
                              ".h", ".hh", ".hpp", ".hxx", ".inc"))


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


def is_production_source(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        return False
    if name.startswith(("build/", "scratch/", "third_party/", "bench/results/",
                        "bench/prompts/", "data/", "deploy/", "docs/", "ref/",
                        "serve/", "tests/")):
        return False
    if name in ("CMakeLists.txt", "CMakePresets.json"):
        return True
    if path.name == "CMakeLists.txt":
        return True
    if name.startswith("cmake/") and path.suffix == ".cmake":
        return True
    if name.startswith(("src/", "include/")):
        return path.suffix in SOURCE_SUFFIXES
    if name.startswith("tools/"):
        return path.suffix == ".py"
    if name.startswith("bench/"):
        return path.suffix in (".py", ".sh")
    return False


def production_sources():
    names = set()
    for extra in ([], ["--others", "--exclude-standard"]):
        listing = capture(["git", "-C", str(ROOT), "ls-files", "-z", *extra])
        names.update(name for name in listing.split("\0") if name)
    return {name: digest(ROOT / name) for name in sorted(names)
            if is_production_source(name)}


def run_environment(base, overrides, scrub):
    """Inherit the caller's environment; P0085 runs start from fixed DF_ controls."""
    env = {name: value for name, value in base.items()
           if not (scrub and name.startswith("DF_"))}
    env.update(overrides)
    return env


def validate_p0085_metrics(metrics, profile):
    """Require complete four-step attribution or unprofiled benchmark timings."""
    def seconds(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    steps = metrics["steps"]
    if metrics["schema"] != "df_model_run.metrics/1" or len(steps) != P0085_STEPS:
        raise ValueError("metrics schema or step count differs")
    required = {(layer, component) for layer in range(40) for component in (
        "routed_experts", "shared_expert", "attention_projection", "attention_body", "mhc")}
    required.add((-1, "head"))
    for position, step in enumerate(steps, 1):
        if step["position"] != position or step["phase"] != (
                "prompt" if position <= 2 else "generation"):
            raise ValueError("metrics position or phase differs")
        if not all(seconds(step[key]) for key in (
                "lookup_seconds", "model_seconds", "output_seconds")):
            raise ValueError("invalid step timing")
        if not profile:
            if "components" in step:
                raise ValueError("hotspot timing must disable component profiling")
            continue
        seen, total = set(), 0.0
        for entry in step["components"]:
            layer, component = entry["layer"], entry["component"]
            if (type(layer) is not int or not -1 <= layer < 40 or
                    not isinstance(component, str) or (layer, component) in seen or
                    type(entry["calls"]) is not int or entry["calls"] <= 0 or
                    not seconds(entry["seconds"])):
                raise ValueError("invalid component metric")
            if layer >= 0 and component == "attention_projection" and entry["calls"] != 2:
                raise ValueError("input/output projection coverage differs")
            seen.add((layer, component))
            total += entry["seconds"]
        if not required <= seen or total > step["model_seconds"] + 1e-6:
            raise ValueError("incomplete or overlapping component attribution")
    model = metrics["summary"]["model_seconds"]
    if not seconds(model) or not math.isclose(
            model, sum(step["model_seconds"] for step in steps), abs_tol=1e-6):
        raise ValueError("model summary differs from step timings")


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
    parser.add_argument("--comparison",
                        choices=("row", "product-lookup", "hotspot", "profile"),
                        default="row",
                        help="P0083 row dispatch, P0084 lookup, P0085 switch or profile")
    parser.add_argument("--optimization-env",
                        help="P0085 DF_... switch toggled off/on by --comparison hotspot")
    parser.add_argument("--text", default="Hello world")
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--generate", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.workers <= 256:
        parser.error("--workers must be in [1,256]")
    hotspot = args.comparison == "hotspot"
    p0085 = hotspot or args.comparison == "profile"
    if p0085 and args.workers != 3:
        parser.error(f"--comparison {args.comparison} requires --workers 3")
    if p0085 and (args.text, args.capacity, args.generate) != (
            P0085_TEXT, P0085_CAPACITY, P0085_GENERATE):
        parser.error(f"--comparison {args.comparison} requires "
                     f"--text {P0085_TEXT!r} --capacity {P0085_CAPACITY} "
                     f"--generate {P0085_GENERATE}")
    if hotspot:
        if args.optimization_env is None:
            parser.error("--comparison hotspot requires --optimization-env")
        if not re.fullmatch(r"DF_[A-Z0-9_]+", args.optimization_env):
            parser.error("--optimization-env must name a DF_... environment variable")
        if args.optimization_env in FIXED_P0085_ENVIRONMENT:
            parser.error("--optimization-env must be the new switch, not a fixed one")
    elif args.optimization_env is not None:
        parser.error("--optimization-env requires --comparison hotspot")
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
    lock_info = {"path": str(BENCHMARK_LOCK), "mode": "external"}
    if p0085:
        lock_stream = BENCHMARK_LOCK.open("a")
        print("waiting for benchmark lock", flush=True)
        fcntl.flock(lock_stream, fcntl.LOCK_EX)
        lock_info.update(mode="acquired", holder=os.getpid())
        print("benchmark lock acquired", flush=True)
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
    if hotspot:
        plan_id = "P0085"
        plans = []
        for label, mode, pair in (("off1", "off", "AB"), ("on1", "on", "AB"),
                                  ("on2", "on", "BA"), ("off2", "off", "BA")):
            mode_environment = dict(FIXED_P0085_ENVIRONMENT)
            mode_environment[args.optimization_env] = "1" if mode == "on" else "0"
            plans.append({"label": label, "mode": mode, "pair": pair,
                          "environment": mode_environment})
    elif args.comparison == "profile":
        plan_id = "P0085"
        mode_environment = dict(FIXED_P0085_ENVIRONMENT)
        mode_environment["DF_MODEL_PROFILE"] = "1"
        plans = [{"label": "profile", "mode": "profile", "pair": None,
                  "environment": mode_environment}]
    else:
        lookup_comparison = args.comparison == "product-lookup"
        plan_id = "P0084" if lookup_comparison else "P0083"
        modes = ("scalar", "lookup") if lookup_comparison else ("serial", "parallel")
        environments = {
            mode: {"DF_EXPERT_ROW_PARALLEL":
                   "1" if lookup_comparison or mode == "parallel" else "0",
                   "DF_EXPERT_ROW_WORKERS": str(args.workers),
                   "DF_EXPERT_PRODUCT_LOOKUP": "1" if mode == "lookup" else "0"}
            for mode in modes}
        plans = [{"label": mode, "mode": mode, "pair": None,
                  "environment": environments[mode]} for mode in modes]
    if hotspot:
        cache_policy = ("Fresh process per run; shared filesystem/page cache uncontrolled; "
                        "no cache eviction or warmup. Run order off, on, on, off (AB/BA); "
                        "DF_MODEL_PROFILE=0 disables breakdown timing.")
    elif args.comparison == "profile":
        cache_policy = ("Single fresh process; shared filesystem/page cache uncontrolled; "
                        "no cache eviction or warmup. DF_MODEL_PROFILE=1 records per-step "
                        "breakdown; no comparison is made.")
    else:
        cache_policy = ("Fresh process per mode; shared filesystem/page cache uncontrolled; "
                        f"no cache eviction or warmup. {plans[0]['mode']} precedes "
                        f"{plans[1]['mode']}.")
    manifest = {
        "plan": plan_id,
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
        "mode_environment": {plan["label"]: plan["environment"] for plan in plans},
        "inherited_df_environment": {name: value for name, value in os.environ.items()
                                     if name.startswith("DF_")},
        "run_order": [plan["mode"] for plan in plans],
        "run_labels": [plan["label"] for plan in plans],
        "sources_sha256": production_sources(),
        "text": args.text, "capacity": args.capacity, "generate": args.generate,
        "cache_policy": cache_policy,
        "oracle": "No reference computation in timed runs.",
        "lock": lock_info,
        "before": environment(), "runs": [],
    }
    if hotspot:
        manifest["optimization_env"] = args.optimization_env
        manifest["timing_policy"] = {
            "profile": "DF_MODEL_PROFILE=0 disables breakdown timing",
            "warmup": "none", "page_cache": "shared, uncontrolled, not evicted",
            "process": "fresh process per run",
            "run_order": [plan["mode"] for plan in plans],
        }
    elif args.comparison == "profile":
        manifest["timing_policy"] = {
            "profile": "DF_MODEL_PROFILE=1 records per-step breakdown",
            "warmup": "none", "page_cache": "shared, uncontrolled, not evicted",
            "process": "fresh process", "comparison": "none",
        }
    write_json(args.output / "input.json", manifest)
    outputs = []
    for plan in plans:
        label = plan["label"]
        command = ["taskset", "-c", args.cpus, sys.executable,
                   str(ROOT / "tools/text_generate.py"),
                   "--runner", str(args.runner), "--checkpoint", str(args.checkpoint),
                   "--engram-tables", str(args.engram_tables),
                   "--tokenizer", str(args.tokenizer), f"--text={args.text}",
                   "--capacity", str(args.capacity), "--generate", str(args.generate),
                   "--metrics", str(args.output / f"{label}.metrics.json"),
                   "--logits", str(args.output / f"{label}.logits.bin")]
        env = run_environment(os.environ, plan["environment"], p0085)
        before = environment()
        start = time.perf_counter()
        with (args.output / f"{label}.json").open("x") as stdout, \
                (args.output / f"{label}.stderr").open("x") as stderr:
            result = subprocess.run(command, env=env, stdout=stdout, stderr=stderr)
        run = {"label": label, "mode": plan["mode"], "pair": plan["pair"],
               "command": command, "returncode": result.returncode,
               "wall_seconds": time.perf_counter() - start,
               "df_environment": {name: value for name, value in env.items()
                                 if name.startswith("DF_")},
               "before": before, "after": environment()}
        manifest["runs"].append(run)
        if result.returncode:
            write_json(args.output / f"{label}.run.json", run)
            manifest["status"] = "run-failed"
            manifest["failures"] = [f"run-failed:{label}"]
            write_json(args.output / "failed.json", manifest)
            write_json(args.output / "manifest.json", manifest)
            return result.returncode
        try:
            output = json.loads((args.output / f"{label}.json").read_text())
            run["metrics"] = json.loads((args.output / f"{label}.metrics.json").read_text())
            run["logits_sha256"] = digest(args.output / f"{label}.logits.bin")
            if p0085:
                validate_p0085_metrics(run["metrics"], args.comparison == "profile")
                if len(output["prompt_token_ids"]) != 2 or len(output["steps"]) != P0085_STEPS:
                    raise ValueError("text run must consume two prompt and two feedback steps")
            outputs.append(output)
        except (OSError, ValueError, KeyError, TypeError) as error:
            run["error"] = str(error)
            write_json(args.output / f"{label}.run.json", run)
            manifest["status"] = "invalid-output"
            manifest["failures"] = [f"invalid-output:{label}:{error}"]
            write_json(args.output / "failed.json", manifest)
            write_json(args.output / "manifest.json", manifest)
            return 1
        write_json(args.output / f"{label}.run.json", run)
        print(f"{label} ({plan['mode']}): {run['wall_seconds']:.3f} s", flush=True)
    if len(outputs) > 1:
        manifest["matching_tokens"] = all(
            outputs[0][key] == output[key]
            for output in outputs[1:]
            for key in ("prompt_token_ids", "generated_token_ids",
                        "generated_text", "steps"))
        manifest["matching_logits"] = len(
            {run["logits_sha256"] for run in manifest["runs"]}) == 1
    else:
        manifest["matching_tokens"] = None
        manifest["matching_logits"] = None
    manifest["after"] = environment()
    failures = []
    if manifest["matching_tokens"] is False or manifest["matching_logits"] is False:
        failures.append("output-mismatch")
    if p0085 and any(len(output["steps"]) != P0085_STEPS for output in outputs):
        failures.append("step-count-mismatch")
    if hotspot:
        timing = {}
        for mode in ("off", "on"):
            runs = [run for run in manifest["runs"] if run["mode"] == mode]
            wall = [run["wall_seconds"] for run in runs]
            model = [run["metrics"]["summary"]["model_seconds"] for run in runs]
            timing[mode] = {
                "wall_seconds": wall,
                "wall_seconds_median": statistics.median(wall),
                "model_seconds": model,
                "model_seconds_median": statistics.median(model),
            }
        timing["on_below_off_wall"] = (timing["on"]["wall_seconds_median"] <
                                       timing["off"]["wall_seconds_median"])
        timing["on_below_off_model"] = (timing["on"]["model_seconds_median"] <
                                        timing["off"]["model_seconds_median"])
        timing["passed"] = (timing["on_below_off_wall"] and
                            timing["on_below_off_model"])
        manifest["timing"] = timing
        if not timing["passed"]:
            failures.append("timing-regression")
    manifest["failures"] = failures
    manifest["status"] = "passed" if not failures else "failed"
    write_json(args.output / "manifest.json", manifest)
    if failures:
        print(f"{args.comparison} comparison failed: {', '.join(failures)}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
