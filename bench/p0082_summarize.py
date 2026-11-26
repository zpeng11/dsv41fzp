#!/usr/bin/env python3
"""Summarize P0082 row-parallel bench runs into results.md / results.json."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SHAPE_LABELS = {
    (32, 32): "small-32",
    (128, 128): "medium-128",
    (512, 512): "medium-512",
    (5120, 2304): "model-5120x2304",
}
WORKERS = (0, 2, 4, 8)


def sh(*args, cwd=None):
    try:
        return subprocess.check_output(args, text=True, cwd=cwd, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unavailable"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_runs(runs_dir):
    processes = []
    records = []
    for path in sorted(Path(runs_dir).glob("*.json")):
        with open(path, encoding="utf-8") as handle:
            process = json.load(handle)
        processes.append(process)
        for cell in process["cells"]:
            record = dict(cell)
            for field in (
                "d", "h", "path", "version", "compiled_git_sha", "compiled_dirty",
                "runtime_git_sha", "runtime_dirty", "version_matches", "seed",
                "route_weight_bits", "warmup", "rounds", "process_wall_s",
            ):
                record[field] = process[field]
            records.append(record)
    if not records:
        sys.exit("no run JSON found")
    return processes, records


def key(run):
    return (run["d"], run["h"], run["path"], run["workers"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--source-dir", required=True)
    args = parser.parse_args()

    processes, runs = load_runs(args.runs)
    by_key = {key(run): run for run in runs}
    runs_dir = Path(args.runs)

    # Byte-for-byte comparisons per shape/path against the serial run.
    comparisons = []
    for (d, h, path, workers), run in sorted(by_key.items()):
        if workers == 0:
            continue
        base = by_key.get((d, h, path, 0))
        label = f"{SHAPE_LABELS.get((d, h), f'{d}x{h}')}_{path}"
        ref_file = runs_dir / f"out_{label}_w0.bin"
        cur_file = runs_dir / f"out_{label}_w{workers}.bin"
        same = ref_file.read_bytes() == cur_file.read_bytes()
        comparisons.append(
            {
                "d": d, "h": h, "path": path, "workers": workers,
                "bitwise_equal_to_serial": same,
                "serial_hash": base["out_fnv1a64"],
                "hash": run["out_fnv1a64"],
            }
        )
        if not same:
            sys.exit(f"bitwise mismatch: {label} workers={workers}")

    # The public and construction-bound entries must agree bit-for-bit.
    cross_path = []
    for (d, h, path, workers) in sorted(by_key):
        if path != "normal":
            continue
        label = SHAPE_LABELS.get((d, h), f"{d}x{h}")
        bound = by_key.get((d, h, "bound", workers))
        if bound is None:
            continue
        normal_file = runs_dir / f"out_{label}_normal_w{workers}.bin"
        bound_file = runs_dir / f"out_{label}_bound_w{workers}.bin"
        same = normal_file.read_bytes() == bound_file.read_bytes()
        cross_path.append({"d": d, "h": h, "workers": workers, "paths_bitwise_equal": same})
        if not same:
            sys.exit(f"normal/bound mismatch: {label} workers={workers}")

    version = runs[0]["version"]
    git_sha = runs[0]["compiled_git_sha"]
    dirty = runs[0]["compiled_dirty"]
    runtime_matches = all(run["version_matches"] for run in runs)
    if not runtime_matches:
        sys.exit("compiled version metadata does not match the work tree at run time")

    lscpu = sh("lscpu")
    cpu_model = next((line.split(":", 1)[1].strip() for line in lscpu.splitlines()
                      if line.startswith("Model name")), "unknown")
    lib = os.environ.get("P0082_META_LIB", "unknown")
    meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine_version": version,
        "git_sha": git_sha,
        "dirty": bool(dirty),
        "git_status": sh("git", "-C", args.source_dir, "status", "--porcelain", "--untracked-files=normal"),
        "build_dir": os.environ.get("P0082_META_BUILD_DIR", "unknown"),
        "library": lib,
        "library_sha256": sha256(lib) if os.path.exists(lib) else "unknown",
        "compile_command": os.environ.get("P0082_META_COMPILE", "unknown"),
        "compiler": sh("g++", "--version").splitlines()[0] if sh("g++", "--version") != "unavailable" else "unknown",
        "host": platform.node(),
        "kernel": platform.release(),
        "cpu_model": cpu_model,
        "affinity_masks": os.environ.get("P0082_META_MASKS", "unknown"),
        "model_rounds": os.environ.get("P0082_META_MODEL_ROUNDS", "auto"),
        "loadavg_before": os.environ.get("P0082_META_LOAD_BEFORE", "unknown"),
        "loadavg_after": os.environ.get("P0082_META_LOAD_AFTER", "unknown"),
        "uptime_before": os.environ.get("P0082_META_UP_BEFORE", "unknown"),
        "uptime_after": os.environ.get("P0082_META_UP_AFTER", "unknown"),
        "lscpu": lscpu,
    }

    # Per-cell speedup against the serial cell of the same shape/path.
    summary = []
    for (d, h, path, workers), run in sorted(by_key.items()):
        serial = by_key[(d, h, path, 0)]["median_ns"]
        summary.append(
            {
                "d": d, "h": h, "path": path, "workers": workers,
                "mode": run["mode"], "rounds": run["rounds"], "warmup": run["warmup"],
                "median_ns": run["median_ns"], "min_ns": run["min_ns"],
                "p10_ns": run["p10_ns"], "p90_ns": run["p90_ns"],
                "mean_ns": run["mean_ns"], "max_ns": run["max_ns"],
                "speedup_vs_serial": serial / run["median_ns"],
                "cpu_ratio": run["cpu_ratio"], "cpu_s": run["cpu_s"], "wall_s": run["wall_s"],
                "out_fnv1a64": run["out_fnv1a64"],
            }
        )

    payload = {
        "version": version,
        "git_sha": git_sha,
        "dirty": bool(dirty),
        "meta": meta,
        "shapes": [
            {"d": d, "h": h, "w1_w3_rows_k": [h, d], "w2_rows_k": [d, h]}
            for (d, h) in sorted({(r["d"], r["h"]) for r in runs})
        ],
        "runs": sorted(runs, key=key),
        "processes": processes,
        "summary": summary,
        "comparisons": comparisons,
        "cross_path_comparisons": cross_path,
    }

    result = Path(args.result)
    result.mkdir(parents=True, exist_ok=True)
    with open(result / "results.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    lines = []
    lines.append("# P0082 CPU FP4 专家行并行测量")
    lines.append("")
    lines.append(f"日期：2026-11-26。生成时间（UTC）：{meta['generated_utc']}。")
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    worst = min(s["speedup_vs_serial"] for s in summary if s["workers"] >= 2)
    parallel_cpu = [s["cpu_ratio"] for s in summary if s["workers"] >= 2]
    lines.append(
        f"所有并行配置的输出与同路径串行逐字节一致（{len(comparisons)} 组），"
        f"普通与 construction-bound 入口在相同配置下也逐字节一致（{len(cross_path)} 组）。"
        f"加速比定义为串行中位耗时 ÷ 本配置中位耗时；在本机当前负载下为 "
        f"{worst:.2f}×～{max(s['speedup_vs_serial'] for s in summary if s['workers'] >= 2):.2f}×，"
        "其中 <1× 表示并行更慢。小 shape 由线程创建/回收主导，为净减速。"
        "同轮并行配置的 CPU/墙钟比为 "
        f"{min(parallel_cpu):.2f}–{max(parallel_cpu):.2f}，只描述本轮测量期间进程实际获得的 CPU 时间；"
        "这些加速比仅代表本轮负载条件，不能推断空闲机器上的加速。具体数值见下表，不预设加速。"
    )
    lines.append("")
    lines.append("## 环境与版本")
    lines.append("")
    lines.append(f"- 引擎：`{version}`，`git_sha={git_sha}`，`dirty={int(dirty)}`（行并行实现未提交）。`version_matches` 只比较编译期与运行期的 HEAD 和 dirty 状态，不是完整源码内容指纹。")
    lines.append(f"- 构建库：`{lib}`，sha256 `{meta['library_sha256']}`。")
    lines.append(f"- 编译器：{meta['compiler']}。编译命令：")
    lines.append("")
    lines.append("```bash")
    lines.append(meta["compile_command"])
    lines.append("```")
    lines.append("")
    lines.append(f"- 主机：{meta['host']}，内核 {meta['kernel']}。")
    lines.append(f"- CPU：{cpu_model}；2 sockets × 29 cores，SMT 2，2 NUMA nodes（ENV-A）。")
    lines.append(f"- 亲和：`{meta['affinity_masks']}`（socket 0 的物理核 10–17，避开 SMT 兄弟核与 socket 1）。")
    lines.append(f"- 后台负载：loadavg 测量前 `{meta['loadavg_before']}`，测量后 `{meta['loadavg_after']}`；同机有 Release/Debug 全量 CTest 与真实长测运行。本进程的 8 个核与 Release CTest 的 CPU 集重叠，绝对耗时被背景负载抬高；交错测量只保证同轮配置间的相对比较。")
    lines.append("")
    lines.append("## 输入与方法")
    lines.append("")
    lines.append("- 形状：`(D, H)` 为 32×32、128×128、512×512 以及 MODEL 真实代表 5120×2304（hidden 5120、moe_intermediate 2304，见 [MODEL §1](../../../docs/MODEL.md#1-概览) 与 [MODEL §3.5](../../../docs/MODEL.md#35-路由srccore)）。每专家调用依次执行 W1 `H×D`、W3 `H×D`、SwiGLU、W2 `D×H` 的 FP4 投影，三矩阵都由行分发覆盖。")
    lines.append("- 输入：固定种子 `20261126` 的 `std::mt19937_64`；BF16 激活在 [-1,1) 均匀取值后 RNE；E2M1 权重字节与 E8M0 scale（码 120–127）同种子生成。route weight = 1.0f。")
    lines.append("- 路径：`normal` = 公共 `df::quant::expert(..., route_weight_bits, ...)`（每次调用校验）；`bound` = `df::quant::detail::run_expert(...)`（construction-bound，跳过固定参数校验）。两者共享 `src/quant/expert.cpp` 的行分发。")
    lines.append("- 配置：开关关闭（serial）；`DF_EXPERT_ROW_PARALLEL=1` 且 `DF_EXPERT_ROW_WORKERS=2/4/8`（worker 数含调用线程）。")
    lines.append("- 计时：每个 `(shape, path)` 独立进程，`taskset` 绑定同一组 8 个物理核；2 次 warmup 后按轮交错测量 serial/2/4/8（每轮轮换起始配置），总目标约 0.75 s，轮数夹在 7–2000，取每配置单次调用耗时中位数；在同轮内用 `CLOCK_PROCESS_CPUTIME_ID` 记录进程 CPU 时间/墙钟比。交错使背景负载漂移对四个配置近似同等影响。")
    if meta["model_rounds"] != "auto":
        lines.append(f"- MODEL 真实形状固定 `--rounds {meta['model_rounds']}`（单次串行约 0.9 s，自动轮数下限过低），其余形状仍自动。")
    lines.append("- 正确性：每个单元写原始 BF16 输出，脚本对同 shape/路径的串行与并行做逐字节比较，并比较普通与 bound 路径。")
    lines.append("")
    lines.append("## 结果")
    lines.append("")

    for (d, h) in sorted({(r["d"], r["h"]) for r in runs}):
        label = SHAPE_LABELS.get((d, h), f"{d}x{h}")
        lines.append(f"### {label}（D={d}, H={h}；W1/W3 {h}×{d}，W2 {d}×{h}）")
        lines.append("")
        for path in ("normal", "bound"):
            lines.append(f"**{path}**")
            lines.append("")
            lines.append("| workers | 中位 ms | 最小 ms | p10 ms | p90 ms | 加速比（串行/本配置） | CPU/墙钟 | rounds |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for workers in WORKERS:
                cell = by_key.get((d, h, path, workers))
                if cell is None:
                    continue
                serial = by_key[(d, h, path, 0)]["median_ns"]
                lines.append(
                    f"| {workers if workers else 'serial'} | {cell['median_ns']/1e6:.4f} | "
                    f"{cell['min_ns']/1e6:.4f} | {cell['p10_ns']/1e6:.4f} | {cell['p90_ns']/1e6:.4f} | "
                    f"{serial/cell['median_ns']:.2f}× | {cell['cpu_ratio']:.2f} | {cell['rounds']} |"
                )
            lines.append("")

    lines.append("## 逐位比较")
    lines.append("")
    lines.append(f"- 并行 vs 同路径串行：{len(comparisons)}/{len(comparisons)} 组逐字节一致。")
    lines.append(f"- normal vs bound：{len(cross_path)}/{len(cross_path)} 组逐字节一致。")
    lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("```bash")
    lines.append(f"cd {args.source_dir}")
    lines.append("cmake --preset cpu-release")
    lines.append("cmake --build --preset cpu-release --target df_quant")
    if meta["model_rounds"] != "auto":
        lines.append(f"P0082_MODEL_ROUNDS={meta['model_rounds']} bash bench/run_p0082_row_parallel_bench.sh")
    else:
        lines.append("bash bench/run_p0082_row_parallel_bench.sh")
    lines.append("```")
    lines.append("")
    lines.append("脚本默认使用本仓库 `build/cpu-release/`，拒绝缺失或早于 `src/quant/expert.cpp` 的库；它只编译 bench TU，不构建生产库。二进制与原始输出写在 `scratch/p0082-bench/`（不入 git），本目录只保留 `README.md` / `results.json`。")
    lines.append("")
    lines.append("## 限制")
    lines.append("")
    lines.append("- 每个 `(shape, path)` 只跑一条交错序列，未跨进程重复；轮内交错抵消负载漂移，但不消除单核被抢占造成的绝对偏差。")
    lines.append("- 只测 socket 0 的 8 个物理核，不代表双路或 NUMA 远端放置。")
    lines.append("- 专家调用包含激活量化与 SwiGLU，行分发只覆盖三个矩阵投影；数值不是内核级加速上限。")
    lines.append("")
    (result / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {result / 'README.md'} and {result / 'results.json'}")


if __name__ == "__main__":
    main()
