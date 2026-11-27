#!/usr/bin/env bash
# P0084 FP4 expert product-lookup measurement driver.
#
# Compiles bench/p0084_product_lookup_bench.cpp against a freshly rebuilt Release
# df_quant library and runs it in two modes with taskset pinning:
#   warm  one fresh process per (shape, row-worker): warms all four cells
#         {normal, bound} x lookup {0, 1}, measures them interleaved, and compares
#         the whole BF16 output and all seven workspace slices bitwise in-process.
#   cold  one fresh process per (shape, row-worker, entry, lookup) whose single
#         timed call is the process's first expert call (baseline lookup=0 is
#         therefore measured on its own process, never after a lookup run). This is
#         first-use latency within a process, not a hardware-cold-cache claim.
# After the runs, every cell dump is compared bitwise: warm cells across worker
# settings, and each cold cell against the same-shape warm cell (or the cold
# normal lookup=0 dump when warm was skipped). Any mismatch exits non-zero.
# Raw JSON, dumps and the environment snapshot go to a fresh
# scratch/p0084-bench-<UTC>/ directory; nothing is written to bench/results.
#
# Usage:
#   P0084_WORKERS="1 2 4" P0084_MODEL_ROUNDS=7 bash bench/run_p0084_product_lookup_bench.sh
#   P0084_MODES="warm" bash bench/run_p0084_product_lookup_bench.sh   # warm only
#
# Env knobs: P0084_BUILD_DIR, P0084_SCRATCH, P0084_MODES, P0084_WORKERS, P0084_WARMUP,
#            P0084_MODEL_ROUNDS, P0084_CPUS, P0084_SHAPES, CXX, GIT.
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
BUILD=${P0084_BUILD_DIR:-$ROOT/build/cpu-release}
LIB=$BUILD/src/quant/libdf_quant.a
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
SCRATCH=${P0084_SCRATCH:-$ROOT/scratch/p0084-bench-$STAMP}
RUNS=$SCRATCH/runs
GEN=$SCRATCH/generated
BIN=$SCRATCH/p0084_bench
CXX=${CXX:-g++}
GIT=${GIT:-$(command -v git)}
MODES=${P0084_MODES:-"warm cold"}
WORKERS=${P0084_WORKERS:-1}
WARMUP=${P0084_WARMUP:-2}
# Physical cores 10..17 of socket 0: SMT siblings (odd ids) and socket 1 stay out.
CPUS=${P0084_CPUS:-20,22,24,26,28,30,32,34}
SHAPES=${P0084_SHAPES:-"small-32 32 32|medium-128 128 128|medium-512 512 512|model-5120x2304 5120 2304"}

# The Release library is rebuilt from the current tree before any evidence is
# collected: an mtime comparison cannot prove the archive matches src/, and the
# build directory could be a Debug tree or belong to another source checkout.
CACHE=$BUILD/CMakeCache.txt
if [[ ! -f $CACHE ]]; then
  echo "missing CMake cache: $CACHE" >&2
  exit 1
fi
CACHE_TYPE=$(sed -n 's/^CMAKE_BUILD_TYPE:STRING=//p' "$CACHE")
CACHE_HOME=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$CACHE")
REAL_ROOT=$(cd "$ROOT" && pwd -P)
REAL_HOME=$(cd "$CACHE_HOME" 2>/dev/null && pwd -P || echo "$CACHE_HOME")
if [[ $CACHE_TYPE != Release ]]; then
  echo "build dir $BUILD is CMAKE_BUILD_TYPE='$CACHE_TYPE', expected Release" >&2
  exit 1
fi
if [[ $REAL_HOME != "$REAL_ROOT" ]]; then
  echo "build dir $BUILD belongs to source '$CACHE_HOME', not '$ROOT'" >&2
  exit 1
fi
if [[ -e $SCRATCH ]]; then
  echo "scratch directory already exists, refusing to reuse: $SCRATCH" >&2
  exit 1
fi

mkdir -p "$SCRATCH" "$RUNS" "$GEN"
: > "$SCRATCH/runs.txt"

{
  echo "== build cache =="
  echo "CMAKE_BUILD_TYPE=$CACHE_TYPE"
  echo "CMAKE_HOME_DIRECTORY=$CACHE_HOME"
  echo "== build df_quant =="
} > "$SCRATCH/build.txt"
cmake --build "$BUILD" --target df_quant -j 2 2>&1 | tee -a "$SCRATCH/build.txt"
if [[ ! -f $LIB ]]; then
  echo "missing Release library after build: $LIB" >&2
  exit 1
fi

# Version metadata compiled into the benchmark TU (docs/BUILD.md §6).
cmake -DSOURCE_DIR="$ROOT" -DGIT_EXECUTABLE="$GIT" \
      -DOUTPUT="$GEN/df/version_info.h" -P "$ROOT/cmake/df_version_gen.cmake"

COMPILE="$CXX -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off -pthread -I $ROOT/include -I $ROOT/src/quant -I $GEN -DP0084_SOURCE_DIR=\\\"$ROOT\\\" $ROOT/bench/p0084_product_lookup_bench.cpp $LIB -o $BIN"
eval "$COMPILE"
echo "$COMPILE" > "$SCRATCH/compile_command.txt"

# The library must carry the switch and the product table under test.
nm -C "$LIB" > "$SCRATCH/library_symbols.txt" 2>/dev/null || true
nm "$LIB" > "$SCRATCH/library_symbols_mangled.txt" 2>/dev/null || true
{
  echo "product_lookup_string=$(grep -ac DF_EXPERT_PRODUCT_LOOKUP "$LIB" || true)"
  echo "row_parallel_string=$(grep -ac DF_EXPERT_ROW_PARALLEL "$LIB" || true)"
  echo "product_table_symbol=$(grep -c 'expert_products' "$SCRATCH/library_symbols.txt" || true)"
  echo "pthread_create_ref=$(grep -c 'pthread_create' "$SCRATCH/library_symbols_mangled.txt" || true)"
} > "$SCRATCH/library_checks.txt"
for key in product_lookup_string product_table_symbol; do
  value=$(sed -n "s/^$key=//p" "$SCRATCH/library_checks.txt")
  if [[ ${value:-0} -lt 1 ]]; then
    echo "library lacks $key" >&2
    exit 1
  fi
done

{
  echo "== git HEAD =="
  "$GIT" -C "$ROOT" rev-parse HEAD
  echo "== git status =="
  "$GIT" -C "$ROOT" status --porcelain --untracked-files=normal
  echo "== VERSION =="
  cat "$ROOT/VERSION"
  echo "== uname =="
  uname -a
  echo "== lscpu =="
  lscpu
  echo "== library =="
  sha256sum "$LIB"
  stat -c '%y %s %n' "$LIB"
  echo "== source sha256 =="
  sha256sum "$ROOT/src/quant/compute.cpp" "$ROOT/src/quant/expert.cpp" \
            "$ROOT/src/quant/linear.cpp" "$ROOT/src/quant/detail.h"
  echo "== benchmark =="
  sha256sum "$BIN"
  echo "== library checks =="
  cat "$SCRATCH/library_checks.txt"
  echo "== cpus requested =="
  echo "$CPUS"
  echo "== modes =="
  echo "${MODES} workers=${WORKERS}"
  echo "== loadavg before =="
  cat /proc/loadavg
  echo "== uptime before =="
  uptime
  echo "== other test/bench processes =="
  pgrep -af 'ctest|df_quant_exec|df_expert_consumer|p0084_bench' || true
} > "$SCRATCH/environment.txt"

runs_json() {
  local stem=$1 label=$2 d=$3 h=$4 workers=$5 rounds=$6 mode=$7 entry=$8 lookup=$9
  local tag=${10} dump_tag=${11}
  taskset -c "$CPUS" "$BIN" --d "$d" --h "$h" --workers "$workers" --rounds "$rounds" \
      --warmup "$WARMUP" --label "$label" --mode "$mode" --entry "$entry" --lookup "$lookup" \
      --library "$LIB" --dump-prefix "$RUNS/dump_${stem}_${dump_tag}" \
      > "$RUNS/${stem}_${tag}.json" 2> "$RUNS/${stem}_${tag}.err"
  local out=$RUNS/${stem}_${tag}.json
  if [[ ! -s $out ]]; then
    cat "${out%.json}.err" >&2
    echo "no JSON emitted for $stem $tag" >&2
    exit 1
  fi
  if [[ -s ${out%.json}.err ]]; then
    sed "s/^/  stderr($stem $tag): /" "${out%.json}.err" >&2
  fi
}

IFS='|' read -r -a SPECS <<< "$SHAPES"
for spec in "${SPECS[@]}"; do
  read -r label d h <<< "$spec"
  for workers in $WORKERS; do
    stem="${label}_w${workers}"
    rounds=0
    if [[ $label == model-* && -n ${P0084_MODEL_ROUNDS:-} ]]; then
      rounds=$P0084_MODEL_ROUNDS
    fi
    if [[ " $MODES " == *" warm "* ]]; then
      echo "run $stem warm (d=$d h=$h workers=$workers rounds=$rounds mask=$CPUS)"
      runs_json "$stem" "$label" "$d" "$h" "$workers" "$rounds" warm normal 0 warm warm
      echo "$stem warm" >> "$SCRATCH/runs.txt"
    fi
    if [[ " $MODES " == *" cold "* ]]; then
      for entry in normal bound; do
        for lookup in 0 1; do
          echo "run $stem cold entry=$entry lookup=$lookup (d=$d h=$h workers=$workers mask=$CPUS)"
          runs_json "$stem" "$label" "$d" "$h" "$workers" 0 cold "$entry" "$lookup" \
              "cold_${entry}_l${lookup}" cold
          echo "$stem cold $entry $lookup" >> "$SCRATCH/runs.txt"
        done
      done
    fi
  done
done

{
  echo "== loadavg after =="
  cat /proc/loadavg
  echo "== uptime after =="
  uptime
} >> "$SCRATCH/environment.txt"

# Cross-process bitwise parity. Every comparison writes one line ending in
# status=ok, status=mismatch or status=missing; the Python tail fails the run on
# anything but status=ok. The expected dump set is derived from MODES only, so a
# mode that was not run contributes no comparisons and its absent dumps are not
# treated as failures.
PARITY=$SCRATCH/parity.txt
: > "$PARITY"

# Compares one reference dump stem against one measured stem, recording every
# absent file by name instead of skipping the comparison.
parity_compare() {
  local desc=$1 ref=$2 cur=$3
  local missing="" out_eq=no ws_eq=no status=mismatch
  [[ -f ${ref}_out.bin ]] || missing+="${missing:+,}ref_out"
  [[ -f ${ref}_ws.bin ]] || missing+="${missing:+,}ref_ws"
  [[ -f ${cur}_out.bin ]] || missing+="${missing:+,}cur_out"
  [[ -f ${cur}_ws.bin ]] || missing+="${missing:+,}cur_ws"
  if [[ -n $missing ]]; then
    echo "$desc missing=$missing out=missing ws=missing status=missing" >> "$PARITY"
    return 0
  fi
  cmp -s "${ref}_out.bin" "${cur}_out.bin" && out_eq=yes
  cmp -s "${ref}_ws.bin" "${cur}_ws.bin" && ws_eq=yes
  [[ $out_eq == yes && $ws_eq == yes ]] && status=ok
  echo "$desc out=$out_eq ws=$ws_eq status=$status" >> "$PARITY"
  return 0
}

# Requires both dumps of an expected cell to exist without comparing them; used
# for the cold scalar reference, which is the baseline of its worker group.
parity_present() {
  local desc=$1 stem=$2
  local missing=""
  [[ -f ${stem}_out.bin ]] || missing+="${missing:+,}out"
  [[ -f ${stem}_ws.bin ]] || missing+="${missing:+,}ws"
  if [[ -n $missing ]]; then
    echo "$desc presence=missing($missing) status=missing" >> "$PARITY"
  else
    echo "$desc presence=ok status=ok" >> "$PARITY"
  fi
  return 0
}

# Warm cells: the first worker's dump is the reference for the other workers.
if [[ " $MODES " == *" warm "* ]]; then
  ref_worker=$(echo "$WORKERS" | awk '{print $1}')
  for spec in "${SPECS[@]}"; do
    read -r label _ _ <<< "$spec"
    for entry in normal bound; do
      for lookup in 0 1; do
        ref=$RUNS/dump_${label}_w${ref_worker}_warm_${entry}_lookup${lookup}
        parity_present "$label warm entry=$entry lookup=$lookup w${ref_worker} ref=self" "$ref"
        for workers in $WORKERS; do
          [[ $workers == "$ref_worker" ]] && continue
          cur=$RUNS/dump_${label}_w${workers}_warm_${entry}_lookup${lookup}
          parity_compare \
            "$label warm entry=$entry lookup=$lookup w${ref_worker}_vs_w${workers} ref=warm" \
            "$ref" "$cur"
        done
      done
    done
  done
fi

# Cold cells: each separate process first-use sample must reproduce the warm dump
# of the same cell when warm mode ran, otherwise the cold normal lookup=0 dump of
# the same worker. Cold normal lookup=0 is that baseline itself, so only its
# presence is required.
if [[ " $MODES " == *" cold "* ]]; then
  for spec in "${SPECS[@]}"; do
    read -r label _ _ <<< "$spec"
    for workers in $WORKERS; do
      for entry in normal bound; do
        for lookup in 0 1; do
          cur=$RUNS/dump_${label}_w${workers}_cold_${entry}_lookup${lookup}
          if [[ " $MODES " == *" warm "* ]]; then
            ref=$RUNS/dump_${label}_w${workers}_warm_${entry}_lookup${lookup}
            parity_compare \
              "$label cold entry=$entry lookup=$lookup w${workers} ref=warm" "$ref" "$cur"
          elif [[ $entry == normal && $lookup == 0 ]]; then
            parity_present "$label cold entry=$entry lookup=$lookup w${workers} ref=baseline" \
              "$cur"
          else
            ref=$RUNS/dump_${label}_w${workers}_cold_normal_lookup0
            parity_compare \
              "$label cold entry=$entry lookup=$lookup w${workers} ref=cold_normal_lookup0" \
              "$ref" "$cur"
          fi
        done
      done
    done
  done
fi

python3 - "$RUNS" "$SCRATCH" "$PARITY" <<'PY'
import json, pathlib, sys

runs_dir, scratch, parity_path = (pathlib.Path(arg) for arg in sys.argv[1:4])
warm, cold, in_process = [], {}, []
for path in sorted(runs_dir.glob("*.json")):
    proc = json.loads(path.read_text())
    if proc["mode"] == "cold":
        cell = proc["cells"][0]
        cold[(proc["label"], proc["workers"], cell["entry"], cell["lookup"])] = cell
        continue
    warm.append(proc)
    in_process.extend((proc["label"], proc["workers"], p) for p in proc["parity"])
    if not proc["parity_ok"]:
        sys.exit(f"in-process parity failed: {path}")

lines = ["| shape | workers | entry | lookup0 med us | lookup1 med us | lookup0 first-use us | "
         "lookup1 first-use us | warm lookup/scalar | first-use lookup/scalar | cpu_ratio0 | cpu_ratio1 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for proc in warm:
    cells = {(c["entry"], c["lookup"]): c for c in proc["cells"]}
    ratios = proc["lookup_ratio"]
    for entry in ("normal", "bound"):
        c0, c1 = cells[(entry, 0)], cells[(entry, 1)]
        k0 = cold.get((proc["label"], proc["workers"], entry, 0))
        k1 = cold.get((proc["label"], proc["workers"], entry, 1))
        first0 = f"{k0['cold_us']:.1f}" if k0 else "-"
        first1 = f"{k1['cold_us']:.1f}" if k1 else "-"
        first_ratio = (f"{k1['cold_us'] / k0['cold_us']:.3f}"
                       if k0 and k1 and k0["cold_us"] else "-")
        lines.append(
            f"| {proc['label']} | {proc['workers']} | {entry} | {c0['median_us']:.1f} | "
            f"{c1['median_us']:.1f} | {first0} | {first1} | {ratios[entry]:.3f} | {first_ratio} | "
            f"{c0['cpu_ratio']:.3f} | {c1['cpu_ratio']:.3f} |")

parity_lines = [line for line in parity_path.read_text().splitlines() if line.strip()]
cross_bad = [line for line in parity_lines if not line.endswith("status=ok")]
if warm:
    print("\n".join(lines))
    print()
print(f"in-process parity (lookup and entry path, whole out + all 7 workspace slices): "
      f"{len(in_process)} pairs")
print(f"cross-process parity (cold vs warm baseline, warm across workers): "
      f"{len(parity_lines)} checks, {len(cross_bad)} failed")
for line in cross_bad:
    print(f"  FAILED {line}")
if cross_bad:
    sys.exit(1)
PY

echo "raw runs, dumps and environment in $SCRATCH"
