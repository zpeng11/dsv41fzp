#!/usr/bin/env bash
# P0082 FP4 expert row-parallel measurement driver.
#
# Builds bench/p0082_row_parallel_bench.cpp against the ready Release df_quant
# library, runs one process per (shape, path, worker count) cell pinned with
# taskset, then summarizes into bench/results/2026-11-26-p0082-cpu-row-parallel/.
# Binaries, raw outputs and per-run JSON stay in scratch/p0082-bench/ (git-ignored).
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
BUILD=${P0082_BUILD_DIR:-$ROOT/build/cpu-release}
LIB=$BUILD/src/quant/libdf_quant.a
SCRATCH=${P0082_SCRATCH:-$ROOT/scratch/p0082-bench}
RESULT=$ROOT/bench/results/2026-11-26-p0082-cpu-row-parallel
RUNS=$SCRATCH/runs
GEN=$SCRATCH/generated
BIN=$SCRATCH/p0082_bench
CXX=${CXX:-g++}
GIT=${GIT:-$(command -v git)}

if [[ ! -f $LIB ]]; then
  echo "missing Release library: $LIB" >&2
  exit 1
fi
if [[ $LIB -ot $ROOT/src/quant/expert.cpp ]]; then
  echo "stale library: $LIB is older than src/quant/expert.cpp" >&2
  exit 1
fi

mkdir -p "$SCRATCH" "$RUNS" "$GEN" "$RESULT"
rm -f "$RUNS"/*.json "$RUNS"/*.bin "$RUNS"/*.err

# Version metadata compiled into the benchmark TU (docs/BUILD.md §6).
cmake -DSOURCE_DIR="$ROOT" -DGIT_EXECUTABLE="$GIT" \
      -DOUTPUT="$GEN/df/version_info.h" -P "$ROOT/cmake/df_version_gen.cmake"

COMPILE="$CXX -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off -pthread -I $ROOT/include -I $ROOT/src/quant -I $GEN -DP0082_SOURCE_DIR=\\\"$ROOT\\\" $ROOT/bench/p0082_row_parallel_bench.cpp $LIB -o $BIN"
eval "$COMPILE"

# The library must actually carry the row dispatch under test.
nm -C "$LIB" > "$SCRATCH/library_symbols.txt" 2>/dev/null || true
nm "$LIB" > "$SCRATCH/library_symbols_mangled.txt" 2>/dev/null || true
if ! grep -aq DF_EXPERT_ROW_PARALLEL "$LIB"; then
  echo "library has no DF_EXPERT_ROW_PARALLEL symbol/string" >&2
  exit 1
fi
if ! grep -q 'parallel_rows' "$SCRATCH/library_symbols.txt"; then
  echo "library has no parallel_rows dispatch" >&2
  exit 1
fi
if ! grep -q 'pthread_create' "$SCRATCH/library_symbols_mangled.txt"; then
  echo "library does not reference pthread_create" >&2
  exit 1
fi

LOAD_BEFORE=$(cat /proc/loadavg)
UP_BEFORE=$(uptime)
{
  echo "== git status =="
  "$GIT" -C "$ROOT" status --porcelain --untracked-files=normal
  echo "== git HEAD =="
  "$GIT" -C "$ROOT" rev-parse HEAD
  echo "== lscpu =="
  lscpu
  echo "== library =="
  sha256sum "$LIB"
  echo "== library mtime =="
  stat -c '%y %s %n' "$LIB"
  echo "== benchmark =="
  sha256sum "$BIN"
  echo "== loadavg before =="
  echo "$LOAD_BEFORE"
  echo "== uptime before =="
  echo "$UP_BEFORE"
} > "$SCRATCH/environment.txt"

# Physical cores 10..17 of socket 0 (SMT siblings are odd-numbered and excluded).
# Every process measures serial and 2/4/8 workers on the same mask, interleaved.
MASK_ALL=20,22,24,26,28,30,32,34

run_cell() {
  local shape=$1 d=$2 h=$3 path=$4 rounds=$5
  local label="${shape}_${path}"
  echo "run $label (d=$d h=$h path=$path rounds=$rounds mask=$MASK_ALL)"
  taskset -c "$MASK_ALL" "$BIN" --d "$d" --h "$h" --path "$path" \
      --rounds "$rounds" --warmup 2 --out-prefix "$RUNS/out_${label}" \
      > "$RUNS/${label}.json" 2> "$RUNS/${label}.err"
  if [[ -s $RUNS/${label}.err ]]; then
    cat "$RUNS/${label}.err" >&2
    exit 1
  fi
}

for spec in "small-32 32 32" "medium-128 128 128" "medium-512 512 512" "model-5120x2304 5120 2304"; do
  read -r shape d h <<< "$spec"
  rounds=0
  if [[ $shape == model-* && -n ${P0082_MODEL_ROUNDS:-} ]]; then
    rounds=$P0082_MODEL_ROUNDS
  fi
  for path in normal bound; do
    run_cell "$shape" "$d" "$h" "$path" "$rounds"
  done
done

LOAD_AFTER=$(cat /proc/loadavg)
UP_AFTER=$(uptime)
{
  echo "== loadavg after =="
  echo "$LOAD_AFTER"
  echo "== uptime after =="
  echo "$UP_AFTER"
} >> "$SCRATCH/environment.txt"

export P0082_META_LOAD_BEFORE="$LOAD_BEFORE"
export P0082_META_LOAD_AFTER="$LOAD_AFTER"
export P0082_META_UP_BEFORE="$UP_BEFORE"
export P0082_META_UP_AFTER="$UP_AFTER"
export P0082_META_BUILD_DIR="$BUILD"
export P0082_META_LIB="$LIB"
export P0082_META_COMPILE="$COMPILE"
export P0082_META_MASKS="process=20,22,24,26,28,30,32,34"
export P0082_META_MODEL_ROUNDS="${P0082_MODEL_ROUNDS:-auto}"

python3 "$ROOT/bench/p0082_summarize.py" \
  --runs "$RUNS" --result "$RESULT" --scratch "$SCRATCH" \
  --source-dir "$ROOT"

echo "results written to $RESULT"
