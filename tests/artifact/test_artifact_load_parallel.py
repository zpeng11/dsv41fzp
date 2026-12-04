#!/usr/bin/env python3
"""P0093 parallel ModelArtifact wo_a load parity, failure, and MXCSR checks.

Verifies D0062 Tier B1 direct off-vs-on equivalence against the validated C++
scalar loader on small-shape df_model_runner_exec across worker counts 1, 2, 4, 8,
clean NaN rejection across chunks/layers, and full MXCSR preservation.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "artifact", ROOT / "tests" / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import model_fixture as fixture  # noqa: E402
from tools import ckpt_lib  # noqa: E402

TOGGLE_VARS = (
    "DF_ARTIFACT_LOAD_PARALLEL",
    "DF_CPU_THREADPOOL",
    "DF_CPU_THREADS",
    "DF_CPU_AFFINITY",
    "DF_EXPERT_ROW_PARALLEL",
    "DF_EXPERT_ROW_WORKERS",
    "DF_PROJECTION_ROW_PARALLEL",
    "DF_SHARED_EXPERT_PARALLEL",
    "DF_HEAD_PARALLEL",
    "DF_ATTENTION_PARALLEL",
    "DF_ENGRAM_PARALLEL",
    "DF_MODEL_PROFILE",
    "DF_EXPERT_PRODUCT_LOOKUP",
    "DF_TEST_MXCSR",
    "DF_TEST_MXCSR_EXACT",
    "DF_TEST_MXCSR_OUT",
)

MXCSR_STATES = (
    "0x1F80",  # default
    "0x3F80",  # round down
    "0x5F80",  # round up
    "0x7F80",  # round zero
    "0x9FC0",  # FTZ + DAZ
    "0x1FBF",  # sticky bits set
    "0x7FBF",  # round zero + sticky bits
    "0x1B80",  # overflow unmasked
)

PROBE_SOURCE = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <xmmintrin.h>

static unsigned expected_mxcsr = 0;
static int active = 0;

__attribute__((constructor))
static void probe_init(void) {
  const char* env = getenv("DF_TEST_MXCSR");
  if (!env || !*env) return;
  expected_mxcsr = (unsigned)strtoul(env, NULL, 16);
  _mm_setcsr(expected_mxcsr);
  active = 1;
}

__attribute__((destructor))
static void probe_fini(void) {
  if (!active) return;
  unsigned actual = _mm_getcsr();
  const char* out_path = getenv("DF_TEST_MXCSR_OUT");
  if (out_path && *out_path) {
    FILE* out = fopen(out_path, "w");
    if (out) {
      fprintf(out, "0x%x\n", actual);
      fclose(out);
    }
  }
  if ((actual & ~0x3Fu) != (expected_mxcsr & ~0x3Fu)) {
    fprintf(stderr, "MXCSR control mismatch: expected=0x%x actual=0x%x\n",
            expected_mxcsr, actual);
    _exit(77);
  }
  if ((actual & (expected_mxcsr & 0x3Fu)) != (expected_mxcsr & 0x3Fu)) {
    fprintf(stderr, "MXCSR sticky cleared: expected=0x%x actual=0x%x\n",
            expected_mxcsr, actual);
    _exit(77);
  }
  const char* exact = getenv("DF_TEST_MXCSR_EXACT");
  if (exact && exact[0] == '1' && actual != expected_mxcsr) {
    fprintf(stderr, "MXCSR exact mismatch: expected=0x%x actual=0x%x\n",
            expected_mxcsr, actual);
    _exit(77);
  }
}
"""


def build_env(overrides, asan_preload=None, extra_preload=None):
    env = {k: v for k, v in os.environ.items() if k not in TOGGLE_VARS}
    env.update(overrides)
    preloads = []
    if asan_preload:
        preloads.append(str(asan_preload))
        env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:exitcode=86"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
    if extra_preload:
        preloads.append(str(extra_preload))
    if preloads:
        env["LD_PRELOAD"] = ":".join(preloads)
    return env


def run_runner(exe, checkpoint, tables, logits_path, env_overrides, asan_preload=None):
    cmd = [
        str(exe),
        "--checkpoint", str(checkpoint),
        "--engram-tables", str(tables),
        "--tokens", str(fixture.PROMPT_TOKENS[0]),
        "--capacity", "1",
        "--generate", "0",
        "--logits", str(logits_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=build_env(env_overrides, asan_preload=asan_preload),
        timeout=1200,
    )
    if "False leaks are possible" in proc.stderr:
        raise AssertionError(f"LSan error: {proc.stderr}")
    return proc


def check_bit_identical_parity(exe, work, built, asan_preload):
    configs = [
        ("serial", {}),
        ("toggle-only", {"DF_ARTIFACT_LOAD_PARALLEL": "1"}),
        ("pool-only", {"DF_CPU_THREADPOOL": "1", "DF_CPU_THREADS": "4"}),
        *[
            (f"w{w}", {"DF_ARTIFACT_LOAD_PARALLEL": "1", "DF_CPU_THREADPOOL": "1",
                       "DF_CPU_THREADS": str(w)})
            for w in (1, 2, 4, 8)
        ],
        ("w4-phys", {
            "DF_ARTIFACT_LOAD_PARALLEL": "1",
            "DF_CPU_THREADPOOL": "1",
            "DF_CPU_THREADS": "4",
            "DF_CPU_AFFINITY": "physical",
        }),
        ("w4-all-toggles", {
            "DF_ARTIFACT_LOAD_PARALLEL": "1",
            "DF_CPU_THREADPOOL": "1",
            "DF_CPU_THREADS": "4",
            "DF_EXPERT_ROW_PARALLEL": "1",
            "DF_PROJECTION_ROW_PARALLEL": "1",
            "DF_SHARED_EXPERT_PARALLEL": "1",
            "DF_HEAD_PARALLEL": "1",
            "DF_ATTENTION_PARALLEL": "1",
            "DF_ENGRAM_PARALLEL": "1",
        }),
    ]

    def run_one(item):
        tag, env = item
        logits = work / f"{tag}.logits.bin"
        res = run_runner(exe, built["checkpoint"], built["tables"], logits, env,
                         asan_preload=asan_preload)
        if res.returncode != 0:
            raise AssertionError(f"{tag} failed rc={res.returncode}: {res.stderr}")
        return tag, res.stdout, logits.read_bytes()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_one, configs))

    _, ref_stdout, ref_bytes = results[0]
    for tag, stdout, raw_bytes in results[1:]:
        if stdout != ref_stdout or raw_bytes != ref_bytes:
            raise AssertionError(f"{tag} output or logits bytes differ from serial baseline")


def make_corrupted_checkpoint(source, dest, layout, tensor_name, byte_offset, bad_byte):
    dest.mkdir(parents=True, exist_ok=True)
    index = (source / fixture.INDEX).read_text()
    (dest / fixture.INDEX).write_text(index)
    for shard in (fixture.ENGRAM_SHARD[1], fixture.ENGRAM_SHARD[14]):
        os.link(source / shard, dest / shard)
    shutil.copy2(source / fixture.NORMAL_SHARD, dest / fixture.NORMAL_SHARD)

    tensor = ckpt_lib.bind(dest, layout)[tensor_name]
    handle = os.open(tensor.path, os.O_RDWR)
    try:
        os.pwrite(handle, bytes([bad_byte]), tensor.offset + byte_offset)
    finally:
        os.close(handle)
    return dest


def check_nan_and_error_rejection(exe, work, built, asan_preload):
    layout = built["layout"]
    cases = (
        ("nan-layer0-weight", "layers.0.attn.wo_a.weight", 0, 0x7F,
         "model dequantization does not accept NaN data"),
        ("nan-layer39-weight", "layers.39.attn.wo_a.weight", 63 * 64 + 17, 0x7F,
         "model dequantization does not accept NaN data"),
        ("nan-layer15-scale", "layers.15.attn.wo_a.scale", 1, 0xFF,
         "scales must be finite and strictly positive"),
    )
    for label, tensor_name, offset, bad_byte, expected_msg in cases:
        ckpt = make_corrupted_checkpoint(
            built["checkpoint"], work / f"bad-{label}", layout,
            tensor_name, offset, bad_byte,
        )
        for par in ("0", "1"):
            logits = work / f"bad-{label}-p{par}.logits.bin"
            env = {"DF_ARTIFACT_LOAD_PARALLEL": par, "DF_CPU_THREADPOOL": "1",
                   "DF_CPU_THREADS": "4"}
            res = run_runner(exe, ckpt, built["tables"], logits, env,
                             asan_preload=asan_preload)
            if res.returncode == 0 or res.returncode == 86:
                raise AssertionError(
                    f"{label} (par={par}) unexpected rc={res.returncode}: {res.stderr}")
            if expected_msg not in res.stderr:
                raise AssertionError(
                    f"{label} (par={par}) stderr missing {expected_msg!r}: {res.stderr!r}")

    missing_ckpt = fixture.copy_index(
        built["checkpoint"], work / "missing-wo-a",
        lambda wmap: wmap.pop("layers.39.attn.wo_a.weight"),
    )
    res = run_runner(
        exe, missing_ckpt, built["tables"], work / "missing-wo-a.logits.bin",
        {"DF_ARTIFACT_LOAD_PARALLEL": "1", "DF_CPU_THREADPOOL": "1", "DF_CPU_THREADS": "4"},
        asan_preload=asan_preload,
    )
    if res.returncode == 0 or res.returncode == 86 or "not in the index" not in res.stderr:
        raise AssertionError(f"missing wo_a failed unexpectedly rc={res.returncode}: {res.stderr}")


def compile_mxcsr_probe(work):
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("C compiler (cc/gcc) required for MXCSR probe")
    src = work / "mxcsr_probe.c"
    so = work / "mxcsr_probe.so"
    src.write_text(PROBE_SOURCE)
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    return so


def check_mxcsr_preservation(exe, work, built, asan_preload):
    probe_so = compile_mxcsr_probe(work)
    nan_ckpt = work / "bad-nan-layer39-weight"

    for mxcsr in MXCSR_STATES:
        observed = {}
        for par in ("0", "1"):
            out_file = work / f"mxcsr-{mxcsr}-p{par}.txt"
            env = build_env(
                {
                    "DF_ARTIFACT_LOAD_PARALLEL": par,
                    "DF_CPU_THREADPOOL": "1",
                    "DF_CPU_THREADS": "4",
                    "DF_TEST_MXCSR": mxcsr,
                    "DF_TEST_MXCSR_OUT": str(out_file),
                },
                asan_preload=asan_preload,
                extra_preload=probe_so,
            )
            proc = subprocess.run(
                [
                    str(exe),
                    "--serve-stdio",
                    "--checkpoint", str(built["checkpoint"]),
                    "--engram-tables", str(built["tables"]),
                    "--capacity", "1",
                ],
                input='{"type":"shutdown"}\n',
                capture_output=True,
                text=True,
                env=env,
                timeout=300,
            )
            if proc.returncode != 0:
                raise AssertionError(
                    f"MXCSR probe failed mxcsr={mxcsr} par={par} rc={proc.returncode}: "
                    f"{proc.stderr}")
            observed[par] = out_file.read_text().strip()
        if observed["0"] != observed["1"]:
            raise AssertionError(
                f"MXCSR exit mismatch off vs on for {mxcsr}: {observed}")

    for mxcsr in ("0x7FBF", "0x9FC0"):
        env = build_env(
            {
                "DF_ARTIFACT_LOAD_PARALLEL": "1",
                "DF_CPU_THREADPOOL": "1",
                "DF_CPU_THREADS": "4",
                "DF_TEST_MXCSR": mxcsr,
                "DF_TEST_MXCSR_EXACT": "1",
            },
            asan_preload=asan_preload,
            extra_preload=probe_so,
        )
        proc = subprocess.run(
            [
                str(exe),
                "--serve-stdio",
                "--checkpoint", str(nan_ckpt),
                "--engram-tables", str(built["tables"]),
                "--capacity", "1",
            ],
            input='{"type":"shutdown"}\n',
            capture_output=True,
            text=True,
            env=env,
            timeout=300,
        )
        if proc.returncode in (0, 77, 86):
            raise AssertionError(
                f"MXCSR error probe failed mxcsr={mxcsr} rc={proc.returncode}: {proc.stderr}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--asan-preload", default=None)
    args = parser.parse_args()
    exe = args.exe.resolve()

    with tempfile.TemporaryDirectory(prefix="artifact-load-parallel-") as tmp:
        work = Path(tmp)
        built = fixture.prepare(work, fixture.TEST_SHAPE, steps=8)
        check_bit_identical_parity(exe, work, built, args.asan_preload)
        check_nan_and_error_rejection(exe, work, built, args.asan_preload)
        check_mxcsr_preservation(exe, work, built, args.asan_preload)

    print("artifact.load.parallel: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
