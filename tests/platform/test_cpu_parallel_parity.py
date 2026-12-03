#!/usr/bin/env python3
"""C++ scalar (off) vs persistent threadpool (on) bit-exact parity (P0087 / D0063).

Validates every P0087 parallel domain directly against the already-verified C++
scalar path across worker counts (1..64, non-divisible slices, workers > items)
and 8-mode MXCSR without invoking Python real-weight reference inference.
"""

import argparse
import dataclasses
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _sub in ("", "tests/quant", "tests/core", "tests/attn", "tests/block", "tests/artifact"):
    sys.path.insert(0, str(ROOT / _sub))

ALL_TOGGLES = (
    "DF_CPU_THREADPOOL", "DF_CPU_THREADS", "DF_CPU_AFFINITY",
    "DF_EXPERT_ROW_PARALLEL", "DF_EXPERT_ROW_WORKERS", "DF_PROJECTION_ROW_PARALLEL",
    "DF_SHARED_EXPERT_PARALLEL", "DF_HEAD_PARALLEL", "DF_ATTENTION_PARALLEL",
    "DF_ENGRAM_PARALLEL", "DF_MODEL_PROFILE", "DF_EXPERT_PRODUCT_LOOKUP",
)
WORKERS = (1, 2, 3, 4, 7, 16, 29, 64)
MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz", "overflow_unmasked")


def make_env(overrides, asan_preload=None):
    env = {k: v for k, v in os.environ.items() if k not in ALL_TOGGLES}
    env.update(overrides)
    if asan_preload:
        env["LD_PRELOAD"] = asan_preload
        env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:exitcode=86"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
    return env


def run_exec(exe, stdin_text, args=(), env_overrides=None, asan_preload=None):
    proc = subprocess.run(
        [str(exe), *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        env=make_env(env_overrides or {}, asan_preload),
        timeout=300,
    )
    if proc.returncode != 0 or "False leaks are possible" in proc.stderr:
        raise AssertionError(
            f"{exe} {args} failed rc={proc.returncode} env={env_overrides}\n"
            f"stderr={proc.stderr.strip()}\nstdout={proc.stdout[:400]}")
    if not proc.stdout.strip():
        raise AssertionError(f"{exe} returned no responses")
    return proc.stdout


def compare_workers(label, exe, stdin_text, domain_env, args=(), workers=WORKERS,
                    extra_env=None, asan_preload=None):
    base_env = dict(extra_env or {})
    serial = run_exec(exe, stdin_text, args, base_env, asan_preload)
    if not re.search(r"\bok\b", serial):
        raise AssertionError(f"{label} scalar fixture never succeeds: {serial[:300]}")
    disabled = dict(base_env, **{domain_env: "1"})
    if run_exec(exe, stdin_text, args, disabled, asan_preload) != serial:
        raise AssertionError(f"{label} domain switch changes output with pool disabled")
    pool_only = dict(base_env, DF_CPU_THREADPOOL="1", DF_CPU_THREADS="4")
    if run_exec(exe, stdin_text, args, pool_only, asan_preload) != serial:
        raise AssertionError(f"{label} pool changes output with domain disabled")
    for w in workers:
        par_env = dict(base_env, DF_CPU_THREADPOOL="1", DF_CPU_THREADS=str(w))
        par_env[domain_env] = "1"
        got = run_exec(exe, stdin_text, args, par_env, asan_preload)
        if got != serial:
            raise AssertionError(f"{label} mismatch at workers={w}:\nserial={serial[:300]}\npar={got[:300]}")


def compare_mxcsr(label, exe, stdin_text, domain_env, status_value="3f",
                  asan_preload=None, modes=MXCSR_MODES):
    clear = "clear" if status_value == "set" else "0"
    for mode in modes:
        for status in (clear, status_value):
            args = (f"--mxcsr={mode}", f"--status={status}")
            serial = run_exec(exe, stdin_text, args, {}, asan_preload)
            par = run_exec(exe, stdin_text, args,
                           {"DF_CPU_THREADPOOL": "1", "DF_CPU_THREADS": "4", domain_env: "1"},
                           asan_preload)
            if par != serial:
                raise AssertionError(f"{label} MXCSR mismatch mode={mode} status={status}")


def check_quant(quant_exec, fp8_exec, asan_preload):
    import test_expert_parity as tep
    import test_fp8_linear_scalar as tfp8
    import test_shared_expert_parity as tsep

    exp_case = next(c for c in tep.parallel_cases() if not c.traced)
    exp_line = exp_case.line() + "\n"
    for extra in ((), ("--row-entry=bound",)):
        for lookup in ("0", "1"):
            compare_workers(f"expert{extra}/lookup={lookup}", quant_exec, exp_line,
                            "DF_EXPERT_ROW_PARALLEL", args=extra, asan_preload=asan_preload,
                            extra_env={"DF_EXPERT_PRODUCT_LOOKUP": lookup})
    compare_mxcsr("expert", quant_exec, exp_line, "DF_EXPERT_ROW_PARALLEL", "set", asan_preload)

    sh_line = "".join(c.line() + "\n" for c in tsep.parity_cases()
                      if c.name.startswith("rectangular.32x32"))
    compare_workers("shared_expert", quant_exec, sh_line, "DF_SHARED_EXPERT_PARALLEL",
                    asan_preload=asan_preload)
    compare_mxcsr("shared_expert", quant_exec, sh_line, "DF_SHARED_EXPERT_PARALLEL", "set", asan_preload)

    fp8_cases = iter(tfp8.parity_cases())
    fp8_line = "".join(next(fp8_cases).line() + "\n" for _ in range(2))
    compare_workers("fp8_linear", fp8_exec, fp8_line,
                    "DF_PROJECTION_ROW_PARALLEL", asan_preload=asan_preload)
    compare_mxcsr("fp8_linear", fp8_exec, fp8_line,
                  "DF_PROJECTION_ROW_PARALLEL", "set", asan_preload)


def check_core_attn_block(args, asan_preload):
    import test_bf16_grouped_linear_scalar as tbf16
    import test_engram_scalar as ten
    import test_full_indexer_scalar as tfi
    import test_model_io as tmio
    import test_reindex_indexer_scalar as tri
    import test_sparse_attention_scalar as tsa

    bf16_cases = tbf16.cases()
    bf16_line = "".join(case.line() + "\n" for case in bf16_cases
                        if case.name in ("layout", "runtime-product-overflow-rows"))
    compare_workers("bf16_grouped", args.bf16_exec, bf16_line,
                    "DF_PROJECTION_ROW_PARALLEL", asan_preload=asan_preload)
    compare_mxcsr("bf16_grouped", args.bf16_exec, bf16_line,
                  "DF_PROJECTION_ROW_PARALLEL", "3f", asan_preload)

    sa_line = (tsa.Case("multiblock", profile="multiblock", trace=True).line() + "\n" +
               tsa.Case("overflow", profile="multiblock", variant="runtime-overflow").line() + "\n")
    compare_workers("sparse_attention", args.sparse_exec, sa_line,
                    "DF_ATTENTION_PARALLEL", asan_preload=asan_preload)
    compare_mxcsr("sparse_attention", args.sparse_exec, sa_line,
                  "DF_ATTENTION_PARALLEL", "3f", asan_preload, modes=MXCSR_MODES[:7])

    fi_case = tfi.FIXTURES["base-trace"]
    fi_line = "".join(dataclasses.replace(fi_case, trace=trace).line() + "\n"
                      for trace in (False, True))
    compare_workers("full_indexer", args.full_indexer_exec, fi_line,
                    "DF_ATTENTION_PARALLEL", asan_preload=asan_preload)
    compare_mxcsr("full_indexer", args.full_indexer_exec, fi_line,
                  "DF_ATTENTION_PARALLEL", asan_preload=asan_preload, modes=MXCSR_MODES[:7])

    ri_line = tri.request_line(tri.FIXTURES["index-p7-trace"]) + "\n"
    compare_workers("reindex_indexer", args.reindex_indexer_exec, ri_line,
                    "DF_ATTENTION_PARALLEL", asan_preload=asan_preload)
    compare_mxcsr("reindex_indexer", args.reindex_indexer_exec, ri_line,
                  "DF_ATTENTION_PARALLEL", asan_preload=asan_preload, modes=MXCSR_MODES[:7])

    en_line = "".join(case.line() + "\n" for case in ten.CORRECT_CASES[:2])
    compare_workers("engram", args.engram_exec, en_line,
                    "DF_ENGRAM_PARALLEL", asan_preload=asan_preload)
    compare_mxcsr("engram", args.engram_exec, en_line,
                  "DF_ENGRAM_PARALLEL", asan_preload=asan_preload, modes=MXCSR_MODES[:7])

    # Prime head row count forces uneven splits; the small finish has fewer than 64 rows.
    dim, rows = 8, 67
    norm_vec = [0x3F80 if (i % 2 == 0) else 0xBF00 for i in range(dim)]
    head_weights = [0x3E80 + ((r * 7 + c * 3) & 0x00FF) for r in range(rows) for c in range(dim)]
    head_line = tmio.request("head", dim, (norm_vec, head_weights)) + "\n"
    fin_head = tuple(v for row in tmio.FIN_HEAD for v in row)
    finish_line = tmio.request(
        "finish", tmio.FIN_D, (tmio.FIN_RESIDUAL, tmio.FIN_PRE, tmio.FIN_NORM, fin_head),
        vocab=tmio.FIN_V) + "\n"
    compare_workers("model_io.head", args.model_io_exec, head_line,
                    "DF_HEAD_PARALLEL", asan_preload=asan_preload)
    compare_workers("model_io.finish", args.model_io_exec, finish_line,
                    "DF_HEAD_PARALLEL", asan_preload=asan_preload)
    compare_mxcsr("model_io.head", args.model_io_exec, head_line,
                  "DF_HEAD_PARALLEL", "3f", asan_preload)


def parse_runner_workers(value):
    parts = value.split(",")
    allowed = {str(worker) for worker in WORKERS}
    if any(part not in allowed for part in parts) or len(parts) != len(set(parts)):
        raise argparse.ArgumentTypeError(
            "workers must be a nonempty, unique comma-separated subset of "
            + ",".join(map(str, WORKERS)))
    return tuple(int(part) for part in parts)


def check_model_runner(runner_exec, asan_preload, workers=WORKERS):
    import model_fixture as fixture

    with tempfile.TemporaryDirectory(prefix="p0087-runner-parity-") as tmp:
        work = Path(tmp)
        built = fixture.prepare(work, fixture.TEST_SHAPE, steps=8)
        tokens_csv = ",".join(str(t) for t in fixture.PROMPT_TOKENS)

        def run_runner(tag, env_overrides):
            logits = work / f"{tag}.logits.bin"
            cmd = [str(runner_exec), "--checkpoint", str(built["checkpoint"]),
                   "--engram-tables", str(built["tables"]),
                   "--tokens", tokens_csv, "--capacity", str(fixture.STEPS),
                   "--generate", str(fixture.GENERATE), "--logits", str(logits)]
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  env=make_env(env_overrides, asan_preload), timeout=1200)
            if proc.returncode != 0:
                raise AssertionError(f"model_runner {tag} failed rc={proc.returncode}: {proc.stderr}")
            return proc.stdout, logits.read_bytes()

        ref_stdout, ref_logits = run_runner("serial", {})
        all_on = {
            "DF_CPU_THREADPOOL": "1",
            "DF_EXPERT_ROW_PARALLEL": "1",
            "DF_PROJECTION_ROW_PARALLEL": "1",
            "DF_SHARED_EXPERT_PARALLEL": "1",
            "DF_HEAD_PARALLEL": "1",
            "DF_ATTENTION_PARALLEL": "1",
            "DF_ENGRAM_PARALLEL": "1",
        }
        for w in workers:
            env = dict(all_on, DF_CPU_THREADS=str(w))
            if w == 4:
                env["DF_CPU_AFFINITY"] = "physical"
            got_stdout, got_logits = run_runner(f"par-w{w}", env)
            if got_stdout != ref_stdout or got_logits != ref_logits:
                raise AssertionError(f"model_runner test_shape mismatch at workers={w}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quant-exec", type=Path)
    parser.add_argument("--fp8-exec", type=Path)
    parser.add_argument("--bf16-exec", type=Path)
    parser.add_argument("--sparse-exec", type=Path)
    parser.add_argument("--full-indexer-exec", type=Path)
    parser.add_argument("--reindex-indexer-exec", type=Path)
    parser.add_argument("--engram-exec", type=Path)
    parser.add_argument("--model-io-exec", type=Path)
    parser.add_argument("--model-runner-exec", type=Path)
    parser.add_argument("--asan-preload", default=None)
    parser.add_argument("--workers", type=parse_runner_workers, default=None,
                        help="runner-only worker subset; default runs every original worker count")
    args = parser.parse_args()
    if args.workers is not None and not args.model_runner_exec:
        parser.error("--workers requires --model-runner-exec")

    ran = 0
    if args.quant_exec and args.fp8_exec:
        check_quant(args.quant_exec, args.fp8_exec, args.asan_preload)
        ran += 1
    if args.bf16_exec:
        check_core_attn_block(args, args.asan_preload)
        ran += 1
    if args.model_runner_exec:
        check_model_runner(args.model_runner_exec, args.asan_preload,
                           WORKERS if args.workers is None else args.workers)
        ran += 1
    if ran == 0:
        raise SystemExit("no executors supplied")
    print(f"platform.cpu_parallel.parity: PASS ({ran} groups)")


if __name__ == "__main__":
    main()
