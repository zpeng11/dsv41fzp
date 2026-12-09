#!/usr/bin/env python3
"""Bit-exact C++ scalar (DF_CPU_SIMD=0) vs AVX-512F (DF_CPU_SIMD=1/avx512) parity (P0090)."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _sub in ("", "tests/quant", "tests/core", "tests/attn", "tests/artifact"):
    sys.path.insert(0, str(ROOT / _sub))

ALL_TOGGLES = (
    "DF_CPU_SIMD", "DF_CPU_THREADPOOL", "DF_CPU_THREADS", "DF_CPU_AFFINITY",
    "DF_EXPERT_ROW_PARALLEL", "DF_EXPERT_ROW_WORKERS", "DF_PROJECTION_ROW_PARALLEL",
    "DF_SHARED_EXPERT_PARALLEL", "DF_HEAD_PARALLEL", "DF_ATTENTION_PARALLEL",
    "DF_ENGRAM_PARALLEL", "DF_ROUTER_PARALLEL", "DF_MHC_PARALLEL",
    "DF_MODEL_PROFILE", "DF_MODEL_PROFILE_DETAIL", "DF_EXPERT_PRODUCT_LOOKUP",
)
WORKERS = (1, 3, 7, 16)
STD_MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_MODES = (*STD_MXCSR_MODES, "overflow_unmasked")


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


def _is_nan_hex(tok):
    if not re.fullmatch(r"[0-9a-f]{4,8}", tok):
        return False
    val = int(tok, 16)
    if len(tok) == 4 or val <= 0xFFFF:
        return (val & 0x7FFF) > 0x7F80
    return (val & 0x7FFFFFFF) > 0x7F800000


def outputs_equal(got, serial):
    if got == serial:
        return True
    got_lines = got.splitlines()
    ser_lines = serial.splitlines()
    if len(got_lines) != len(ser_lines):
        return False
    for gl, sl in zip(got_lines, ser_lines):
        if gl == sl:
            continue
        gt = gl.split()
        st = sl.split()
        if len(gt) != len(st):
            return False
        for a, b in zip(gt, st):
            if a != b and not (_is_nan_hex(a) and _is_nan_hex(b)):
                return False
    return True


def compare_simd_pair(label, exe, stdin_text, domain_env, args=(), workers=WORKERS,
                       extra_env=None, asan_preload=None):
    base_env = dict(extra_env or {})
    serial = run_exec(exe, stdin_text, args, {**base_env, "DF_CPU_SIMD": "0"}, asan_preload)
    if not re.search(r"\bok\b", serial):
        raise AssertionError(f"{label} scalar fixture never succeeds: {serial[:300]}")
    # Default-off and invalid values must match DF_CPU_SIMD=0.
    for off_val in (None, "0", "avx2", "AVX512"):
        env = dict(base_env)
        if off_val is not None:
            env["DF_CPU_SIMD"] = off_val
        got = run_exec(exe, stdin_text, args, env, asan_preload)
        if not outputs_equal(got, serial):
            raise AssertionError(f"{label} mismatch for DF_CPU_SIMD={off_val!r}")

    for simd_val in ("1", "avx512"):
        # Single-threaded AVX-512F.
        got = run_exec(exe, stdin_text, args, {**base_env, "DF_CPU_SIMD": simd_val}, asan_preload)
        if not outputs_equal(got, serial):
            raise AssertionError(f"{label} mismatch for DF_CPU_SIMD={simd_val} serial")

        # Threadpool OFF + legacy domain toggle ON (where applicable) vs Threadpool ON.
        for tp in ("0", "1"):
            for w in workers:
                env = dict(base_env, DF_CPU_SIMD=simd_val, DF_CPU_THREADPOOL=tp,
                           DF_CPU_THREADS=str(w), DF_EXPERT_ROW_WORKERS=str(w))
                env[domain_env] = "1"
                got = run_exec(exe, stdin_text, args, env, asan_preload)
                if not outputs_equal(got, serial):
                    raise AssertionError(
                        f"{label} mismatch simd={simd_val} tp={tp} workers={w}:\n"
                        f"serial={serial[:300]}\ngot={got[:300]}")


def compare_mxcsr(label, exe, stdin_text, domain_env, status_value="set",
                  asan_preload=None, modes=MXCSR_MODES):
    clear = "clear" if status_value == "set" else "0"
    for mode in modes:
        for status in (clear, status_value):
            args = (f"--mxcsr={mode}", f"--status={status}")
            serial = run_exec(exe, stdin_text, args, {"DF_CPU_SIMD": "0"}, asan_preload)
            for tp in ("0", "1"):
                env = {"DF_CPU_SIMD": "1", "DF_CPU_THREADPOOL": tp,
                       "DF_CPU_THREADS": "4", domain_env: "1"}
                got = run_exec(exe, stdin_text, args, env, asan_preload)
                if not outputs_equal(got, serial):
                    raise AssertionError(
                        f"{label} MXCSR mismatch mode={mode} status={status} tp={tp}")


def check_quant(quant_exec, fp8_exec, asan_preload):
    import test_expert_parity as tep
    import test_fp8_linear_scalar as tfp8
    import test_shared_expert_parity as tsep

    exp_cases = [c for c in tep.parallel_cases()]
    exp_ord = "".join(c.line() + "\n" for c in exp_cases if not c.traced)
    exp_trace = "".join(c.line() + "\n" for c in exp_cases if c.traced)
    for extra in ((), ("--row-entry=bound",)):
        for lookup in ("0", "1"):
            compare_simd_pair(f"expert{extra}/lookup={lookup}", quant_exec, exp_ord,
                              "DF_EXPERT_ROW_PARALLEL", args=extra, asan_preload=asan_preload,
                              extra_env={"DF_EXPERT_PRODUCT_LOOKUP": lookup})
    compare_simd_pair("expert.trace", quant_exec, exp_trace,
                      "DF_EXPERT_ROW_PARALLEL", asan_preload=asan_preload)
    compare_mxcsr("expert", quant_exec, exp_ord, "DF_EXPERT_ROW_PARALLEL", "set", asan_preload)

    sh_ord = "".join(c.line() + "\n" for c in tsep.parity_cases() if not c.traced)
    sh_trace = "".join(c.line() + "\n" for c in tsep.parity_cases() if c.traced)
    compare_simd_pair("shared_expert", quant_exec, sh_ord,
                      "DF_SHARED_EXPERT_PARALLEL", asan_preload=asan_preload)
    compare_simd_pair("shared_expert.trace", quant_exec, sh_trace,
                      "DF_SHARED_EXPERT_PARALLEL", asan_preload=asan_preload)
    compare_mxcsr("shared_expert", quant_exec, sh_ord,
                  "DF_SHARED_EXPERT_PARALLEL", "set", asan_preload)

    fp8_ord = "".join(c.line() + "\n" for c in tfp8.parity_cases() if not c.trace)
    fp8_trace = "".join(c.line() + "\n" for c in tfp8.parity_cases() if c.trace)
    compare_simd_pair("fp8_linear", fp8_exec, fp8_ord,
                      "DF_PROJECTION_ROW_PARALLEL", asan_preload=asan_preload)
    compare_simd_pair("fp8_linear.trace", fp8_exec, fp8_trace,
                      "DF_PROJECTION_ROW_PARALLEL", asan_preload=asan_preload)
    compare_mxcsr("fp8_linear", fp8_exec, fp8_ord,
                  "DF_PROJECTION_ROW_PARALLEL", "set", asan_preload)


def parse_workers(value):
    parts = value.split(",")
    allowed = {str(w) for w in WORKERS}
    if any(p not in allowed for p in parts) or len(parts) != len(set(parts)):
        raise argparse.ArgumentTypeError("workers must be subset of " + ",".join(map(str, WORKERS)))
    return tuple(int(p) for p in parts)


def check_model_runner(runner_exec, asan_preload, workers=WORKERS):
    import model_fixture as fixture

    with tempfile.TemporaryDirectory(prefix="p0090-runner-parity-") as tmp:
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

        base_pool = {
            "DF_EXPERT_PRODUCT_LOOKUP": "1",
            "DF_CPU_THREADPOOL": "1",
            "DF_EXPERT_ROW_PARALLEL": "1",
            "DF_PROJECTION_ROW_PARALLEL": "1",
            "DF_SHARED_EXPERT_PARALLEL": "1",
            "DF_HEAD_PARALLEL": "1",
            "DF_ATTENTION_PARALLEL": "1",
            "DF_ENGRAM_PARALLEL": "1",
            "DF_ROUTER_PARALLEL": "1",
            "DF_MHC_PARALLEL": "1",
        }
        ref_stdout, ref_logits = run_runner("serial-off", {"DF_CPU_SIMD": "0"})

        # Threadpool OFF + DF_CPU_SIMD=1/avx512.
        for simd_val in ("1", "avx512"):
            got_stdout, got_logits = run_runner(f"tp0-{simd_val}", {"DF_CPU_SIMD": simd_val})
            if got_stdout != ref_stdout or got_logits != ref_logits:
                raise AssertionError(f"model_runner test_shape mismatch tp=0 simd={simd_val}")

        # Threadpool ON across workers with DF_CPU_SIMD=0 vs 1 (mhc serial & parallel).
        for w in workers:
            env_off = dict(base_pool, DF_CPU_THREADS=str(w), DF_CPU_SIMD="0", DF_MHC_PARALLEL="0")
            env_on = dict(base_pool, DF_CPU_THREADS=str(w), DF_CPU_SIMD="1", DF_MHC_PARALLEL="0")
            off_out, off_log = run_runner(f"tp1-w{w}-off", env_off)
            on_out, on_log = run_runner(f"tp1-w{w}-on", env_on)
            if off_out != ref_stdout or off_log != ref_logits:
                raise AssertionError(f"model_runner test_shape mismatch tp=1 simd=0 w={w}")
            if on_out != ref_stdout or on_log != ref_logits:
                raise AssertionError(f"model_runner test_shape mismatch tp=1 simd=1 w={w}")
            if w == workers[-1]:
                mhc_out, mhc_log = run_runner(
                    f"tp1-w{w}-mhc1", dict(base_pool, DF_CPU_THREADS=str(w), DF_CPU_SIMD="1"))
                if mhc_out != ref_stdout or mhc_log != ref_logits:
                    raise AssertionError(f"model_runner test_shape mismatch tp=1 simd=1 mhc=1 w={w}")


def check_core_and_attn(args, asan_preload):
    if args.core_exec:
        import test_router_parity as trp
        cases = [c for c in trp.directed_cases() if not c.traced][:4]
        cases += [trp.RouteCase(f"overflow-{i}", *d) for i, d in enumerate(trp.independent.overflow_fixtures()[:1])]
        stdin = "".join(c.line() + "\n" for c in cases)
        compare_simd_pair("router", args.core_exec, stdin, "DF_ROUTER_PARALLEL",
                          workers=(1, 4), asan_preload=asan_preload)
        compare_mxcsr("router", args.core_exec, stdin, "DF_ROUTER_PARALLEL", "3f", asan_preload)

    if args.mhc_exec:
        import test_mhc_scalar as tms
        reqs = [r for r in tms.environment_requests(tms.environment_fixture())
                if ".trace" not in r.name and ".budget" not in r.name]
        stdin = "".join(r.line() + "\n" for r in reqs)
        compare_simd_pair("mhc", args.mhc_exec, stdin, "DF_MHC_PARALLEL",
                          workers=(1, 4), asan_preload=asan_preload)
        compare_mxcsr("mhc", args.mhc_exec, stdin, "DF_MHC_PARALLEL", "3f", asan_preload, STD_MXCSR_MODES)

    if args.bf16_exec:
        import test_bf16_grouped_linear_scalar as tbgl
        edges = (0x0000, 0x8000, 0x0001, 0x807F, 0x3F80, 0xBF80)
        g, n, k = 3, 19, 17
        mg_in = tuple(edges[i % 6] if i < 6 else (0x3C00 + (i * 17) % 0x300) for i in range(g * k))
        mg_rows = tuple(
            tuple(0x3B00 + ((r * 31 + c * 13) % 0x380) for c in range(k))
            for r in range(g * n)
        )
        mg_case = tbgl.Case("multi-group-non16", mg_in, tbgl.matrix(g, n, k, mg_rows))
        ovf_rows = list(mg_rows)
        ovf_rows[n + 3] = (0x7F7F,) + ovf_rows[n + 3][1:]
        mg_ovf_in = list(mg_in)
        mg_ovf_in[k] = 0x7F7F
        mg_ovf = tbgl.Case("multi-group-overflow", tuple(mg_ovf_in), tbgl.matrix(g, n, k, tuple(ovf_rows)))
        reqs = [s for s in tbgl.cases()] + [mg_case, mg_ovf] + tbgl.rejections()
        stdin = "".join(c.line() + "\n" for c in reqs)
        compare_simd_pair("bf16_grouped", args.bf16_exec, stdin, "DF_PROJECTION_ROW_PARALLEL",
                          workers=(1, 4), asan_preload=asan_preload)
        compare_mxcsr("bf16_grouped", args.bf16_exec, stdin, "DF_PROJECTION_ROW_PARALLEL", "3f", asan_preload)

    if args.sparse_exec:
        import test_sparse_attention_scalar as tsa
        cases = [tsa.Case("mb", profile="multiblock"), tsa.Case("empty", profile="empty"),
                 tsa.Case("sub", profile="subnormal"), tsa.Case("full", profile="full"),
                 tsa.Case("ovf", variant="runtime-overflow")]
        stdin = "".join(c.line() + "\n" for c in cases)
        compare_simd_pair("sparse_attention", args.sparse_exec, stdin, "DF_ATTENTION_PARALLEL",
                          workers=(1, 4), asan_preload=asan_preload)
        compare_mxcsr("sparse_attention", args.sparse_exec, stdin, "DF_ATTENTION_PARALLEL", "3f", asan_preload, STD_MXCSR_MODES)

    if args.compressor_exec:
        import test_compressor_scalar as tcs
        cases = [tcs.FIXTURES[n] for n in ("standard-even", "mixed-group", "tie-signed-zero",
                                           "subnormal", "underflow", "product-overflow")]
        stdin = "".join(c.line() + "\n" for c in cases)
        compare_simd_pair("compressor", args.compressor_exec, stdin, "DF_ATTENTION_PARALLEL",
                          workers=(1, 4), asan_preload=asan_preload)
        compare_mxcsr("compressor", args.compressor_exec, stdin, "DF_ATTENTION_PARALLEL", "3f", asan_preload, STD_MXCSR_MODES)

    if args.full_indexer_exec:
        import test_full_indexer_scalar as tfis
        cases = [tfis.FIXTURES[n] for n in ("base", "wide-i96-varied", "negative-weights", "count-513-tie")
                 if n in tfis.FIXTURES]
        if not cases:
            cases = [c for c in tfis.FIXTURES.values() if not c.trace][:4]
        stdin = "".join(c.line() + "\n" for c in cases)
        compare_simd_pair("full_indexer", args.full_indexer_exec, stdin, "DF_ATTENTION_PARALLEL",
                          workers=(1, 4), asan_preload=asan_preload)
        compare_mxcsr("full_indexer", args.full_indexer_exec, stdin, "DF_ATTENTION_PARALLEL", "3f", asan_preload, STD_MXCSR_MODES)

    if args.reindex_indexer_exec:
        import test_reindex_indexer_scalar as tris
        cases = [tris.FIXTURES[n] for n in ("index-p7-ordinary", "pool-nonidentity-mapping",
                                           "index-n513-ordinary", "index-zero-p23-trace")
                 if n in tris.FIXTURES]
        stdin = "".join(tris.request_line(c) + "\n" for c in cases)
        compare_simd_pair("reindex_indexer", args.reindex_indexer_exec, stdin, "DF_ATTENTION_PARALLEL",
                          workers=(1, 4), asan_preload=asan_preload)
        compare_mxcsr("reindex_indexer", args.reindex_indexer_exec, stdin, "DF_ATTENTION_PARALLEL", "3f", asan_preload, STD_MXCSR_MODES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quant-exec", type=Path)
    parser.add_argument("--fp8-exec", type=Path)
    parser.add_argument("--core-exec", type=Path)
    parser.add_argument("--mhc-exec", type=Path)
    parser.add_argument("--bf16-exec", type=Path)
    parser.add_argument("--sparse-exec", type=Path)
    parser.add_argument("--compressor-exec", type=Path)
    parser.add_argument("--full-indexer-exec", type=Path)
    parser.add_argument("--reindex-indexer-exec", type=Path)
    parser.add_argument("--model-runner-exec", type=Path)
    parser.add_argument("--asan-preload", default=None)
    parser.add_argument("--workers", type=parse_workers, default=None)
    args = parser.parse_args()
    ran = 0
    if args.quant_exec and args.fp8_exec:
        check_quant(args.quant_exec, args.fp8_exec, args.asan_preload)
        ran += 1
    if any((args.core_exec, args.mhc_exec, args.bf16_exec, args.sparse_exec,
            args.compressor_exec, args.full_indexer_exec, args.reindex_indexer_exec)):
        check_core_and_attn(args, args.asan_preload)
        ran += 1
    if args.model_runner_exec:
        check_model_runner(args.model_runner_exec, args.asan_preload,
                           WORKERS if args.workers is None else args.workers)
        ran += 1
    if ran == 0:
        raise SystemExit("no executors supplied")
    print(f"kernels.avx512_parity: PASS ({ran} groups)")


if __name__ == "__main__":
    main()
