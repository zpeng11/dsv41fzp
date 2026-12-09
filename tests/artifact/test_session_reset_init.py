#!/usr/bin/env python3
"""P0095 tests: in-place reset(), DF_SESSION_INIT_PARALLEL=1, and DF_ARTIFACT_PREFETCH."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "artifact", ROOT / "tests" / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import model_fixture as fixture  # noqa: E402
import test_artifact_load_parallel as par_lib  # noqa: E402
from serve.runner_client import RunnerClient, RunnerError  # noqa: E402
from tools import ckpt_lib  # noqa: E402


def build_clean_env(overrides, asan_preload=None, extra_preload=None):
    env = par_lib.build_env(overrides, asan_preload=asan_preload,
                            extra_preload=extra_preload)
    env.pop("DF_SESSION_INIT_PARALLEL", None)
    env.pop("DF_ARTIFACT_PREFETCH", None)
    env.update(overrides)
    return env


def run_oneshot(exe, checkpoint, tables, logits_path, env_overrides, asan_preload):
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
        cmd, capture_output=True, text=True,
        env=build_clean_env(env_overrides, asan_preload=asan_preload),
        timeout=1200,
    )
    if "False leaks are possible" in proc.stderr:
        raise AssertionError(f"LSan error: {proc.stderr}")
    return proc


def check_parallel_init_and_prefetch_parity(exe, work, built, asan_preload):
    configs = [
        ("serial", {}),
        ("init-toggle-only", {"DF_SESSION_INIT_PARALLEL": "1"}),
        *[
            (f"init-w{w}", {"DF_SESSION_INIT_PARALLEL": "1",
                            "DF_CPU_THREADPOOL": "1", "DF_CPU_THREADS": str(w)})
            for w in (1, 2, 4, 8)
        ],
        ("init-w4-phys", {"DF_SESSION_INIT_PARALLEL": "1",
                          "DF_CPU_THREADPOOL": "1", "DF_CPU_THREADS": "4",
                          "DF_CPU_AFFINITY": "physical"}),
        ("prefetch-invalid", {"DF_ARTIFACT_PREFETCH": "invalid"}),
        ("prefetch-seq", {"DF_ARTIFACT_PREFETCH": "sequential"}),
        ("prefetch-willneed", {"DF_ARTIFACT_PREFETCH": "willneed",
                               "DF_SESSION_INIT_PARALLEL": "1",
                               "DF_CPU_THREADPOOL": "1", "DF_CPU_THREADS": "4"}),
    ]

    def run_one(item):
        tag, overrides = item
        logits = work / f"{tag}.logits.bin"
        res = run_oneshot(exe, built["checkpoint"], built["tables"], logits,
                          overrides, asan_preload)
        if res.returncode != 0:
            raise AssertionError(f"{tag} failed rc={res.returncode}: {res.stderr}")
        return tag, res.stdout, logits.read_bytes()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_one, configs))

    _, ref_stdout, ref_bytes = results[0]
    for tag, stdout, raw in results[1:]:
        if stdout != ref_stdout or raw != ref_bytes:
            raise AssertionError(f"{tag} output or logits differ from serial baseline")


def check_parallel_init_rejection_and_mxcsr(exe, work, built, asan_preload):
    layout = built["layout"]
    cases = (
        ("nan-expert-scale", "layers.39.ffn.experts.0.w1.scale", 0, b"\xff",
         "NaN expert weight scale codes are not accepted"),
        ("nan-wq-a", "layers.15.attn.wq_a.weight", 0, b"\x7f",
         "NaN FP8 matrix weight codes are not accepted"),
        ("nan-head", "head.weight", 0, b"\xc0\x7f",
         "model IO head weights must be finite BF16"),
    )
    bad_dirs = {}
    for label, tensor_name, offset, bad_bytes, expected_msg in cases:
        ckpt = par_lib.make_corrupted_checkpoint(
            built["checkpoint"], work / f"bad-{label}", layout,
            tensor_name, offset, bad_bytes[0],
        )
        if len(bad_bytes) > 1:
            t = ckpt_lib.bind(ckpt, layout)[tensor_name]
            import os
            fd = os.open(t.path, os.O_RDWR)
            try:
                os.pwrite(fd, bad_bytes, t.offset + offset)
            finally:
                os.close(fd)
        bad_dirs[label] = ckpt
        for par in ("0", "1"):
            logits = work / f"bad-{label}-p{par}.logits.bin"
            env = {"DF_SESSION_INIT_PARALLEL": par, "DF_CPU_THREADPOOL": "1",
                   "DF_CPU_THREADS": "4"}
            res = run_oneshot(exe, ckpt, built["tables"], logits, env, asan_preload)
            if res.returncode == 0 or res.returncode == 86:
                raise AssertionError(
                    f"{label} (par={par}) unexpected rc={res.returncode}: {res.stderr}")
            if expected_msg not in res.stderr:
                raise AssertionError(
                    f"{label} (par={par}) missing {expected_msg!r}: {res.stderr!r}")

    probe_so = par_lib.compile_mxcsr_probe(work)
    for mxcsr in par_lib.MXCSR_STATES:
        observed = {}
        for par in ("0", "1"):
            out_file = work / f"mxcsr-init-{mxcsr}-p{par}.txt"
            env = build_clean_env(
                {
                    "DF_SESSION_INIT_PARALLEL": par,
                    "DF_ARTIFACT_PREFETCH": "willneed" if par == "1" else "0",
                    "DF_CPU_THREADPOOL": "1",
                    "DF_CPU_THREADS": "4",
                    "DF_TEST_MXCSR": mxcsr,
                    "DF_TEST_MXCSR_OUT": str(out_file),
                },
                asan_preload=asan_preload,
                extra_preload=probe_so,
            )
            proc = subprocess.run(
                [str(exe), "--serve-stdio",
                 "--checkpoint", str(built["checkpoint"]),
                 "--engram-tables", str(built["tables"]), "--capacity", "1"],
                input='{"id":"bye","op":"shutdown"}\n',
                capture_output=True, text=True, env=env, timeout=300,
            )
            if proc.returncode != 0:
                raise AssertionError(
                    f"MXCSR probe failed mxcsr={mxcsr} par={par}: {proc.stderr}")
            observed[par] = out_file.read_text().strip()
        if observed["0"] != observed["1"]:
            raise AssertionError(f"MXCSR mismatch for {mxcsr}: {observed}")

    for mxcsr in ("0x7FBF", "0x9FC0"):
        observed = {}
        for par in ("0", "1"):
            out_file = work / f"mxcsr-err-{mxcsr}-p{par}.txt"
            env = build_clean_env(
                {
                    "DF_SESSION_INIT_PARALLEL": par,
                    "DF_CPU_THREADPOOL": "1",
                    "DF_CPU_THREADS": "4",
                    "DF_TEST_MXCSR": mxcsr,
                    "DF_TEST_MXCSR_OUT": str(out_file),
                },
                asan_preload=asan_preload,
                extra_preload=probe_so,
            )
            proc = subprocess.run(
                [str(exe), "--serve-stdio",
                 "--checkpoint", str(bad_dirs["nan-expert-scale"]),
                 "--engram-tables", str(built["tables"]), "--capacity", "1"],
                input='{"id":"bye","op":"shutdown"}\n',
                capture_output=True, text=True, env=env, timeout=300,
            )
            if proc.returncode in (0, 77, 86):
                raise AssertionError(
                    f"MXCSR error probe failed mxcsr={mxcsr} par={par} rc={proc.returncode}")
            observed[par] = out_file.read_text().strip()
        if observed["0"] != observed["1"]:
            raise AssertionError(f"MXCSR error mismatch for {mxcsr}: {observed}")


def check_stdio_inplace_reset_and_atomicity(exe, work, built, asan_preload):
    fresh_a_logits = work / "fresh-a.logits.bin"
    fresh_b_logits = work / "fresh-b.logits.bin"
    for prompt, cap, lp in (([3, 4], 4, fresh_a_logits), ([5, 6], 4, fresh_b_logits)):
        res = subprocess.run(
            [str(exe), "--checkpoint", str(built["checkpoint"]),
             "--engram-tables", str(built["tables"]),
             "--tokens", ",".join(str(t) for t in prompt),
             "--capacity", str(cap), "--generate", "1", "--logits", str(lp)],
            capture_output=True, text=True,
            env=build_clean_env({}, asan_preload=asan_preload), check=True,
        )
    ref_a = fresh_a_logits.read_bytes()
    ref_b = fresh_b_logits.read_bytes()

    client = RunnerClient(
        str(exe), str(built["checkpoint"]), str(built["tables"]), capacity=4,
        env=build_clean_env({"DF_SESSION_INIT_PARALLEL": "1",
                             "DF_CPU_THREADPOOL": "1", "DF_CPU_THREADS": "4"},
                            asan_preload=asan_preload),
    )
    try:
        a1 = work / "stdio-a1.logits.bin"
        ev_a1 = list(client.generate_stream(
            "a1", [3, 4], 2,
            sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
            stop_token_ids=[], reset=True,
            extensions={"logits": {"path": str(a1)}},
        ))
        assert a1.read_bytes() == ref_a

        # Alternate independent conversation B via reset=True (same capacity -> in-place).
        b1 = work / "stdio-b1.logits.bin"
        ev_b1 = list(client.generate_stream(
            "b1", [5, 6], 2,
            sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
            stop_token_ids=[], reset=True,
            extensions={"logits": {"path": str(b1)}},
        ))
        assert b1.read_bytes() == ref_b
        assert ev_b1[-1]["metrics"]["reset_seconds"] >= 0.0

        # Explicit reset -> repeat A -> verify bit-identical logits & tokens.
        r_ok = client.reset("r1")
        assert r_ok["position"] == 0 and r_ok["capacity"] == 4
        a2 = work / "stdio-a2.logits.bin"
        ev_a2 = list(client.generate_stream(
            "a2", [3, 4], 2,
            sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
            stop_token_ids=[], reset=False,
            extensions={"logits": {"path": str(a2)}},
        ))
        assert a2.read_bytes() == ref_a
        assert [e["output_token_id"] for e in ev_a1 if e["type"] == "token"] == \
               [e["output_token_id"] for e in ev_a2 if e["type"] == "token"]

        # Atomic rejection on oversized capacity change leaves existing session intact.
        try:
            client.reset("r-bad", capacity=1 << 30)
        except RunnerError as err:
            assert err.code == "invalid_request"
            assert client.session_valid and client.capacity == 4
        else:
            raise AssertionError("oversized capacity reset was expected to fail")
        pong = client.ping("p-after-bad")
        assert pong["position"] == 3 and pong["capacity"] == 4 and pong["session_valid"]

        # Valid capacity change succeeds and preserves bit-exact logits.
        r_cap = client.reset("r-cap6", capacity=6)
        assert r_cap["capacity"] == 6 and r_cap["position"] == 0
        a3 = work / "stdio-a3.logits.bin"
        list(client.generate_stream(
            "a3", [3, 4], 2,
            sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
            stop_token_ids=[], reset=False,
            extensions={"logits": {"path": str(a3)}},
        ))
        assert a3.read_bytes() == ref_a
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--asan-preload", default=None)
    args = parser.parse_args()
    exe = args.exe.resolve()

    with tempfile.TemporaryDirectory(prefix="session-reset-init-") as tmp:
        work = Path(tmp)
        built = fixture.prepare(work, fixture.TEST_SHAPE, steps=8)
        check_parallel_init_and_prefetch_parity(exe, work, built, args.asan_preload)
        check_parallel_init_rejection_and_mxcsr(exe, work, built, args.asan_preload)
        check_stdio_inplace_reset_and_atomicity(exe, work, built, args.asan_preload)

    print("artifact.session_reset_init: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
