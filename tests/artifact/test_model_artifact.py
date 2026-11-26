#!/usr/bin/env python3
"""P0080 artifact acceptance.

The parity suite builds the small real-safetensors checkpoint and the structural
Engram tables once, then delegates the three-step comparison to the
``model_runner`` spec: the spec recomputes the full reference from the same
checkpoint and the workdir table, so no oracle is duplicated here.  The
contract suite reuses the same fixture and runs one executable that covers the
public entry and the internal small-shape access.

    python3 tests/artifact/test_model_artifact.py --suite parity \
        --exe build/.../df_model_runner_exec
    python3 tests/artifact/test_model_artifact.py --suite contract \
        --exe build/.../df_model_artifact_contract
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "artifact", ROOT / "tests" / "tools",
               ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn", ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import model_fixture as fixture  # noqa: E402
from tools import ckpt_lib  # noqa: E402

STEPS = 3
ROW_HISTORY = 8


def parity(exe):
    spec = ckpt_lib.load_spec("model_runner")
    if tuple(spec.TEST_SHAPE) != fixture.TEST_SHAPE:
        raise SystemExit(f"model_runner TEST_SHAPE {spec.TEST_SHAPE} differs "
                         f"from the artifact fixture {fixture.TEST_SHAPE}")
    with tempfile.TemporaryDirectory(prefix="artifact-parity-") as scratch:
        work = Path(scratch)
        built = fixture.prepare(work, spec.TEST_SHAPE, steps=ROW_HISTORY)
        report = ckpt_lib.check(spec, built["checkpoint"], [exe], steps=STEPS,
                                test_shape=True, workdir=work)
    coverage = report.get("coverage", {})
    if (not report["pass"] or report["comparisons"] <= 0 or
            coverage.get("reference_steps") != STEPS or
            coverage.get("generate") != STEPS - 1):
        raise SystemExit(f"parity report is incomplete: {report}")
    print(f"artifact parity: PASS {report['comparisons']} comparisons, "
          f"{STEPS} steps, {report['seconds']} s")


def contract(exe):
    with tempfile.TemporaryDirectory(prefix="artifact-contract-") as scratch:
        work = Path(scratch)
        built = fixture.prepare(work)
        tensor_layout = built["layout"]
        checkpoint = built["checkpoint"]

        missing = fixture.copy_index(
            checkpoint, work / "missing",
            lambda weight_map: weight_map.pop("norm.weight"))

        bad_layout = dict(tensor_layout)
        bad_layout["norm.weight"] = (("BF16",),
                                     (fixture.TEST_SHAPE[0] + 1,))
        wrong_shape = fixture.write_checkpoint(work / "wrong-shape", bad_layout)

        empty = work / "empty"
        empty.mkdir()
        plain_file = work / "plain-file"
        plain_file.write_text("not a checkpoint")

        probe = fixture.probe_bytes(checkpoint, tensor_layout).hex()
        command = [str(exe), "--valid", str(checkpoint),
                   "--missing", str(missing),
                   "--wrong-shape", str(wrong_shape),
                   "--empty", str(empty), "--file", str(plain_file),
                   "--probe", probe]
        result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or result.stderr:
        raise SystemExit(f"contract executable failed rc={result.returncode}: "
                         f"{result.stderr.strip()}")
    if "model_artifact_contract: PASS" not in result.stdout:
        raise SystemExit(f"contract response: {result.stdout!r}")
    print("artifact contract: PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("parity", "contract"), required=True)
    parser.add_argument("--exe", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.suite == "parity":
            parity(args.exe.absolute())
        else:
            contract(args.exe.absolute())
    except ckpt_lib.CheckFailure as error:
        print(f"artifact {args.suite}: FAIL {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
