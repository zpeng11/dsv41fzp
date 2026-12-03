#!/usr/bin/env python3
"""P0080/P0083/P0085 artifact, text-entry and model profiling acceptance.

The parity suite builds the small real-safetensors checkpoint, the structural
Engram tables and a character tokenizer once, then delegates the multi-step
comparison to the ``model_runner`` spec: the spec recomputes the full reference
from the same checkpoint and the workdir table, so no oracle is duplicated here.
The same fixture then drives ``tools/text_generate.py`` over the test-shape
runner; its prompt tokens, generated ids and logits must match that reference
run, so the text entry shares the parity numbers instead of repeating an oracle.
The contract suite reuses the same fixture and runs one executable that covers
the public entry and the internal small-shape access.

    python3 tests/artifact/test_model_artifact.py --suite parity \
        --exe build/.../df_model_runner_exec --text-entry tools/text_generate.py
    python3 tests/artifact/test_model_artifact.py --suite contract \
        --exe build/.../df_model_artifact_contract
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "artifact", ROOT / "tests" / "tools",
               ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn", ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import model_fixture as fixture  # noqa: E402
import ref_cache  # noqa: E402
from tools import ckpt_lib  # noqa: E402

STEPS = fixture.STEPS
PROMPT = fixture.PROMPT_TOKENS
GENERATE = fixture.GENERATE
ROW_HISTORY = 8


def parity(exe, text_entry, *, no_ref_cache=False):
    spec = ckpt_lib.load_spec("model_runner")
    if tuple(spec.TEST_SHAPE) != fixture.TEST_SHAPE:
        raise SystemExit(f"model_runner TEST_SHAPE {spec.TEST_SHAPE} differs "
                         f"from the artifact fixture {fixture.TEST_SHAPE}")
    if (tuple(spec.TEST_PROMPT_TOKENS) != tuple(PROMPT) or
            spec.TEST_GENERATE != GENERATE or
            spec.TEST_STEPS != STEPS):
        raise SystemExit("model_runner prompt schedule differs from the fixture")
    with tempfile.TemporaryDirectory(prefix="artifact-parity-") as scratch:
        work = Path(scratch)
        built = fixture.prepare(work, spec.TEST_SHAPE, steps=ROW_HISTORY)
        reference_steps = spec._reference_steps

        def cached_reference(ctx, tables, prompt, steps, progress):
            if not ctx.test_shape:
                raise AssertionError("the test cache requires a synthetic context")

            def oracle():
                return [(step.logits_bits, step.greedy_token) for step in
                        reference_steps(ctx, tables, prompt, steps, progress)]

            rows = ref_cache.reference(
                "model-artifact", ctx.checkpoint,
                {"layout": spec.layout(ctx.shape), "shape": ctx.shape,
                 "prompt": prompt, "steps": steps, "capacity": spec.CAPACITY},
                oracle, materials=(built["tables"],), disabled=no_ref_cache)
            if len(rows) != steps or any(len(row) != ctx.shape[12] for row, _ in rows):
                raise AssertionError("incomplete reference artifact")
            return [spec.FirstStep(tuple(row), greedy) for row, greedy in rows]

        previous_profile = os.environ.get("DF_MODEL_PROFILE")
        os.environ["DF_MODEL_PROFILE"] = "1"
        try:
            with patch.object(spec, "_reference_steps", cached_reference):
                report = ckpt_lib.check(spec, built["checkpoint"], [exe],
                                        test_shape=True, workdir=work)
        finally:
            if previous_profile is None:
                os.environ.pop("DF_MODEL_PROFILE", None)
            else:
                os.environ["DF_MODEL_PROFILE"] = previous_profile
        if not report["pass"]:
            raise SystemExit(f"parity report is incomplete: {report}")
        coverage = report.get("coverage", {})
        if (report["comparisons"] <= 0 or
                coverage.get("reference_steps") != STEPS or
                coverage.get("tokens") != list(PROMPT) or
                coverage.get("generate") != GENERATE):
            raise SystemExit(f"parity report is incomplete: {report}")
        reference_logits = (work / "model-runner-logits-0.bin").read_bytes()
        text = text_consumer(work, built, exe, text_entry,
                             coverage["reference_greedy"], reference_logits)
    print(f"artifact parity: PASS {report['comparisons']} comparisons, "
          f"{len(PROMPT)} prompt + {GENERATE} feedback steps, "
          f"text entry {text} output tokens, {report['seconds']} s")


def text_consumer(work, built, exe, text_entry, reference_greedy, reference_logits):
    """Drive the text entry over the same fixture and compare with the parity run.

    The entry yields one output token per model step from the last prompt
    position on, so two prompt plus two feedback steps produce three outputs;
    the first prompt prediction stays in ``steps`` as an intermediate.
    """
    tokenizer = fixture.write_tokenizer(work / "tokenizer.json")
    expected_output = list(reference_greedy[len(PROMPT) - 1:])
    expected_text = fixture.token_text(expected_output)
    def run(profile, projection):
        prefix = "projection-on" if projection else ("profile-on" if profile else "profile-off")
        logits_path = work / f"{prefix}.logits.bin"
        metrics_path = work / f"{prefix}.metrics.json"
        command = [sys.executable, str(text_entry), "--runner", str(exe),
                   "--checkpoint", str(built["checkpoint"]),
                   "--engram-tables", str(built["tables"]),
                   "--tokenizer", str(tokenizer), "--text", fixture.PROMPT_TEXT,
                   "--capacity", str(STEPS), "--generate", str(GENERATE + 1),
                   "--logits", str(logits_path), "--metrics", str(metrics_path)]
        env = dict(os.environ, DF_MODEL_PROFILE=str(int(profile)),
                   DF_PROJECTION_ROW_PARALLEL=str(int(projection)),
                   DF_EXPERT_ROW_WORKERS="3")
        result = subprocess.run(command, capture_output=True, text=True, env=env)
        if result.returncode != 0:
            raise SystemExit(f"text entry {prefix} failed rc={result.returncode}: "
                             f"{result.stderr.strip()}")
        try:
            report = json.loads(result.stdout)
        except ValueError:
            raise SystemExit(f"text entry stdout is not JSON: {result.stdout!r}")
        if report.get("prompt_token_ids") != list(PROMPT):
            raise SystemExit(f"text prompt ids {report.get('prompt_token_ids')} "
                             f"!= {list(PROMPT)}")
        if report.get("generated_token_ids") != expected_output:
            raise SystemExit(f"text generated ids {report.get('generated_token_ids')} "
                             f"!= {expected_output}")
        steps = report.get("steps")
        if (not isinstance(steps, list) or len(steps) != STEPS or
                [step.get("position") for step in steps] != list(range(1, STEPS + 1)) or
                [step.get("greedy_token") for step in steps] != list(reference_greedy)):
            raise SystemExit(f"text steps differ from the parity run: {steps}")
        if logits_path.read_bytes() != reference_logits:
            raise SystemExit(f"text entry {prefix} logits differ from the parity run")
        if report.get("generated_text") != expected_text:
            raise SystemExit(f"text decode {report.get('generated_text')!r} "
                             f"!= {expected_text!r}")
        check_metrics(json.loads(metrics_path.read_text()), profile)
        return steps

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run, profile, projection) for profile, projection
                   in ((False, False), (True, False), (False, True))]
        outputs = [future.result() for future in futures]
    if any(steps != outputs[0] for steps in outputs[1:]):
        raise SystemExit("profiling or projection parallelism changes model steps")
    return len(expected_output)


def check_metrics(metrics, profile):
    """Check per-step attribution over the real small-shape model consumer."""
    steps = metrics.get("steps", [])
    if metrics.get("schema") != "df_model_run.metrics/1" or len(steps) != STEPS:
        raise SystemExit("model metrics schema or step count differs")
    layer_components = {"routed_experts", "shared_expert", "attention_projection",
                        "attention_body", "mhc"}
    for position, step in enumerate(steps, 1):
        phase = "prompt" if position <= len(PROMPT) else "generation"
        if step.get("position") != position or step.get("phase") != phase:
            raise SystemExit("model metrics position or phase differs")
        for key in ("lookup_seconds", "model_seconds", "output_seconds"):
            value = step.get(key)
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise SystemExit(f"invalid model metric {key}: {value}")
        if not profile:
            if "components" in step:
                raise SystemExit("disabled profiling emits components")
            continue
        components = step.get("components")
        if not isinstance(components, list) or not components:
            raise SystemExit("enabled profiling omits components")
        seen = set()
        seconds = 0.0
        for entry in components:
            if set(entry) != {"layer", "component", "calls", "seconds"}:
                raise SystemExit(f"invalid component fields: {entry}")
            layer, component = entry["layer"], entry["component"]
            if type(layer) is not int or not -1 <= layer < 40:
                raise SystemExit(f"invalid profile layer: {layer}")
            if not isinstance(component, str) or not component:
                raise SystemExit(f"invalid profile component: {component}")
            if (layer, component) in seen:
                raise SystemExit("duplicate layer/component metric")
            seen.add((layer, component))
            if type(entry["calls"]) is not int or entry["calls"] <= 0:
                raise SystemExit(f"invalid component call count: {entry}")
            if layer >= 0 and component == "attention_projection" and entry["calls"] != 2:
                raise SystemExit("attention profile must include input and output projection")
            value = entry["seconds"]
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise SystemExit(f"invalid component timing: {entry}")
            seconds += value
        required = {(layer, component) for layer in range(40)
                    for component in layer_components} | {(-1, "head")}
        if not required <= seen:
            raise SystemExit(f"missing layer/component metrics: {sorted(required - seen)}")
        if seconds > step["model_seconds"] + 1e-6:
            raise SystemExit("component timings double-count model time")
    model_seconds = sum(step["model_seconds"] for step in steps)
    if not math.isclose(metrics["summary"]["model_seconds"], model_seconds, abs_tol=1e-6):
        raise SystemExit("model timing summary differs from steps")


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
    parser.add_argument("--text-entry", type=Path,
                        help="tools/text_generate.py driven by the parity suite")
    parser.add_argument("--no-ref-cache", action="store_true")
    args = parser.parse_args()
    if args.suite == "parity" and args.text_entry is None:
        parser.error("--text-entry is required for the parity suite")
    try:
        if args.suite == "parity":
            parity(args.exe.absolute(), args.text_entry.absolute(),
                   no_ref_cache=args.no_ref_cache)
        else:
            contract(args.exe.absolute())
    except ckpt_lib.CheckFailure as error:
        print(f"artifact {args.suite}: FAIL {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
