#!/usr/bin/env python3
"""P0029 shared-expert source mutations; only completed numeric differences count."""

import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_shared_expert as expected_helpers  # noqa: E402
from ref import shared_expert as formal  # noqa: E402


LINEAR_CALL = '''        output.append(fp8_grouped_dot(
            codes,
            matrix.w_codes[weight_offset:weight_offset + matrix.k],
            scales,
            matrix.scale_b[scale_offset:scale_offset + scale_stride],
            output="bf16",
        ))'''

PROJECTION_ONLY_LINEAR_CALL = '''        if truncate:
            value = fp8_grouped_dot(
                codes,
                matrix.w_codes[weight_offset:weight_offset + matrix.k],
                scales,
                matrix.scale_b[scale_offset:scale_offset + scale_stride],
                output="fp32",
            )
            output.append(struct.unpack("<I", struct.pack("<f", value))[0] >> 16)
        else:
            output.append(fp8_grouped_dot(
                codes,
                matrix.w_codes[weight_offset:weight_offset + matrix.k],
                scales,
                matrix.scale_b[scale_offset:scale_offset + scale_stride],
                output="bf16",
            ))'''

MUTATIONS = (
    ("wrong-scale-row", ((
        "scale_offset = (row // 32) * scale_stride",
        "scale_offset = 0",
    ),)),
    ("swap-w1-w3", ((
        "gate = _linear(input_codes, input_scales, w1)\n"
        "    up = _linear(input_codes, input_scales, w3)",
        "gate = _linear(input_codes, input_scales, w3)\n"
        "    up = _linear(input_codes, input_scales, w1)",
    ),)),
    ("truncate-projection-bf16", (
        ("from collections.abc import Sequence", "import struct\nfrom collections.abc import Sequence"),
        ("def _linear(codes, scales, matrix: FP8Matrix)",
         "def _linear(codes, scales, matrix: FP8Matrix, *, truncate=False)"),
        (LINEAR_CALL, PROJECTION_ONLY_LINEAR_CALL),
        ("gate = _linear(input_codes, input_scales, w1)\n"
         "    up = _linear(input_codes, input_scales, w3)",
         "gate = _linear(input_codes, input_scales, w1, truncate=True)\n"
         "    up = _linear(input_codes, input_scales, w3, truncate=True)"),
    )),
    ("omit-second-activation-quant", ((
        "hidden_codes, hidden_scales = act_quant(hidden)",
        "hidden_codes, hidden_scales = input_codes, input_scales",
    ),)),
)


def assert_expected(actual, expected):
    """Require the pristine public entries to match every independent boundary."""
    for field in ("input_codes", "input_scales", "gate_bf16", "up_bf16",
                  "hidden_codes", "hidden_scales", "output_bf16"):
        if getattr(actual, field) != expected[field]:
            raise RuntimeError(f"pristine trace differs from independent {field} expectation")
    for field in expected_helpers.BRIDGE_FIELDS:
        if getattr(actual.bridge, field) != expected["bridge"][field]:
            raise RuntimeError(f"pristine trace differs from independent bridge.{field} expectation")


def load_mutant(path, source, slug):
    """Execute one temporary source module without retaining a sys.modules entry."""
    name = f"_p0029_shared_expert_mutant_{slug.replace('-', '_')}"
    if name in sys.modules:
        raise RuntimeError(f"temporary module name already present: {name}")
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    if name in sys.modules:
        raise RuntimeError(f"temporary module leaked into sys.modules: {name}")
    return module


def convert_args(module, args):
    matrices = tuple(module.FP8Matrix(item.n, item.k, item.w_codes, item.scale_b)
                     for item in args[1:])
    return (args[0], *matrices)


def completed_probe(module, args):
    direct = module.shared_expert(*args)
    traced = module.trace_shared_expert(*args)
    if direct != traced.output_bf16:
        raise RuntimeError("ordinary and trace entries completed with different outputs")
    return direct, traced


def differences(formal_trace, mutant_trace, formal_direct, mutant_direct):
    fields = [("direct_output", formal_direct, mutant_direct)]
    fields.extend((name, getattr(formal_trace, name), getattr(mutant_trace, name))
                  for name in ("gate_bf16", "up_bf16", "hidden_codes",
                               "hidden_scales", "output_bf16"))
    records = []
    for name, correct, wrong in fields:
        changed = [index for index, pair in enumerate(zip(correct, wrong))
                   if pair[0] != pair[1]]
        if len(correct) != len(wrong):
            raise RuntimeError(f"{name} length changed rather than completing normally")
        if changed:
            first = changed[0]
            records.append({
                "field": name,
                "count": len(changed),
                "first_index": first,
                "formal": correct[first],
                "mutant": wrong[first],
            })
    return records


def main():
    source_path = ROOT / "ref" / "shared_expert.py"
    source_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    pristine_source = source_path.read_text()
    args = expected_helpers.fixture(64, 64)
    scale_cols = args[1].k // 32
    if args[1].scale_b[:scale_cols] == args[1].scale_b[scale_cols:2 * scale_cols]:
        raise RuntimeError("row-32 sensitivity case lacks distinct scale rows")

    independent = expected_helpers.expected_shared_expert(*args)
    formal_direct, formal_trace = completed_probe(formal, args)
    assert_expected(formal_trace, independent)
    if formal_direct != independent["output_bf16"]:
        raise RuntimeError("pristine ordinary result differs from independent expectation")

    evidence = []
    formal_module = sys.modules.get("ref.shared_expert")
    with tempfile.TemporaryDirectory(prefix="p0029-shared-expert-sensitivity-") as directory:
        for slug, edits in MUTATIONS:
            source = pristine_source
            for anchor, replacement in edits:
                if source.count(anchor) != 1:
                    raise RuntimeError(f"{slug}: mutation anchor is not unique")
                source = source.replace(anchor, replacement)
            mutant = load_mutant(Path(directory) / f"{slug}.py", source, slug)
            mutant_args = convert_args(mutant, args)
            mutant_direct, mutant_trace = completed_probe(mutant, mutant_args)
            changed = differences(formal_trace, mutant_trace, formal_direct, mutant_direct)
            changed_fields = {record["field"] for record in changed}
            if "direct_output" not in changed_fields or "output_bf16" not in changed_fields:
                raise RuntimeError(f"{slug}: completed formal output did not change")
            evidence.append({
                "class": slug,
                "case": {"d": 64, "h": 64},
                "differences": changed,
                "formal_output": list(formal_direct),
                "mutant_output": list(mutant_direct),
            })

    if hashlib.sha256(source_path.read_bytes()).hexdigest() != source_digest:
        raise RuntimeError("formal shared-expert source changed during sensitivity run")
    if sys.modules.get("ref.shared_expert") is not formal_module:
        raise RuntimeError("formal shared-expert module identity was polluted")
    leaked = [name for name in sys.modules if name.startswith("_p0029_shared_expert_mutant_")]
    if leaked:
        raise RuntimeError(f"temporary modules leaked: {leaked}")
    print("P0029_SHARED_EXPERT_SENSITIVITY " +
          json.dumps(evidence, separators=(",", ":"), sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
