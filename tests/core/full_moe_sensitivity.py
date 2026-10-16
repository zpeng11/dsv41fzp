#!/usr/bin/env python3
"""P0031 full-MoE source mutations; only completed numeric differences count.

Temporary source variants of ref/full_moe.py are executed from a private copy;
the accepted oracle is never edited and its digest is checked before and after.
Cases and expectations come from the independent machinery of the full-MoE
combination suite, so no expectation calls the module under test.

Real-composition variants run the actual routed and shared branches on the
accepted fixtures.  A join variant whose real cases do not separate it is
instead proven by a directed private injection of branch outputs: both public
entries still run to completion, and the same-case correct baseline is the
independent join of exactly those injected outputs.
"""

import contextlib
import hashlib
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tests" / "quant"))

import test_full_moe as expected_helpers  # noqa: E402
from ref import full_moe as formal  # noqa: E402

D = 32

WIDEN_ROUTED = "    partials = tuple(_unsigned(value, 32) for value in routed_bits)"
JOIN_ADD = "    merged_bits = _accumulate(partials, shared)"
FINAL_CONVERT = ("    return merged_bits, tuple(fp32_bits_to_bf16(value) "
                 "for value in merged_bits)")
ORDINARY_SHARED = ("        shared_bf16 = shared_expert(inputs, shared_w1, "
                   "shared_w2, shared_w3)")
TRACE_SHARED = "        shared_bf16 = shared_result.output_bf16"

VARIANTS = (
    {
        "slug": "omit-shared",
        "injection": False,
        "requires_join_change": True,
        "edits": (
            (ORDINARY_SHARED,
             "        shared_expert(inputs, shared_w1, shared_w2, shared_w3)\n"
             "        shared_bf16 = (0,) * gate.k"),
            (TRACE_SHARED,
             "        shared_bf16 = (0,) * len(shared_result.output_bf16)"),
        ),
    },
    {
        "slug": "duplicate-shared",
        "injection": True,
        "requires_join_change": True,
        "edits": ((
            JOIN_ADD,
            "    merged_bits = _accumulate(_accumulate(partials, shared), shared)",
        ),),
    },
    {
        "slug": "early-routed-bf16-rounding",
        "injection": True,
        "requires_join_change": True,
        "edits": ((
            WIDEN_ROUTED,
            "    partials = tuple(fp32_bits_to_bf16(_unsigned(value, 32)) << 16\n"
            "                    for value in routed_bits)",
        ),),
    },
    {
        "slug": "truncating-final-conversion",
        "injection": True,
        "requires_join_change": False,
        "edits": ((
            FINAL_CONVERT,
            "    return merged_bits, tuple(_unsigned(value, 32) >> 16\n"
            "                             for value in merged_bits)",
        ),),
    },
)

CHECKED_FIELDS = ("merged_bits", "output_bf16")
BRANCH_NAMES = ("routed", "trace_routed", "shared_expert", "trace_shared_expert")

# Directed injection material: low mantissa bits above the BF16 rounding
# boundary, so truncation and early BF16 rounding both move the joined value.
INJECT_ROUTED = tuple(0x3F80C000 if index % 2 else 0xBF808001 for index in range(D))
INJECT_SHARED = tuple(0x3C00 if index % 2 else 0xBC00 for index in range(D))


def call_entries(module, args, kwargs):
    """Complete both public entries; any raise is an error, never a detection."""
    direct = module.moe(*args, **kwargs)
    traced = module.trace_moe(*args, **kwargs)
    if direct != traced.output_bf16:
        raise RuntimeError("ordinary and trace entries completed with different outputs")
    return direct, traced


def differences(formal_direct, formal_trace, mutant_direct, mutant_trace):
    """Record completed numeric differences between accepted and mutant results."""
    fields = [("direct_output", formal_direct, mutant_direct)]
    fields.extend((name, getattr(formal_trace, name), getattr(mutant_trace, name))
                  for name in CHECKED_FIELDS)
    records = []
    for name, correct, wrong in fields:
        if len(correct) != len(wrong):
            raise RuntimeError(f"{name} length changed rather than completing normally")
        changed = [index for index, pair in enumerate(zip(correct, wrong))
                   if pair[0] != pair[1]]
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


def load_mutant(path, source, slug):
    """Execute one temporary source module without retaining a sys.modules entry."""
    name = f"_p0031_full_moe_mutant_{slug.replace('-', '_')}"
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


def mutated_source(pristine, slug, edits):
    source = pristine
    for anchor, replacement in edits:
        if source.count(anchor) != 1:
            raise RuntimeError(f"{slug}: mutation anchor is not unique")
        source = source.replace(anchor, replacement)
    return source


@contextlib.contextmanager
def injected_branches(module, routed_bits, shared_bf16):
    """Replace only the branch outputs of one module object; both entries still run."""
    replacements = {
        "routed": lambda *args, **kwargs: routed_bits,
        "trace_routed": lambda *args, **kwargs: types.SimpleNamespace(
            output_bits=routed_bits),
        "shared_expert": lambda *args, **kwargs: shared_bf16,
        "trace_shared_expert": lambda *args, **kwargs: types.SimpleNamespace(
            output_bf16=shared_bf16),
    }
    saved = {name: getattr(module, name) for name in BRANCH_NAMES}
    try:
        for name, value in replacements.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in saved.items():
            setattr(module, name, value)


def build_cases():
    """Fixed text and image cases with their independent same-case baselines."""
    cases = []
    for label, maker in (("text", expected_helpers.make_text_case),
                         ("image", expected_helpers.make_image_case)):
        args, kwargs = maker()
        if not isinstance(args, tuple) or len(args) != 7:
            raise RuntimeError(f"{label}: case args are not the seven moe() positions")
        if not isinstance(kwargs, dict):
            raise RuntimeError(f"{label}: case kwargs are not a mapping")
        expected = expected_helpers.expected_case(args, kwargs)
        for name in CHECKED_FIELDS:
            if name not in expected:
                raise RuntimeError(f"{label}: independent expectation lacks {name}")
        direct, trace = call_entries(formal, args, kwargs)
        for name in CHECKED_FIELDS:
            if getattr(trace, name) != expected[name]:
                raise RuntimeError(f"{label}: pristine trace differs from {name}")
        if direct != expected["output_bf16"]:
            raise RuntimeError(f"{label}: pristine ordinary result differs from baseline")
        if not any(expected["output_bf16"]):
            raise RuntimeError(f"{label}: case output is entirely zero")
        cases.append((label, args, kwargs, expected, direct, trace))
    return tuple(cases)


def injected_counterexample(mutant, slug):
    """Directed private join probe: injected branch outputs, both entries completing."""
    args, kwargs = expected_helpers.make_text_case()
    merged, output = expected_helpers.independent_merge(INJECT_ROUTED, INJECT_SHARED)
    with injected_branches(formal, INJECT_ROUTED, INJECT_SHARED):
        formal_direct, formal_trace = call_entries(formal, args, kwargs)
    if formal_trace.merged_bits != merged or formal_direct != output:
        raise RuntimeError(f"{slug}: injected baseline disagrees with independent join")
    with injected_branches(mutant, INJECT_ROUTED, INJECT_SHARED):
        mutant_direct, mutant_trace = call_entries(mutant, args, kwargs)
    changed = differences(formal_direct, formal_trace, mutant_direct, mutant_trace)
    if "output_bf16" not in {record["field"] for record in changed}:
        raise RuntimeError(f"{slug}: injected probe did not change the final result")
    return {
        "class": slug,
        "evidence": "private-join-injection",
        "case": "injected-branch-outputs",
        "differences": changed,
        "formal_output": list(formal_direct),
        "mutant_output": list(mutant_direct),
    }


def main():
    source_path = ROOT / "ref" / "full_moe.py"
    source_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    pristine_source = source_path.read_text()
    cases = build_cases()

    evidence = []
    summary = []
    formal_module = sys.modules.get("ref.full_moe")
    with tempfile.TemporaryDirectory(prefix="p0031-full-moe-sensitivity-") as directory:
        for variant in VARIANTS:
            slug = variant["slug"]
            source = mutated_source(pristine_source, slug, variant["edits"])
            mutant = load_mutant(Path(directory) / f"{slug}.py", source, slug)
            real = []
            for label, args, kwargs, expected, formal_direct, formal_trace in cases:
                mutant_direct, mutant_trace = call_entries(mutant, args, kwargs)
                changed = differences(formal_direct, formal_trace,
                                      mutant_direct, mutant_trace)
                if expected["output_bf16"] != formal_direct:
                    raise RuntimeError(f"{slug}/{label}: baseline drifted during run")
                fields = {record["field"] for record in changed}
                if "output_bf16" not in fields:
                    continue
                if variant["requires_join_change"] and "merged_bits" not in fields:
                    raise RuntimeError(
                        f"{slug}/{label}: final result moved without a join change")
                real.append({
                    "class": slug,
                    "evidence": "real-composition",
                    "case": label,
                    "differences": changed,
                    "formal_output": list(formal_direct),
                    "mutant_output": list(mutant_direct),
                })
            if real:
                evidence.extend(real)
            elif variant["injection"]:
                evidence.append(injected_counterexample(mutant, slug))
            else:
                raise RuntimeError(f"{slug}: no completed numeric counterexample found")
            summary.append((slug, len(real),
                            [record["evidence"] for record in evidence
                             if record["class"] == slug][0]))

    if hashlib.sha256(source_path.read_bytes()).hexdigest() != source_digest:
        raise RuntimeError("formal full-MoE source changed during sensitivity run")
    if sys.modules.get("ref.full_moe") is not formal_module:
        raise RuntimeError("formal full-MoE module identity was polluted")
    leaked = [name for name in sys.modules if name.startswith("_p0031_full_moe_mutant_")]
    if leaked:
        raise RuntimeError(f"temporary modules leaked: {leaked}")
    print(f"P0031_FULL_MOE_SENSITIVITY variants={len(VARIANTS)} cases={len(cases)} "
          f"records={len(evidence)} " +
          json.dumps(evidence, separators=(",", ":"), sort_keys=True), flush=True)
    for slug, real_count, kind in summary:
        print(f"  {slug}: real-counterexamples={real_count} evidence={kind}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
