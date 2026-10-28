#!/usr/bin/env python3
"""P0052 production-source fault sensitivity for compressed attention.

Each class is one unique textual substitution in a temporary copy of
``src/attn/compressed_attention.cpp``.  The copy is compiled once with the
Release flags from ``compile_commands.json`` and linked against the already
built static libraries.  The original tree is never modified.

A class is accepted only when the correct baseline matches the reviewed
``ref.compressed_attention._evaluate`` result, the mutant exits zero with a
protocol-valid response, and a directed contracted field differs numerically.
Rejection, a crash, a compile failure or a changed non-directed field is not a
numeric detection.  Raw return code, stdout and stderr are retained separately
for the baseline and every mutant.

Usage:
    python3 tests/attn/compressed_attention_sensitivity.py \
        --exe build/.../df_compressed_attention_exec \
        --build build/... --report scratch/p0052-production/sensitivity.json
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/attn/compressed_attention.cpp"
EXECUTOR = ROOT / "tests/attn/compressed_attention_exec.cpp"

INCLUDE_REWRITES = (
    ('#include "../core/attention_output_projection_detail.h"',
     f'#include "{ROOT}/src/core/attention_output_projection_detail.h"'),
    ('#include "../core/attention_projection_detail.h"',
     f'#include "{ROOT}/src/core/attention_projection_detail.h"'),
    ('#include "../core/bf16_grouped_linear_detail.h"',
     f'#include "{ROOT}/src/core/bf16_grouped_linear_detail.h"'),
    ('#include "../core/rope_detail.h"',
     f'#include "{ROOT}/src/core/rope_detail.h"'),
    ('#include "../quant/detail.h"',
     f'#include "{ROOT}/src/quant/detail.h"'),
    ('#include "../quant/fp8_linear_detail.h"',
     f'#include "{ROOT}/src/quant/fp8_linear_detail.h"'),
)


def load_driver():
    path = ROOT / "tests/attn/test_compressed_attention_scalar.py"
    spec = importlib.util.spec_from_file_location(
        "p0052_scalar_sensitivity_driver", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def mutations():
    """Unique real-source replacements with a directed detecting field."""
    return (
        ("qr-input",
         ("p1025-trace",),
         (("    df::attn::detail::evaluate_full_indexer(\n"
           "        input, qr, position, history.index, params.indexer,",
           "    df::attn::detail::evaluate_full_indexer(\n"
           "        input, input, position, history.index, params.indexer,"),),
         "selected"),
        ("forward-base",
         ("p3-trace",),
         (("  df::core::detail::evaluate_rope_qkv(\n"
           "      position, df::core::RopeProfile::kYarn, projected_q, "
           "projected_kv,",
           "  df::core::detail::evaluate_rope_qkv(\n"
           "      position, df::core::RopeProfile::kBase, projected_q, "
           "projected_kv,"),),
         "rotated_q"),
        ("inverse-base",
         ("p3-trace",),
         (("  df::core::detail::evaluate_rope_attention_inverse(\n"
           "      position, df::core::RopeProfile::kYarn, attention, "
           "inverse_rope, inverse,",
           "  df::core::detail::evaluate_rope_attention_inverse(\n"
           "      position, df::core::RopeProfile::kBase, attention, "
           "inverse_rope, inverse,"),),
         "inverse"),
        ("writeback-bypass",
         ("p3-trace",),
         (("  df::quant::dequantize_swa(codes, swa_data_shape, scales, "
           "swa_scale_shape,\n                            current);",
           "  df::quant::dequantize_swa(codes, swa_data_shape, scales, "
           "swa_scale_shape,\n                            current);\n"
           "  std::copy_n(rotated_kv.begin(), size.head_dim, current.begin());"),),
         "current_kv"),
        ("wrong-selected-row",
         ("sens-p3-trace",),
         (("    const auto row = static_cast<std::size_t>(slot);",
           "    const auto row = std::size_t{0};"),),
         "hidden"),
        ("offset-mapping",
         ("sens-p129-trace",),
         (("    values[size.local_slots + index] =\n"
           "        static_cast<std::int32_t>(size.source_rows + index);",
           "    values[size.local_slots + index] =\n"
           "        static_cast<std::int32_t>(index);"),),
         "indices"),
    )


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture_flags(entry):
    flags = entry.get("arguments")
    if flags is None:
        flags = shlex.split(entry["command"])
    source_file = entry.get("file")
    filtered = []
    index = 1
    while index < len(flags):
        value = flags[index]
        if value in ("-o", "-MT", "-MF", "-MQ"):
            index += 2
        elif value in ("-c", "-MD", "-MMD"):
            index += 1
        elif (source_file is not None and not value.startswith("-") and
              Path(value).resolve() == Path(source_file).resolve()):
            index += 1
        else:
            filtered.append(value)
            index += 1
    return flags[0], filtered


def execution_evidence(exe, cases, driver):
    started = time.time_ns()
    try:
        responses, evidence = driver.raw_execution(exe, cases)
    except driver.ExecutorFailure as error:
        responses, evidence = None, error.evidence
        evidence["failure"] = str(error)
    evidence.update({"started_ns": started, "finished_ns": time.time_ns(),
                     "fixtures": [case.name for case in cases]})
    if responses is not None:
        evidence["responses"] = responses
    return responses, evidence


def detect(name, cases, responses, expected_field, driver, evidence):
    attempts = []
    for case, response in zip(cases, responses):
        record = {"fixture": case.name, "response": response}
        attempts.append(record)
        if "error" in response:
            record["detection"] = "rejected-not-counted"
            continue
        differences = driver.numeric_mismatches(case, response)
        record["differing_fields"] = differences
        if not differences:
            record["detection"] = "completed-unchanged"
            continue
        if expected_field not in differences:
            record["detection"] = "directed-field-unchanged"
            continue
        record["detection"] = "completed-directed-numeric-mismatch"
        evidence["detection"] = {
            "fixture": case.name,
            "differing_fields": differences,
            "expected_field": expected_field,
            "kind": record["detection"],
        }
        evidence["attempts"] = attempts
        return True
    evidence["attempts"] = attempts
    raise AssertionError(f"{name}: no completed directed numeric detection")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="P0052 production compressed-attention source sensitivity")
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args(argv)
    if arguments.report.exists():
        parser.error("report target must not already exist")
    selected = [item for item in mutations()
                if not arguments.case or item[0] in arguments.case]
    if not selected or set(arguments.case) - {item[0] for item in selected}:
        parser.error("no matching P0052 source mutations")
    if not SOURCE.is_file() or not EXECUTOR.is_file():
        raise AssertionError("the production source or executor is missing")

    driver = load_driver()
    source = SOURCE.read_text()
    build = arguments.build.resolve()
    executable_path = arguments.exe.resolve()
    commands = json.loads(
        (build / "compile_commands.json").read_text())
    entry = next(
        (item for item in commands
         if Path(item["file"]).resolve() == SOURCE), None)
    if entry is None:
        raise AssertionError(
            "src/attn/compressed_attention.cpp is missing from "
            "compile_commands.json")
    compiler, flags = fixture_flags(entry)
    work_directory = Path(entry["directory"]).resolve()
    libraries = [build / "src" / name / f"libdf_{name}.a"
                 for name in ("attn", "core", "quant")]

    candidate_names = []
    for _, fixtures, _, _ in selected:
        for fixture in fixtures:
            if fixture not in candidate_names:
                candidate_names.append(fixture)
    candidates = [driver.FIXTURES[name] for name in candidate_names]
    report = {
        "plan": "P0052",
        "source": str(SOURCE),
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "driver": str(ROOT / "tests/attn/test_compressed_attention_scalar.py"),
        "numeric_module": str(
            ROOT / "tests/attn/compressed_attention_numeric.py"),
        "compile_commands": str(build / "compile_commands.json"),
        "compile_directory": str(work_directory),
        "baseline": {
            "path": str(executable_path),
            "sha256": digest(executable_path),
            "fixtures": candidate_names,
        },
        "libraries": {str(path): digest(path) for path in libraries},
        "mutations": [],
        "status": "running",
    }
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    try:
        baseline_responses, baseline_evidence = execution_evidence(
            executable_path, candidates, driver)
        report["baseline"]["execution"] = baseline_evidence
        if baseline_responses is None:
            raise AssertionError(baseline_evidence["failure"])
        for case, response in zip(candidates, baseline_responses):
            driver.check(case, response)
        with tempfile.TemporaryDirectory(
                prefix="p0052-compressed-attention-mutants-") as directory:
            work = Path(directory)
            for name, fixtures, substitutions, expected_field in selected:
                cases = [driver.FIXTURES[fixture] for fixture in fixtures]
                evidence = {"name": name, "fixtures": list(fixtures),
                            "expected_field": expected_field}
                report["mutations"].append(evidence)
                altered_source = source
                for old, new in substitutions:
                    if altered_source.count(old) != 1:
                        raise AssertionError(
                            f"{name}: expected one unique mutation site: {old!r}")
                    altered_source = altered_source.replace(old, new)
                for old, new in INCLUDE_REWRITES:
                    if altered_source.count(old) != 1:
                        raise AssertionError(
                            f"{name}: expected one include site: {old!r}")
                    altered_source = altered_source.replace(old, new)
                altered = work / f"{name}.cpp"
                altered.write_text(altered_source)
                executable = work / name
                command = [
                    compiler, *flags,
                    "-I" + str(ROOT / "include"),
                    "-I" + str(ROOT / "src"),
                    "-I" + str(ROOT / "src/attn"),
                    "-I" + str(ROOT / "tests/attn"),
                    str(altered), str(EXECUTOR),
                    *map(str, libraries), "-o", str(executable),
                ]
                started = time.time_ns()
                compile_process = subprocess.run(
                    command, cwd=work_directory, env=environment,
                    capture_output=True, text=True, timeout=180)
                evidence.update({
                    "substitutions": [
                        {"old": old, "new": new} for old, new in substitutions],
                    "compile": {
                        "argv": command,
                        "started_ns": started,
                        "finished_ns": time.time_ns(),
                        "returncode": compile_process.returncode,
                        "stdout": compile_process.stdout,
                        "stderr": compile_process.stderr,
                    },
                })
                if compile_process.returncode or compile_process.stderr:
                    raise AssertionError(
                        f"{name}: compile failed or warned: "
                        f"{compile_process.stderr[-2000:]}")
                evidence["mutant_sha256"] = digest(executable)
                responses, execution = execution_evidence(
                    executable, cases, driver)
                evidence["execution"] = execution
                if responses is None:
                    raise AssertionError(execution["failure"])
                detect(name, cases, responses, expected_field, driver, evidence)
        report["status"] = "passed"
        print(f"P0052 production source sensitivity: {len(selected)}/"
              f"{len(selected)}, completed directed numeric mismatches only")
        return 0
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
