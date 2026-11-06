#!/usr/bin/env python3
"""P0065 ratio-1 Full Block production-source sensitivity.

Each class is one exact regex substitution in a temporary copy of
``src/block/ratio1_block.cpp``; the working tree and the reviewed Python oracle
are never modified. A class counts as a numeric detection only when

* an unmodified same-source baseline compiles and matches the reviewed
  ``ref/ratio1_block`` expectation through the scalar driver on the selected
  fixture,
* the mutant compiles without diagnostics, exits zero and returns a
  protocol-valid success response, and
* the formal Block result named by the mutation differs from that one shared
  oracle response.

A rejection, crash, timeout or compile failure is notnumeric. Early state
commit is not listed as a numeric mutant: it requires the separate FFN
late-failure invariance class and must not be presented as a numerical result.

Compilation, raw invocation and evidence helpers are reused from the accepted
P0064 ``tests/attn/ratio1_attention_sublayer_sensitivity.py`` module through a
private importlib instance; only its include roots and compile-stream file
modes are adjusted here.

Usage:
    python3 tests/block/ratio1_block_sensitivity.py \
        --exe build/cpu-release/tests/block/df_ratio1_block_exec \
        --build build/cpu-release \
        --report scratch/p0065/sensitivity.json \
        --artifacts scratch/p0065/sensitivity-artifacts
"""

import argparse
import contextlib
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
BASE_PATH = ROOT / "tests/attn/ratio1_attention_sublayer_sensitivity.py"
DRIVER_PATH = ROOT / "tests/block/test_ratio1_block_scalar.py"
EXECUTOR_PATH = ROOT / "tests/block/ratio1_block_exec.cpp"
SOURCE_KEY = "ratio1_block"
SOURCE_PATH = ROOT / "src/block/ratio1_block.cpp"
REFERENCE_PATHS = (
    ROOT / "ref/ratio1_block.py",
    ROOT / "ref/ratio1_attention_sublayer.py",
    ROOT / "ref/ratio1_attention_runtime.py",
    ROOT / "ref/swa_block.py",
    ROOT / "ref/ffn.py",
    ROOT / "tests/block/ratio1_block_scalar_numeric.py",
    ROOT / "tests/block/ratio1_block_production_fixture.h",
    ROOT / "src/block/ratio1_block.cpp",
    ROOT / "src/block/ratio1_block_detail.h",
    ROOT / "include/df/block/ratio1_block.h",
)
LIBRARY_NAMES = ("block", "attn", "core", "quant")
CASE_NAMES = ("private-p1-trace",)
INCLUDE_ROOTS = (
    ROOT / "include",
    ROOT / "src",
    ROOT / "src/attn",
    ROOT / "src/core",
    ROOT / "src/quant",
    ROOT / "src/block",
    ROOT / "tests/block",
    ROOT / "tests/attn",
    ROOT / "tests/core",
)


@dataclasses.dataclass(frozen=True)
class Mutation:
    name: str
    expected_field: str
    anchor: str
    note: str
    edits: tuple

    @property
    def source_keys(self):
        return (SOURCE_KEY,)


def planned_mutations():
    """Three directed classes with unique anchors in the frozen Block source."""
    return (
        Mutation(
            name="ffn-incoming-pre",
            expected_field="residual",
            anchor="FFN Attention-pre seam",
            note="Pass the explicit upstream pre to FFN instead of the actual "
                 "Attention-to-FFN pre. The legal call completes and the final "
                 "FFN residual/next-pre differ from the shared oracle.",
            edits=((
                r"(df::core::ffn\(\s*attention_residual,\s*)"
                r"std::span<const std::uint32_t>\(future_pre\.data\(\), "
                r"df::core::kMhcCopies\)",
                r"\1incoming_pre",
            ),),
        ),
        Mutation(
            name="wrong-final-pre",
            expected_field="next_pre",
            anchor="Block final pre publication",
            note="Publish the Attention pre as the Block next-pre while the "
                 "residual stays correct. The legal call completes and the "
                 "formal next-pre differs from the shared oracle.",
            edits=((
                r"(return \{)(next_pre)"
                r"(, out_snapshot\.current_kv_bf16\.first\(counts\.head_dim\),)",
                r"\1(static_cast<void>(next_pre), future_pre)\3",
            ),),
        ),
        Mutation(
            name="committed-window-bit",
            expected_field="swa",
            anchor="committed local window",
            note="Flip one bit in the committed local window after the legal "
                 "state commit. Formal results and both seams remain, while "
                 "the committed state field differs from the shared oracle.",
            edits=((
                r"(df::attn::detail::commit_ratio1_runtime_state\(\s*state, "
                r"work_snapshot\.attention\.attention, shape, position\);)",
                r"\1 state.swa_bf16[0] ^= 1u;",
            ),),
        ),
    )


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_base():
    base = load_module("p0065_block_sensitivity_helpers", BASE_PATH)
    base.INCLUDE_ROOTS = INCLUDE_ROOTS
    original_archive = base._archive_compile_streams

    def archive(artifacts, name, stdout_bytes, stderr_bytes):
        result = original_archive(artifacts, name, stdout_bytes, stderr_bytes)
        for key in ("stdout_file", "stderr_file"):
            Path(result[key]).chmod(0o600)
        return result

    base._archive_compile_streams = archive
    return base


def load_driver():
    return load_module("p0065_block_scalar_driver", DRIVER_PATH)


def select_mutations(names):
    specs = planned_mutations()
    if not names:
        return list(specs)
    known = {item.name for item in specs}
    unknown = [name for name in names if name not in known]
    if unknown:
        raise AssertionError("unknown mutation: " + ", ".join(unknown))
    return [item for item in specs if item.name in names]


def selected_cases(driver):
    available = {case.name: case for case in driver._fixed_pairs()}
    missing = [name for name in CASE_NAMES if name not in available]
    if missing:
        raise AssertionError(
            "driver fixture names are missing: " + ", ".join(missing))
    return tuple(available[name] for name in CASE_NAMES)


def numeric_mismatches(driver, case, response, wanted):
    if "error" in response:
        return None
    names = list(driver.numeric.STATE_FIELDS) + list(driver.numeric.OUTPUT_FIELDS)
    if case.trace:
        names += list(driver.numeric.TRACE_FIELDS)
    return [name for name in names if response.get(name) != wanted[name]]


def detect(driver, mutation, cases, wanted, responses):
    attempts = []
    if responses is None:
        return {"fixture": None, "differing_fields": [],
                "expected_field": mutation.expected_field, "numeric": False,
                "kind": "execution-failed", "attempts": attempts}
    for case, response in zip(cases, responses):
        record = {"fixture": case.name}
        attempts.append(record)
        differences = numeric_mismatches(
            driver, case, response, wanted[case.name])
        if differences is None:
            record["detection"] = "rejected-not-counted"
            continue
        record["differing_fields"] = differences
        if not differences:
            record["detection"] = "completed-unchanged"
            continue
        if mutation.expected_field not in differences:
            record["detection"] = "directed-field-unchanged"
            continue
        record["detection"] = "completed-directed-numeric-mismatch"
        return {"fixture": case.name, "differing_fields": differences,
                "expected_field": mutation.expected_field, "numeric": True,
                "kind": "numeric", "attempts": attempts}
    return {"fixture": None, "differing_fields": [],
            "expected_field": mutation.expected_field, "numeric": False,
            "kind": "not-detected", "attempts": attempts}


def check_baseline(driver, cases, responses):
    if responses is None:
        raise AssertionError("baseline execution failed")
    for case, response in zip(cases, responses):
        driver.check_case(unittest.TestCase(), case, response)


@contextlib.contextmanager
def clean_compiler_environment():
    keys = ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS")
    saved = {key: os.environ.get(key) for key in keys}
    for key in keys:
        os.environ.pop(key, None)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def secure_artifacts(directory):
    if directory is None:
        return
    directory.chmod(0o700)
    for path in directory.iterdir():
        if path.is_file():
            path.chmod(0o755 if path.name.startswith("binary-") else 0o600)


def digest_map(base, paths):
    return {str(Path(path).resolve()): base.digest(path) for path in paths}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="P0065 ratio-1 Full Block production-source sensitivity")
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args(argv)

    if arguments.report.exists():
        parser.error("report target must not already exist")
    if not arguments.exe.is_file():
        parser.error("--exe must name an existing executable")
    if not EXECUTOR_PATH.is_file():
        parser.error(f"missing executor source: {EXECUTOR_PATH}")
    build = arguments.build.resolve()
    commands_path = build / "compile_commands.json"
    if not commands_path.is_file():
        raise AssertionError(f"{commands_path} is missing")
    libraries = [build / "src" / name / f"libdf_{name}.a"
                 for name in LIBRARY_NAMES]
    missing = [path for path in libraries if not path.is_file()]
    if missing:
        raise AssertionError(
            "static libraries are missing: " + ", ".join(map(str, missing)))
    if arguments.artifacts is None:
        arguments.artifacts = (arguments.report.parent /
                               f"{arguments.report.stem}-artifacts")
    if arguments.artifacts.exists():
        parser.error("--artifacts must name a new directory")
    arguments.artifacts.mkdir(parents=True, exist_ok=False)
    arguments.artifacts.chmod(0o700)

    base = load_base()
    driver = load_driver()
    selected = select_mutations(arguments.case)
    cases = selected_cases(driver)
    wanted = {case.name: driver.numeric.expected_case(case) for case in cases}
    commands = json.loads(commands_path.read_text())
    driver.ARTIFACTS = arguments.artifacts
    driver.SOURCE_IDENTITIES = driver._identity_map(
        (*driver.DEFAULT_SOURCES, EXECUTOR_PATH, SOURCE_PATH))
    driver.EXE_IDENTITIES = {
        str(arguments.exe.resolve()): base.digest(arguments.exe)}

    report = {
        "plan": "P0065",
        "executor": str(EXECUTOR_PATH),
        "executor_sha256": base.digest(EXECUTOR_PATH),
        "driver": str(DRIVER_PATH),
        "driver_sha256": base.digest(DRIVER_PATH),
        "source": str(SOURCE_PATH),
        "source_sha256": base.digest(SOURCE_PATH),
        "references": {str(path): base.digest(path)
                       for path in REFERENCE_PATHS},
        "compile_commands": str(commands_path),
        "compile_commands_sha256": base.digest(commands_path),
        "baseline": {"path": str(arguments.exe.resolve()),
                     "sha256": base.digest(arguments.exe)},
        "libraries": {str(path): base.digest(path) for path in libraries},
        "protocol": driver.protocol_identity(),
        "fixtures": [case.name for case in cases],
        "mutations": [],
        "limitations": [
            "Mutants live only in temporary copies; the working tree and the "
            "reviewed Python oracle are not modified.",
            "A rejection, crash, timeout or compile failure is notnumeric, "
            "never a wrong numerical result.",
            "Early state commit is not implemented as a numeric mutant; that "
            "class requires the separate FFN late-failure invariance check.",
            "Only the reviewed private p3 trace fixture is used, with one "
            "shared oracle response for the baseline and all mutants.",
        ],
        "status": "running",
    }

    def identity_snapshot():
        return {
            "executor_sha256": base.digest(EXECUTOR_PATH),
            "driver_sha256": base.digest(DRIVER_PATH),
            "references": {str(path): base.digest(path)
                           for path in REFERENCE_PATHS},
            "compile_commands_sha256": base.digest(commands_path),
            "baseline_exe_sha256": base.digest(arguments.exe),
            "libraries": {str(path): base.digest(path)
                          for path in libraries},
            "source_sha256": base.digest(SOURCE_PATH),
            "driver_sources": driver._identity_map(
                driver.SOURCE_IDENTITIES.keys()),
        }

    initial_identity = identity_snapshot()
    report["identity_at_start"] = initial_identity
    try:
        source, entry = base.resolve_source(selected[0], commands)
        original = Path(source).read_text()
        report["mutation_source"] = str(Path(source).resolve())
        with tempfile.TemporaryDirectory(
                prefix="p0065-ratio1-block-mutants-") as directory:
            work = Path(directory)
            with clean_compiler_environment():
                baseline_exe, baseline_compile = base.compile_variant(
                    f"baseline-{Path(source).stem}", original, entry,
                    EXECUTOR_PATH, libraries, work, arguments.artifacts)
            baseline_before = base.verify_binary(
                baseline_exe, baseline_compile, "baseline-before")
            try:
                baseline_response, baseline_run = base.execution_evidence(
                    driver, baseline_exe, cases)
            finally:
                baseline_after = base.verify_binary(
                    baseline_exe, baseline_compile, "baseline-after")
            baseline_run.update({"binary_sha256_before": baseline_before,
                                 "binary_sha256_after": baseline_after})
            report["baseline"].update(
                {"compile": baseline_compile, "execution": baseline_run})
            check_baseline(driver, cases, baseline_response)

            for mutation in selected:
                record = {
                    "name": mutation.name,
                    "source_keys": list(mutation.source_keys),
                    "anchor": mutation.anchor,
                    "note": mutation.note,
                    "expected_field": mutation.expected_field,
                    "source": str(Path(source).resolve()),
                    "baseline": report["baseline"],
                    "mutant": None,
                    "detection": None,
                    "status": "running",
                }
                try:
                    altered = base.apply_edits(mutation, original)
                    with clean_compiler_environment():
                        mutant_exe, mutant_compile = base.compile_variant(
                            mutation.name, altered, entry, EXECUTOR_PATH,
                            libraries, work, arguments.artifacts)
                    mutant_before = base.verify_binary(
                        mutant_exe, mutant_compile, "mutant-before")
                    try:
                        mutant_response, mutant_run = base.execution_evidence(
                            driver, mutant_exe, cases)
                    finally:
                        mutant_after = base.verify_binary(
                            mutant_exe, mutant_compile, "mutant-after")
                    mutant_run.update({"binary_sha256_before": mutant_before,
                                       "binary_sha256_after": mutant_after})
                    record["mutant"] = {"compile": mutant_compile,
                                        "execution": mutant_run}
                    detection = detect(driver, mutation, cases, wanted,
                                       mutant_response)
                    record["detection"] = detection
                    record["status"] = ("detected" if detection["numeric"]
                                        else "not-detected")
                except Exception as error:  # noqa: BLE001 - recorded below
                    record["status"] = "notnumeric-source-failure"
                    record["failure"] = f"{type(error).__name__}: {error}"
                    record["detection"] = {
                        "numeric": False,
                        "kind": "compile-or-source-failure",
                        "expected_field": mutation.expected_field,
                        "attempts": [],
                    }
                    evidence = getattr(error, "evidence", None)
                    if evidence is not None:
                        record["mutant"] = {"compile": evidence,
                                            "execution": None}
                report["mutations"].append(record)

        final_identity = identity_snapshot()
        report["identity_at_end"] = final_identity
        if final_identity != initial_identity:
            report["status"] = "identity-changed"
            report["failure"] = (
                "source, executor, baseline executable, libraries or compile "
                "commands changed during the run")
        else:
            report["status"] = (
                "complete"
                if report["mutations"] and all(
                    item["status"] == "detected"
                    for item in report["mutations"])
                else "incomplete")
    except Exception as error:  # noqa: BLE001 - the report records the failure
        report["status"] = "failed"
        report["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        secure_artifacts(arguments.artifacts)
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
