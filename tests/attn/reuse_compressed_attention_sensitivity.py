#!/usr/bin/env python3
"""P0054 minimal production-source sensitivity for Reuse/publish.

Three directed classes only. Each class is one exact textual substitution in a
temporary copy of one production source; the tree is never modified. A class
counts as a numeric detection only when

* the unmodified same-source baseline completes every selected fixture and
  matches the reviewed reference through the scalar driver,
* the mutant process exits zero with a protocol-valid response, and
* the same fixture completes with a different directed field.

A rejection, crash, timeout or compile failure is reported as ``notnumeric``;
it is never presented as a wrong numerical result. Class C exercises a local
write-back error (the current KV row is replaced by the previous local row); it
does not claim source-layer provenance authentication.

Usage:
    python3 tests/attn/reuse_compressed_attention_sensitivity.py \
        --exe build/.../df_reuse_compressed_attention_exec \
        --build build/... --report scratch/p0054-production/sensitivity.json
"""

import argparse
import dataclasses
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
EXECUTOR = ROOT / "tests/attn/reuse_compressed_attention_exec.cpp"
DRIVER_PATH = ROOT / "tests/attn/test_reuse_compressed_attention_scalar.py"
NUMERIC_PATH = ROOT / "tests/attn/reuse_compressed_attention_numeric.py"
REFERENCE_PATHS = (
    ROOT / "ref/reuse_compressed_attention.py",
    ROOT / "ref/compressed_attention_publish.py",
    ROOT / "ref/_reuse_compressed_attention_core.py",
)
INCLUDE_ROOTS = (
    ROOT / "include",
    ROOT / "src",
    ROOT / "src/attn",
    ROOT / "tests/attn",
)
LIBRARY_NAMES = ("attn", "core", "quant")


@dataclasses.dataclass(frozen=True)
class Mutation:
    name: str
    source: Path
    fixtures: tuple
    expected_field: str
    anchor: str
    note: str
    edits: tuple = ()


def mutations():
    return (
        Mutation(
            name="publish-formal-selected",
            source=ROOT / "src/attn/compressed_attention_runtime.cpp",
            fixtures=("publish-p3-trace",),
            expected_field="selected",
            anchor="commit: copy the Indexer's selected slots into selected_out",
            note="Leave the formal selected output zeroed while the state and "
                 "hidden result still commit; the published descriptor differs "
                 "from the reviewed selection.",
            edits=((
                "  if (publish && size.selected != 0) {\n"
                "    std::copy_n(work.attention.selected.begin(), size.selected,\n"
                "                selected_out.begin());\n"
                "  }\n",
                "  if (publish && size.selected != 0) {\n"
                "    std::fill_n(selected_out.begin(), size.selected,\n"
                "                std::int32_t{0});\n"
                "  }\n",
            ),),
        ),
        Mutation(
            name="reuse-wrong-selected-slot",
            source=ROOT / "src/attn/compressed_attention_core.cpp",
            fixtures=("reuse-p3-trace",),
            expected_field="hidden",
            anchor="main-row decode: read selected[index]",
            note="Duplicate the last selected slot instead of reading each "
                 "ascending slot; the Reuse candidate set changes.",
            edits=((
                "    const std::int32_t slot = selected[index];",
                "    const std::size_t selected_index =\n"
                "        index + 1 < size.selected ? index + 1 : size.selected - 1;\n"
                "    const std::int32_t slot = selected[selected_index];",
            ),),
        ),
        Mutation(
            name="reuse-stale-current-writeback",
            source=ROOT / "src/attn/reuse_compressed_attention.cpp",
            fixtures=("reuse-p3-trace",),
            expected_field="current_kv",
            anchor="commit: copy work.current_kv_bf16 into current_kv_out",
            note="Write the previous local window row instead of this step's "
                 "quantized current KV; this is a local write-back error, not a "
                 "cross-layer source claim.",
            edits=((
                "  std::copy_n(work.current_kv_bf16.begin(), size.core.head_dim,\n"
                "              current_kv_out.begin());\n",
                "  const std::size_t local_offset =\n"
                "      size.core.local_rows == 0\n"
                "          ? 0\n"
                "          : (size.core.local_rows - 1) * size.core.head_dim;\n"
                "  std::copy_n(work.candidates_bf16.begin() + local_offset,\n"
                "              size.core.head_dim, current_kv_out.begin());\n",
            ),),
        ),
    )


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return digest_bytes(Path(path).read_bytes())


def load_driver():
    spec = importlib.util.spec_from_file_location(
        "p0054_reuse_sensitivity_driver", DRIVER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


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


def apply_edits(mutation, source):
    altered = source
    for old, new in mutation.edits:
        count = altered.count(old)
        if count != 1:
            raise AssertionError(
                f"{mutation.name}: expected one unique site, found {count}: "
                f"{old!r}")
        altered = altered.replace(old, new)
    return altered


def compile_variant(name, altered_source, entry, libraries, work):
    compiler, flags = fixture_flags(entry)
    altered = work / f"{name}.cpp"
    altered.write_text(altered_source)
    executable = work / name
    command = [
        compiler, *flags,
        *[f"-I{root}" for root in INCLUDE_ROOTS],
        str(altered), str(EXECUTOR),
        *map(str, libraries), "-o", str(executable),
    ]
    started = time.time_ns()
    process = subprocess.run(
        command, cwd=Path(entry["directory"]).resolve(), capture_output=True,
        text=True, timeout=600, env=dict(os.environ,
                                        PYTHONDONTWRITEBYTECODE="1"))
    evidence = {
        "argv": command,
        "started_ns": started,
        "finished_ns": time.time_ns(),
        "returncode": process.returncode,
        "stdout": process.stdout,
        "stderr": process.stderr,
        "source_sha256": digest_bytes(altered_source.encode()),
        "executable_sha256": (digest(executable)
                              if executable.is_file() else None),
    }
    if process.returncode or process.stderr:
        error = AssertionError(
            f"{name}: compile failed or warned: {process.stderr[-2000:]}")
        error.evidence = evidence
        raise error
    return executable, evidence


def execution_evidence(exe, cases, driver):
    started = time.time_ns()
    try:
        responses, evidence = driver.raw_execution(exe, cases)
    except driver.ExecutorFailure as error:
        responses, evidence = None, error.evidence
        evidence["failure"] = str(error)
    for name in ("stdin_bytes", "stdout_bytes", "stderr_bytes"):
        data = evidence.pop(name, None)
        if data is not None:
            stem = name[:-len("_bytes")]
            evidence[f"{stem}_length"] = len(data)
            evidence[f"{stem}_sha256"] = hashlib.sha256(data).hexdigest()
    evidence.update({
        "started_ns": started,
        "finished_ns": time.time_ns(),
        "fixtures": [case.name for case in cases],
    })
    if responses is not None:
        evidence["responses"] = responses
    return responses, evidence


def check_baseline(cases, responses, driver):
    if responses is None:
        raise AssertionError("baseline execution failed")
    for case, response in zip(cases, responses):
        driver.check(case, response)


def detect(mutation, cases, responses, driver):
    if responses is None:
        return {
            "fixture": None,
            "differing_fields": [],
            "expected_field": mutation.expected_field,
            "numeric": False,
            "attempts": [],
            "kind": "execution-failed",
        }
    attempts = []
    for case, response in zip(cases, responses):
        record = {"fixture": case.name, "response": response}
        attempts.append(record)
        if "error" in response:
            record["detection"] = "rejected-not-counted"
            continue
        try:
            differences = driver.numeric_mismatches(case, response)
        except AssertionError as error:
            record["detection"] = "rejected-not-counted"
            record["failure"] = str(error)
            continue
        record["differing_fields"] = differences
        if not differences:
            record["detection"] = "completed-unchanged"
            continue
        if mutation.expected_field not in differences:
            record["detection"] = "directed-field-unchanged"
            continue
        record["detection"] = "completed-directed-numeric-mismatch"
        return {
            "fixture": case.name,
            "differing_fields": differences,
            "expected_field": mutation.expected_field,
            "numeric": True,
            "attempts": attempts,
        }
    return {
        "fixture": None,
        "differing_fields": [],
        "expected_field": mutation.expected_field,
        "numeric": False,
        "attempts": attempts,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="P0054 Reuse/publish source sensitivity")
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args(argv)
    if arguments.report.exists():
        parser.error("report target must not already exist")

    specs = mutations()
    names = [item.name for item in specs]
    if arguments.case:
        unknown = [name for name in arguments.case if name not in names]
        if unknown:
            parser.error("unknown mutation: " + ", ".join(unknown))
        selected = [item for item in specs if item.name in arguments.case]
    else:
        selected = list(specs)
    if not selected:
        parser.error("no matching P0054 source mutations")

    build = arguments.build.resolve()
    commands_path = build / "compile_commands.json"
    if not commands_path.is_file():
        raise AssertionError(f"{commands_path} is missing")
    commands = json.loads(commands_path.read_text())
    libraries = [build / "src" / name / f"libdf_{name}.a"
                 for name in LIBRARY_NAMES]
    missing = [path for path in libraries if not path.is_file()]
    if missing:
        raise AssertionError(
            "static libraries are missing: " + ", ".join(map(str, missing)))

    driver = load_driver()
    if arguments.artifacts is not None:
        driver.ARTIFACTS = arguments.artifacts

    sources = {}
    for mutation in selected:
        if mutation.source in sources:
            continue
        entry = next(
            (item for item in commands
             if Path(item["file"]).resolve() == mutation.source.resolve()),
            None)
        if entry is None:
            raise AssertionError(
                f"{mutation.source.name} is missing from compile_commands.json")
        if not mutation.source.is_file():
            raise AssertionError(f"{mutation.source} is missing")
        sources[mutation.source] = (
            entry, mutation.source.read_text())

    report = {
        "plan": "P0054",
        "executor": str(EXECUTOR),
        "executor_sha256": digest(EXECUTOR),
        "driver": str(DRIVER_PATH),
        "driver_sha256": digest(DRIVER_PATH),
        "numeric_module": str(NUMERIC_PATH),
        "numeric_sha256": digest(NUMERIC_PATH),
        "references": {
            str(path): digest(path) for path in REFERENCE_PATHS
        },
        "compile_commands": str(commands_path),
        "compile_commands_sha256": digest(commands_path),
        "baseline": {
            "path": str(arguments.exe.resolve()),
            "sha256": digest(arguments.exe),
        },
        "libraries": {str(path): digest(path) for path in libraries},
        "mutations": [],
        "status": "running",
    }

    try:
        with tempfile.TemporaryDirectory(
                prefix="p0054-reuse-mutants-") as directory:
            work = Path(directory)
            compiled_baselines = {}
            for mutation in selected:
                entry, original = sources[mutation.source]
                cases = [driver.FIXTURES[name]
                         for name in mutation.fixtures]
                record = {
                    "name": mutation.name,
                    "source": str(mutation.source),
                    "source_sha256": digest_bytes(original.encode()),
                    "anchor": mutation.anchor,
                    "note": mutation.note,
                    "fixtures": [case.name for case in cases],
                    "expected_field": mutation.expected_field,
                    "baseline": None,
                    "mutant": None,
                    "detection": None,
                    "status": "running",
                }
                try:
                    if mutation.source not in compiled_baselines:
                        baseline_exe, baseline_evidence = compile_variant(
                            f"baseline-{mutation.source.stem}", original,
                            entry, libraries, work)
                        compiled_baselines[mutation.source] = (
                            baseline_exe, baseline_evidence)
                    baseline_exe, baseline_evidence = compiled_baselines[
                        mutation.source]
                    record["baseline"] = {
                        "compile": baseline_evidence, "execution": None,
                    }
                    baseline_response, baseline_run = execution_evidence(
                        baseline_exe, cases, driver)
                    record["baseline"]["execution"] = baseline_run
                    if baseline_response is None:
                        record["status"] = (
                            "notnumeric-baseline-execution-failed")
                        record["detection"] = {
                            "numeric": False,
                            "kind": "baseline-execution-failed",
                            "attempts": [],
                        }
                        report["mutations"].append(record)
                        continue
                    try:
                        check_baseline(cases, baseline_response, driver)
                    except AssertionError as error:
                        record["status"] = "baseline-reference-mismatch"
                        record["failure"] = str(error)
                        record["detection"] = {
                            "numeric": False,
                            "kind": "baseline-reference-mismatch",
                            "attempts": [],
                        }
                        report["mutations"].append(record)
                        continue

                    altered = apply_edits(mutation, original)
                    mutant_exe, mutant_compile = compile_variant(
                        mutation.name, altered, entry, libraries, work)
                    record["mutant"] = {
                        "compile": mutant_compile, "execution": None,
                    }
                    mutant_response, mutant_run = execution_evidence(
                        mutant_exe, cases, driver)
                    record["mutant"]["execution"] = mutant_run
                    if mutant_response is None:
                        record["status"] = (
                            "notnumeric-mutant-execution-failed")
                        record["detection"] = {
                            "numeric": False,
                            "kind": "mutant-execution-failed",
                            "attempts": [],
                        }
                        report["mutations"].append(record)
                        continue
                    detection = detect(mutation, cases, mutant_response,
                                       driver)
                    record["detection"] = detection
                    record["status"] = ("detected" if detection["numeric"]
                                        else "not-detected")
                except Exception as error:  # noqa: BLE001 - recorded below
                    record["status"] = "notnumeric-source-failure"
                    record["failure"] = f"{type(error).__name__}: {error}"
                    record["detection"] = {
                        "numeric": False,
                        "kind": "compile-or-source-failure",
                        "attempts": [],
                    }
                    evidence = getattr(error, "evidence", None)
                    if evidence is not None:
                        if record["baseline"] is None:
                            record["baseline"] = {
                                "compile": evidence, "execution": None,
                            }
                        else:
                            record["mutant"] = {
                                "compile": evidence, "execution": None,
                            }
                report["mutations"].append(record)
        report["status"] = (
            "complete"
            if report["mutations"] and all(
                item["status"] == "detected"
                for item in report["mutations"])
            else "incomplete")
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(report, indent=2) + "\n")
    except Exception as error:  # noqa: BLE001 - the report records the failure
        report["status"] = "failed"
        report["failure"] = f"{type(error).__name__}: {error}"
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(report, indent=2) + "\n")
        raise
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
