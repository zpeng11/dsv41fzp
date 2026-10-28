#!/usr/bin/env python3
"""P0053 production-source fault sensitivity for the compressed-attention runtime.

Each selected class is one unique textual substitution in a temporary copy of
``src/attn/compressed_attention_runtime.cpp``.  The copy is compiled once with
the exact flags recorded in ``compile_commands.json`` and linked against the
already-built static libraries; the original tree is never modified.

A numeric class is accepted only when

* the correct baseline for the same fixture matches the reviewed
  ``ref.compressed_attention_runtime._evaluate`` projection through the new
  scalar driver (one cached trace per material),
* the mutant process exits zero with a protocol-valid response, and
* a completed step differs in the directed hidden or formal post-step state.

A rejection, crash, timeout or compile failure is not a numeric detection.
Early-commit classes, when enabled, are reported separately as ``notnumeric``:
they may only demonstrate broken failure atomicity.

Raw return code, stdout, stderr, timestamps, executable hashes and source
hashes are retained for every baseline and every mutant compile/execution.

Usage:
    python3 tests/attn/compressed_attention_runtime_sensitivity.py \
        --exe build/.../df_compressed_attention_runtime_exec \
        --build build/... \
        --report scratch/p0053-production/runtime-sensitivity.json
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
SOURCE = ROOT / "src/attn/compressed_attention_runtime.cpp"
EXECUTOR = ROOT / "tests/attn/compressed_attention_runtime_exec.cpp"
DRIVER_PATH = ROOT / "tests/attn/test_compressed_attention_runtime_scalar.py"
NUMERIC_PATH = ROOT / "tests/attn/compressed_attention_runtime_numeric.py"
REFERENCE_PATH = ROOT / "ref/compressed_attention_runtime.py"

INCLUDE_ROOTS = (
    ROOT / "include",
    ROOT / "src",
    ROOT / "src/attn",
    ROOT / "tests/attn",
)
LIBRARY_NAMES = ("attn", "core", "quant")
NUMERIC_FIELDS = (
    "state_position", "pending_kv", "pending_score", "main_packed",
    "main_scales", "index_packed", "index_scales", "swa", "hidden",
    "current_kv", "latent", "selected",
)
FAILURE_FLAGS = ("state", "workspace", "formal", "trace")


@dataclasses.dataclass(frozen=True)
class Mutation:
    """One directed production-source class.

    ``edits`` holds the reviewed exact substitution for the landed source.  A
    missing or non-unique anchor is fatal; the harness never guesses a
    replacement site.
    """

    name: str
    kind: str
    fixtures: tuple
    expected_field: object
    anchor: str
    note: str
    edits: tuple = ()


def mutations():
    """The directed classes with anchors from the landed runtime source."""
    return (
        Mutation(
            name="commit-position",
            kind="numeric",
            fixtures=("p3-trace",),
            expected_field="state_position",
            anchor="evaluate tail: state.next_position = position + 1u",
            note="Keep the completed step's state at position, so the formal "
                 "post-step position no longer advances.",
            edits=((
                "  state.next_position = position + 1u;",
                "  state.next_position = position;",
            ),),
        ),
        Mutation(
            name="pending-source",
            kind="numeric",
            fixtures=("p0-trace",),
            expected_field="pending_kv",
            anchor="commit pending: copy work.next_pending_kv_bits into "
                   "state.pending_kv_bits",
            note="Commit a zero row instead of the Compressor's next pending "
                 "row; hidden stays correct and the post-step state differs.",
            edits=((
                "  std::copy_n(work.next_pending_kv_bits.begin(), size.head_dim,\n"
                "              state.pending_kv_bits.begin());",
                "  std::fill_n(state.pending_kv_bits.begin(), size.head_dim,\n"
                "              std::uint32_t{0});",
            ),),
        ),
        Mutation(
            name="window-offset",
            kind="numeric",
            fixtures=("p129-trace",),
            expected_field="swa",
            anchor="commit window: memmove drops the oldest local row before "
                   "appending current KV",
            note="Leave the full window unshifted, so only the committed local "
                 "history differs after a completed full-window step.",
            edits=((
                "      std::memmove(state.swa_bf16.data(), state.swa_bf16.data() + size.head_dim,\n"
                "                   (size.local - 1) * size.head_dim * sizeof(std::uint16_t));",
                "      std::memmove(state.swa_bf16.data(), state.swa_bf16.data(),\n"
                "                   (size.local - 1) * size.head_dim * sizeof(std::uint16_t));",
            ),),
        ),
    )


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return digest_bytes(Path(path).read_bytes())


def load_driver():
    spec = importlib.util.spec_from_file_location(
        "p0053_runtime_sensitivity_driver", DRIVER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fixture_flags(entry):
    """Return the compiler and compile_commands flags without -o/-c inputs."""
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
    """Apply reviewed, unique substitutions or fail before compilation."""
    if not mutation.edits:
        raise AssertionError(
            f"{mutation.name}: anchor {mutation.anchor!r} is not selected yet; "
            f"fill Mutation.edits after {SOURCE.name} lands")
    altered = source
    for old, new in mutation.edits:
        count = altered.count(old)
        if count != 1:
            raise AssertionError(
                f"{mutation.name}: expected one unique mutation site, "
                f"found {count}: {old!r}")
        altered = altered.replace(old, new)
    return altered


def execution_evidence(exe, cases, driver):
    started = time.time_ns()
    try:
        responses, evidence = driver.raw_execution(exe, cases)
    except driver.ExecutorFailure as error:
        responses, evidence = None, error.evidence
        evidence["failure"] = str(error)
    evidence.update({
        "started_ns": started,
        "finished_ns": time.time_ns(),
        "fixtures": [case.name for case in cases],
    })
    if responses is not None:
        evidence["responses"] = responses
    return responses, evidence


def reference_projection(cases, driver):
    """Force the reviewed runtime trace once per material through the driver."""
    numeric = driver.numeric
    cache = numeric._trace_reference.cache_info()
    before = {"hits": cache.hits, "misses": cache.misses,
              "currsize": cache.currsize}
    projected = {}
    for case in cases:
        driver.expected(case)
        projected[case.name] = "reference-ready"
    cache = numeric._trace_reference.cache_info()
    after = {"hits": cache.hits, "misses": cache.misses,
             "currsize": cache.currsize}
    return {
        "driver": str(DRIVER_PATH),
        "numeric": str(NUMERIC_PATH),
        "reference": str(REFERENCE_PATH),
        "projection": projected,
        "trace_cache_before": before,
        "trace_cache_after": after,
        "trace_evaluated_once_per_material": after["misses"] - before["misses"]
        <= len({case.material for case in cases}),
    }


def check_baseline(cases, responses, driver):
    for case, response in zip(cases, responses):
        driver.check(case, response)


def detect_numeric(mutation, cases, responses, driver, evidence):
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
        expected = mutation.expected_field
        if expected not in differences:
            record["detection"] = "directed-field-unchanged"
            continue
        record["detection"] = "completed-directed-numeric-mismatch"
        evidence["detection"] = {
            "fixture": case.name,
            "differing_fields": differences,
            "expected_field": expected,
            "kind": record["detection"],
        }
        evidence["attempts"] = attempts
        return
    evidence["attempts"] = attempts
    raise AssertionError(
        f"{mutation.name}: no completed directed numeric detection")


def detect_failure_atomicity(mutation, cases, responses, driver, evidence):
    """Early-commit detection: only a broken rejection boundary is reported."""
    attempts = []
    for case, response in zip(cases, responses):
        record = {"fixture": case.name, "response": response}
        attempts.append(record)
        if "error" not in response:
            record["detection"] = "completed-not-a-failure-probe"
            continue
        changed = [name for name in FAILURE_FLAGS if response.get(name) == 1]
        record["changed_failure_flags"] = changed
        if not changed:
            record["detection"] = "rejection-unchanged"
            continue
        record["detection"] = "notnumeric-failure-atomicity-changed"
        evidence["detection"] = {
            "fixture": case.name,
            "changed_failure_flags": changed,
            "kind": "notnumeric",
            "numeric": False,
        }
        evidence["attempts"] = attempts
        return
    evidence["attempts"] = attempts
    raise AssertionError(
        f"{mutation.name}: early commit did not break failure atomicity")


def compile_mutant(name, altered_source, compiler, flags, compile_directory,
                   work, libraries, environment):
    # Outputs live in the caller's temporary directory; the compiler still runs
    # from the original build directory so any relative flag resolves there.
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
        command, cwd=compile_directory, env=environment,
        capture_output=True, text=True, timeout=300)
    evidence = {
        "argv": command,
        "started_ns": started,
        "finished_ns": time.time_ns(),
        "returncode": process.returncode,
        "stdout": process.stdout,
        "stderr": process.stderr,
    }
    if process.returncode or process.stderr:
        evidence["executable_sha256"] = (digest(executable)
                                         if executable.is_file() else None)
        raise AssertionError(
            f"{name}: compile failed or warned: {process.stderr[-2000:]}")
    evidence["executable_sha256"] = digest(executable)
    return altered, executable, evidence


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="P0053 production compressed-attention runtime sensitivity")
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args(argv)
    if arguments.report.exists():
        parser.error("report target must not already exist")

    specs = mutations()
    names = [item.name for item in specs]
    if arguments.case:
        requested = list(arguments.case)
        unknown = [name for name in requested if name not in names]
        if unknown or not requested:
            parser.error(
                "no matching P0053 source mutation: " + ", ".join(unknown))
        selected = [item for item in specs if item.name in requested]
    else:
        selected = list(specs)
    if not selected:
        parser.error("no matching P0053 source mutations")

    if not SOURCE.is_file():
        raise AssertionError(
            f"{SOURCE} is not present; select anchors after the runtime "
            "source lands")
    if not EXECUTOR.is_file() or not DRIVER_PATH.is_file():
        raise AssertionError("the runtime executor or scalar driver is missing")

    driver = load_driver()
    source = SOURCE.read_text()
    build = arguments.build.resolve()
    executable_path = arguments.exe.resolve()
    commands_path = build / "compile_commands.json"
    if not commands_path.is_file():
        raise AssertionError(f"{commands_path} is missing")
    commands = json.loads(commands_path.read_text())
    entry = next(
        (item for item in commands
         if Path(item["file"]).resolve() == SOURCE), None)
    if entry is None:
        raise AssertionError(
            f"{SOURCE.name} is missing from compile_commands.json")
    compiler, flags = fixture_flags(entry)
    work_directory = Path(entry["directory"]).resolve()
    libraries = [build / "src" / name / f"libdf_{name}.a"
                 for name in LIBRARY_NAMES]
    missing_libraries = [path for path in libraries if not path.is_file()]
    if missing_libraries:
        raise AssertionError(
            "static libraries are missing: "
            + ", ".join(str(path) for path in missing_libraries))

    candidate_names = []
    for mutation in selected:
        for fixture in mutation.fixtures:
            if fixture not in candidate_names:
                candidate_names.append(fixture)
    unknown_fixtures = [name for name in candidate_names
                        if name not in driver.FIXTURES]
    if unknown_fixtures:
        raise AssertionError(
            "unknown scalar fixtures: " + ", ".join(unknown_fixtures))
    candidates = [driver.FIXTURES[name] for name in candidate_names]

    report = {
        "plan": "P0053",
        "source": str(SOURCE),
        "source_sha256": digest_bytes(source.encode()),
        "executor": str(EXECUTOR),
        "executor_sha256": digest(EXECUTOR),
        "driver": str(DRIVER_PATH),
        "driver_sha256": digest(DRIVER_PATH),
        "numeric_module": str(NUMERIC_PATH),
        "numeric_sha256": digest(NUMERIC_PATH),
        "reference": str(REFERENCE_PATH),
        "reference_sha256": digest(REFERENCE_PATH),
        "compile_commands": str(commands_path),
        "compile_commands_sha256": digest(commands_path),
        "compile_directory": str(work_directory),
        "compiler": compiler,
        "flags": flags,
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
        # The reviewed reference is projected once per material and then reused
        # by the baseline check through the driver's cached trace.
        report["baseline"]["reference"] = reference_projection(
            candidates, driver)
        baseline_responses, baseline_evidence = execution_evidence(
            executable_path, candidates, driver)
        report["baseline"]["execution"] = baseline_evidence
        if baseline_responses is None:
            raise AssertionError(baseline_evidence["failure"])
        check_baseline(candidates, baseline_responses, driver)
        baseline_by_name = dict(zip(candidate_names, baseline_responses))

        with tempfile.TemporaryDirectory(
                prefix="p0053-runtime-mutants-") as directory:
            work = Path(directory)
            for mutation in selected:
                cases = [driver.FIXTURES[name] for name in mutation.fixtures]
                case_names = [case.name for case in cases]
                evidence = {
                    "name": mutation.name,
                    "kind": mutation.kind,
                    "fixtures": case_names,
                    "expected_field": mutation.expected_field,
                    "anchor": mutation.anchor,
                    "note": mutation.note,
                }
                report["mutations"].append(evidence)

                # Reuse the one correct baseline batch: only this class's
                # parsed responses are projected; the raw process evidence stays
                # in report.baseline.execution.
                evidence["baseline_execution"] = {
                    "shared_raw": "baseline.execution",
                    "fixtures": case_names,
                    "responses": [baseline_by_name[name]
                                  for name in case_names],
                }

                altered_source = apply_edits(mutation, source)
                evidence["edits"] = [
                    {"old": old, "new": new} for old, new in mutation.edits]
                evidence["altered_source_sha256"] = digest_bytes(
                    altered_source.encode())
                _, executable, compile_evidence = compile_mutant(
                    mutation.name, altered_source, compiler, flags,
                    work_directory, work, libraries, environment)
                evidence["compile"] = compile_evidence
                evidence["mutant_sha256"] = compile_evidence[
                    "executable_sha256"]

                responses, execution = execution_evidence(
                    executable, cases, driver)
                evidence["execution"] = execution
                if responses is None:
                    raise AssertionError(execution["failure"])
                if mutation.kind == "numeric":
                    if mutation.expected_field not in NUMERIC_FIELDS:
                        raise AssertionError(
                            f"{mutation.name}: unknown directed field "
                            f"{mutation.expected_field!r}")
                    detect_numeric(mutation, cases, responses, driver, evidence)
                elif mutation.kind == "notnumeric":
                    detect_failure_atomicity(
                        mutation, cases, responses, driver, evidence)
                else:
                    raise AssertionError(
                        f"{mutation.name}: unknown mutation kind "
                        f"{mutation.kind!r}")

        report["status"] = "passed"
        numeric_count = sum(1 for item in report["mutations"]
                            if item["kind"] == "numeric")
        notnumeric_count = sum(1 for item in report["mutations"]
                               if item["kind"] == "notnumeric")
        print(f"P0053 runtime source sensitivity: {numeric_count} numeric, "
              f"{notnumeric_count} notnumeric, "
              f"completed directed detections only")
        return 0
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        if not arguments.report.exists():
            arguments.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
