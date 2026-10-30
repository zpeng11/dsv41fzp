#!/usr/bin/env python3
"""P0055 production-source sensitivity for ratio-1 rows and candidate retrieval.

Each class is one exact textual substitution in a temporary copy of one real
production source; the tree is never modified.  A class counts as a numeric
detection only when

* the unmodified same-source baseline compiles and matches the reviewed
  reference through the scalar driver on every selected fixture,
* the mutant compiles, exits zero and returns a protocol-valid response, and
* the same fixture completes with a different directed numeric field.

A rejection, crash, timeout or compile failure is reported as ``notnumeric``;
it is never presented as a wrong numerical result.  The four classes carry
exact anchors from the landed sources: the row YaRN position, ratio-2 score
rows, the omitted latest-block pin and the block maximum comparison.  The tree
is never modified; a mutation file may override the built-in edits.

Usage:
    python3 tests/attn/candidate_indexer_sensitivity.py \
        --exe build/.../df_candidate_indexer_exec \
        --build build/... --report scratch/p0055-production/sensitivity.json

``--executor-source`` defaults to
``tests/attn/candidate_indexer_exec.cpp``.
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
DRIVER_PATH = ROOT / "tests/attn/test_candidate_indexer_scalar.py"
REFERENCE_PATHS = (
    ROOT / "ref/ratio1_index_k.py",
    ROOT / "ref/candidate_indexer.py",
)
INCLUDE_ROOTS = (
    ROOT / "include",
    ROOT / "src",
    ROOT / "src/attn",
    ROOT / "src/core",
    ROOT / "src/quant",
    ROOT / "tests/attn",
)
LIBRARY_NAMES = ("attn", "core", "quant")


@dataclasses.dataclass(frozen=True)
class Mutation:
    name: str
    source_keys: tuple
    fixtures: tuple
    expected_field: str
    anchor: str
    note: str
    edits: tuple = ()
    pending: str = None


def planned_mutations():
    """Four directed classes with exact anchors in the landed C++ sources."""
    return (
        Mutation(
            name="row-position-anchor",
            source_keys=("ratio1_index_k",),
            fixtures=("row-p7-trace",),
            expected_field="packed",
            anchor="ratio1_index_k.cpp make_rope_factors(position, kYarn)",
            note="Shift the row's YaRN anchor by one position; the formal "
                 "packed/scales encoding must differ from the same-case "
                 "correct baseline.",
            edits=((
                "  const auto factors = df::core::detail::make_rope_factors(\n"
                "      position, df::core::RopeProfile::kYarn, max_precision);",
                "  const auto factors = df::core::detail::make_rope_factors(\n"
                "      position == 0 ? 0 : position - 1,\n"
                "      df::core::RopeProfile::kYarn, max_precision);",
            ),)),
        Mutation(
            name="candidate-ratio2-score-rows",
            source_keys=("full_indexer",),
            fixtures=("index-p7-trace", "index-n513-trace"),
            expected_field="score_bf16",
            anchor="full_indexer.cpp scores index history row(row)",
            note="Score each ratio-1 history row as a repeated ratio-2 pair "
                 "while keeping the visible prefix and formal lengths; scores "
                 "and the position selection must change.",
            edits=((
                "    df::quant::dequantize_index_k(\n"
                "        history.packed.row(row, size.packed_stride), data_shape,\n"
                "        history.scales.row(row, size.scale_stride), scale_shape, k_row);",
                "    df::quant::dequantize_index_k(\n"
                "        history.packed.row(row / 2, size.packed_stride), data_shape,\n"
                "        history.scales.row(row / 2, size.scale_stride), scale_shape, k_row);",
            ),)),
        Mutation(
            name="candidate-omit-latest-pin",
            source_keys=("candidate_indexer",),
            fixtures=("pool-blocks-16385", "pool-blocks-16392"),
            expected_field="blocks",
            anchor="candidate_indexer.cpp pinned latest vs ranked selection",
            note="Replace the pinned-latest selection with a plain top-k over "
                 "all block scores.  With B=2049 and a low latest block the "
                 "mutant omits it while still returning a unique, ascending, "
                 "protocol-valid pool; only the formal block IDs differ.",
            edits=((
                "  if (pool > 1) {\n"
                "    select_topk(block_score_out.first(blocks - 1), blocks_out.first(pool - 1));\n"
                "  }\n"
                "  blocks_out[pool - 1] = static_cast<std::int32_t>(blocks - 1);",
                "  select_topk(block_score_out.first(blocks), blocks_out.first(pool));",
            ),)),
        Mutation(
            name="candidate-wrong-block-max",
            source_keys=("candidate_indexer",),
            fixtures=("pool-last-block-zero-tie",),
            expected_field="block_score_bf16",
            anchor="candidate_indexer.cpp block maximum comparison",
            note="Use >= instead of > on an equal -0/+0 maximum.  Only the "
                 "block-score seam is required to differ; every block fits the "
                 "pool, so the formal block IDs may stay unchanged.",
            edits=((
                "      if (value > best_value) {",
                "      if (value >= best_value) {",
            ),)),
    )


def load_mutations(path=None):
    if path is None:
        return planned_mutations()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise AssertionError("mutation file must contain a JSON list")
    mutations = []
    for item in data:
        edits = tuple(tuple(pair) for pair in item.get("edits", ()))
        if edits and any(len(pair) != 2 for pair in edits):
            raise AssertionError(f"{item.get('name')}: edits must be pairs")
        mutations.append(Mutation(
            name=item["name"],
            source_keys=tuple(item["source_keys"]),
            fixtures=tuple(item["fixtures"]),
            expected_field=item["expected_field"],
            anchor=item["anchor"],
            note=item["note"],
            edits=edits,
            pending=item.get("pending")))
    return tuple(mutations)


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return digest_bytes(Path(path).read_bytes())


def load_driver():
    spec = importlib.util.spec_from_file_location(
        "p0055_candidate_indexer_sensitivity_driver", DRIVER_PATH)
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


def resolve_source(mutation, commands):
    """Resolve a source by exact path or by a unique translation-unit stem."""
    for key in mutation.source_keys:
        candidate = Path(key)
        if candidate.is_file():
            matches = [item for item in commands
                       if Path(item["file"]).resolve() == candidate.resolve()]
            if len(matches) == 1:
                return candidate.resolve(), matches[0]
        matches = [item for item in commands
                   if Path(item["file"]).stem == key]
        if len(matches) == 1:
            return Path(matches[0]["file"]).resolve(), matches[0]
        if len(matches) > 1:
            raise AssertionError(
                f"{mutation.name}: source key {key!r} is ambiguous")
    raise AssertionError(
        f"{mutation.name}: none of {mutation.source_keys!r} is in "
        "compile_commands.json")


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


def _as_bytes(value):
    if value is None:
        return b""
    if isinstance(value, bytes):
        return value
    return value.encode("utf-8")


def _archive_compile_streams(artifacts, name, stdout_bytes, stderr_bytes):
    artifacts.mkdir(parents=True, exist_ok=True)
    stamp = f"{name}-{time.time_ns()}"
    safe = str(name).replace("/", "_").replace(" ", "_")
    stdout_path = artifacts / f"compile-{safe}-{stamp}-stdout.bin"
    stderr_path = artifacts / f"compile-{safe}-{stamp}-stderr.bin"
    stdout_path.write_bytes(stdout_bytes)
    stderr_path.write_bytes(stderr_bytes)
    return {
        "stdout": stdout_bytes.decode("latin-1"),
        "stderr": stderr_bytes.decode("latin-1"),
        "stdout_sha256": digest_bytes(stdout_bytes),
        "stdout_length": len(stdout_bytes),
        "stdout_file": str(stdout_path),
        "stderr_sha256": digest_bytes(stderr_bytes),
        "stderr_length": len(stderr_bytes),
        "stderr_file": str(stderr_path),
    }


def compile_variant(name, altered_source, entry, executor, libraries, work,
                    artifacts):
    compiler, flags = fixture_flags(entry)
    altered = work / f"{name}.cpp"
    altered.write_text(altered_source)
    executable = work / name
    command = [
        compiler, *flags,
        *[f"-I{root}" for root in INCLUDE_ROOTS],
        str(altered), str(executor),
        *map(str, libraries), "-o", str(executable),
    ]
    started = time.time_ns()
    evidence = {
        "argv": command,
        "started_ns": started,
        "returncode": None,
        "timeout": False,
        "execution_error": None,
        "source_sha256": digest_bytes(altered_source.encode()),
        "executable_sha256": None,
    }
    stdout_bytes, stderr_bytes = b"", b""
    try:
        process = subprocess.run(
            command, cwd=Path(entry["directory"]).resolve(),
            capture_output=True, timeout=600,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        stdout_bytes = process.stdout or b""
        stderr_bytes = process.stderr or b""
        evidence.update({
            "finished_ns": time.time_ns(),
            "returncode": process.returncode,
            "executable_sha256": (digest(executable)
                                  if executable.is_file() else None),
        })
    except subprocess.TimeoutExpired as error:
        stdout_bytes = _as_bytes(getattr(error, "stdout", None))
        stderr_bytes = _as_bytes(getattr(error, "stderr", None))
        evidence.update({
            "finished_ns": time.time_ns(),
            "timeout": True,
            "execution_error": type(error).__name__,
        })
        evidence.update(_archive_compile_streams(
            artifacts, name, stdout_bytes, stderr_bytes))
        failure = AssertionError(f"{name}: compile timed out")
        failure.evidence = evidence
        raise failure from error
    except OSError as error:
        evidence.update({
            "finished_ns": time.time_ns(),
            "execution_error": type(error).__name__,
        })
        evidence.update(_archive_compile_streams(
            artifacts, name, stdout_bytes, stderr_bytes))
        failure = AssertionError(f"{name}: cannot run compiler: {error}")
        failure.evidence = evidence
        raise failure from error
    evidence.update(_archive_compile_streams(
        artifacts, name, stdout_bytes, stderr_bytes))
    if evidence["returncode"] or stderr_bytes:
        error = AssertionError(
            f"{name}: compile failed or warned: "
            f"{evidence['stderr'][-2000:]}")
        error.evidence = evidence
        raise error
    return executable, evidence


def verify_binary(exe, compile_evidence, phase):
    expected = compile_evidence.get("executable_sha256")
    actual = digest(exe)
    if expected is None or actual != expected:
        raise AssertionError(
            f"{phase}: executable hash differs from compile evidence")
    return actual


def execution_evidence(driver, exe, cases):
    started = time.time_ns()
    try:
        responses, evidence = driver.raw_execution(exe, cases)
    except driver.ExecutorFailure as error:
        responses, evidence = None, error.evidence
        evidence["failure"] = str(error)
    if evidence.get("artifacts") is None:
        raise AssertionError("raw invocation was not archived")
    for name in ("request_bytes", "stdout_bytes", "stderr_bytes"):
        data = evidence.pop(name, None)
        if data is not None:
            stem = name[:-len("_bytes")]
            evidence[f"{stem}_length"] = len(data)
            evidence[f"{stem}_sha256"] = digest_bytes(data)
    evidence.update({
        "started_ns": started,
        "finished_ns": time.time_ns(),
        "fixtures": [case.name for case in cases],
    })
    if responses is not None:
        evidence["responses"] = responses
    return responses, evidence


def check_baseline(driver, cases, responses):
    if responses is None:
        raise AssertionError("baseline execution failed")
    for case, response in zip(cases, responses):
        driver.check(case, response)


def detect(driver, mutation, cases, responses):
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
        description="P0055 candidate-indexer source sensitivity")
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--executor-source", type=Path,
                        default=ROOT / "tests/attn/candidate_indexer_exec.cpp")
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--mutation-file", type=Path)
    arguments = parser.parse_args(argv)
    if arguments.report.exists():
        parser.error("report target must not already exist")
    if not arguments.executor_source.is_file():
        parser.error("--executor-source must name an existing C++ source")
    if arguments.artifacts is None:
        arguments.artifacts = (arguments.report.parent /
                               f"{arguments.report.stem}-artifacts")
    if arguments.artifacts.exists():
        parser.error("--artifacts must name a new directory")
    arguments.artifacts.mkdir(parents=True, exist_ok=False)

    specs = load_mutations(arguments.mutation_file)
    names = [item.name for item in specs]
    if arguments.case:
        unknown = [name for name in arguments.case if name not in names]
        if unknown:
            parser.error("unknown mutation: " + ", ".join(unknown))
        selected = [item for item in specs if item.name in arguments.case]
    else:
        selected = list(specs)
    if not selected:
        parser.error("no matching P0055 source mutations")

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
    driver.ARTIFACTS = arguments.artifacts

    report = {
        "plan": "P0055",
        "executor": str(arguments.executor_source.resolve()),
        "executor_sha256": digest(arguments.executor_source),
        "driver": str(DRIVER_PATH),
        "driver_sha256": digest(DRIVER_PATH),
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
        "protocol": driver.wire().identity(),
        "mutations": [],
        "status": "running",
    }

    def identity_snapshot():
        return {
            "executor_sha256": digest(arguments.executor_source),
            "driver_sha256": digest(DRIVER_PATH),
            "references": {
                str(path): digest(path) for path in REFERENCE_PATHS
            },
            "compile_commands_sha256": digest(commands_path),
            "baseline_exe_sha256": digest(arguments.exe),
            "libraries": {str(path): digest(path) for path in libraries},
            "mutation_sources": {
                str(path): digest(path) for path in mutation_sources
            },
            "driver_source_identities": driver._identity_map(
                driver.SOURCE_IDENTITIES.keys()),
        }

    mutation_sources = set()
    for mutation in selected:
        if mutation.pending or not mutation.edits:
            continue
        source, _ = resolve_source(mutation, commands)
        mutation_sources.add(source)
    driver.SOURCE_IDENTITIES = driver._identity_map(
        (*driver.DEFAULT_IDENTITY_PATHS, arguments.executor_source,
         *sorted(mutation_sources)))

    initial_identity = identity_snapshot()
    report["identity_at_start"] = initial_identity

    try:
        with tempfile.TemporaryDirectory(
                prefix="p0055-candidate-mutants-") as directory:
            work = Path(directory)
            compiled_baselines = {}
            executor_sha = digest(arguments.executor_source)
            library_hashes = tuple(digest(path) for path in libraries)
            for mutation in selected:
                record = {
                    "name": mutation.name,
                    "source_keys": list(mutation.source_keys),
                    "anchor": mutation.anchor,
                    "note": mutation.note,
                    "fixtures": list(mutation.fixtures),
                    "expected_field": mutation.expected_field,
                    "source": None,
                    "source_sha256": None,
                    "baseline": None,
                    "mutant": None,
                    "detection": None,
                    "status": "running",
                }
                if mutation.pending or not mutation.edits:
                    record["status"] = "source-pending"
                    record["pending"] = (
                        mutation.pending or "exact source edit anchors missing")
                    report["mutations"].append(record)
                    continue
                cases = [driver.FIXTURES[name]
                         for name in mutation.fixtures]
                try:
                    source, entry = resolve_source(mutation, commands)
                    original = source.read_text()
                    record["source"] = str(source)
                    record["source_sha256"] = digest_bytes(
                        original.encode())
                    baseline_key = (str(source),
                                    digest_bytes(original.encode()),
                                    executor_sha, library_hashes)
                    if baseline_key not in compiled_baselines:
                        baseline_exe, baseline_evidence = compile_variant(
                            f"baseline-{source.stem}", original, entry,
                            arguments.executor_source, libraries, work,
                            arguments.artifacts)
                        compiled_baselines[baseline_key] = (
                            baseline_exe, baseline_evidence)
                    baseline_exe, baseline_evidence = \
                        compiled_baselines[baseline_key]
                    if (not baseline_exe.is_file() or
                            digest(baseline_exe) !=
                            baseline_evidence["executable_sha256"]):
                        raise AssertionError(
                            "cached baseline executable identity drifted")
                    record["baseline"] = {
                        "compile": baseline_evidence, "execution": None,
                    }
                    baseline_before = verify_binary(
                        baseline_exe, baseline_evidence, "baseline-before")
                    try:
                        baseline_response, baseline_run = execution_evidence(
                            driver, baseline_exe, cases)
                    finally:
                        baseline_after = verify_binary(
                            baseline_exe, baseline_evidence, "baseline-after")
                    baseline_run.update({
                        "binary_sha256_before": baseline_before,
                        "binary_sha256_after": baseline_after,
                    })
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
                        check_baseline(driver, cases, baseline_response)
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
                        mutation.name, altered, entry,
                        arguments.executor_source, libraries, work,
                        arguments.artifacts)
                    record["mutant"] = {
                        "compile": mutant_compile, "execution": None,
                    }
                    mutant_before = verify_binary(
                        mutant_exe, mutant_compile, "mutant-before")
                    try:
                        mutant_response, mutant_run = execution_evidence(
                            driver, mutant_exe, cases)
                    finally:
                        mutant_after = verify_binary(
                            mutant_exe, mutant_compile, "mutant-after")
                    mutant_run.update({
                        "binary_sha256_before": mutant_before,
                        "binary_sha256_after": mutant_after,
                    })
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
                    detection = detect(driver, mutation, cases,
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
