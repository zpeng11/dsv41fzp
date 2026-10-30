#!/usr/bin/env python3
"""P0056 production-source sensitivity for the pooled Reindex entry.

Each class is one exact textual substitution in a temporary copy of the real
``src/attn/reindex_indexer.cpp``; the tree is never modified.  A class counts as
a numeric detection only when

* the unmodified same-source baseline compiles and matches the reviewed
  reference through the scalar driver on every selected fixture,
* the mutant compiles, exits zero and returns a protocol-valid response, and
* the same fixture completes with a different directed numeric field.

A rejection, crash, timeout or compile failure is reported as ``notnumeric``;
it is never presented as a wrong numerical result.  The three classes are the
global-slot mapping, one bounded adjacent history-row lookup and the Q rotation
position.  The baseline source is compiled once and reused; only each mutant is
compiled again, so one Release configuration is enough.

Usage:
    python3 tests/attn/reindex_indexer_sensitivity.py \
        --exe build/.../df_reindex_indexer_exec \
        --build build/... --report scratch/p0056-production/sensitivity.json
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
DRIVER_PATH = ROOT / "tests/attn/test_reindex_indexer_scalar.py"
EXECUTOR_PATH = ROOT / "tests/attn/reindex_indexer_exec.cpp"
FIXTURE_PATH = ROOT / "tests/attn/reindex_indexer_production_fixture.h"
SENSITIVITY_PATH = Path(__file__).resolve()
REFERENCE_PATHS = (
    ROOT / "ref/reindex_indexer.py",
    ROOT / "ref/candidate_indexer.py",
    ROOT / "ref/full_indexer.py",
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


def planned_mutations():
    """Three directed classes with exact anchors in the landed source."""
    return (
        Mutation(
            name="global-slot-map",
            source_keys=("reindex_indexer",),
            fixtures=("pool-nonidentity-mapping",),
            expected_field="selected",
            anchor="reindex_indexer.cpp select_reindex_pool global remap",
            note="Keep the compact rank indices in the formal selection instead "
                 "of mapping them through the ascending global slots. The pool "
                 "is non-identity and every retained index is also a valid "
                 "global slot, so the response still parses and completes.",
            edits=((
                "    selected[index] = slots[static_cast<std::size_t>(selected[index])];",
                "    selected[index] = static_cast<std::int32_t>(selected[index]);",
            ),)),
        Mutation(
            name="adjacent-history-row",
            source_keys=("reindex_indexer",),
            fixtures=("index-p7-trace",),
            expected_field="pool_score_bf16",
            anchor="reindex_indexer.cpp pooled row lookup",
            note="Decode the next visible history row (wrapping at N) for each "
                 "pool slot. Metadata, slots and lengths are unchanged, so the "
                 "completed trace differs only through consumed row content.",
            edits=((
                "    const std::size_t lookup = static_cast<std::size_t>(slots[index]);",
                "    const std::size_t lookup =\n"
                "        (static_cast<std::size_t>(slots[index]) + 1) % size.rows;",
            ),)),
        Mutation(
            name="query-position-half",
            source_keys=("reindex_indexer",),
            fixtures=("index-p7-trace",),
            expected_field="q_rotated_bf16",
            anchor="reindex_indexer.cpp run_full_query_weights position",
            note="Rotate the query with the half position while leaving history "
                 "rows, pool structure and the formal mapping untouched.",
            edits=((
                "  detail::run_full_query_weights(x, qr, position, params, query_work, shape,",
                "  detail::run_full_query_weights(x, qr, position / 2, params, query_work, shape,",
            ),)),
    )


def load_mutations(path=None):
    if path is None:
        return planned_mutations()
    return load_mutation_bytes(Path(path).read_bytes())


def load_mutation_bytes(raw):
    data = json.loads(raw)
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
            edits=edits))
    return tuple(mutations)


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return digest_bytes(Path(path).read_bytes())


def required_digest(path):
    candidate = Path(path)
    if not candidate.is_file():
        raise AssertionError(f"identity source is missing: {candidate}")
    return digest(candidate)


def load_driver():
    spec = importlib.util.spec_from_file_location(
        "p0056_reindex_indexer_sensitivity_driver", DRIVER_PATH)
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
    for name in ("stdout_bytes", "stderr_bytes"):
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
        description="P0056 reindex-indexer source sensitivity")
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--executor-source", type=Path, default=EXECUTOR_PATH)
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

    mutation_raw = None
    mutation_file_evidence = None
    if arguments.mutation_file is not None:
        mutation_path = arguments.mutation_file.resolve()
        if not mutation_path.is_file():
            parser.error("--mutation-file must name an existing file")
        mutation_raw = mutation_path.read_bytes()
        raw_copy = arguments.artifacts / "mutation-file.raw"
        raw_copy.write_bytes(mutation_raw)
        mutation_file_evidence = {
            "path": str(mutation_path),
            "sha256": digest_bytes(mutation_raw),
            "length": len(mutation_raw),
            "raw_file": str(raw_copy),
            "raw_file_sha256": digest_bytes(raw_copy.read_bytes()),
        }
        specs = load_mutation_bytes(mutation_raw)
    else:
        specs = planned_mutations()
    names = [item.name for item in specs]
    if arguments.case:
        unknown = [name for name in arguments.case if name not in names]
        if unknown:
            parser.error("unknown mutation: " + ", ".join(unknown))
        selected = [item for item in specs if item.name in arguments.case]
    else:
        selected = list(specs)
    if not selected:
        parser.error("no matching P0056 source mutations")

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

    def mutation_file_state():
        if arguments.mutation_file is None:
            return None
        path = arguments.mutation_file.resolve()
        raw = path.read_bytes()
        return {
            "path": str(path),
            "sha256": digest_bytes(raw),
            "length": len(raw),
            "raw_file": str(arguments.artifacts / "mutation-file.raw"),
        }

    def config_state():
        return {
            "executor": {
                "path": str(arguments.executor_source.resolve()),
                "sha256": required_digest(arguments.executor_source),
            },
            "fixture_header": {
                "path": str(FIXTURE_PATH),
                "sha256": required_digest(FIXTURE_PATH),
            },
            "driver": {
                "path": str(DRIVER_PATH),
                "sha256": required_digest(DRIVER_PATH),
            },
            "sensitivity": {
                "path": str(SENSITIVITY_PATH),
                "sha256": required_digest(SENSITIVITY_PATH),
            },
            "mutation_file": mutation_file_state(),
            "references": {
                str(path): required_digest(path) for path in REFERENCE_PATHS
            },
            "compile_commands": {
                "path": str(commands_path),
                "sha256": required_digest(commands_path),
            },
            "baseline_exe": {
                "path": str(arguments.exe.resolve()),
                "sha256": required_digest(arguments.exe),
            },
            "libraries": {
                str(path): required_digest(path) for path in libraries
            },
        }

    def config_hash():
        return digest_bytes(json.dumps(
            config_state(), sort_keys=True, separators=(",", ":")).encode())

    report = {
        "plan": "P0056",
        "executor": str(arguments.executor_source.resolve()),
        "executor_sha256": required_digest(arguments.executor_source),
        "fixture_header": {
            "path": str(FIXTURE_PATH),
            "sha256": required_digest(FIXTURE_PATH),
        },
        "driver": str(DRIVER_PATH),
        "driver_sha256": required_digest(DRIVER_PATH),
        "sensitivity": str(SENSITIVITY_PATH),
        "sensitivity_sha256": required_digest(SENSITIVITY_PATH),
        "mutation_file": mutation_file_evidence,
        "config": config_state(),
        "config_sha256": config_hash(),
        "references": {
            str(path): required_digest(path) for path in REFERENCE_PATHS
        },
        "compile_commands": str(commands_path),
        "compile_commands_sha256": required_digest(commands_path),
        "baseline": {
            "path": str(arguments.exe.resolve()),
            "sha256": required_digest(arguments.exe),
        },
        "libraries": {
            str(path): required_digest(path) for path in libraries
        },
        "protocol": driver.wire().identity(),
        "mutations": [],
        "status": "running",
    }

    def identity_snapshot():
        config = config_state()
        return {
            "config": config,
            "config_sha256": digest_bytes(json.dumps(
                config, sort_keys=True, separators=(",", ":")).encode()),
            "mutation_sources": {
                str(path): required_digest(path) for path in mutation_sources
            },
            "driver_source_identities": driver._identity_map(
                driver.SOURCE_IDENTITIES.keys()),
        }

    mutation_sources = set()
    for mutation in selected:
        source, _ = resolve_source(mutation, commands)
        mutation_sources.add(source)
    driver.SOURCE_IDENTITIES = driver._identity_map(
        (*driver.DEFAULT_IDENTITY_PATHS, arguments.executor_source,
         FIXTURE_PATH, SENSITIVITY_PATH, *sorted(mutation_sources)))

    initial_identity = identity_snapshot()
    report["identity_at_start"] = initial_identity
    if mutation_file_evidence is not None:
        captured = initial_identity["config"]["mutation_file"]
        if any(captured[key] != mutation_file_evidence[key]
               for key in ("path", "sha256", "length")):
            raise AssertionError("mutation configuration changed after parsing")

    try:
        with tempfile.TemporaryDirectory(
                prefix="p0056-reindex-mutants-") as directory:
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
                        for case, response in zip(cases, baseline_response):
                            driver.check(case, response)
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
