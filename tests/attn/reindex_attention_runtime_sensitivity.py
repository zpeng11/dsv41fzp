#!/usr/bin/env python3
"""P0062 production-source sensitivity for the Reindex runtime step.

Each class is one exact substitution in a temporary copy of a frozen production
translation unit; the working tree is never modified.  The three directed
classes are:

* ``window-not-rolled`` in ``src/attn/reindex_attention_runtime.cpp`` -- the
  full local window is not shifted before the new row is committed;
* ``shared-main-old-row`` in ``src/attn/compressed_attention_core.cpp`` -- the
  consumption stage dequantizes the previous main row for every row after the
  first;
* ``consume-slot-swap`` in ``src/attn/reindex_attention.cpp`` -- the first two
  selected pool slots are exchanged before consumption.

A class counts as a numeric detection only when

* the supplied actual Release ``--exe`` matches the reviewed upper reference on
  the selected fixtures (the driver uses one cached trace per material),
* an unmodified temporary copy of the same source compiles with the recorded
  compile flags, completes, and matches the same upper reference,
* the mutant compiles, exits zero, returns a protocol-valid completed response,
  and the directed state/formal field differs from the upper reference.

A rejection, crash, timeout, compile failure or unchanged payload is
``notnumeric``; it is never presented as a wrong numerical result.  Headers,
the executor and all other translation units stay the built ones.

Usage:
    python3 tests/attn/reindex_attention_runtime_sensitivity.py \\
        --exe build/cpu-release/tests/attn/df_reindex_attention_runtime_exec \\
        --build build/cpu-release \\
        --report scratch/p0062-runtime/sensitivity.json
"""

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
DRIVER_PATH = ROOT / "tests/attn/test_reindex_attention_runtime_scalar.py"
REFERENCE_PATHS = (
    ROOT / "ref/reindex_attention_runtime.py",
    ROOT / "ref/reindex_attention.py",
    ROOT / "ref/_reuse_compressed_attention_core.py",
    ROOT / "tests/attn/reindex_attention_runtime_scalar_numeric.py",
    ROOT / "tests/attn/reindex_attention_runtime_scalar_fixture.py",
    ROOT / "include/df/attn/reindex_attention_runtime.h",
    ROOT / "include/df/attn/reindex_attention.h",
    ROOT / "src/attn/reindex_attention_runtime_detail.h",
    ROOT / "src/attn/reindex_attention_detail.h",
    ROOT / "tests/attn/reindex_attention_runtime_production_fixture.h",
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
SOURCE_WINDOW = "src/attn/reindex_attention_runtime.cpp"
SOURCE_CORE = "src/attn/compressed_attention_core.cpp"
SOURCE_REINDEX = "src/attn/reindex_attention.cpp"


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
    """Three directed classes anchored in frozen production translation units."""
    return (
        Mutation(
            name="window-not-rolled",
            source_keys=(SOURCE_WINDOW,),
            fixtures=("private-window-p127-trace",),
            expected_field="swa",
            anchor="commit() local-window memmove guard",
            note="Skip the oldest-row move at the first full window. The call "
                 "completes and publishes the same formal result, but the "
                 "committed local window differs.",
            edits=((
                r"  if \(local == kReindexAttentionWindow - 1\) \{",
                "  if (false) {"),),
        ),
        Mutation(
            name="shared-main-old-row",
            source_keys=(SOURCE_CORE,),
            fixtures=("private-mutation-p3-trace", "private-p3-trace"),
            expected_field="hidden",
            anchor="run_consume_stage() dequantized main row",
            note="Dequantize the previous main packed/scales row for every "
                 "slot after zero. The call completes with the same selection "
                 "and state, but the consumed history and hidden differ.",
            edits=((
                r"    df::quant::dequantize_main_kv\(\n"
                r"        main_packed\.row\(row, size\.main_packed_stride\), "
                r"main_data_shape,\n"
                r"        main_scales\.row\(row, size\.main_scale_stride\), "
                r"main_scale_shape,\n"
                r"        destination\);",
                "    const std::size_t stale_row = row == 0 ? 0 : row - 1;\n"
                "    df::quant::dequantize_main_kv(\n"
                "        main_packed.row(stale_row, size.main_packed_stride), "
                "main_data_shape,\n"
                "        main_scales.row(stale_row, size.main_scale_stride), "
                "main_scale_shape,\n"
                "        destination);"),),
        ),
        Mutation(
            name="consume-slot-swap",
            source_keys=(SOURCE_REINDEX,),
            fixtures=("private-mutation-p3-trace", "private-p3-trace"),
            expected_field="selected",
            anchor="run() selected commitment before run_consume_stage()",
            note="Exchange the first two selected global slots before "
                 "consumption. Both slots stay valid, the call completes, and "
                 "the published selection differs from the upper reference.",
            edits=((
                r"  std::copy_n\(work\.indexer\.selected\.begin\(\), "
                r"core\.selected,\n"
                r"              work\.selected\.begin\(\)\);\n\n"
                r"  detail::run_consume_stage\(",
                "  std::copy_n(work.indexer.selected.begin(), core.selected,\n"
                "              work.selected.begin());\n"
                "  if (core.selected > 1) {\n"
                "    const std::int32_t slot = work.selected[0];\n"
                "    work.selected[0] = work.selected[1];\n"
                "    work.selected[1] = slot;\n"
                "  }\n\n"
                "  detail::run_consume_stage("),),
        ),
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


def _write_private(path, data):
    payload = data.encode("utf-8") if isinstance(data, str) else data
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(payload)
    os.chmod(path, 0o600)


def load_driver():
    spec = importlib.util.spec_from_file_location(
        "p0062_reindex_runtime_sensitivity_driver", DRIVER_PATH)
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
              (Path(value).resolve() == Path(source_file).resolve() or
               Path(value).name == Path(source_file).name)):
            index += 1
        else:
            filtered.append(value)
            index += 1
    return flags[0], filtered


def resolve_source(mutation, commands):
    """Resolve a production source and a compile_commands entry for its flags."""
    for key in mutation.source_keys:
        candidates = (Path(key), ROOT / key)
        source = next((item for item in candidates if item.is_file()), None)
        if source is None:
            continue
        source = source.resolve()
        exact = [item for item in commands
                 if Path(item["file"]).resolve() == source]
        if len(exact) == 1:
            return source, exact[0], "exact"
        stem = [item for item in commands
                if Path(item["file"]).stem == source.stem]
        if len(stem) == 1:
            return source, stem[0], "stem"
        siblings = [item for item in commands
                    if Path(item["file"]).resolve().parent == source.parent]
        if siblings:
            signatures = {tuple((flags[0], tuple(flags[1])))
                          for flags in (fixture_flags(item)
                                        for item in siblings)}
            if len(signatures) != 1:
                raise AssertionError(
                    f"{mutation.name}: sibling compile flags are ambiguous")
            return source, siblings[0], "sibling"
        raise AssertionError(
            f"{mutation.name}: no compile entry for {source}")
    raise AssertionError(
        f"{mutation.name}: none of {mutation.source_keys!r} exists")


def apply_edits(mutation, source):
    altered = source
    for pattern, replacement in mutation.edits:
        altered, count = re.subn(pattern, replacement, altered, count=0)
        if count != 1:
            raise AssertionError(
                f"{mutation.name}: expected one unique regex site, found "
                f"{count}: {pattern!r}")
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
    _write_private(stdout_path, stdout_bytes)
    _write_private(stderr_path, stderr_bytes)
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
    _write_private(altered, altered_source)
    executable = work / name
    artifacts.mkdir(parents=True, exist_ok=True)
    stamp = f"{name}-{time.time_ns()}"
    safe = str(name).replace("/", "_").replace(" ", "_")
    source_archive = artifacts / f"source-{safe}-{stamp}.cpp"
    _write_private(source_archive, altered_source)
    binary_archive = artifacts / f"binary-{safe}-{stamp}"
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
        "source_file": str(source_archive),
        "source_file_sha256": digest(source_archive),
        "executable_sha256": None,
        "binary_file": None,
        "binary_file_sha256": None,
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
    if executable.is_file():
        shutil.copyfile(executable, binary_archive)
        os.chmod(binary_archive, 0o755)
        evidence["binary_file"] = str(binary_archive)
        evidence["binary_file_sha256"] = digest(binary_archive)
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


def _sanitize(value):
    if isinstance(value, bytes):
        return {"sha256": digest_bytes(value), "length": len(value)}
    if isinstance(value, dict):
        return {key: _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    return value


def execution_evidence(driver, exe, cases):
    driver.EXE_IDENTITIES = {str(Path(exe).resolve()): digest(exe)}
    started = time.time_ns()
    responses = None
    try:
        responses, evidence = driver.raw_execution(exe, cases)
    except driver.ExecutorFailure as error:
        evidence = error.evidence
        evidence["failure"] = str(error)
    if evidence.get("artifacts") is None:
        raise AssertionError("raw invocation was not archived")
    for name in ("stdout_bytes", "stderr_bytes", "request_bytes"):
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
    return responses, _sanitize(evidence)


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
        description="P0062 Reindex runtime production-source sensitivity")
    parser.add_argument("--exe", type=Path, required=True,
                        help="the actual Release executor to validate as baseline")
    parser.add_argument(
        "--executor-source", type=Path,
        default=ROOT / "tests/attn/reindex_attention_runtime_exec.cpp")
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--mutation-file", type=Path)
    arguments = parser.parse_args(argv)
    if arguments.report.exists():
        parser.error("report target must not already exist")
    if not arguments.exe.is_file():
        parser.error("--exe must name an existing executable")
    if not arguments.executor_source.is_file():
        parser.error("--executor-source must name an existing C++ source")
    arguments.executor_source = arguments.executor_source.resolve()
    if arguments.artifacts is None:
        arguments.artifacts = (arguments.report.parent /
                               f"{arguments.report.stem}-artifacts")
    if arguments.artifacts.exists():
        parser.error("--artifacts must name a new directory")
    arguments.artifacts.mkdir(parents=True, exist_ok=False)
    os.chmod(arguments.artifacts, 0o700)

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
        parser.error("no matching P0062 source mutations")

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
    driver.EXE_IDENTITIES = {str(arguments.exe.resolve()): digest(arguments.exe)}

    report = {
        "plan": "P0062",
        "executor": str(arguments.executor_source.resolve()),
        "executor_sha256": digest(arguments.executor_source),
        "driver": str(DRIVER_PATH),
        "driver_sha256": digest(DRIVER_PATH),
        "references": {
            str(path): digest(path) for path in REFERENCE_PATHS
        },
        "compile_commands": str(commands_path),
        "compile_commands_sha256": digest(commands_path),
        "release_baseline": {
            "path": str(arguments.exe.resolve()),
            "sha256": digest(arguments.exe),
        },
        "libraries": {str(path): digest(path) for path in libraries},
        "protocol": driver.protocol_identity(),
        "mutations": [],
        "limitations": [
            "Mutants live only in temporary copies; the working tree is not "
            "modified and no formal artifact is claimed from a mutant.",
            "The supplied actual Release --exe is executed as the release "
            "baseline; the caller must supply the Release executor.",
            "The shared-main class is anchored in the real "
            "compressed_attention_core.cpp translation unit, the window class "
            "in reindex_attention_runtime.cpp, and the slot class in "
            "reindex_attention.cpp; headers, the executor and other units "
            "stay the built ones.",
            "Only these three directed seams are exercised; no broader "
            "coverage is claimed.",
            "The reviewed Python oracle is not modified; a rejection, crash, "
            "timeout or compile failure is reported as notnumeric.",
            "If compile_commands has no exact entry for a source, its flags "
            "are taken from sibling entries in the same directory only when "
            "those siblings agree exactly; the report records the match kind.",
        ],
        "status": "running",
    }

    resolved = {}
    mutation_sources = set()
    for mutation in selected:
        if mutation.pending or not mutation.edits:
            continue
        source, entry, match = resolve_source(mutation, commands)
        resolved[mutation.name] = (source, entry, match)
        mutation_sources.add(source)
    driver.SOURCE_IDENTITIES = driver._identity_map(
        (*driver.DEFAULT_IDENTITY_PATHS, arguments.executor_source,
         *sorted(mutation_sources)))

    def identity_snapshot():
        return {
            "executor_sha256": digest(arguments.executor_source),
            "driver_sha256": digest(DRIVER_PATH),
            "references": {
                str(path): digest(path) for path in REFERENCE_PATHS
            },
            "compile_commands_sha256": digest(commands_path),
            "release_exe_sha256": digest(arguments.exe),
            "libraries": {str(path): digest(path) for path in libraries},
            "mutation_sources": {
                str(path): digest(path) for path in mutation_sources
            },
            "driver_source_identities": driver._identity_map(
                driver.SOURCE_IDENTITIES.keys()),
        }

    initial_identity = identity_snapshot()
    report["identity_at_start"] = initial_identity

    try:
        with tempfile.TemporaryDirectory(
                prefix="p0062-reindex-runtime-mutants-") as directory:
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
                    "compile_flag_match": None,
                    "release_baseline": None,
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
                    release_response, release_run = execution_evidence(
                        driver, arguments.exe, cases)
                    record["release_baseline"] = {"execution": release_run}
                    if release_response is None:
                        record["status"] = (
                            "notnumeric-release-baseline-execution-failed")
                        record["detection"] = {
                            "numeric": False,
                            "kind": "release-baseline-execution-failed",
                            "attempts": [],
                        }
                        report["mutations"].append(record)
                        continue
                    try:
                        check_baseline(driver, cases, release_response)
                    except AssertionError as error:
                        record["status"] = "release-baseline-reference-mismatch"
                        record["failure"] = str(error)
                        record["detection"] = {
                            "numeric": False,
                            "kind": "release-baseline-reference-mismatch",
                            "attempts": [],
                        }
                        report["mutations"].append(record)
                        continue

                    source, entry, match = resolved[mutation.name]
                    original = source.read_text()
                    record["source"] = str(source)
                    record["source_sha256"] = digest_bytes(
                        original.encode())
                    record["compile_flag_match"] = match
                    baseline_key = (str(source),
                                    digest_bytes(original.encode()),
                                    executor_sha, library_hashes,
                                    tuple(digest_bytes(
                                        Path(item["file"]).read_bytes())
                                        for item in [entry]))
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
                                "compile": _sanitize(evidence),
                                "execution": None,
                            }
                        else:
                            record["mutant"] = {
                                "compile": _sanitize(evidence),
                                "execution": None,
                            }
                report["mutations"].append(record)
        final_identity = identity_snapshot()
        report["identity_at_end"] = final_identity
        if final_identity != initial_identity:
            report["status"] = "identity-changed"
            report["failure"] = (
                "source, executor, release executable, libraries or compile "
                "commands changed during the run")
        else:
            report["status"] = (
                "complete"
                if report["mutations"] and all(
                    item["status"] == "detected"
                    for item in report["mutations"])
                else "incomplete")
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        _write_private(arguments.report,
                       json.dumps(report, indent=2) + "\n")
    except Exception as error:  # noqa: BLE001 - the report records the failure
        report["status"] = "failed"
        report["failure"] = f"{type(error).__name__}: {error}"
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        _write_private(arguments.report,
                       json.dumps(report, indent=2) + "\n")
        raise
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
