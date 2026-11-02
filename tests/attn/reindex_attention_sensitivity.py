#!/usr/bin/env python3
"""P0059 production-source sensitivity for ratio-1 Reindex main attention.

Each class is one exact regex substitution in a temporary copy of the frozen
production source (``src/attn/reindex_attention.cpp`` or
``src/attn/compressed_attention_core.cpp``); the working tree is never
modified.  A class counts as a numeric detection only when

* the unmodified same-source baseline compiles and matches the reviewed upper
  reference through ``test_reindex_attention_scalar.py`` on the selected
  fixture,
* the mutant compiles, exits zero and returns a protocol-valid response, and
* the same fixture completes with the directed formal field changed.

A rejection, crash, timeout or compile failure is ``notnumeric``; it is never
presented as a wrong numerical result.  The three classes are the shared-qr
seam (selection changes), main-KV consumption (hidden changes) and a legal
global-slot/main-row offset (hidden changes).  The offset class uses the small
p=7 balanced fixture, so it proves a directed consumption error at numeric
resolution and makes no real large non-contiguous-pool claim.

Pass ``--mutation-file`` to override the built-in anchors; a class without
edits is reported as ``source-pending`` and is never counted.

Usage:
    python3 tests/attn/reindex_attention_sensitivity.py \\
        --exe build/release/tests/attn/df_reindex_attention_exec \\
        --build build/release \\
        --report scratch/p0059-production/sensitivity.json \\
        --artifacts scratch/p0059-production/sensitivity-artifacts

``--executor-source`` defaults to
``tests/attn/reindex_attention_exec.cpp``.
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
DRIVER_PATH = ROOT / "tests/attn/test_reindex_attention_scalar.py"
EXECUTOR_PATH = ROOT / "tests/attn/reindex_attention_exec.cpp"
REFERENCE_PATHS = (
    ROOT / "ref/reindex_attention.py",
    ROOT / "tests/attn/reindex_attention_expected.py",
    ROOT / "tests/attn/reindex_attention_fixture.py",
    ROOT / "include/df/attn/reindex_attention.h",
    ROOT / "src/attn/reindex_attention.cpp",
    ROOT / "src/attn/reindex_attention_detail.h",
    ROOT / "src/attn/reindex_indexer.cpp",
    ROOT / "src/attn/reindex_indexer_detail.h",
    ROOT / "src/attn/compressed_attention_core.cpp",
    ROOT / "src/attn/compressed_attention_core.h",
    ROOT / "src/attn/attn_preflight.h",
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
    coverage: str = None


def planned_mutations():
    """Three directed classes anchored in the frozen production sources."""
    return (
        Mutation(
            name="qr-cross-wire",
            source_keys=("reindex_attention",),
            fixtures=("private-qr-p512-trace",),
            expected_field="selected",
            anchor="reindex_attention.cpp:262-264 "
                   "run_reindex_indexer_core_rows(input, qr, ...) second "
                   "argument",
            note="Feed the input/x row where the same-execution retrieval "
                 "expects the shared qr.  The call still completes; at N=513 "
                 "the formal selection changes while the source remains the "
                 "same reviewed material.",
            coverage="private-qr-p512-trace selection difference at N=513",
            edits=((r"(detail::run_reindex_indexer_core_rows"
                    r"\(\s*input,\s*)qr(,)", r"\1input\2"),),
        ),
        Mutation(
            name="main-kv-wrong-consumption",
            source_keys=("compressed_attention_core",),
            fixtures=("private-mutation-p7-trace",),
            expected_field="hidden",
            anchor="compressed_attention_core.cpp run_consume_stage "
                   "const auto row = static_cast<std::size_t>(slot);",
            note="Consume main row 0 for every selected global slot on the "
                 "reviewed balanced mutation=True fixture (zero main Q and "
                 "asymmetric output map).  Every slot stays in range, the "
                 "call completes and the delivered hidden changes while the "
                 "formal selection stays from the same retrieval.",
            coverage="private-mutation-p7-trace hidden difference; every "
                     "selected slot is consumed as main row 0",
            edits=((r"(const auto row = static_cast<std::size_t>\()"
                    r"slot(\);)", r"\g<1>0u\g<2>"),),
        ),
        Mutation(
            name="global-slot-main-row-offset",
            source_keys=("reindex_attention",),
            fixtures=("private-mutation-p7-trace",),
            expected_field="hidden",
            anchor="reindex_attention.cpp around detail::run_consume_stage; "
                   "clamp staged global slots after a one-row offset, then "
                   "restore the original indexer selection",
            note="Consume min(slot + 1, N - 1) instead of slot on the reviewed "
                 "balanced mutation=True fixture.  This omits the first row "
                 "and repeats the last rather than merely permuting the full "
                 "set.  Restore the original staged selection after consumption; "
                 "only an actual hidden difference counts as detection.",
            coverage="private-mutation-p7-trace hidden difference; in-range "
                     "clamped one-row mapping error, not a large "
                     "non-contiguous-pool claim.",
            edits=((r"(\n  detail::run_consume_stage\([\s\S]*?"
                    r"\n      max_precision\);)",
                    "\n  for (std::size_t index = 0; index < core.selected; "
                    "++index) {\n"
                    "    work.selected[index] = static_cast<std::int32_t>(\n"
                    "        std::min(static_cast<std::size_t>("
                    "work.selected[index]) + 1u, size.rows - 1u));\n"
                    "  }\n"
                    "\\1"
                    "\n  std::copy_n(work.indexer.selected.begin(), "
                    "core.selected, work.selected.begin());"),),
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
            pending=item.get("pending"),
            coverage=item.get("coverage")))
    return tuple(mutations)


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return digest_bytes(Path(path).read_bytes())


def identity_tree(paths):
    present, missing = {}, []
    for path in paths:
        candidate = Path(path)
        if candidate.is_file():
            present[str(candidate.resolve())] = digest(candidate)
        else:
            missing.append(str(candidate))
    return present, missing


def load_driver():
    spec = importlib.util.spec_from_file_location(
        "p0059_reindex_attention_sensitivity_driver", DRIVER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def driver_protocol(driver):
    for name in ("protocol_identity", "protocol"):
        value = getattr(driver, name, None)
        if callable(value):
            return value()
        if value is not None:
            return value
    return "reindex-attention-v1"


def archive_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    except TypeError:
        text = json.dumps(data, indent=2, sort_keys=True, default=repr) + "\n"
    path.write_text(text, encoding="utf-8")
    return {"file": str(path), "sha256": digest(path)}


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
    artifacts.mkdir(parents=True, exist_ok=True)
    stamp = f"{name}-{time.time_ns()}"
    safe = str(name).replace("/", "_").replace(" ", "_")
    source_archive = artifacts / f"source-{safe}-{stamp}.cpp"
    source_archive.write_text(altered_source)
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
        binary_archive.chmod(0o755)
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


def _call_raw(driver, exe, case):
    """Call the scalar driver's singular raw execution API."""
    try:
        result = driver.raw_execution(exe, case)
    except TypeError:
        result = driver.raw_execution(exe, [case])
    if not isinstance(result, tuple) or len(result) != 2:
        raise AssertionError("raw_execution must return (response, evidence)")
    response, evidence = result
    if isinstance(response, (list, tuple)) and len(response) == 1:
        response = response[0]
    return response, evidence


def _clean_evidence(evidence, artifacts=None, label="execution"):
    if evidence is None:
        return {}
    cleaned = {}
    for key, value in dict(evidence).items():
        if key.endswith("_bytes"):
            data = _as_bytes(value)
            stem = key[:-len("_bytes")]
            cleaned[f"{stem}_length"] = len(data)
            cleaned[f"{stem}_sha256"] = digest_bytes(data)
            if artifacts is not None:
                safe = (str(label).replace("/", "_").replace(" ", "_") +
                        "-" + str(stem).replace("/", "_").replace(" ", "_"))
                path = artifacts / f"exec-{safe}-{time.time_ns()}.bin"
                path.write_bytes(data)
                cleaned[f"{stem}_file"] = str(path)
        else:
            cleaned[key] = value
    return cleaned


def execution_evidence(driver, exe, cases, artifacts=None):
    driver.EXE_IDENTITIES = {str(Path(exe).resolve()): digest(exe)}
    evidence = {
        "started_ns": time.time_ns(),
        "finished_ns": None,
        "fixtures": [case.name for case in cases],
        "cases": [],
        "failure": None,
    }
    responses = []
    for case in cases:
        try:
            response, raw = _call_raw(driver, exe, case)
        except Exception as error:  # noqa: BLE001 - evidence is recorded
            raw = getattr(error, "evidence", None)
            cleaned = _clean_evidence(raw, artifacts, case.name)
            cleaned["failure"] = f"{type(error).__name__}: {error}"
            evidence["cases"].append({"fixture": case.name,
                                      "evidence": cleaned})
            evidence["failure"] = cleaned["failure"]
            evidence["finished_ns"] = time.time_ns()
            return None, evidence
        cleaned = _clean_evidence(raw, artifacts, case.name)
        cleaned["fixture"] = case.name
        if response is not None:
            cleaned["response"] = response
        evidence["cases"].append({"fixture": case.name,
                                  "evidence": cleaned})
        responses.append(response)
    evidence["finished_ns"] = time.time_ns()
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
        if response is None or "error" in response:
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
        description="P0059 Reindex main-attention source sensitivity")
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--executor-source", type=Path, default=None)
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
    if arguments.executor_source is None:
        arguments.executor_source = EXECUTOR_PATH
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
        parser.error("no matching P0059 source mutations")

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

    if not arguments.executor_source.is_file():
        candidates = sorted({
            Path(item["file"]).resolve() for item in commands
            if Path(item["file"]).parent == ROOT / "tests/attn" and
            "reindex_attention" in Path(item["file"]).name and
            "exec" in Path(item["file"]).name})
        if len(candidates) != 1:
            raise AssertionError(
                "executor source not found; pass --executor-source; "
                f"candidates={list(map(str, candidates))}")
        arguments.executor_source = candidates[0]
    arguments.executor_source = arguments.executor_source.resolve()

    driver = load_driver()
    for name in ("ARTIFACTS", "EXE_IDENTITIES", "SOURCE_IDENTITIES"):
        if hasattr(driver, name):
            continue
        setattr(driver, name, None)
    driver.ARTIFACTS = arguments.artifacts
    driver.EXE_IDENTITIES = {
        str(arguments.exe.resolve()): digest(arguments.exe)}

    references, missing_references = identity_tree(REFERENCE_PATHS)
    driver.SOURCE_IDENTITIES = dict(references)

    report = {
        "plan": "P0059",
        "executor": str(arguments.executor_source.resolve()),
        "executor_sha256": digest(arguments.executor_source),
        "driver": str(DRIVER_PATH),
        "driver_sha256": digest(DRIVER_PATH),
        "references": references,
        "missing_references": missing_references,
        "compile_commands": str(commands_path),
        "compile_commands_sha256": digest(commands_path),
        "baseline": {
            "path": str(arguments.exe.resolve()),
            "sha256": digest(arguments.exe),
        },
        "libraries": {str(path): digest(path) for path in libraries},
        "protocol": driver_protocol(driver),
        "mutations": [],
        "status": "running",
    }

    mutation_sources = set()
    for mutation in selected:
        if mutation.pending or not mutation.edits:
            continue
        source, _ = resolve_source(mutation, commands)
        mutation_sources.add(source)
    requested_identities, _ = identity_tree(
        (*REFERENCE_PATHS, arguments.executor_source, *sorted(mutation_sources)))
    driver.SOURCE_IDENTITIES = dict(requested_identities)

    def identity_snapshot():
        present, absent = identity_tree(
            (*REFERENCE_PATHS, arguments.executor_source,
             *sorted(mutation_sources)))
        return {
            "executor_sha256": digest(arguments.executor_source),
            "driver_sha256": digest(DRIVER_PATH),
            "references": present,
            "missing_references": absent,
            "compile_commands_sha256": digest(commands_path),
            "baseline_exe_sha256": digest(arguments.exe),
            "libraries": {str(path): digest(path) for path in libraries},
            "mutation_sources": {
                str(path): digest(path) for path in mutation_sources
            },
        }

    initial_identity = identity_snapshot()
    report["identity_at_start"] = initial_identity
    report["identity_at_start_file"] = archive_json(
        arguments.artifacts / "identity-at-start.json", initial_identity)

    try:
        with tempfile.TemporaryDirectory(
                prefix="p0059-reindex-attention-mutants-") as directory:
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
                    "coverage": mutation.coverage,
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
                missing_fixtures = [
                    name for name in mutation.fixtures
                    if name not in driver.FIXTURES]
                if missing_fixtures:
                    record["status"] = "source-pending"
                    record["pending"] = (
                        "fixtures not present in scalar driver: " +
                        ", ".join(missing_fixtures))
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
                            driver, baseline_exe, cases, arguments.artifacts)
                    finally:
                        baseline_after = verify_binary(
                            baseline_exe, baseline_evidence, "baseline-after")
                    baseline_run.update({
                        "binary_sha256_before": baseline_before,
                        "binary_sha256_after": baseline_after,
                    })
                    baseline_run["evidence_file"] = archive_json(
                        arguments.artifacts /
                        f"baseline-execution-{mutation.name}.json",
                        baseline_run)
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
                        f"mutant-{mutation.name}", altered, entry,
                        arguments.executor_source, libraries, work,
                        arguments.artifacts)
                    record["mutant"] = {
                        "compile": mutant_compile, "execution": None,
                    }
                    mutant_before = verify_binary(
                        mutant_exe, mutant_compile, "mutant-before")
                    try:
                        mutant_response, mutant_run = execution_evidence(
                            driver, mutant_exe, cases, arguments.artifacts)
                    finally:
                        mutant_after = verify_binary(
                            mutant_exe, mutant_compile, "mutant-after")
                    mutant_run.update({
                        "binary_sha256_before": mutant_before,
                        "binary_sha256_after": mutant_after,
                    })
                    mutant_run["evidence_file"] = archive_json(
                        arguments.artifacts /
                        f"mutant-execution-{mutation.name}.json",
                        mutant_run)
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
        report["identity_at_end_file"] = archive_json(
            arguments.artifacts / "identity-at-end.json", final_identity)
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
        report["finished_ns"] = time.time_ns()
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        with arguments.report.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(report, indent=2) + "\n")
    except Exception as error:  # noqa: BLE001 - the report records the failure
        report["status"] = "failed"
        report["failure"] = f"{type(error).__name__}: {error}"
        report["finished_ns"] = time.time_ns()
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        with arguments.report.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(report, indent=2) + "\n")
        raise
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
