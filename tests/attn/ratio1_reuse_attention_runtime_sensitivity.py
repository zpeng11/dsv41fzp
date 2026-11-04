#!/usr/bin/env python3
"""P0063 production-source sensitivity for the ratio-1 Reuse runtime step.

Each variant is a temporary byte copy of one real production TU with one exact
textual substitution. The work tree is never edited. A variant counts as a
numeric detection only when both the installed and recompiled baselines pass
the new reference, the variant itself completes with a protocol-valid,
tail-intact response, and a directed formal state/output field differs from the
reference. Build failures, rejections, crashes and unchanged results are
recorded as notnumeric.

Usage:
    python3 tests/attn/ratio1_reuse_attention_runtime_sensitivity.py \
        --exe build/cpu-release/tests/attn/df_ratio1_reuse_attention_runtime_exec \
        --build build/cpu-release --report <new.json> --artifacts <new dir>
"""

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
RUNTIME_SOURCE = ROOT / "src/attn/ratio1_reuse_attention_runtime.cpp"
SHARED_SOURCE = ROOT / "src/attn/ratio1_reuse_attention.cpp"
EXECUTOR = ROOT / "tests/attn/ratio1_reuse_attention_runtime_exec.cpp"
DRIVER_PATH = ROOT / "tests/attn/test_ratio1_reuse_attention_runtime_scalar.py"
GUARDED = (
    RUNTIME_SOURCE, SHARED_SOURCE, EXECUTOR, DRIVER_PATH,
    ROOT / "src/attn/ratio1_reuse_attention_runtime_detail.h",
    ROOT / "src/attn/ratio1_reuse_attention_detail.h",
    ROOT / "include/df/attn/ratio1_reuse_attention_runtime.h",
    ROOT / "include/df/attn/ratio1_reuse_attention.h",
    ROOT / "include/df/attn/ratio1_reuse_selection.h",
)

RUNTIME_WINDOW = (
    "  if (size.local_rows == kRatio1ReuseAttentionWindow - 1) {")
RUNTIME_PROGRESS = "  state.next_position = position + 1u;"
STD_INCLUDE = "#include <stdexcept>\n"
CONSUME_CALL = (
    "  detail::run_consume_stage(\n"
    "      core, work.rotated_q_bf16.first(core.q_count), history.swa_bf16,\n"
    "      {history.main_packed, {}, size.rows},\n"
    "      {history.main_scales, {}, size.rows}, false, selection.selected,\n"
    "      position, params.sink, params.output_projection, workspace,\n"
    "      work.hidden_bf16.first(core.d), max_precision);\n")
WRONG_MAIN = (
    "  std::vector<std::int32_t> wrong_selected(selection.selected.size(), 0);\n"
    + CONSUME_CALL.replace("selection.selected,", "wrong_selected,"))
WRONG_SOURCE = (
    "  std::vector<std::uint16_t> wrong_swa(history.swa_bf16.size(), 0);\n"
    + CONSUME_CALL.replace("history.swa_bf16,", "wrong_swa,"))


@dataclasses.dataclass(frozen=True)
class Mutation:
    name: str
    tu: str
    fixture: str
    expected_field: str
    anchor: str
    note: str
    edits: tuple


MUTATIONS = (
    Mutation(
        "unrolled-window", "runtime", "runtime-p128", "window",
        "commit: keep the old W-1 window instead of rolling it",
        "The memmove branch is disabled; the newest row overwrites the oldest "
        "slot and the window no longer advances.",
        ((RUNTIME_WINDOW, "  if (false) {"),)),
    Mutation(
        "wrong-progress", "runtime", "runtime-p3", "state_position",
        "commit: publish the consumed position instead of p+1",
        "The same numerical result is committed with stale local progress.",
        ((RUNTIME_PROGRESS, "  state.next_position = position;"),)),
    Mutation(
        "wrong-main-row", "shared", "runtime-sensitive", "hidden",
        "run: consume a wrong selected main multiset",
        "Every selected slot is replaced by slot zero; preflight still sees "
        "the formal selection.",
        ((STD_INCLUDE, STD_INCLUDE + "#include <vector>\n"),
         (CONSUME_CALL, WRONG_MAIN))),
    Mutation(
        "wrong-source-window", "shared", "runtime-sensitive", "hidden",
        "run: consume a zero local SWA source",
        "The local source rows are replaced by finite zero rows while the "
        "shared main rows and selection stay untouched.",
        ((STD_INCLUDE, STD_INCLUDE + "#include <vector>\n"),
         (CONSUME_CALL, WRONG_SOURCE))),
)


class StepFailure(Exception):
    def __init__(self, message, record):
        super().__init__(message)
        self.record = record


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    try:
        return digest_bytes(Path(path).read_bytes())
    except OSError:
        return None


def source_state():
    return {str(path.relative_to(ROOT)): digest(path) for path in GUARDED}


def load_driver():
    spec = importlib.util.spec_from_file_location(
        "p0063_reuse_runtime_driver", DRIVER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def compile_flags(entry):
    flags = entry.get("arguments") or shlex.split(entry["command"])
    source = Path(entry["file"]).resolve()
    directory = Path(entry["directory"]).resolve()
    filtered = []
    index = 1
    while index < len(flags):
        value = flags[index]
        if value in ("-o", "-MT", "-MF", "-MQ"):
            index += 2
        elif value in ("-c", "-MD", "-MMD"):
            index += 1
        elif not value.startswith("-"):
            candidate = Path(value)
            if not candidate.is_absolute():
                candidate = directory / candidate
            if candidate.resolve() == source:
                index += 1
            else:
                filtered.append(value)
                index += 1
        else:
            filtered.append(value)
            index += 1
    return flags[0], filtered


def save(directory, record):
    path = directory / "evidence.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)


def archive(directory, record, stdout, stderr, environment):
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "command.json").write_text(
        json.dumps(record["argv"], indent=2) + "\n", encoding="utf-8")
    environment_path = directory / "environment.json"
    environment_path.write_text(
        json.dumps(environment, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    os.chmod(environment_path, 0o600)
    (directory / "stdout.bin").write_bytes(stdout)
    (directory / "stderr.bin").write_bytes(stderr)
    record["artifacts"] = {
        "directory": str(directory),
        "command": str(directory / "command.json"),
        "environment": str(directory / "environment.json"),
        "stdout": str(directory / "stdout.bin"),
        "stderr": str(directory / "stderr.bin"),
        "evidence": str(directory / "evidence.json"),
    }
    save(directory, record)


def run_recorded(directory, argv, cwd, timeout=600):
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    before = source_state()
    started = time.time_ns()
    failure = None
    try:
        process = subprocess.run(
            [str(item) for item in argv], cwd=str(cwd), capture_output=True,
            timeout=timeout, env=environment)
        returncode, stdout, stderr = (process.returncode,
                                      process.stdout or b"",
                                      process.stderr or b"")
    except subprocess.TimeoutExpired as error:
        returncode, stdout, stderr = (None, error.stdout or b"",
                                      error.stderr or b"")
        failure = f"timeout after {timeout}s"
    except OSError as error:
        returncode, stdout, stderr = None, b"", str(error).encode()
        failure = f"{type(error).__name__}: {error}"
    record = {
        "argv": [str(item) for item in argv], "cwd": str(cwd),
        "started_ns": started, "finished_ns": time.time_ns(),
        "returncode": returncode, "failure": failure,
        "source_before": before, "source_after": source_state(),
    }
    archive(directory, record, stdout, stderr, environment)
    if failure is not None:
        raise StepFailure(failure, record)
    return record, stdout, stderr


def compile_tu(directory, source, entry, work, extra_include=None):
    compiler, flags = compile_flags(entry)
    object_path = work / f"{directory.name}.o"
    argv = [compiler, *flags]
    if extra_include is not None:
        argv.append(f"-I{extra_include}")
    argv += ["-c", str(source), "-o", str(object_path)]
    record, _, stderr = run_recorded(directory, argv, entry["directory"])
    record.update(kind="compile", source=str(source),
                  source_sha256=digest(source), object=str(object_path),
                  object_sha256=digest(object_path))
    save(directory, record)
    if record["returncode"] or stderr or not object_path.is_file():
        raise StepFailure(
            f"compile failed rc={record['returncode']}: {stderr[-2000:]!r}",
            record)
    return object_path, record


def link_exe(directory, objects, libraries, work, compiler, options):
    executable = work / directory.name
    argv = [compiler, *options, *map(str, objects), *map(str, libraries),
            "-o", str(executable)]
    record, _, stderr = run_recorded(directory, argv, ROOT)
    record.update(kind="link",
                  objects={str(path): digest(path) for path in objects},
                  libraries={str(path): digest(path) for path in libraries},
                  executable=str(executable),
                  executable_sha256=digest(executable))
    save(directory, record)
    if record["returncode"] or stderr or not executable.is_file():
        raise StepFailure(
            f"link failed rc={record['returncode']}: {stderr[-2000:]!r}",
            record)
    return executable, record


def entry_for(commands, path):
    matches = [entry for entry in commands
               if Path(entry["file"]).resolve() == path.resolve()]
    if len(matches) != 1:
        raise AssertionError(f"{path} has {len(matches)} compiler entries")
    return matches[0]


def execute(driver, executable, cases):
    try:
        return driver.raw_execution(executable, cases)
    except driver.ExecutorFailure as error:
        raise StepFailure(str(error), error.evidence) from error


def execution_summary(evidence):
    metadata = evidence.get("artifacts") or {}
    result = {name: evidence.get(name) for name in (
        "argv", "start_time_ns", "end_time_ns", "returncode",
        "execution_error", "timeout", "exe_before_sha256", "exe_after_sha256",
        "source_before", "source_after")}
    result["artifacts"] = {name: metadata.get(name) for name in (
        "metadata_file", "stdin_file", "stdout_file", "stderr_file",
        "stdin_sha256", "stdout_sha256", "stderr_sha256", "elapsed_ns")}
    return result


def response_summary(response):
    return {"tail": response.get("tail"), "error": response.get("error"),
            "state_position": response.get("state_position"),
            "field_lengths": {name: len(value) for name, value in
                              response.items() if isinstance(value, tuple)},
            "sha256": digest_bytes(json.dumps(response, sort_keys=True).encode())}


def apply_edits(mutation, original):
    altered = original
    for old, new in mutation.edits:
        count = altered.count(old)
        if count != 1:
            raise AssertionError(
                f"{mutation.name}: expected one unique site, found {count}")
        altered = altered.replace(old, new)
    return altered


def run_baseline(driver, executable, cases):
    responses, evidence = execute(driver, executable, cases)
    for case, response in zip(cases, responses):
        driver.check(case, response)
        if driver.numeric_mismatches(case, response):
            raise AssertionError(
                f"{case.name}: baseline differs from the runtime reference")
    return {case.name: response for case, response in zip(cases, responses)}, \
        evidence


def detect(case, response, field, driver):
    result = {"fixture": case.name, "expected_field": field,
              "response": response_summary(response), "numeric": False}
    if "error" in response:
        result["status"] = "rejected-not-counted"
        return result
    if response.get("tail") != 1:
        result["status"] = "invalid-tail-not-counted"
        return result
    try:
        differences = driver.numeric_mismatches(case, response)
    except AssertionError as error:
        result["status"] = "reference-rejected-not-counted"
        result["failure"] = str(error)
        return result
    result["differing_fields"] = differences
    if not differences:
        result["status"] = "completed-unchanged"
    elif field not in differences:
        result["status"] = "directed-field-unchanged"
    else:
        result["status"] = "completed-directed-numeric-mismatch"
        result["numeric"] = True
    return result


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="P0063 ratio-1 Reuse runtime source sensitivity")
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args(argv)
    if arguments.report.exists():
        parser.error("report target must not already exist")
    if arguments.artifacts.exists():
        parser.error("artifacts target must not already exist")
    if arguments.case:
        unknown = [name for name in arguments.case
                   if name not in {item.name for item in MUTATIONS}]
        if unknown:
            parser.error("unknown mutation: " + ", ".join(unknown))
        selected = [item for item in MUTATIONS if item.name in arguments.case]
    else:
        selected = list(MUTATIONS)
    if not selected:
        parser.error("no mutation selected")

    build = arguments.build.resolve()
    source_exe = arguments.exe.resolve()
    report_path = arguments.report.resolve()
    artifacts = arguments.artifacts.resolve()
    commands_path = build / "compile_commands.json"
    libraries = [build / "src" / name / f"libdf_{name}.a"
                 for name in ("attn", "core", "quant")]
    for path in (source_exe, commands_path, RUNTIME_SOURCE, SHARED_SOURCE,
                 EXECUTOR, DRIVER_PATH, *libraries):
        if not path.is_file():
            parser.error(f"missing required file: {path}")

    initial = source_state()
    artifacts.mkdir(parents=True)
    (artifacts / "work").mkdir()
    driver = load_driver()
    driver.ARTIFACTS = artifacts / "executions"
    report = {
        "plan": "P0063", "runtime_source": str(RUNTIME_SOURCE),
        "runtime_source_sha256": digest(RUNTIME_SOURCE),
        "shared_source": str(SHARED_SOURCE),
        "shared_source_sha256": digest(SHARED_SOURCE),
        "executor": str(EXECUTOR), "executor_sha256": digest(EXECUTOR),
        "driver": str(DRIVER_PATH), "driver_sha256": digest(DRIVER_PATH),
        "compile_commands": str(commands_path),
        "compile_commands_sha256": digest(commands_path),
        "libraries": {str(path): digest(path) for path in libraries},
        "baselines": {}, "mutations": [], "status": "running",
        "started_ns": time.time_ns(),
    }
    try:
        commands = json.loads(commands_path.read_text(encoding="utf-8"))
        shared_entry = entry_for(commands, SHARED_SOURCE)
        executor_entry = entry_for(commands, EXECUTOR)
        runtime_entry = shared_entry
        original_runtime = RUNTIME_SOURCE.read_bytes().decode("utf-8")
        original_shared = SHARED_SOURCE.read_bytes().decode("utf-8")
        if digest_bytes(original_runtime.encode()) != report[
                "runtime_source_sha256"]:
            raise AssertionError("runtime source text is not byte-stable")
        if digest_bytes(original_shared.encode()) != report[
                "shared_source_sha256"]:
            raise AssertionError("shared source text is not byte-stable")

        work, steps = artifacts / "work", artifacts / "steps"
        executor_compiler, executor_flags = compile_flags(executor_entry)
        options = [flag for flag in executor_flags if flag.startswith(
            "-fsanitize") or flag in ("-fno-sanitize-recover=all",
                                      "-fno-omit-frame-pointer")]
        executor_object, executor_compile = compile_tu(
            steps / "00-exec-compile", EXECUTOR, executor_entry, work)
        report["executor_compile"] = executor_compile

        runtime_baseline_source = work / "runtime-baseline.cpp"
        runtime_baseline_source.write_bytes(original_runtime.encode())
        runtime_object, runtime_compile = compile_tu(
            steps / "01-runtime-baseline-compile", runtime_baseline_source,
            runtime_entry, work, ROOT / "src/attn")
        shared_baseline_source = work / "shared-baseline.cpp"
        shared_baseline_source.write_bytes(original_shared.encode())
        shared_object, shared_compile = compile_tu(
            steps / "02-shared-baseline-compile", shared_baseline_source,
            shared_entry, work, ROOT / "src/attn")
        baseline_exe, baseline_link = link_exe(
            steps / "03-baseline-link",
            (runtime_object, shared_object, executor_object),
            libraries, work, executor_compiler, options)

        cases = []
        for mutation in selected:
            if mutation.fixture not in driver.FIXTURES:
                raise AssertionError(f"unknown fixture: {mutation.fixture}")
            if mutation.fixture not in {case.name for case in cases}:
                cases.append(driver.FIXTURES[mutation.fixture])
        installed_responses, installed_run = run_baseline(
            driver, source_exe, cases)
        compiled_responses, compiled_run = run_baseline(
            driver, baseline_exe, cases)
        for case in cases:
            if not driver.response_equal(installed_responses[case.name],
                                         compiled_responses[case.name]):
                raise AssertionError(
                    f"{case.name}: installed/recompiled baselines disagree")
        report["baselines"] = {
            "installed": {"path": str(source_exe), "sha256": digest(source_exe),
                          "fixtures": [case.name for case in cases],
                          "execution": execution_summary(installed_run)},
            "recompiled": {
                "runtime_source_sha256": digest(runtime_baseline_source),
                "shared_source_sha256": digest(shared_baseline_source),
                "runtime_compile": runtime_compile,
                "shared_compile": shared_compile,
                "link": baseline_link,
                "executable_sha256": digest(baseline_exe),
                "fixtures": [case.name for case in cases],
                "execution": execution_summary(compiled_run)},
        }

        for index, mutation in enumerate(selected):
            case = driver.FIXTURES[mutation.fixture]
            prefix = f"{index + 10:02d}-{mutation.name}"
            record = {"name": mutation.name, "tu": mutation.tu,
                      "fixture": mutation.fixture,
                      "expected_field": mutation.expected_field,
                      "anchor": mutation.anchor, "note": mutation.note,
                      "compile": None, "link": None, "execution": None,
                      "detection": None, "status": "running"}
            try:
                original = (original_runtime if mutation.tu == "runtime"
                            else original_shared)
                entry = (runtime_entry if mutation.tu == "runtime"
                         else shared_entry)
                altered = apply_edits(mutation, original)
                mutant_source = work / f"{mutation.name}.cpp"
                mutant_source.write_bytes(altered.encode())
                record["mutant_source"] = str(mutant_source)
                record["mutant_source_sha256"] = digest(mutant_source)
                mutant_object, mutant_compile = compile_tu(
                    steps / f"{prefix}-compile", mutant_source, entry, work,
                    ROOT / "src/attn")
                record["compile"] = mutant_compile
                objects = ((mutant_object, shared_object, executor_object)
                           if mutation.tu == "runtime"
                           else (runtime_object, mutant_object, executor_object))
                mutant_exe, mutant_link = link_exe(
                    steps / f"{prefix}-link", objects, libraries, work,
                    executor_compiler, options)
                record["link"] = mutant_link
                responses, run = execute(driver, mutant_exe, [case])
                record["execution"] = execution_summary(run)
                detection = detect(case, responses[0],
                                   mutation.expected_field, driver)
                detection["baseline_differing_fields"] = [
                    name for name in responses[0] if name != "tail" and
                    responses[0].get(name) != installed_responses[
                        case.name].get(name)]
                record["detection"] = detection
                record["numeric"] = detection["numeric"]
                record["status"] = ("detected" if detection["numeric"]
                                    else "not-detected")
            except StepFailure as error:
                evidence = getattr(error, "record", {})
                if evidence.get("kind") == "compile":
                    record["compile"] = evidence
                elif evidence.get("kind") == "link":
                    record["link"] = evidence
                record["status"] = "notnumeric-build-or-execution-failure"
                record["numeric"] = False
                record["failure"] = str(error)
                record["failure_evidence"] = (
                    evidence if evidence.get("kind")
                    else {"argv": evidence.get("argv"),
                          "returncode": evidence.get("returncode"),
                          "artifacts": evidence.get("artifacts")})
            except Exception as error:  # noqa: BLE001 - recorded below
                record["status"] = "notnumeric-source-failure"
                record["numeric"] = False
                record["failure"] = f"{type(error).__name__}: {error}"
            report["mutations"].append(record)

        report["source_after"] = source_state()
        if report["source_after"] != initial:
            report["status"] = "failed"
            report["failure"] = "guarded source changed during the run"
        else:
            report["status"] = ("complete" if report["mutations"] and all(
                record.get("numeric") for record in report["mutations"])
                else "incomplete")
    except Exception as error:  # noqa: BLE001 - report then fail closed
        report["status"] = "failed"
        report["failure"] = f"{type(error).__name__}: {error}"
        report["source_after"] = source_state()
        report["finished_ns"] = time.time_ns()
        write_report(report_path, report)
        print(f"ratio1 reuse runtime sensitivity: {report['failure']}",
              file=sys.stderr)
        return 1

    report["finished_ns"] = time.time_ns()
    write_report(report_path, report)
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
