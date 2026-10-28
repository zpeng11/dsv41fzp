"""P0051 production-source faults checked against the reviewed Full indexer oracle.

Each selected mutation is a unique textual substitution in a temporary copy of
``src/attn/full_indexer.cpp``.  The copy is compiled with the original
``compile_commands.json`` flags and linked against the already-built static
libraries, so the original tree is never modified.  A mutation is accepted only
when the correct baseline passes, the mutant completes without a rejection, and
the completed response differs numerically from the baseline.  Where an
independent faulty expectation exists, the mutant must also match that intended
wrong arithmetic.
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

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True

SOURCE = ROOT / "src/attn/full_indexer.cpp"

INCLUDE_REWRITES = (
    ('#include "../core/rope_detail.h"',
     f'#include "{ROOT}/src/core/rope_detail.h"'),
    ('#include "../quant/detail.h"',
     f'#include "{ROOT}/src/quant/detail.h"'),
    ('#include "../quant/fp8_linear_detail.h"',
     f'#include "{ROOT}/src/quant/fp8_linear_detail.h"'),
)


def load_driver():
    path = ROOT / "tests/attn/test_full_indexer_scalar.py"
    spec = importlib.util.spec_from_file_location(
        "p0051_scalar_sensitivity_driver", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def mutations():
    """Unique production replacements with directed detecting fixtures."""
    return (
        ("qr-source",
         ("base-trace", "distinguished-heads"),
         (("df::quant::fp8_linear(qr, params.wq_b,",
           "df::quant::fp8_linear(x, params.wq_b,"),),
         "qr-uses-x"),
        ("q-position",
         ("base-trace",),
         (("      position, df::core::RopeProfile::kYarn, max_precision);",
           "      position > 0u ? position - 1u : 0u, "
           "df::core::RopeProfile::kYarn, max_precision);"),),
         "query-position"),
        ("mix-scale",
         ("base-trace",),
         (("constexpr std::uint32_t kMixingScale = 0x3C800000u;",
           "constexpr std::uint32_t kMixingScale = 0x3D000000u;"),),
         "mix-scale"),
        ("score-bf16-truncation",
         ("distinguished-heads", "wide-i96-varied", "base-trace"),
         (("const std::uint16_t dot_bf16 = df::quant::detail::bf16_rne(dot);",
           "const std::uint16_t dot_bf16 = "
           "static_cast<std::uint16_t>(dot >> 16);"),
          ("const std::uint16_t weighted_bf16 =\n"
           "        df::quant::detail::bf16_rne(weighted);",
           "const std::uint16_t weighted_bf16 =\n"
           "        static_cast<std::uint16_t>(weighted >> 16);"),
          ("const std::uint16_t score = "
           "df::quant::detail::bf16_rne(head_sum);",
           "const std::uint16_t score = "
           "static_cast<std::uint16_t>(head_sum >> 16);"),
          ("const std::uint16_t scaled = "
           "df::quant::detail::bf16_rne(product);",
           "const std::uint16_t scaled = "
           "static_cast<std::uint16_t>(product >> 16);")),
         "truncate-stage-bf16"),
        ("rank-order",
         ("distinguished-heads", "base-trace"),
         (("""  for (std::size_t i = 1; i < size; ++i) {
    const std::int32_t value = selected[i];
    std::size_t position = i;
    while (position != 0 && selected[position - 1] > value) {
      selected[position] = selected[position - 1];
      --position;
    }
    selected[position] = value;
  }""",
           """  std::sort(selected.begin(),
            selected.begin() + static_cast<std::ptrdiff_t>(size),
            [&](std::int32_t left, std::int32_t right) {
              const std::int32_t left_value =
                  score_number(scores[static_cast<std::size_t>(left)]);
              const std::int32_t right_value =
                  score_number(scores[static_cast<std::size_t>(right)]);
              return left_value > right_value ||
                     (left_value == right_value && left < right);
            });"""),),
         "keep-rank-order"),
        ("tie-high",
         ("count-513-tie",),
         (("           (left_value == right_value && left < right);",
           "           (left_value == right_value && left > right);"),),
         "tie-high"),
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


def raw_execution(exe, cases, driver, evidence, preload=None):
    argv = [str(exe)]
    evidence.update({"argv": argv,
                     "requests": [case.name for case in cases],
                     "started_ns": time.time_ns()})
    try:
        responses = driver.execute(exe, cases, preload=preload)
    except Exception as error:
        evidence["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        evidence["finished_ns"] = time.time_ns()
    evidence["responses"] = responses
    return responses


def faulty_expected(case, fault, driver):
    material = case.material
    params = driver.impl.FullIndexerParams(
        driver.FP8Matrix(material.shape.heads * material.shape.index_head_dim,
                         material.shape.q_rank, material.wq_codes,
                         material.wq_scales),
        material.weights_proj,
    )
    history = driver.impl.FullIndexerHistory(material.history_packed,
                                             material.history_scales)
    return driver.numeric.wanted(
        material.x, material.qr, material.position, history, params,
        dim=material.shape.dim, q_rank=material.shape.q_rank,
        heads=material.shape.heads,
        index_head_dim=material.shape.index_head_dim,
        max_precision=material.budget, fault=fault)


def matches_fault(case, response, wanted):
    if response.get("n") != len(wanted["output"]):
        return False
    if response.get("out") != wanted["output"]:
        return False
    if case.trace:
        for name in ("q_projected_bf16", "q_rotated_bf16", "q_packed",
                     "q_scales", "weights_projected_bf16",
                     "weights_scaled_bf16", "score_bf16"):
            if response.get(name) != wanted[name]:
                return False
    return True


def differs_from_baseline(case, wanted, driver):
    baseline = driver.expected_case(case)
    if baseline["out"] != wanted["output"]:
        return True
    if case.trace:
        for name in ("q_projected_bf16", "q_rotated_bf16", "q_packed",
                     "q_scales", "weights_projected_bf16",
                     "weights_scaled_bf16", "score_bf16"):
            if baseline[name] != wanted[name]:
                return True
    return False


def detect(name, cases, mutant_responses, expected_fault, driver, evidence):
    attempts = []
    for case, response in zip(cases, mutant_responses):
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
        if expected_fault is None:
            record["detection"] = "completed-numeric-mismatch"
            evidence["detection"] = record["detection"]
            evidence["fixture"] = case.name
            evidence["differing_fields"] = differences
            evidence["attempts"] = attempts
            return True
        wanted = faulty_expected(case, expected_fault, driver)
        if not differs_from_baseline(case, wanted, driver):
            record["detection"] = "fixture-cannot-separate-fault"
            continue
        if not matches_fault(case, response, wanted):
            record["detection"] = "wrong-arithmetic-does-not-match-expectation"
            continue
        record["detection"] = "completed-expected-wrong-arithmetic"
        evidence["detection"] = record["detection"]
        evidence["fixture"] = case.name
        evidence["differing_fields"] = differences
        evidence["independent_fault"] = expected_fault
        evidence["attempts"] = attempts
        return True
    evidence["attempts"] = attempts
    raise AssertionError(f"{name}: no completed numeric detection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args()
    if args.report.exists():
        parser.error("report target must not already exist")
    selected = [item for item in mutations()
                if not args.case or item[0] in args.case]
    if not selected or set(args.case) - {item[0] for item in selected}:
        parser.error("no matching P0051 source mutations")

    driver = load_driver()
    source = SOURCE.read_text()
    commands = json.loads((args.build / "compile_commands.json").read_text())
    entry = next(
        (item for item in commands
         if Path(item["file"]).resolve() == SOURCE), None)
    if entry is None:
        raise AssertionError(
            "src/attn/full_indexer.cpp is missing from compile_commands.json")
    compiler, flags = fixture_flags(entry)
    libraries = [args.build / "src" / name / f"libdf_{name}.a"
                 for name in ("attn", "core", "quant")]

    candidate_names = []
    for _, fixtures, _, _ in selected:
        for fixture in fixtures:
            if fixture not in candidate_names:
                candidate_names.append(fixture)
    candidates = [driver.FIXTURES[name] for name in candidate_names]
    baseline = {}
    report = {
        "plan": "P0051",
        "source": str(SOURCE),
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "driver": str(ROOT / "tests/attn/test_full_indexer_scalar.py"),
        "numeric_module": str(ROOT / "tests/attn/full_indexer_numeric.py"),
        "compile_commands": str(args.build / "compile_commands.json"),
        "compile_directory": entry["directory"],
        "baseline": {
            "path": str(args.exe),
            "sha256": digest(args.exe),
            "fixtures": candidate_names,
            "execution": baseline,
        },
        "libraries": {str(path): digest(path) for path in libraries},
        "mutations": [],
        "status": "running",
    }
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    try:
        responses = raw_execution(args.exe, candidates, driver, baseline)
        for case, response in zip(candidates, responses):
            driver.check(case, response)
        with tempfile.TemporaryDirectory(
                prefix="p0051-full-indexer-mutants-") as directory:
            work = Path(directory)
            for name, fixtures, substitutions, expected_fault in selected:
                cases = [driver.FIXTURES[fixture] for fixture in fixtures]
                evidence = {"name": name, "fixtures": list(fixtures),
                            "expected_fault": expected_fault}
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
                    str(altered),
                    str(ROOT / "tests/attn/full_indexer_exec.cpp"),
                    *map(str, libraries), "-o", str(executable),
                ]
                started = time.time_ns()
                compile_process = subprocess.run(
                    command, cwd=entry["directory"], env=environment,
                    capture_output=True, text=True, timeout=180)
                evidence.update({
                    "substitutions": [{"old": old, "new": new}
                                      for old, new in substitutions],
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
                execution = {}
                evidence["execution"] = execution
                mutant_responses = raw_execution(
                    executable, cases, driver, execution)
                detect(name, cases, mutant_responses, expected_fault, driver,
                       evidence)
        report["status"] = "passed"
        print(f"P0051 production source mutations: {len(selected)}/"
              f"{len(selected)}, completed numeric mismatches only")
        return 0
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
