"""P0050 production-source faults checked against the reviewed compressed-KV oracle.

Each selected mutation is a unique textual substitution in a temporary copy of
``src/attn/compressed_kv.cpp``.  The copy is compiled with the original
``compile_commands.json`` flags and linked against the already-built static
libraries, so the original tree is never modified.  A mutation is accepted only
when the correct baseline passes, the mutant completes without a rejection, and
the completed response differs numerically from the baseline.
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

_CURRENT = "      group_start, df::core::RopeProfile::kYarn, max_precision);"


def load_driver():
    path = ROOT / "tests/attn/test_compressed_kv_scalar.py"
    spec = importlib.util.spec_from_file_location(
        "p0050_scalar_sensitivity_driver", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def mutations():
    """Unique production replacements with a directed detecting fixture."""
    return (
        ("current-position",
         ((_CURRENT,
           "      position, df::core::RopeProfile::kYarn, max_precision);"),),
         "base-trace"),
        ("slot-position",
         ((_CURRENT,
           "      position / 2u, df::core::RopeProfile::kYarn, max_precision);"),),
         "base-trace"),
        ("rotate-before-wk",
         (("""  df::core::bf16_grouped_linear(
      latent, {1, size.index, size.head, params.wk_weight_bf16},
""",
           """  df::core::detail::rotate_rope_row(
      latent,
      df::core::detail::make_rope_factors(
          static_cast<std::uint32_t>(position - 1u),
          df::core::RopeProfile::kYarn, max_precision),
      work.main_rope.rotated_bits.first(df::core::kRopeDim),
      work.main_rotated_bf16.first(size.head));
  df::core::bf16_grouped_linear(
      work.main_rotated_bf16.first(size.head),
      {1, size.index, size.head, params.wk_weight_bf16},
"""),),
         "base-trace"),
        # Swapping both profiles is not used: the index row's staged scale
        # capacity is I/32, so retagging it as main_kv (I/16) is a capacity
        # rejection rather than a completed numeric fault.
        ("wrong-nibble",
         (("""  std::copy(staged.main_packed.begin(), staged.main_packed.end(), out.main_packed.begin());
""",
           """  for (std::size_t index = 0; index < staged.main_packed.size(); ++index)
    out.main_packed[index] = static_cast<std::uint8_t>(
        (staged.main_packed[index] >> 4) | (staged.main_packed[index] << 4));
"""),),
         "base-trace"),
        ("wrong-wk-row",
         (("#include <stdexcept>",
           "#include <stdexcept>\n#include <vector>"),
          ("""  const auto projected = work.index_projected_bf16.first(size.index);
""",
           """  std::vector<std::uint16_t> permuted_wk(params.wk_weight_bf16.begin(),
                                          params.wk_weight_bf16.end());
  std::rotate(permuted_wk.begin(),
              permuted_wk.begin() + static_cast<std::ptrdiff_t>(size.head),
              permuted_wk.end());
  const auto projected = work.index_projected_bf16.first(size.index);
"""),
          ("      latent, {1, size.index, size.head, params.wk_weight_bf16},",
           "      latent, {1, size.index, size.head, permuted_wk},")),
         "wide-trace"),
        ("wrong-norm-direction",
         (("#include <stdexcept>",
           "#include <stdexcept>\n#include <vector>"),
          ("""  const auto projected = work.index_projected_bf16.first(size.index);
""",
           """  std::vector<std::uint16_t> reversed_norm(params.k_norm_weight_bf16.begin(),
                                            params.k_norm_weight_bf16.end());
  std::reverse(reversed_norm.begin(), reversed_norm.end());
  const auto projected = work.index_projected_bf16.first(size.index);
"""),
          ("  df::core::rms_norm(projected, params.k_norm_weight_bf16,",
           "  df::core::rms_norm(projected, reversed_norm,")),
         "base-trace"),
    )


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture_flags(entry):
    flags = entry.get("arguments")
    if flags is None:
        flags = shlex.split(entry["command"])
    filtered = []
    index = 1
    while index < len(flags):
        value = flags[index]
        if value == "-o":
            index += 2
        elif value == "-c":
            index += 2
        else:
            filtered.append(value)
            index += 1
    return flags[0], filtered


def raw_execution(exe, case, driver, evidence):
    argv = [str(exe)]
    evidence.update({"argv": argv, "request": case.line(), "started_ns": time.time_ns()})
    try:
        process = subprocess.run(
            argv, input=case.line() + "\n", text=True, capture_output=True,
            timeout=1800, env=driver.launch_env(exe))
    except (OSError, subprocess.TimeoutExpired) as error:
        evidence.update({"returncode": None, "stdout": str(getattr(error, "stdout", None)),
                         "stderr": str(getattr(error, "stderr", None)), "error": repr(error)})
        raise
    finally:
        evidence["finished_ns"] = time.time_ns()
    evidence.update({
        "returncode": process.returncode,
        "stdout": process.stdout,
        "stderr": process.stderr,
    })
    if process.returncode or process.stderr:
        raise AssertionError(
            f"executor failed {process.returncode}: {process.stderr[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != 1:
        raise AssertionError(f"expected one response, got {len(lines)}")
    evidence["response"] = driver.parse(case, lines[0])
    return evidence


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
        parser.error("no matching P0050 source mutations")

    driver = load_driver()
    source_path = ROOT / "src/attn/compressed_kv.cpp"
    source = source_path.read_text()
    commands = json.loads((args.build / "compile_commands.json").read_text())
    entry = next(
        (item for item in commands
         if Path(item["file"]).resolve() == source_path), None)
    if entry is None:
        raise AssertionError(
            "src/attn/compressed_kv.cpp is missing from compile_commands.json")
    compiler, flags = fixture_flags(entry)
    libraries = [args.build / "src" / name / f"libdf_{name}.a"
                 for name in ("attn", "core", "quant")]
    baseline_case = driver.FIXTURES["base-trace"]
    baseline = {}
    report = {
        "plan": "P0050",
        "source": str(source_path),
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "compile_commands": str(args.build / "compile_commands.json"),
        "compile_directory": entry["directory"],
        "baseline": {
            "path": str(args.exe),
            "sha256": digest(args.exe),
            "case": baseline_case.name,
            "execution": baseline,
        },
        "libraries": {str(path): digest(path) for path in libraries},
        "mutations": [],
        "status": "running",
    }
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    try:
        raw_execution(args.exe, baseline_case, driver, baseline)
        driver.check(baseline_case, baseline["response"])
        with tempfile.TemporaryDirectory(
                prefix="p0050-compressed-kv-mutants-") as directory:
            work = Path(directory)
            for name, substitutions, fixture_name in selected:
                case = driver.FIXTURES[fixture_name]
                evidence = {"name": name, "fixture": fixture_name, "baseline_before": {}}
                report["mutations"].append(evidence)
                raw_execution(args.exe, case, driver, evidence["baseline_before"])
                driver.check(case, evidence["baseline_before"]["response"])
                altered_source = source
                for old, new in substitutions:
                    if altered_source.count(old) != 1:
                        raise AssertionError(
                            f"{name}: expected one unique mutation site: {old!r}")
                    altered_source = altered_source.replace(old, new)
                altered = work / f"{name}.cpp"
                altered.write_text(altered_source)
                executable = work / name
                command = [
                    compiler, *flags,
                    "-I" + str(ROOT / "include"),
                    "-I" + str(ROOT / "src"),
                    "-I" + str(ROOT / "src/attn"),
                    str(altered),
                    str(ROOT / "tests/attn/compressed_kv_exec.cpp"),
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
                raw_execution(executable, case, driver, execution)
                if "error" in execution["response"]:
                    raise AssertionError(
                        f"{name}: rejection is not numeric detection: "
                        f"{execution['response']}")
                differences = driver.numeric_mismatches(
                    case, execution["response"])
                if not differences:
                    raise AssertionError(
                        f"{name}: completed mutant was not detected")
                evidence["detection"] = "completed-numeric-mismatch"
                evidence["differing_fields"] = differences
                evidence["baseline_after"] = {}
                raw_execution(args.exe, case, driver, evidence["baseline_after"])
                driver.check(case, evidence["baseline_after"]["response"])
        report["status"] = "passed"
        print(f"P0050 production source mutations: {len(selected)}/"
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
