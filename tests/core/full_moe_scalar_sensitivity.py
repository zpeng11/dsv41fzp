#!/usr/bin/env python3
"""P0032 production source-variant acceptance for the full-MoE CPU scalar.

Each variant is a private temporary copy of one production translation unit under
`src/`, compiled with the exact options of `build/<preset>/compile_commands.json`
and linked against the untouched objects and libraries of the same build, so the
variant differs from production in that one source only.  Detection is decided by
the executor driver (`tests/core/test_full_moe_scalar.py --numeric-report`): a
class counts as detected only when every named real case completes, the case set
is exactly the expected one, and the formal BF16 output prefix differs from the
same-case oracle baseline.  Exceptions, rejections, harness faults and
workspace-only or boundary-only movement are never a detection.

The pristine production sources are read-only here: the repository tree is never
written, and the digests of the two mutated sources are re-checked afterwards.
The pipeline is fail-closed: a missing or unusable executor, a non-zero executor
exit, a short report, an unreplaced anchor or a variant that produces no numeric
difference all fail the run.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
DRIVER = Path(__file__).resolve().parent / "test_full_moe_scalar.py"
DEFAULT_BUILD = ROOT / "build" / "cpu-debug"

# The four real text/image cases the report must contain, in ordinary and observed
# form.  The names are cross-checked against the driver so a rename cannot pass.
EXPECTED_CASES = ("real-text.ordinary", "real-text.trace",
                  "real-image.ordinary", "real-image.trace")

# Objects the variant link needs beyond the mutated unit: the remaining core
# objects, the quant archive and the executor object of the same build.
COMPILE_TARGETS = ("/src/quant/", "/src/core/", "full_moe_exec.cpp")

# (slug, source, unique anchor, replacement).  Every replacement is a real defect
# in the production numerics, not a test-side approximation.
VARIANTS = (
    {
        "slug": "early-bf16-rounding-routed",
        "source": "src/core/full_moe.cpp",
        "anchor": "  std::copy(routed_bits.begin(), routed_bits.end(), merged_write.begin());",
        "replacement": """  for (std::size_t index = 0; index < d; ++index) {
    merged_write[index] =
        static_cast<std::uint32_t>(df::quant::detail::bf16_rne(routed_bits[index])) << 16;
  }""",
        "defect": "the routed FP32 partial sum is rounded to BF16 before the join",
    },
    {
        "slug": "omit-shared",
        "source": "src/core/full_moe.cpp",
        "anchor": "  accumulate_expert_output(shared_bf16.first(d), merged_write);",
        "replacement": "  (void)shared_bf16;",
        "defect": "the shared expert output never reaches the join",
    },
    {
        "slug": "duplicate-shared",
        "source": "src/core/full_moe.cpp",
        "anchor": "  accumulate_expert_output(shared_bf16.first(d), merged_write);",
        "replacement": ("  accumulate_expert_output(shared_bf16.first(d), merged_write);\n"
                        "  accumulate_expert_output(shared_bf16.first(d), merged_write);"),
        "defect": "the shared expert output is joined twice",
    },
    {
        "slug": "wrong-final-conversion",
        "source": "src/core/full_moe.cpp",
        "anchor": "    out_write[index] = df::quant::detail::bf16_rne(merged_write[index]);",
        "replacement": "    out_write[index] = static_cast<std::uint16_t>(merged_write[index] >> 16);",
        "defect": "the final BF16 conversion truncates instead of rounding to nearest even",
    },
    {
        "slug": "duplicate-route-weight",
        "source": "src/core/moe.cpp",
        "anchor": """    df::quant::expert(input, expert_snapshot.w1, expert_snapshot.w2, expert_snapshot.w3,
                      pair.weight_bits, work_snapshot.expert,
                      work_snapshot.expert_output.first(sizes.d));""",
        "replacement": """    df::quant::expert(input, expert_snapshot.w1, expert_snapshot.w2, expert_snapshot.w3,
                      pair.weight_bits, work_snapshot.expert,
                      work_snapshot.expert_output.first(sizes.d));
    const auto weighted_row = work_snapshot.expert_output.first(sizes.d);
    for (std::size_t element = 0; element < sizes.d; ++element) {
      weighted_row[element] = df::quant::detail::bf16_rne(df::quant::detail::multiply_finite(
          static_cast<std::uint32_t>(weighted_row[element]) << 16, pair.weight_bits));
    }""",
        "defect": "the real router weight is applied a second time to the routed expert row",
    },
)


class Failure(RuntimeError):
    """A runner-level fault: never a detection, always a non-zero exit."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def anchor_sites():
    """Every anchor must be unique in its source, so no edit can land elsewhere."""
    sites = {}
    for variant in VARIANTS:
        text = (ROOT / variant["source"]).read_text()
        count = text.count(variant["anchor"])
        if count != 1:
            raise Failure(f"{variant['slug']}: anchor appears {count} times in "
                          f"{variant['source']}, not once")
        sites[variant["slug"]] = count
    return sites


def driver_cases():
    """Read the case names and widths back from the driver, so a rename cannot pass."""
    spec = importlib.util.spec_from_file_location("_p0032_report_driver", DRIVER)
    if spec is None or spec.loader is None:
        raise Failure(f"cannot load the executor driver {DRIVER}")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tests" / "quant"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        cases = tuple(module.selected_real_cases())
        widths = {case.name: (case.d, case.traced) for case in cases}
    finally:
        sys.modules.pop(spec.name, None)
    names = tuple(case.name for case in cases)
    if names != EXPECTED_CASES:
        raise Failure(f"driver default cases are {names}, expected {EXPECTED_CASES}")
    for name, (width, _) in widths.items():
        if not isinstance(width, int) or width <= 0:
            raise Failure(f"driver case {name} reports a non-positive D")
    return widths


def link_arguments(build):
    """The build's own link line for the executor, minus its output and its objects.

    Reproducing the link by hand would drop whatever the configured build adds — the
    sanitizer runtime, for one — so the flags are lifted from the build itself and
    only the object list and output path are replaced.
    """
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        raise Failure(f"no CMakeCache.txt in {build}")
    program = next((line.split("=", 1)[1] for line in cache.read_text().splitlines()
                    if line.startswith("CMAKE_MAKE_PROGRAM:")), None)
    if not program or not Path(program).is_file():
        raise Failure(f"build tree records no usable make program in {cache}")
    process = subprocess.run([program, "-t", "commands", "df_full_moe_exec"],
                             cwd=build, capture_output=True, text=True)
    if process.returncode:
        raise Failure(f"cannot read the executor link line: {process.stderr[-500:]}")
    target = "tests/core/df_full_moe_exec"
    links = [line for line in process.stdout.splitlines()
             if f" -o {target} " in line and "&&" in line]
    if len(links) != 1:
        raise Failure(f"expected one executor link line, got {len(links)}")
    segments = [segment.strip() for segment in links[0].split("&&")]
    chosen = [segment for segment in segments if f" -o {target} " in segment]
    if len(chosen) != 1:
        raise Failure(f"expected one executor link command, got {len(chosen)}")
    argv = shlex.split(chosen[0])
    core = next((part for part in argv if part.endswith("libdf_core.a")), None)
    quant = next((part for part in argv if part.endswith("libdf_quant.a")), None)
    if core is None or quant is None or argv[0] != "/usr/bin/c++":
        raise Failure(f"executor link line lacks the production libraries: {argv}")
    root = (build / core).parent.parent.parent
    return [part if not part.endswith(".a") else str(root / part) for part in argv]


def compile_entries(build):
    """The exact compile commands of the variant link, taken from the build tree."""
    commands = build / "compile_commands.json"
    if not commands.is_file():
        raise Failure(f"no compile_commands.json in {build}")
    entries = [entry for entry in json.loads(commands.read_text())
               if any(token in entry["file"] for token in COMPILE_TARGETS)]
    sources = sorted({entry["file"] for entry in entries})
    for needed in ("/src/core/full_moe.cpp", "/src/core/moe.cpp", "full_moe_exec.cpp"):
        if not any(path.endswith(needed) for path in sources):
            raise Failure(f"compile database lacks {needed}")
    for entry in entries:
        if not Path(entry["file"]).is_file():
            raise Failure(f"compiled source is missing: {entry['file']}")
    return entries


def build_executor(entries, link, variant, directory, build):
    """Compile the variant tree and link it with the build's own link line."""
    mirror = directory / "src" / "core"
    mirror.mkdir(parents=True)
    os.symlink(ROOT / "src" / "quant", directory / "src" / "quant")
    objects = directory / "objs"
    objects.mkdir()
    replaced = {}
    fingerprint = None
    if variant is not None:
        relative = Path(variant["source"])
        replaced[str(ROOT / relative)] = directory / relative
        for item in (ROOT / "src" / "core").iterdir():
            if item.is_file() and item != ROOT / relative:
                os.symlink(item, mirror / item.name)
        mutated = (ROOT / relative).read_text().replace(variant["anchor"],
                                                       variant["replacement"], 1)
        if mutated == (ROOT / relative).read_text():
            raise Failure(f"{variant['slug']}: the substitution changed no source text")
        variant_path = directory / relative
        variant_path.write_text(mutated)
        fingerprint = digest(variant_path)
    log = []
    for entry in entries:
        argv = shlex.split(entry["command"])
        target = replaced.get(entry["file"], entry["file"])
        argv[argv.index("-o") + 1] = str(objects / (Path(target).name + ".o"))
        argv[-1] = str(target)
        process = subprocess.run(argv, cwd=entry["directory"], capture_output=True, text=True)
        log.append({"command": " ".join(argv), "returncode": process.returncode})
        if process.returncode:
            raise Failure(f"compiling {target} failed: {process.stderr[-2000:]}")
    executable = directory / "exe"
    argv = list(link)
    drop = {index for index, part in enumerate(argv) if part.endswith(".o") or part.endswith(".a")}
    drop |= {argv.index("-o"), argv.index("-o") + 1}
    kept = [part for index, part in enumerate(argv) if index not in drop]
    # The dependency file must not land back in the build tree, so it is redirected
    # into the private directory while every flag that affects the code stays.
    for index, part in enumerate(kept):
        if part.startswith("-Wl,--dependency-file="):
            kept[index] = "-Wl,--dependency-file=" + str(directory / "link.d")
    built = [str(objects / (Path(entry["file"]).name + ".o")) for entry in entries]
    command = [*kept, *built, "-o", str(executable)]
    process = subprocess.run(command, cwd=str(build), capture_output=True, text=True)
    log.append({"command": " ".join(command), "returncode": process.returncode})
    if process.returncode:
        raise Failure(f"linking the variant executor failed: {process.stderr[-2000:]}")
    error = executable_error(executable)
    if error:
        raise Failure(error)
    return executable, log, fingerprint


def executable_error(path):
    if not path.exists():
        return f"executor does not exist: {path}"
    if not path.is_file():
        return f"executor is not a file: {path}"
    if not os.access(path, os.X_OK):
        return f"executor is not executable: {path}"
    return None


def run_report(executable):
    """One report invocation; exactly one clean report is required, faults are failures.

    A damaged or duplicated report, unexpected diagnostics, or trailing output on the
    channel the report is read from would make a missing difference look like a pass,
    so all three are refused rather than ignored.
    """
    process = subprocess.run(
        [sys.executable, str(DRIVER), "--exe", str(executable), "--numeric-report"],
        capture_output=True, text=True, timeout=3600)
    if process.stderr.strip():
        raise Failure(f"driver wrote to stderr for {executable}: {process.stderr[-1000:]!r}")
    lines = process.stdout.splitlines()
    reports = [line for line in lines if line.startswith("P0032_NUMERIC ")]
    if len(reports) != 1:
        raise Failure(f"expected exactly one numeric report from {executable}, got "
                      f"{len(reports)}: stdout={process.stdout[-1000:]!r}")
    if len(lines) != 1:
        raise Failure(f"unexpected stdout beside the report from {executable}: "
                      f"{[line for line in lines if line not in reports][:4]}")
    try:
        payload = json.loads(reports[0][len("P0032_NUMERIC "):])
    except json.JSONDecodeError as error:
        raise Failure(f"malformed numeric report: {error}") from error
    return process.returncode, payload


def check_indices(value, width, where):
    """`formal_output_diff` is a strictly increasing run of in-range integer indices."""
    if not isinstance(value, list):
        raise Failure(f"{where}: difference list is not a list")
    if any(type(index) is not int for index in value):
        raise Failure(f"{where}: difference indices are not integers")
    if len(set(value)) != len(value):
        raise Failure(f"{where}: duplicate difference indices")
    if value != sorted(value):
        raise Failure(f"{where}: difference indices are unordered")
    if any(not 0 <= index < width for index in value):
        raise Failure(f"{where}: difference index outside 0..{width - 1}")


ELEMENT_LABEL = re.compile(r"\[(\d+)\]$")


def check_labels(value, key, width, where):
    """Boundary and trace differences are element labels for one named field.

    Every label must name this field and either one in-range element or its length,
    so a report that mixes fields or points outside D can never be counted.
    """
    if not isinstance(value, list):
        raise Failure(f"{where}: difference list is not a list")
    seen = set()
    for label in value:
        if not isinstance(label, str):
            raise Failure(f"{where}: difference label is not a string")
        if label == f"{key}.length":
            continue
        match = ELEMENT_LABEL.search(label)
        if not label.startswith(f"{key}[") or match is None:
            raise Failure(f"{where}: difference label {label!r} does not belong to {key}")
        index = int(match.group(1))
        if not 0 <= index < width:
            raise Failure(f"{where}: difference label {label!r} is outside 0..{width - 1}")
        if index in seen:
            raise Failure(f"{where}: duplicate difference label for element {index}")
        seen.add(index)


BOUNDARY_FIELDS = {"routed_bits", "shared_output", "merged"}
TRACE_FIELDS = {"trace_routed", "trace_shared", "trace_merged"}


def validate_report(payload, widths, slug):
    """Report schema and completion obligations; every violation is a failure."""
    if set(payload) != {"completed", "errors", "pending"}:
        raise Failure(f"{slug}: report keys are {sorted(payload)}")
    for key in ("errors", "pending"):
        if not isinstance(payload[key], list):
            raise Failure(f"{slug}: {key} is not a list")
    if payload["errors"]:
        raise Failure(f"{slug}: executor reported {payload['errors']}")
    if payload["pending"]:
        raise Failure(f"{slug}: calls left pending {payload['pending']}")
    if not isinstance(payload["completed"], list):
        raise Failure(f"{slug}: completed is not a list")
    names = [entry.get("case") for entry in payload["completed"]]
    if len(names) != len(set(names)):
        raise Failure(f"{slug}: duplicate completed cases in {names}")
    if set(names) != set(widths):
        raise Failure(f"{slug}: completed cases {sorted(map(str, names))} are not "
                      f"{sorted(widths)}")
    for entry in payload["completed"]:
        case = entry["case"]
        width, traced = widths[case]
        keys = {"case", "formal_output_diff", "boundary_diff"} | ({"trace_diff"} if traced else set())
        if set(entry) != keys:
            raise Failure(f"{slug}/{case}: entry keys are {sorted(entry)}, expected {sorted(keys)}")
        check_indices(entry["formal_output_diff"], width, f"{slug}/{case}/formal_output_diff")
        if not isinstance(entry["boundary_diff"], dict):
            raise Failure(f"{slug}/{case}: boundary_diff is not an object")
        if set(entry["boundary_diff"]) != BOUNDARY_FIELDS:
            raise Failure(f"{slug}/{case}: boundary_diff keys are "
                          f"{sorted(entry['boundary_diff'])}")
        for key, value in entry["boundary_diff"].items():
            check_labels(value, key, width, f"{slug}/{case}/{key}")
        if traced:
            if not isinstance(entry["trace_diff"], dict):
                raise Failure(f"{slug}/{case}: trace_diff is not an object")
            if set(entry["trace_diff"]) != TRACE_FIELDS:
                raise Failure(f"{slug}/{case}: trace_diff keys are "
                              f"{sorted(entry['trace_diff'])}")
            for key, value in entry["trace_diff"].items():
                check_labels(value, key, width, f"{slug}/{case}/{key}")
    return payload["completed"]


def diff_counts(entries):
    """Per case: formal BF16 differences and the full boundary picture."""
    return {entry["case"]: {"formal_output_diff": len(entry["formal_output_diff"]),
                            "boundary_diff": {key: len(value)
                                              for key, value in entry["boundary_diff"].items()},
                            "trace_diff": {key: len(value)
                                           for key, value in entry.get("trace_diff", {}).items()}}
            for entry in entries}


def self_check(payload, widths):
    """Negative control of the validator: every damaged report must be rejected.

    A report that merely looks empty must not pass, so the probes damage the schema,
    the completion obligations and the difference lists themselves, and every probe
    has to be refused before the run is allowed to continue.
    """
    completed = payload["completed"]
    traced = next(entry for entry in completed if "trace_diff" in entry)
    plain = next(entry for entry in completed if "trace_diff" not in entry)

    def damaged(entry, **changes):
        return {**entry, **changes}

    broken = {
        "errors": {**payload, "errors": ["Rejected: case returned invalid_argument"]},
        "non-list-errors": {**payload, "errors": None},
        "pending": {**payload, "pending": [completed[0]["case"]]},
        "short": {**payload, "completed": completed[:-1]},
        "extra-key": {**payload, "harness": 1},
        "duplicate-case": {**payload, "completed": [completed[0]] * len(completed)},
        "renamed-case": {**payload, "completed": [damaged(completed[0], case="renamed")]
                         + completed[1:]},
        "unexpected-trace": {**payload, "completed": [damaged(plain, trace_diff={})]
                             + [entry for entry in completed if entry is not plain]},
        "missing-trace": {**payload, "completed": [damaged(traced, trace_diff=None)]
                          + [entry for entry in completed if entry is not traced]},
        "partial-trace": {**payload, "completed": [damaged(traced, trace_diff={"trace_routed": []})]
                          + [entry for entry in completed if entry is not traced]},
        "short-boundary": {**payload, "completed": [damaged(plain, boundary_diff={"merged": []})]
                           + [entry for entry in completed if entry is not plain]},
        "extra-entry-key": {**payload, "completed": [damaged(plain, verdict=0)]
                            + [entry for entry in completed if entry is not plain]},
        "nonlist-formal": {**payload, "completed": [damaged(plain, formal_output_diff=0)]
                           + [entry for entry in completed if entry is not plain]},
        "string-index": {**payload, "completed": [damaged(plain, formal_output_diff=["0"])]
                         + [entry for entry in completed if entry is not plain]},
        "bool-index": {**payload, "completed": [damaged(plain, formal_output_diff=[True])]
                       + [entry for entry in completed if entry is not plain]},
        "out-of-range": {**payload, "completed": [damaged(
            plain, formal_output_diff=[widths[plain["case"]][0]])]
            + [entry for entry in completed if entry is not plain]},
        "negative-index": {**payload, "completed": [damaged(plain, formal_output_diff=[-1])]
                           + [entry for entry in completed if entry is not plain]},
        "duplicate-index": {**payload, "completed": [damaged(plain, formal_output_diff=[0, 0])]
                            + [entry for entry in completed if entry is not plain]},
        "unordered-index": {**payload, "completed": [damaged(plain, formal_output_diff=[1, 0])]
                            + [entry for entry in completed if entry is not plain]},
        "bad-boundary-list": {**payload, "completed": [damaged(
            plain, boundary_diff={**plain["boundary_diff"], "merged": "0"})]
            + [entry for entry in completed if entry is not plain]},
        "foreign-boundary-label": {**payload, "completed": [damaged(
            plain, boundary_diff={**plain["boundary_diff"], "merged": ["routed_bits[0]"]})]
            + [entry for entry in completed if entry is not plain]},
        "unlabelled-boundary": {**payload, "completed": [damaged(
            plain, boundary_diff={**plain["boundary_diff"], "merged": ["merged"]})]
            + [entry for entry in completed if entry is not plain]},
        "nonstring-boundary-label": {**payload, "completed": [damaged(
            plain, boundary_diff={**plain["boundary_diff"], "merged": [0]})]
            + [entry for entry in completed if entry is not plain]},
        "out-of-range-boundary": {**payload, "completed": [damaged(
            plain, boundary_diff={**plain["boundary_diff"],
                                  "merged": [f"merged[{widths[plain['case']][0]}]"]})]
            + [entry for entry in completed if entry is not plain]},
        "duplicate-boundary-label": {**payload, "completed": [damaged(
            plain, boundary_diff={**plain["boundary_diff"], "merged": ["merged[0]", "merged[0]"]})]
            + [entry for entry in completed if entry is not plain]},
        "foreign-trace-label": {**payload, "completed": [damaged(
            traced, trace_diff={**traced["trace_diff"], "trace_shared": ["trace_routed[0]"]})]
            + [entry for entry in completed if entry is not traced]},
    }
    for name, candidate in broken.items():
        try:
            validate_report(candidate, widths, "self-check")
        except Failure:
            continue
        raise Failure(f"self-check: validator accepted a {name} report")
    if validate_report(payload, widths, "self-check") != completed:
        raise Failure("self-check: the clean report did not survive the validator")
    return sorted(broken)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD,
                        help="configured build tree whose compiler options and objects are reused")
    parser.add_argument("--json-out", type=Path, default=None,
                        help="write the evidence record here as well as to stdout")
    arguments = parser.parse_args(argv)
    build = arguments.build_dir.resolve()

    sites = anchor_sites()
    widths = driver_cases()
    entries = compile_entries(build)
    link = link_arguments(build)
    pristine = {variant["source"]: digest(ROOT / variant["source"]) for variant in VARIANTS}

    record = {"build_dir": str(build), "driver": str(DRIVER),
              "expected_cases": list(widths), "anchor_sites": sites,
              "case_widths": {name: width for name, (width, _) in widths.items()},
              "source_fingerprints": {**pristine,
                                      "tests/core/full_moe_exec.cpp":
                                          digest(ROOT / "tests/core/full_moe_exec.cpp"),
                                      "tests/core/test_full_moe_scalar.py": digest(DRIVER)},
              "compiled_sources": sorted({entry["file"] for entry in entries}),
              "baseline": None, "variants": [], "self_check": []}

    with tempfile.TemporaryDirectory(prefix="p0032-full-moe-scalar-") as workspace:
        root = Path(workspace)
        baseline_exe, baseline_log, _ = build_executor(entries, link, None, root / "baseline", build)
        code, payload = run_report(baseline_exe)
        baseline_cases = validate_report(payload, widths, "baseline")
        counts = diff_counts(baseline_cases)
        if any(item["formal_output_diff"] or any(item["boundary_diff"].values()) or
               any(item["trace_diff"].values()) for item in counts.values()):
            raise Failure(f"baseline is not clean: {counts}")
        if code != 0:
            raise Failure(f"baseline exited {code} with a clean report")
        record["self_check"] = self_check(payload, widths)
        record["baseline"] = {"exit": code, "commands": baseline_log, "diff_counts": counts}

        for variant in VARIANTS:
            slug = variant["slug"]
            executable, log, fingerprint = build_executor(entries, link, variant, root / slug, build)
            code, payload = run_report(executable)
            completed = validate_report(payload, widths, slug)
            counts = diff_counts(completed)
            silent = [name for name, item in counts.items() if not item["formal_output_diff"]]
            if silent:
                raise Failure(f"{slug}: no formal BF16 difference for {silent}")
            if code != 1:
                raise Failure(f"{slug}: detected variant exited {code}, expected 1")
            record["variants"].append({
                "slug": slug, "defect": variant["defect"], "source": variant["source"],
                "variant_fingerprint": fingerprint,
                "exit": code, "commands": log, "diff_counts": counts,
                "boundary_diff_counts": {name: item["boundary_diff"]
                                         for name, item in counts.items()}})

    for source, before in pristine.items():
        if digest(ROOT / source) != before:
            raise Failure(f"production source changed during the run: {source}")

    print("P0032_FULL_MOE_SCALAR_SENSITIVITY " +
          json.dumps(record, separators=(",", ":"), sort_keys=True), flush=True)
    print(f"  baseline clean, variants={len(record['variants'])} "
          f"cases={len(widths)} all detected", flush=True)
    for item in record["variants"]:
        print(f"  {item['slug']}: " +
              " ".join(f"{name}={value['formal_output_diff']}"
                       for name, value in sorted(item["diff_counts"].items())), flush=True)
    if arguments.json_out:
        arguments.json_out.write_text(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
