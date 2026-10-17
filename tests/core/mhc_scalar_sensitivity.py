#!/usr/bin/env python3
"""P0036 production mHC / RMSNorm completed source-variant gate.

Each variant is a real edit of src/core/mhc.cpp or src/core/mhc_math.cpp copied
into a throwaway tree and linked against the external build's static
libdf_core.a / libdf_quant.a together with the shared tests/core/mhc_exec.cpp
executor, so no heavy rebuild is repeated.  A variant is a detection only when
it compiles warning-free, runs to completion, returns no error response, and
moves a named stage or output away from the independent tests/core/mhc_expected.py
expectation for the same fixture.  Compile failures, warnings, executor faults
and parameter rejections never count.  The worktree is only read; temp trees are
removed automatically and nothing is cached.

The compiler and the per-unit compile arguments (mhc.cpp, mhc_math.cpp and
mhc_exec.cpp each carry their own set) are read from the build's
compile_commands.json, so the run reproduces the external configuration exactly;
a missing file or entry is a hard failure rather than a silent fallback.  The
compiler defaults to the one in the build's mhc.cpp entry; --cxx overrides it and
is recorded as compiler_override.

Run:
  python3 tests/core/mhc_scalar_sensitivity.py --build-dir <cmake-build> [--report out.json]
"""

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
sys.path.insert(0, str(ROOT / "tests" / "core"))

import mhc_expected as expected
import test_mhc_scalar as suite

EXECUTOR = ROOT / "tests" / "core" / "mhc_exec.cpp"
CORE_SOURCE = "src/core/mhc.cpp"
MATH_SOURCE = "src/core/mhc_math.cpp"
EXEC_SOURCE = "tests/core/mhc_exec.cpp"
WARNING_TOKEN = "warning:"


class GateError(Exception):
    """Any gate-level failure; never a detection."""


class ErrorResponse(Exception):
    """The variant completed with a numeric error response instead of a value."""


def require_ok(response):
    if isinstance(response, dict) and set(response) == {"error"}:
        raise ErrorResponse(response["error"])
    return response


# ------------------------------------------------------------------- probes --

def probe_mixes(client):
    residual, fn = suite.seed_fixture()
    scale, base = suite.seed_scale(), suite.seed_base()
    got = suite.assemble_mixes(require_ok(
        client.mixes(residual, fn, scale, base, traced=True)))
    wanted = expected.expected_hc_mixes(residual, fn, scale, base)
    return got, wanted, expected.MIXES_FIELDS


def probe_split(client):
    mixes, scale, base = suite.tail_mixes()
    got = suite.assemble_split(require_ok(client.split(mixes, scale, base, traced=True)))
    wanted = expected.expected_split_sinkhorn(mixes, scale, base)
    return got, wanted, expected.SPLIT_FIELDS


def probe_post(client):
    residual, fn = suite.seed_fixture()
    scale, base = suite.seed_scale(), suite.seed_base()
    _, post, comb = expected.expected_hc_mixes(residual, fn, scale, base)["output"]
    x = (suite.bf16(Fraction(1)),) * suite.DEPTH
    got = require_ok(client.post(x, residual, post, comb, traced=True))
    wanted = expected.expected_hc_post(x, residual, post, comb)
    return got, wanted, expected.POST_FIELDS


def probe_rms(client):
    x, weight = suite.rms_fixture()
    got = require_ok(client.rms_norm(x, weight, traced=True))
    wanted = expected.expected_rms_norm(x, weight)
    return got, wanted, expected.RMS_FIELDS


def probe_rsqrt(client):
    anchor = suite.RSQRT_EXTRA_ROUNDING_ANCHOR
    response = require_ok(client.nonlinear("mhc_rsqrt", anchor))
    got = {"value": response["value"]}
    wanted = {"value": expected.rsqrt_bits(anchor)}
    return got, wanted, ("value",)


PROBES = {
    "mixes": probe_mixes,
    "split": probe_split,
    "post": probe_post,
    "rms": probe_rms,
    "rsqrt": probe_rsqrt,
}


def differences(got, wanted, fields, prefix=""):
    result = []
    ordered = [name for name in fields if name != "output"]
    ordered += [name for name in fields if name == "output"]
    for name in ordered:
        if name == "split":
            result += differences(got["split"], wanted["split"], expected.SPLIT_FIELDS,
                                  prefix + "split.")
            continue
        left, right = got[name], wanted[name]
        if isinstance(right, int) and isinstance(left, (tuple, list)):
            left = left[0]
        if isinstance(right, (tuple, list)) or isinstance(left, (tuple, list)):
            same = tuple(left) == tuple(right)
        else:
            same = left == right
        if not same:
            result.append(prefix + name)
    return result


def value_at(record, dotted):
    value = record
    for part in dotted.split("."):
        value = value[part]
    return value


def jsonable(value):
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    return value


# ----------------------------------------------------------- source mutants --

def require_unique(text, anchor, label):
    if text.count(anchor) != 1:
        raise GateError(f"{label}: anchor appears {text.count(anchor)} times")


def apply_edits(text, edits, label):
    for anchor, replacement in edits:
        require_unique(text, anchor, label)
        text = text.replace(anchor, replacement)
    return text


def swap_rounds(text):
    """Move the whole column-normalization group before the row group in one
    Sinkhorn iteration, keeping each phase's own denominator and trace store."""
    loop = "  for (std::size_t iteration = 0; iteration < kSplitIterations; ++iteration) {"
    row_group = "    for (std::size_t j = 0; j < kMhcCopies; ++j) {"
    index_store = "    for (std::size_t index = 0; index < kMhcCopies * kMhcCopies; ++index) {"
    col_group = "    for (std::size_t k = 0; k < kMhcCopies; ++k) {"
    end_marker = "\n  }\n}\n\nHcMixes split_core"
    closing = "\n  }"
    require_unique(text, loop, "sinkhorn-round-order")
    start = text.index(loop)
    row_start = text.index(row_group, start)
    row_store = text.index(index_store, row_start)
    col_start = text.index(col_group, row_store)
    col_store = text.index(index_store, col_start)
    end = text.index(end_marker, col_store)
    row_code = text[row_start:row_store]
    row_store_code = text[row_store:col_start]
    column_code = text[col_start:col_store]
    column_store_code = text[col_store:end]
    if text.count(index_store) != 2:
        raise GateError("sinkhorn-round-order: store loop count")
    reordered = column_code + column_store_code + row_code + row_store_code + closing
    return text[:row_start] + reordered + text[end + len(closing):]


def swap_rsqrt(text):
    """Land the two-rounding R(1/R(sqrt(x))) rsqrt while keeping the certified
    algorithm on a reachable value-selected branch, so no production helper turns
    unused and compilation stays warning-clean."""
    marker = "std::uint32_t mhc_rsqrt(std::uint32_t bits) {"
    end_marker = "\nMhcBounds mhc_exp_bounds(std::uint32_t bits, unsigned precision) {"
    include = '#include "router_fixed.h"'
    require_unique(text, marker, "rsqrt-extra-rounding")
    require_unique(text, include, "rsqrt-extra-rounding include")
    text = text.replace(marker, "std::uint32_t mhc_rsqrt_certified(std::uint32_t bits) {", 1)
    end = text.index(end_marker)
    wrapper = ("\n"
               "std::uint32_t mhc_rsqrt(std::uint32_t bits) {\n"
               '  require_finite(bits, "mHC rsqrt input must be finite FP32");\n'
               "  if ((bits & kSign) != 0 || (bits & kMagnitude) == 0) {\n"
               '    throw std::invalid_argument("mHC rsqrt input must be finite and positive");\n'
               "  }\n"
               "  const std::uint32_t certified = mhc_rsqrt_certified(bits);\n"
               "  const std::uint32_t rounded = divide_fp32(kOne, sqrt_fp32(bits));\n"
               "  return certified == rounded ? certified : rounded;\n"
               "}\n")
    text = text[:end] + wrapper + text[end:]
    return text.replace(include, include + '\n#include "router_detail.h"')


@dataclass(frozen=True)
class Variant:
    name: str
    target: str
    probe: str
    edits: tuple = ()
    transform: object = None

    def mutate(self, text):
        try:
            if self.transform is not None:
                return self.transform(text)
            return apply_edits(text, self.edits, self.name)
        except ValueError as error:
            raise GateError(f"{self.name}: source anchor failure: {error}") from error


VARIANTS = (
    Variant(
        "mean-over-dim", "src/core/mhc.cpp", "mixes",
        edits=(('  const std::uint32_t mean = divide_checked(square_sum, integer_bits(length), "mean");',
                '  const std::uint32_t mean = divide_checked(square_sum, integer_bits(dim), "mean");'),),
    ),
    Variant(
        "projection-reverse", "src/core/mhc.cpp", "mixes",
        edits=(('    const std::size_t offset = row * length;\n'
                '    std::uint32_t accumulator = 0;\n'
                '    for (std::size_t index = 0; index < length; ++index) {',
                '    const std::size_t offset = row * length;\n'
                '    std::uint32_t accumulator = 0;\n'
                '    for (std::size_t index = length; index-- > 0;) {'),),
    ),
    Variant(
        "comb-transpose-post", "src/core/mhc.cpp", "post",
        edits=(('            multiply_checked(comb[source * kMhcCopies + copy], widen(residual[source * d + column]),',
                '            multiply_checked(comb[copy * kMhcCopies + source], widen(residual[source * d + column]),'),),
    ),
    Variant("sinkhorn-round-order", "src/core/mhc.cpp", "split", transform=swap_rounds),
    Variant(
        "sinkhorn-omit-epsilon", "src/core/mhc.cpp", "split",
        edits=(('          require_positive(add_checked(row_sum, kHcEpsilonBits, "row denominator"),\n'
                '                           "row denominator");',
                '          require_positive(row_sum, "row denominator");'),),
    ),
    Variant("rsqrt-extra-rounding", "src/core/mhc_math.cpp", "rsqrt", transform=swap_rsqrt),
    Variant(
        "rms-premature-bf16", "src/core/mhc.cpp", "rms",
        edits=(('    const std::uint32_t norm = multiply_checked(widen(x[index]), inverse, "normalized value");\n'
                '    const std::uint32_t scaled = multiply_checked(widen(weight[index]), norm, "weighted value");',
                '    const std::uint32_t norm = multiply_checked(widen(x[index]), inverse, "normalized value");\n'
                '    const std::uint32_t scaled = multiply_checked(\n'
                '        widen(weight[index]), widen(df::quant::detail::bf16_rne(norm)), "weighted value");'),),
    ),
)


# ------------------------------------------------------------- build / link --

def checked_run(command):
    proc = subprocess.run([str(item) for item in command], capture_output=True, text=True,
                          timeout=900)
    if proc.returncode:
        tail = (proc.stdout or "")[-2000:] + (proc.stderr or "")[-2000:]
        raise GateError("command failed: " + " ".join(str(item) for item in command) + "\n" + tail)
    return proc


def entry_tokens(entry):
    if "arguments" in entry:
        return list(entry["arguments"])
    return shlex.split(entry["command"])


def strip_compile_args(entry):
    """Original compile options minus the compiler, -I/-c/-o (with arguments) and
    the input file, recorded verbatim so the variant is built with the same flags."""
    tokens = entry_tokens(entry)
    source = str(entry.get("file", ""))
    args = []
    skip = False
    for token in tokens[1:]:
        if skip:
            skip = False
            continue
        if token == "-o":
            skip = True
            continue
        if token in ("-c", source):
            continue
        if token in ("-MF", "-MT", "-MQ"):
            skip = True
            continue
        if token.startswith("-I") or token.startswith("-M"):
            continue
        args.append(token)
    if not args:
        raise GateError(f"no compile args recovered for {source}")
    return args


def build_arguments(build_dir):
    """Compiler plus each contract translation unit's own compile arguments.

    The exec and the production core do not share one flag set (the exec does not
    link df_strict_fp), so every unit is captured separately. A missing
    compile_commands.json or entry is a hard failure: without it the gate cannot
    claim the same configuration as the external build.
    """
    commands = build_dir / "compile_commands.json"
    if not commands.is_file():
        raise GateError(f"missing {commands}; cannot reproduce the external compile configuration")
    wanted = (CORE_SOURCE, MATH_SOURCE, EXEC_SOURCE)
    selected = {}
    compiler = None
    for entry in json.loads(commands.read_text()):
        path = str(entry.get("file", ""))
        for suffix in wanted:
            if not path.endswith("/" + suffix):
                continue
            if suffix in selected:
                raise GateError(f"compile_commands.json has duplicate entries for {suffix}")
            if suffix == CORE_SOURCE:
                tokens = entry_tokens(entry)
                if not tokens:
                    raise GateError(f"empty compile command for {suffix}")
                compiler = tokens[0]
            selected[suffix] = strip_compile_args(entry)
    missing = [suffix for suffix in wanted if suffix not in selected]
    if missing:
        raise GateError(f"compile_commands.json lacks entries for {missing}")
    return compiler, selected


def locate_libraries(build_dir):
    core = build_dir / "src" / "core" / "libdf_core.a"
    quant = build_dir / "src" / "quant" / "libdf_quant.a"
    if core.is_file() and quant.is_file():
        return core, quant
    cores = sorted(build_dir.rglob("libdf_core.a"))
    quants = sorted(build_dir.rglob("libdf_quant.a"))
    if len(cores) != 1 or len(quants) != 1:
        raise GateError(
            f"cannot locate a unique libdf_core.a / libdf_quant.a under {build_dir}; "
            f"found cores={[str(p) for p in cores]} quants={[str(p) for p in quants]}")
    return cores[0], quants[0]


def copy_tree(destination):
    (destination / "src").mkdir(parents=True)
    shutil.copytree(ROOT / "include", destination / "include")
    shutil.copytree(ROOT / "src" / "core", destination / "src" / "core")
    shutil.copytree(ROOT / "src" / "quant", destination / "src" / "quant")
    shutil.copy2(EXECUTOR, destination / "mhc_exec.cpp")


def compile_object(cxx, args, source, output, include_dirs):
    command = [cxx, *args, *["-I" + str(item) for item in include_dirs], "-c", str(source),
               "-o", str(output)]
    proc = checked_run(command)
    diagnostics = (proc.stdout or "") + (proc.stderr or "")
    if WARNING_TOKEN in diagnostics:
        raise GateError(f"compilation emitted diagnostics for {source}:\n{diagnostics[-2000:]}")


def link_executable(cxx, args, objects, core, quant, output):
    command = [cxx, *args, *[str(item) for item in objects], str(core), str(quant), "-o",
               str(output)]
    proc = checked_run(command)
    diagnostics = (proc.stdout or "") + (proc.stderr or "")
    if WARNING_TOKEN in diagnostics:
        raise GateError(f"link emitted diagnostics for {output}:\n{diagnostics[-2000:]}")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------- the gate --

RUN_CACHE = {}


def run_probe(probe_name, client):
    key = (probe_name, str(client.exe))
    if key not in RUN_CACHE:
        got, wanted, fields = PROBES[probe_name](client)
        RUN_CACHE[key] = (differences(got, wanted, fields), got, wanted, fields)
    return RUN_CACHE[key]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True, type=Path,
                        help="existing CMake build directory with libdf_core.a/libdf_quant.a")
    parser.add_argument("--cxx", default=None,
                        help="compiler override; default is the build's mhc.cpp compiler")
    parser.add_argument("--report", type=Path, default=None,
                        help="write per-variant fingerprints and detections as JSON")
    args = parser.parse_args(argv)

    build_dir = args.build_dir.resolve()
    if not build_dir.is_dir():
        parser.error(f"--build-dir is not a directory: {build_dir}")
    core, quant = locate_libraries(build_dir)
    build_compiler, compile_args = build_arguments(build_dir)
    cxx = args.cxx if args.cxx is not None else build_compiler

    report = {
        "build_dir": str(build_dir),
        "command": " ".join(shlex.quote(item)
                            for item in [sys.executable, str(Path(__file__).resolve()),
                                         *sys.argv[1:]]),
        "compiler": cxx,
        "compiler_override": args.cxx is not None,
        "compile_args": compile_args,
        "flags": list(compile_args[CORE_SOURCE]),
        "args": list(compile_args[CORE_SOURCE]),
        "libraries": {"df_core": str(core), "df_quant": str(quant)},
        "variants": [],
    }

    try:
        with tempfile.TemporaryDirectory(prefix="p0036-mhc-sensitivity-") as temporary:
            base = Path(temporary) / "pristine"
            copy_tree(base)
            build = base / "build"
            build.mkdir()
            includes = [base / "include", base / "src" / "core", base / "src" / "quant"]
            compile_object(cxx, compile_args[EXEC_SOURCE], base / "mhc_exec.cpp",
                           build / "exec.o", includes)
            compile_object(cxx, compile_args[CORE_SOURCE], base / "src/core/mhc.cpp",
                           build / "mhc.o", includes)
            compile_object(cxx, compile_args[MATH_SOURCE], base / "src/core/mhc_math.cpp",
                           build / "mhc_math.o", includes)
            baseline = build / "mhc_exec"
            link_executable(cxx, compile_args[CORE_SOURCE],
                            [build / "exec.o", build / "mhc.o", build / "mhc_math.o"],
                            core, quant, baseline)
            report["baseline"] = {
                "mhc_sha256": digest(base / "src/core/mhc.cpp"),
                "mhc_math_sha256": digest(base / "src/core/mhc_math.cpp"),
            }
            baseline_client = suite.Client(baseline)

            selections = sorted({variant.probe for variant in VARIANTS})
            for probe_name in selections:
                diffs, _, _, _ = run_probe(probe_name, baseline_client)
                if diffs:
                    raise GateError(f"pristine baseline moved named stages on {probe_name}: {diffs}")
            print(f"P0036 baseline: {len(selections)} probes clean with the build's own compile "
                  f"args ({compile_args[CORE_SOURCE]})", flush=True)

            detected = 0
            for variant in VARIANTS:
                directory = Path(temporary) / variant.name
                shutil.copytree(base, directory, ignore=shutil.ignore_patterns("build"))
                target = directory / variant.target
                original = target.read_text()
                mutated = variant.mutate(original)
                if mutated == original:
                    raise GateError(f"{variant.name}: mutation left the source unchanged")
                target.write_text(mutated)
                fingerprint = digest(target)

                object_name = "mhc.o" if variant.target.endswith("mhc.cpp") else "mhc_math.o"
                pristine_name = "mhc_math.o" if object_name == "mhc.o" else "mhc.o"
                object_path = directory / "build" / object_name
                (directory / "build").mkdir()
                compile_object(cxx, compile_args[variant.target], target, object_path, includes)
                executable = directory / "build" / "mhc_exec"
                link_executable(cxx, compile_args[CORE_SOURCE],
                                [build / "exec.o", object_path, build / pristine_name],
                                core, quant, executable)

                record = {"name": variant.name, "target": variant.target,
                          "source_sha256": fingerprint, "probe": variant.probe,
                          "status": "error", "differences": []}
                try:
                    diffs, got, wanted, _ = run_probe(variant.probe, suite.Client(executable))
                except ErrorResponse as error:
                    record["status"] = "error-response"
                    record["detail"] = error.args[0] if error.args else "error"
                    report["variants"].append(record)
                    raise GateError(f"{variant.name}: completed with error response "
                                    f"{record['detail']}")
                if not diffs:
                    record["status"] = "not-detected"
                    report["variants"].append(record)
                    raise GateError(f"{variant.name}: no named stage or output differed from "
                                    "the independent expectation")

                hit = diffs[0]
                record["status"] = "detected"
                record["field"] = hit
                record["differences"] = diffs
                record["first"] = {"got": jsonable(value_at(got, hit)),
                                   "wanted": jsonable(value_at(wanted, hit))}
                report["variants"].append(record)
                detected += 1
                print(f"P0036 variant {variant.name}: detected field={hit} probe={variant.probe} "
                      f"sha256={fingerprint[:16]} first={record['first']}", flush=True)

            report["detected"] = detected
            report["total"] = len(VARIANTS)
            if detected != len(VARIANTS):
                raise GateError(f"only {detected}/{len(VARIANTS)} variants detected")
    except GateError as error:
        print(f"P0036 sensitivity FAILED: {error}", file=sys.stderr)
        if args.report is not None:
            args.report.write_text(json.dumps(report, indent=2, sort_keys=True))
        return 1

    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"P0036 sensitivity: {len(VARIANTS)}/{len(VARIANTS)} production source variants "
          "detected by completed numeric/stage differences against the independent expectation",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
