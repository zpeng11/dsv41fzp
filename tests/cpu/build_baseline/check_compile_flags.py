"""P0070: verify every compilation entry against the CPU numeric baseline.

Production sources require strict FP flags; test sources must not inherit them,
except for the build-baseline probes. Sanitizer profiles cover the entries in
that build, without maintaining a list of targets for each test scope.
"""

import argparse
import json
from pathlib import Path
import re
import shlex
import sys

ROOT = Path(__file__).resolve().parents[3]
STRICT = ["-fno-fast-math", "-ffp-contract=off"]
FORBIDDEN_EVERYWHERE = ["-ffast-math", "-Ofast", "-funsafe-math-optimizations", "-ffinite-math-only"]
SANITIZE = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
PROFILES = ("default", "quant-sanitize", "core-sanitize")


def compilation(entry):
    """Resolve the source and target from one CMake compilation command."""
    if not isinstance(entry, dict):
        raise ValueError("compilation entry must be an object")
    directory = Path(entry["directory"])
    if not directory.is_absolute() or not entry["file"]:
        raise ValueError("compilation directory must be absolute and source nonempty")
    source = (directory / entry["file"]).resolve().relative_to(ROOT)
    if "arguments" in entry:
        flags = entry["arguments"]
        if not isinstance(flags, list) or any(not isinstance(flag, str) for flag in flags):
            raise ValueError("arguments must be a list of strings")
    else:
        command = entry["command"]
        if not isinstance(command, str):
            raise ValueError("command must be a string")
        flags = shlex.split(command)
    if not flags or "-c" not in flags:
        raise ValueError("missing compilation command")
    output = entry.get("output", "")
    if not isinstance(output, str):
        raise ValueError("output must be a string")
    if not output:
        try:
            output = flags[flags.index("-o") + 1]
        except (ValueError, IndexError) as error:
            raise ValueError("missing object output") from error
    target = re.search(r"(?:^|/)CMakeFiles/([^/]+)\.dir/", output)
    if target is None:
        raise ValueError(f"cannot identify CMake target from {output!r}")
    return source, target[1], flags


def last_option(flags, prefix):
    return next((flag for flag in reversed(flags) if flag.startswith(prefix)), None)


def check_entry(entry, profile):
    """Check the actual flags using source ownership and the explicit FP probes."""
    source, target, flags = compilation(entry)
    if not source.parts or source.parts[0] not in ("src", "tests"):
        raise ValueError(f"unknown source category: {source}")
    in_cpu_kernels = len(source.parts) >= 3 and source.parts[:3] == ("src", "kernels", "cpu")
    probe = target if source.parent == Path("tests/cpu/build_baseline") else ""
    strict = source.parts[0] == "src" or probe in ("bb_fp_env", "bb_contract_strict")
    contraction = probe in ("bb_contract_strict", "bb_contract_fast")
    present = list(STRICT) if strict else []
    absent = [] if strict else list(STRICT)
    absent += ["-fno-exceptions"]
    if contraction:
        present += ["-O2", "-mfma"]
    else:
        absent += ["-mfma"]
    if probe == "bb_contract_fast":
        present += ["-ffp-contract=fast"]
    else:
        absent += ["-ffp-contract=fast"]
    if profile != "default":
        present += SANITIZE

    missing = [flag for flag in present if flag not in flags]
    unexpected = [flag for flag in flags if flag in absent or flag in FORBIDDEN_EVERYWHERE
                  or flag.startswith("-march=")
                  or (not in_cpu_kernels and flag.startswith("-mavx512"))
                  or (profile == "default" and flag.startswith("-fsanitize"))]
    if last_option(flags, "-std=") != "-std=c++20":
        missing.append("-std=c++20 as the effective language standard")
    if strict and last_option(flags, "-ffp-contract=") != "-ffp-contract=off":
        missing.append("-ffp-contract=off as the effective contraction mode")
    if probe == "bb_contract_fast" and last_option(flags, "-ffp-contract=") != "-ffp-contract=fast":
        missing.append("-ffp-contract=fast as the effective contraction mode")
    if contraction and last_option(flags, "-O") != "-O2":
        missing.append("-O2 as the effective optimization level")
    if contraction and next((flag for flag in reversed(flags)
                             if flag in ("-mfma", "-mno-fma")), None) != "-mfma":
        missing.append("-mfma as the effective FMA mode")
    if profile != "default":
        unexpected += [flag for flag in flags if flag.startswith("-fno-sanitize=")
                       or flag == "-fsanitize-recover" or flag.startswith("-fsanitize-recover=")]
    if profile != "default" and "-fomit-frame-pointer" in flags:
        unexpected.append("-fomit-frame-pointer")
    if missing or unexpected:
        print(f"FAIL {target}:{source}: missing={missing} unexpected={unexpected}")
        return False
    print(f"PASS {target}:{source}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile-commands", required=True)
    ap.add_argument("--profile", choices=PROFILES, default="default")
    args = ap.parse_args()
    try:
        with open(args.compile_commands, encoding="utf-8") as file:
            entries = json.load(file)
        if not isinstance(entries, list) or not entries:
            raise ValueError("compilation database must be a nonempty list")
    except (OSError, ValueError) as error:
        print(f"FAIL compilation database: {error}")
        return 1

    ok = True
    for index, entry in enumerate(entries):
        try:
            ok = check_entry(entry, args.profile) and ok
        except (KeyError, TypeError, ValueError) as error:
            print(f"FAIL entry {index}: {error}")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
