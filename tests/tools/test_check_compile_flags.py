"""P0070: compile-command coverage and numeric flag rejection controls."""

import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "tests/cpu/build_baseline/check_compile_flags.py"
STRICT = ["-fno-fast-math", "-ffp-contract=off"]
SANITIZE = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]


def entry(source="src/core/new.cpp", flags=(), target="df_new", *, arguments=False):
    command = ["g++", "-std=c++20", *flags, "-o", f"CMakeFiles/{target}.dir/new.cpp.o",
               "-c", str(ROOT / source)]
    result = {"directory": str(ROOT / "build/cpu-release"), "file": str(ROOT / source)}
    result["arguments" if arguments else "command"] = command if arguments else shlex.join(command)
    return result


class CompileFlagsTests(unittest.TestCase):
    def check(self, entries, profile="default"):
        with tempfile.TemporaryDirectory(prefix="df-compile-flags-") as directory:
            database = Path(directory) / "compile_commands.json"
            database.write_text(json.dumps(entries), encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(CHECKER), "--compile-commands", str(database),
                 "--profile", profile], capture_output=True, text=True,
            )

    def assert_rejected(self, entries, message, profile="default"):
        result = self.check(entries, profile)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(message, result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_new_targets_and_each_translation_unit_are_checked(self):
        entries = [entry(flags=STRICT), entry("tests/block/new_exec.cpp", target="df_new_exec")]
        result = self.check(entries)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.count("PASS "), 2)
        self.assert_rejected(entries + [entry("src/core/second.cpp")], "missing=")
        self.assert_rejected(entries + [entry("tests/block/second.cpp", STRICT)], "unexpected=")

    def test_command_and_arguments_with_relative_source_and_output(self):
        row = entry(flags=STRICT, arguments=True)
        row["file"] = "../../src/core/new.cpp"
        row["output"] = "src/core/CMakeFiles/df_new.dir/new.cpp.o"
        result = self.check([row])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("df_new:src/core/new.cpp", result.stdout)

    def test_only_baseline_probes_receive_exceptions(self):
        rows = [
            entry("tests/cpu/build_baseline/fp_env.cpp", STRICT, "bb_fp_env"),
            entry("tests/cpu/build_baseline/contract_probe.cpp", [*STRICT, "-O2", "-mfma"],
                  "bb_contract_strict"),
            entry("tests/cpu/build_baseline/contract_probe.cpp", ["-O2", "-mfma", "-ffp-contract=fast"],
                  "bb_contract_fast"),
        ]
        result = self.check(rows)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_rejected([entry("tests/block/new.cpp", STRICT, "bb_fp_env")], "unexpected=")
        self.assert_rejected([entry("tests/cpu/build_baseline/fp_env.cpp", target="bb_fp_env")], "missing=")

    def test_forbidden_options_and_exception_support(self):
        for flag in ("-ffast-math", "-Ofast", "-funsafe-math-optimizations",
                     "-ffinite-math-only", "-march=native", "-mfma", "-fno-exceptions",
                     "-ffp-contract=fast"):
            with self.subTest(flag=flag):
                self.assert_rejected([entry(flags=[*STRICT, flag])], "unexpected=")

    def test_effective_standard_contraction_and_probe_optimization(self):
        for flag in ("-std=gnu++20", "-ffp-contract=on"):
            with self.subTest(flag=flag):
                self.assert_rejected([entry(flags=[*STRICT, flag])], "as the effective")
        for flag, message in (("-O3", "effective optimization"), ("-mno-fma", "effective FMA")):
            self.assert_rejected([
                entry("tests/cpu/build_baseline/contract_probe.cpp",
                      [*STRICT, "-O2", "-mfma", flag], "bb_contract_strict"),
            ], message)

    def test_sanitizer_profiles_check_only_present_entries(self):
        for profile, domain in (("quant-sanitize", "quant"), ("core-sanitize", "core")):
            with self.subTest(profile=profile):
                rows = [entry(f"src/{domain}/new.cpp", [*STRICT, *SANITIZE]),
                        entry(f"tests/{domain}/new.cpp", SANITIZE)]
                result = self.check(rows, profile)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assert_rejected([entry(flags=STRICT)], "missing=", profile)
                for flag in ("-fno-sanitize=address", "-fomit-frame-pointer", "-fsanitize-recover",
                             "-fsanitize-recover=all", "-fsanitize-recover=undefined"):
                    self.assert_rejected([entry(flags=[*STRICT, *SANITIZE, flag])], "unexpected=", profile)
        self.assert_rejected([entry(flags=[*STRICT, *SANITIZE])], "unexpected=")

    def test_unknown_source_category(self):
        self.assert_rejected([entry("deploy/new.cpp", STRICT)], "unknown source category")
        self.assert_rejected([entry("../outside.cpp", STRICT)], "FAIL entry")

    def test_avx512_flags_allowed_only_in_src_kernels_cpu(self):
        avx512_flags = ["-mavx512f", "-mavx512bw", "-mavx512dq", "-mavx512vl"]
        ok_entry = entry("src/kernels/cpu/avx512_quant.cpp", [*STRICT, *avx512_flags],
                         "df_kernels_cpu")
        result = self.check([ok_entry])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        san_entry = entry("src/kernels/cpu/avx512_quant.cpp",
                          [*STRICT, *avx512_flags, *SANITIZE], "df_kernels_cpu")
        for profile in ("quant-sanitize", "core-sanitize"):
            result = self.check([san_entry], profile)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for bad_flag in ("-march=native", "-mfma", "-ffast-math", "-ffp-contract=fast"):
            self.assert_rejected([entry("src/kernels/cpu/avx512_quant.cpp",
                                        [*STRICT, *avx512_flags, bad_flag], "df_kernels_cpu")],
                                 "unexpected=")
        self.assert_rejected([entry("src/kernels/cpu/avx512_quant.cpp", avx512_flags,
                                    "df_kernels_cpu")], "missing=")
        for leaked_src, target in (("src/quant/expert.cpp", "df_quant"),
                                   ("src/core/moe.cpp", "df_core"),
                                   ("tests/kernels/test_avx512.cpp", "df_kernels_test"),
                                   ("tests/quant/quant_exec.cpp", "df_quant_exec")):
            for flag in (*avx512_flags, "-mavx512vnni"):
                flags = [*STRICT, flag] if leaked_src.startswith("src/") else [flag]
                with self.subTest(src=leaked_src, flag=flag):
                    self.assert_rejected([entry(leaked_src, flags, target)], "unexpected=")

    def test_empty_malformed_and_unparseable_entries(self):
        for rows in ([], {}, [None], [{}]):
            with self.subTest(rows=rows):
                self.assert_rejected(rows, "FAIL")
        malformed = [entry(flags=STRICT) for _ in range(4)]
        malformed[0]["command"] = "g++ '"
        malformed[1]["command"] = ""
        malformed[2]["command"] = "g++ -std=c++20 -c new.cpp"
        malformed[3]["output"] = "unclassified.o"
        for key, value in (("command", 42), ("command", ["g++"]),
                           ("command", {"compiler": "g++"}), ("output", None),
                           ("output", []), ("output", 0)):
            malformed.append({**entry(flags=STRICT), key: value})
        for row in malformed:
            with self.subTest(row=row):
                self.assert_rejected([row], "FAIL entry")


if __name__ == "__main__":
    unittest.main()
