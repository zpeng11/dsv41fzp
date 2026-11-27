#!/usr/bin/env python3
"""P0080/P0083 CLI protocol smoke for the runner and its test-shape twin.

Only argument handling is checked: help succeeds and every invalid command line
fails with a nonempty stderr. The production runner's --metrics flag is checked
for duplicate/missing values and for refusing an existing output path. No
checkpoint is created here; valid execution is covered by small-shape parity,
and the real-weight baseline exercises the metrics write.

    python3 tests/artifact/test_model_cli.py \
        --run build/.../df_model_run --runner build/.../df_model_runner_exec
"""

import argparse
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROGRAMS = ("run", "runner")
INVALID = (
    ("no arguments", []),
    ("unknown argument", ["--bogus"]),
    ("missing --tokens", ["--checkpoint", "c", "--engram-tables", "e",
                          "--capacity", "1", "--generate", "0"]),
    ("missing --capacity", ["--checkpoint", "c", "--engram-tables", "e",
                            "--tokens", "0", "--generate", "0"]),
    ("token outside vocabulary", ["--checkpoint", "c", "--engram-tables", "e",
                                  "--tokens", "129280", "--capacity", "1",
                                  "--generate", "0"]),
    ("capacity below steps", ["--checkpoint", "c", "--engram-tables", "e",
                              "--tokens", "0", "--capacity", "1",
                              "--generate", "1"]),
    ("duplicate --tokens", ["--checkpoint", "c", "--engram-tables", "e",
                            "--tokens", "0", "--tokens", "1",
                            "--capacity", "1", "--generate", "0"]),
)

# --metrics is a production-runner flag; these cases pass a stub checkpoint so
# argument handling fails before any model access.
BASE_RUN = ["--checkpoint", "c", "--engram-tables", "e", "--tokens", "0",
            "--capacity", "1", "--generate", "0"]
INVALID_METRICS = (
    ("duplicate --metrics", ["--metrics", "a", "--metrics", "b"]),
    ("missing value for --metrics", ["--metrics"]),
)


class CliSmoke(unittest.TestCase):
    executables = {}

    def test_help(self):
        for key, executable in self.executables.items():
            for flag in ("--help", "-h"):
                with self.subTest(program=key, flag=flag):
                    result = subprocess.run([str(executable), flag],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0)
                    self.assertEqual(result.stderr, "")
                    self.assertIn("Usage:", result.stdout)

    def test_invalid_arguments(self):
        for key, executable in self.executables.items():
            for name, arguments in INVALID:
                with self.subTest(program=key, case=name):
                    result = subprocess.run([str(executable), *arguments],
                                            capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotEqual(result.stderr.strip(), "")

    def test_metrics_arguments(self):
        executable = self.executables["run"]
        for name, arguments in INVALID_METRICS:
            with self.subTest(case=name):
                result = subprocess.run([str(executable), *BASE_RUN, *arguments],
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(name, result.stderr)
        # A pre-existing metrics path is not overwritten, and the open failure
        # precedes any checkpoint access (the stub paths are never read).
        with tempfile.TemporaryDirectory(prefix="cli-metrics-") as scratch:
            existing = Path(scratch) / "metrics.json"
            existing.write_text("keep")
            result = subprocess.run([str(executable), *BASE_RUN,
                                     "--metrics", str(existing)],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("metrics", result.stderr)
            self.assertEqual(existing.read_text(), "keep")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--runner", required=True, type=Path)
    args = parser.parse_args()
    CliSmoke.executables = {"run": args.run.absolute(),
                            "runner": args.runner.absolute()}
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CliSmoke)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
