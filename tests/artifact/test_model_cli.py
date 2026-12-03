#!/usr/bin/env python3
"""P0080/P0083/P0085 CLI protocol smoke for both model runner shapes.

Argument handling covers help, invalid command lines and exclusive metrics
outputs. Valid execution and profiling are covered by small-shape parity.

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
    ("serve-stdio with --tokens", ["--serve-stdio", "--checkpoint", "c",
                                   "--engram-tables", "e", "--capacity", "2",
                                   "--tokens", "0"]),
    ("serve-stdio missing --capacity", ["--serve-stdio", "--checkpoint", "c",
                                        "--engram-tables", "e"]),
    ("negative temperature", ["--checkpoint", "c", "--engram-tables", "e",
                              "--tokens", "0", "--capacity", "1",
                              "--generate", "0", "--temperature", "-0.5"]),
    ("zero top-p", ["--checkpoint", "c", "--engram-tables", "e",
                    "--tokens", "0", "--capacity", "1",
                    "--generate", "0", "--top-p", "0"]),
)

# Stub checkpoints keep invalid argument handling ahead of model access.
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
        for key, executable in self.executables.items():
            for name, arguments in INVALID_METRICS:
                with self.subTest(program=key, case=name):
                    result = subprocess.run([str(executable), *BASE_RUN, *arguments],
                                            capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(name, result.stderr)
            with self.subTest(program=key, case="existing metrics"), \
                    tempfile.TemporaryDirectory(prefix="cli-metrics-") as scratch:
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
