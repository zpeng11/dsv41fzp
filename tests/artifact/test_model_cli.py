#!/usr/bin/env python3
"""P0080 CLI protocol smoke for the production runner and its test-shape twin.

Only argument handling is checked: help succeeds and every invalid command line
fails with a nonempty stderr. No checkpoint is created here; valid execution is
covered by the artifact parity test.

    python3 tests/artifact/test_model_cli.py \
        --run build/.../df_model_run --runner build/.../df_model_runner_exec
"""

import argparse
import subprocess
import sys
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
