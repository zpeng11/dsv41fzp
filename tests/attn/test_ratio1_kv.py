#!/usr/bin/env python3
"""P0057 ratio-1 dual-row reference acceptance entry and harness controls."""

import argparse
import contextlib
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import candidate_indexer_fixture as shared  # noqa: E402
from ratio1_kv_contract_tests import (  # noqa: E402
    ContractTests, EnvironmentTests, RoutingTests,
)
from ratio1_kv_numeric import (  # noqa: E402
    CombinationTests, RuntimeTests, WiringFaultTests,
)

MARKER = "P0057_RATIO1_KV_CASES"


def _empty_summary(marker, args, unmatched=None):
    summary = {
        "marker": marker,
        "suite": args.suite,
        "case": list(args.case),
        "cases": 0,
        "passed": 0,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
        "method_failures": 0,
        "method_errors": 0,
        "method_skipped": 0,
        "success": False,
        "duration": 0.0,
        "tests": [],
    }
    if unmatched:
        summary["unmatched"] = list(unmatched)
    return summary


def _write_summary(path, summary):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def make_main(marker, suites, description):
    def main(argv=None):
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("--suite", choices=tuple(suites), default="all")
        parser.add_argument("--case", action="append", default=[])
        parser.add_argument("--json", action="store_true")
        parser.add_argument("--summary", type=Path, default=None)
        args = parser.parse_args(argv)
        loaded = unittest.TestSuite(
            unittest.TestLoader().loadTestsFromTestCase(test_case)
            for test_case in suites[args.suite])
        tests = list(shared.iter_tests(loaded))
        if args.case:
            missing = [text for text in args.case
                       if not any(text in test.id() for test in tests)]
            if missing:
                print(f"{marker} 0", flush=True)
                print("unmatched case filters: " + repr(missing),
                      file=sys.stderr)
                summary = _empty_summary(marker, args, missing)
                if args.summary is not None:
                    _write_summary(args.summary, summary)
                if args.json:
                    print(f"{marker}_SUMMARY " +
                          json.dumps(summary, sort_keys=True), flush=True)
                return 2
            tests = [test for test in tests
                     if any(text in test.id() for text in args.case)]
        print(f"{marker} {len(tests)}", flush=True)
        if not tests:
            summary = _empty_summary(marker, args)
            if args.summary is not None:
                _write_summary(args.summary, summary)
            if args.json:
                print(f"{marker}_SUMMARY " +
                      json.dumps(summary, sort_keys=True), flush=True)
            return 2
        started = time.perf_counter()
        runner = unittest.TextTestRunner(
            verbosity=2, resultclass=shared.RecordingResult)
        result = runner.run(unittest.TestSuite(tests))
        duration = time.perf_counter() - started
        summary = shared.summarize(marker, result, duration)
        summary["suite"] = args.suite
        summary["case"] = list(args.case)
        if args.summary is not None:
            _write_summary(args.summary, summary)
        if args.json:
            print(f"{marker}_SUMMARY " +
                  json.dumps(summary, sort_keys=True), flush=True)
        return 0 if summary["success"] else 1

    return main


class HarnessTests(unittest.TestCase):
    def test_positive_control_selects_and_emits_one_summary(self):
        class Selected(unittest.TestCase):
            ran = False

            def test_selected_positive_control(self):
                type(self).ran = True

        Selected.ran = False
        control = make_main(MARKER, {"all": (Selected,)}, "P0057 control")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                code = control(["--suite", "all",
                                "--case", "test_selected_positive_control",
                                "--json", "--summary", str(path)])
            self.assertEqual(code, 0)
            self.assertTrue(Selected.ran)
            self.assertIn(f"{MARKER} 1", stdout.getvalue())
            lines = [line for line in stdout.getvalue().splitlines()
                     if line.startswith(f"{MARKER}_SUMMARY ")]
            self.assertEqual(len(lines), 1)
            emitted = json.loads(lines[0][len(f"{MARKER}_SUMMARY "):])
            written = json.loads(path.read_text(encoding="utf-8"))
            for summary in (emitted, written):
                self.assertEqual(summary["cases"], 1)
                self.assertEqual(summary["tests"][0]["status"], "pass")
                self.assertTrue(summary["success"])
                self.assertEqual(summary["suite"], "all")

    def test_no_match_and_partial_no_match_are_nonzero(self):
        class Selected(unittest.TestCase):
            ran = False

            def test_selected_positive_control(self):
                type(self).ran = True

        for cases, missing in (
                (("__p0057_no_match__",), ["__p0057_no_match__"]),
                (("test_selected_positive_control", "__p0057_no_match__"),
                 ["__p0057_no_match__"])):
            Selected.ran = False
            control = make_main(MARKER, {"all": (Selected,)}, "P0057 control")
            argv = ["--suite", "all", "--json"]
            for case in cases:
                argv += ["--case", case]
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "summary.json"
                stdout, stderr = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(stdout), \
                        contextlib.redirect_stderr(stderr):
                    code = control(argv + ["--summary", str(path)])
                self.assertEqual(code, 2)
                self.assertIn(f"{MARKER} 0", stdout.getvalue())
                self.assertFalse(Selected.ran)
                lines = [line for line in stdout.getvalue().splitlines()
                         if line.startswith(f"{MARKER}_SUMMARY ")]
                self.assertEqual(len(lines), 1)
                emitted = json.loads(lines[0][len(f"{MARKER}_SUMMARY "):])
                written = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(emitted, written)
                for summary in (emitted, written):
                    self.assertEqual(summary["cases"], 0)
                    self.assertFalse(summary["success"])
                    self.assertEqual(summary["unmatched"], missing)
                    self.assertEqual(summary["case"], list(cases))
                    self.assertEqual(summary["suite"], "all")

    def test_summary_target_is_exclusive_and_unchanged(self):
        class Selected(unittest.TestCase):
            ran = False

            def test_selected_positive_control(self):
                type(self).ran = True

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.json"
            sentinel = b'{"sentinel": true}\n'
            path.write_bytes(sentinel)
            with self.assertRaises(FileExistsError):
                _write_summary(path, {"marker": MARKER})
            self.assertEqual(path.read_bytes(), sentinel)

            Selected.ran = False
            control = make_main(MARKER, {"all": (Selected,)}, "P0057 control")
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                with self.assertRaises(FileExistsError):
                    control(["--suite", "all",
                             "--case", "test_selected_positive_control",
                             "--json", "--summary", str(path)])
            self.assertEqual(path.read_bytes(), sentinel)

            Selected.ran = False
            control = make_main(MARKER, {"all": (Selected,)}, "P0057 control")
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                with self.assertRaises(FileExistsError):
                    control(["--suite", "all", "--case", "__p0057_no_match__",
                             "--json", "--summary", str(path)])
            self.assertFalse(Selected.ran)
            self.assertEqual(path.read_bytes(), sentinel)

    def test_error_and_skip_controls_are_nonzero(self):
        class ErrorCase(unittest.TestCase):
            def test_error(self):
                raise RuntimeError("P0057 error control")

        class SkipCase(unittest.TestCase):
            def test_skip(self):
                self.skipTest("P0057 skip control")

        for case, status in ((ErrorCase, "error"), (SkipCase, "skip")):
            control = make_main(MARKER, {"all": (case,)}, "P0057 control")
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "summary.json"
                stdout, stderr = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(stdout), \
                        contextlib.redirect_stderr(stderr):
                    code = control(["--json", "--summary", str(path)])
                self.assertEqual(code, 1)
                summary = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(summary["cases"], 1)
                self.assertEqual(summary["tests"][0]["status"], status)
                self.assertFalse(summary["success"])
                lines = [line for line in stdout.getvalue().splitlines()
                         if line.startswith(f"{MARKER}_SUMMARY ")]
                self.assertEqual(len(lines), 1)


SUITES = {
    "all": (CombinationTests, WiringFaultTests, RuntimeTests,
            ContractTests, RoutingTests, EnvironmentTests, HarnessTests),
    "combination": (CombinationTests, WiringFaultTests, RuntimeTests),
    "contract": (ContractTests, RoutingTests, EnvironmentTests, HarnessTests),
    "environment": (EnvironmentTests,),
}


if __name__ == "__main__":
    sys.exit(make_main(
        MARKER, SUITES,
        "P0057 ratio-1 dual-row Python-reference acceptance")())
