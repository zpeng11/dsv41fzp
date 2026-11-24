#!/usr/bin/env python3
"""P0078 directed Python acceptance for the model first/last numeric stages.

The chain is one-directional: exact Fraction/grid expectations first verify
``ref/model_io.py``, then the production executor is compared with that ref.
Scope is one small embedding/head/finish case, sequential-reduction
counterexamples, signed zero ties, BF16 widening into the FP32 subnormal range,
and per-stage overflow. The environment suite replays one small finish input
under the eight BUILD-directed MXCSR environments with clear and set sticky
status, without widening the sample matrix. Full-model two-step parity belongs
to the model session test.

Entry points:
    python3 tests/block/test_model_io.py --exe <path> --suite parity
    python3 tests/block/test_model_io.py --exe <path> --suite environment
    python3 tests/block/test_model_io.py --exe <a> --exe <b> --suite parity
"""

import argparse
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected as exact  # noqa: E402
from ref import model_io as impl  # noqa: E402

EXE = None
VERSION = "model-io-v1"
H = 4
MAX_BF16 = 0x7F7F
SUBNORMAL_BF16 = 0x0001
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error",
               "out_of_range")


def fp32(value, negative_zero=False):
    return exact.fp32(Fraction(value), negative_zero)


def bf16(value, negative_zero=False):
    return exact.bf16_of(fp32(value, negative_zero))


def expected_head(normalized, weights, dim):
    """Independent per-row dot product: rounded products, then rounded adds."""
    rows = len(weights) // dim
    logits = []
    for row in range(rows):
        total = 0
        for column in range(dim):
            product = exact.mul_bits(exact.widen16(normalized[column]),
                                     exact.widen16(weights[row * dim + column]))
            total = exact.add_bits(total, product)
        logits.append(total)
    return tuple(logits)


def expected_finish(residual, pre, norm, head_weights, dim, vocabulary):
    collapsed = exact.expected_hc_pre(residual, pre)["output"]
    normalized = exact.expected_rms_norm(collapsed, norm)["output"]
    logits = expected_head(normalized, head_weights, dim)
    best = 0
    for index in range(1, len(logits)):
        if exact.value(logits[index]) > exact.value(logits[best]):
            best = index
    return collapsed, normalized, logits, best


# --- embedding: first and last vocabulary rows, signed zero, subnormal --------

EMBED_D, EMBED_V = 5, 3
EMBEDDING = (
    (bf16(Fraction(1, 2)), bf16(Fraction(-1, 4)), bf16(Fraction(3, 2)),
     bf16(0), bf16(0, negative_zero=True)),
    (bf16(2), bf16(-2), bf16(Fraction(1, 8)), bf16(Fraction(-1, 2)), bf16(3)),
    (SUBNORMAL_BF16, bf16(-1), bf16(Fraction(3, 4)), bf16(4), bf16(-8)),
)
EMBED_FLAT = tuple(value for row in EMBEDDING for value in row)
EMBED_NORM = (bf16(1), bf16(Fraction(1, 2)), bf16(Fraction(-3, 2)),
              bf16(2), bf16(Fraction(1, 4)))
EMBED_HEAD = tuple(bf16(1) for _ in range(EMBED_V * EMBED_D))

# --- head reduction counterexamples ------------------------------------------

REDUCE_CASES = (
    # 1 + 2**-24 ties to even, then -1 leaves +0; a fused sum is 2**-24.
    ((bf16(1), bf16(Fraction(1, 4096)), bf16(1)),
     ((bf16(1), bf16(Fraction(1, 4096)), bf16(-1)),)),
    # each 2**-24 addition ties to even, so the sequential sum stays 1;
    # a fused sum is 1 + 2**-23.
    ((bf16(1), bf16(Fraction(1, 4096)), bf16(Fraction(1, 4096))),
     ((bf16(1), bf16(Fraction(1, 4096)), bf16(Fraction(1, 4096))),)),
    # exact BF16 widening of the smallest subnormal, no FTZ.
    ((SUBNORMAL_BF16, bf16(2), bf16(0)),
     ((bf16(1), bf16(0), bf16(0)),)),
)
REDUCE_D = 3
REDUCE_EXPECTED = (
    fp32(0),
    fp32(1),
    0x00010000,
)

# --- finish composition: first and last head rows ----------------------------

FIN_D, FIN_V = 4, 3
FIN_RESIDUAL = tuple(
    value for row in (
        (bf16(Fraction(1, 2)), bf16(Fraction(-1, 4)), bf16(Fraction(3, 2)),
         bf16(2)),
        (bf16(Fraction(1, 4)), bf16(Fraction(3, 4)), bf16(-1),
         bf16(Fraction(1, 2))),
        (bf16(Fraction(-1, 2)), bf16(Fraction(1, 8)), bf16(Fraction(1, 4)),
         bf16(Fraction(-3, 2))),
        (bf16(0), bf16(1), bf16(Fraction(-3, 4)), bf16(Fraction(1, 4))),
    ) for value in row
)
FIN_PRE = (fp32(Fraction(1, 2)), fp32(Fraction(-1, 4)),
           fp32(Fraction(5, 4)), fp32(Fraction(3, 4)))
FIN_NORM = (bf16(1), bf16(Fraction(1, 2)), bf16(Fraction(-3, 2)), bf16(2))
FIN_HEAD = (
    (bf16(1), bf16(Fraction(1, 2)), bf16(-1), bf16(Fraction(1, 4))),
    (bf16(-2), bf16(1), bf16(Fraction(3, 4)), bf16(Fraction(1, 2))),
    (SUBNORMAL_BF16, bf16(Fraction(-1, 2)), bf16(2), bf16(-1)),
)

# --- tie fixtures: zero and equal rows ---------------------------------------

TIE_D, TIE_V = 3, 3
TIE_RESIDUAL = tuple(
    value for _ in range(H)
    for value in (bf16(1), bf16(Fraction(1, 2)), bf16(Fraction(-1, 4)))
)
TIE_PRE = (fp32(1), fp32(0), fp32(0), fp32(0))
TIE_NORM = (bf16(1), bf16(1), bf16(1))
TIE_ZERO_HEAD = tuple(bf16(0) for _ in range(TIE_V * TIE_D))
TIE_EQUAL_HEAD = tuple(
    bf16(value) for _ in range(TIE_V)
    for value in (1, Fraction(1, 2), -1)
)
TIE_LATE_HEAD = (
    (bf16(0), bf16(0), bf16(0)),
    (bf16(1), bf16(0), bf16(0)),
    (bf16(1), bf16(0), bf16(0)),
)


def section(values):
    return " ".join(f"{value:x}" for value in values)


def request(op, d, sections, *, vocab=0, token=0):
    header = f"{VERSION} op={op} d={d} vocab={vocab} token={token}"
    return header + " ; " + " ; ".join(section(values) for values in sections)


def parse_response(line):
    parts = [part.strip() for part in line.split(" ; ")]
    header = parts[0].split()
    if len(header) < 3 or header[0] != VERSION:
        raise AssertionError(f"malformed response: {line!r}")
    if header[1] == "err":
        changed = int(header[3].split("=", 1)[1])
        return {"error": header[2], "mxcsr_changed": changed}
    if header[1] != "ok":
        raise AssertionError(f"malformed response: {line!r}")
    result = {"op": header[2], "mxcsr_changed": int(header[3].split("=", 1)[1])}
    for part in parts[1:]:
        tokens = part.split()
        name, values = tokens[0], tokens[1:]
        if name == "greedy":
            result["greedy"] = int(values[0])
        else:
            result[name] = tuple(int(value, 16) for value in values)
    return result


def execute(lines, *, mxcsr=None, status=None):
    if EXE is None:
        raise AssertionError("--exe is required")
    arguments = [str(EXE)]
    if mxcsr is not None:
        arguments.append(f"--mxcsr={mxcsr}")
    if status is not None:
        arguments.append(f"--status={status}")
    process = subprocess.run(arguments, input="\n".join(lines) + "\n",
                             text=True, capture_output=True, timeout=120)
    if process.returncode:
        raise AssertionError(
            f"executor failed {process.returncode}: {process.stderr[-2000:]}")
    output = process.stdout.splitlines()
    if len(output) != len(lines):
        raise AssertionError(f"expected {len(lines)} responses, got {len(output)}")
    return [parse_response(line) for line in output]


class ParityTests(unittest.TestCase):
    def reference_finish(self, residual, pre, norm, head, dim, vocabulary):
        """Verify the ref against the exact expectation, then return it."""
        wanted = expected_finish(residual, pre, norm, head, dim, vocabulary)
        result = impl.finish(residual, pre, norm, head, dim=dim,
                             vocabulary=vocabulary)
        actual = (result.collapsed_bf16, result.normalized_bf16,
                  result.logits_bits, result.greedy_token)
        self.assertEqual(actual, wanted)
        return result

    def test_embedding_copies_first_and_last_rows(self):
        lines = [request("embed", EMBED_D,
                         (EMBED_FLAT, EMBED_NORM, EMBED_HEAD),
                         vocab=EMBED_V, token=token)
                 for token in (0, EMBED_V - 1)]
        responses = execute(lines)
        for token, response in zip((0, EMBED_V - 1), responses):
            with self.subTest(token=token):
                reference = impl.embed(token, EMBED_FLAT, dim=EMBED_D,
                                       vocabulary=EMBED_V)
                self.assertEqual(reference, EMBEDDING[token])
                self.assertNotIn("error", response)
                self.assertEqual(response["mxcsr_changed"], 0)
                self.assertEqual(response["residual"], reference * H)
        self.assertEqual(EMBEDDING[0][-1], 0x8000)
        with self.assertRaises(ValueError):
            impl.embed(EMBED_V, EMBED_FLAT, dim=EMBED_D, vocabulary=EMBED_V)

    def test_validate_rejects_nonfinite_weight_payload(self):
        bad_head = list(EMBED_HEAD)
        bad_head[-1] = 0x7F80
        response = execute([request("embed", EMBED_D,
                                    (EMBED_FLAT, EMBED_NORM, bad_head),
                                    vocab=EMBED_V, token=0)])[0]
        self.assertEqual(response.get("error"), "invalid_argument", response)
        self.assertNotIn("residual", response)

    def test_head_sequential_reduction_and_exact_widening(self):
        lines = []
        for normalized, rows in REDUCE_CASES:
            flat = tuple(value for row in rows for value in row)
            lines.append(request("head", REDUCE_D, (normalized, flat)))
        responses = execute(lines)
        for index, ((normalized, rows), response) in enumerate(
                zip(REDUCE_CASES, responses)):
            flat = tuple(value for row in rows for value in row)
            wanted = expected_head(normalized, flat, REDUCE_D)
            with self.subTest(case=index):
                self.assertEqual(wanted, (REDUCE_EXPECTED[index],))
                reference = impl.head(normalized, flat, dim=REDUCE_D)
                self.assertEqual(reference, wanted)
                self.assertNotIn("error", response)
                self.assertEqual(response["logits"], reference)
        self.assertNotEqual(REDUCE_EXPECTED[0], fp32(Fraction(1, 2 ** 24)))
        self.assertNotEqual(REDUCE_EXPECTED[1], fp32(1 + Fraction(1, 2 ** 23)))

    def test_head_zero_and_equal_rows_select_lowest_id(self):
        zero_reference = self.reference_finish(
            TIE_RESIDUAL, TIE_PRE, TIE_NORM, TIE_ZERO_HEAD, TIE_D, TIE_V)
        self.assertEqual(zero_reference.logits_bits, (0,) * TIE_V)
        zero = execute([request("finish", TIE_D,
                                (TIE_RESIDUAL, TIE_PRE, TIE_NORM,
                                 TIE_ZERO_HEAD),
                                vocab=TIE_V)])[0]
        self.assertNotIn("error", zero)
        self.assertEqual(zero["logits"], zero_reference.logits_bits)
        self.assertEqual(zero["greedy"], zero_reference.greedy_token)
        self.assertEqual(impl.argmax((0x80000000, 0, 0)), 0)
        self.assertEqual(impl.argmax((0, 0x80000000, 0)), 0)

        equal_reference = self.reference_finish(
            TIE_RESIDUAL, TIE_PRE, TIE_NORM, TIE_EQUAL_HEAD, TIE_D, TIE_V)
        self.assertEqual(len(set(equal_reference.logits_bits)), 1)
        equal = execute([request("finish", TIE_D,
                                 (TIE_RESIDUAL, TIE_PRE, TIE_NORM,
                                  TIE_EQUAL_HEAD),
                                 vocab=TIE_V)])[0]
        self.assertNotIn("error", equal)
        self.assertEqual(equal["logits"], equal_reference.logits_bits)
        self.assertEqual(equal["greedy"], equal_reference.greedy_token)

        late_flat = tuple(value for row in TIE_LATE_HEAD for value in row)
        late_reference = self.reference_finish(
            TIE_RESIDUAL, TIE_PRE, TIE_NORM, late_flat, TIE_D, TIE_V)
        self.assertEqual(late_reference.logits_bits[0], 0)
        self.assertEqual(late_reference.logits_bits[1],
                         late_reference.logits_bits[2])
        self.assertGreater(exact.value(late_reference.logits_bits[1]), 0)
        self.assertEqual(late_reference.greedy_token, 1)
        late = execute([request("finish", TIE_D,
                                (TIE_RESIDUAL, TIE_PRE, TIE_NORM, late_flat),
                                vocab=TIE_V)])[0]
        self.assertNotIn("error", late)
        self.assertEqual(late["logits"], late_reference.logits_bits)
        self.assertEqual(late["greedy"], late_reference.greedy_token)
        self.assertEqual(impl.argmax((fp32(-2), fp32(-1), fp32(-1))), 1)

    def test_head_product_overflow_is_a_runtime_failure(self):
        normalized = (MAX_BF16, MAX_BF16)
        rows = ((MAX_BF16, MAX_BF16),)
        with self.assertRaises(ValueError):
            expected_head(normalized, rows[0], 2)
        with self.assertRaises(ValueError):
            impl.head(normalized, rows[0], dim=2)
        response = execute([request("head", 2, (normalized, rows[0]))])[0]
        self.assertIn(response.get("error"), ERROR_KINDS, response)
        self.assertNotIn("logits", response)

    def test_head_rejects_nonfinite_normalized(self):
        normalized = (0x7F80, bf16(1))
        row = (bf16(1), bf16(1))
        with self.assertRaises(ValueError):
            impl.head(normalized, row, dim=2)
        response = execute([request("head", 2, (normalized, row))])[0]
        self.assertIn(response.get("error"), ERROR_KINDS, response)
        self.assertNotIn("logits", response)

    def test_finish_matches_independent_stage_composition(self):
        flat_head = tuple(value for row in FIN_HEAD for value in row)
        reference = self.reference_finish(
            FIN_RESIDUAL, FIN_PRE, FIN_NORM, flat_head, FIN_D, FIN_V)
        self.assertIsInstance(reference, impl.ModelFinish)
        self.assertNotEqual(reference.logits_bits[0],
                            reference.logits_bits[-1])
        response = execute([request(
            "finish", FIN_D,
            (FIN_RESIDUAL, FIN_PRE, FIN_NORM, flat_head),
            vocab=FIN_V)])[0]
        self.assertNotIn("error", response)
        self.assertEqual(response["mxcsr_changed"], 0)
        self.assertEqual(response["collapsed"], reference.collapsed_bf16)
        self.assertEqual(response["normalized"], reference.normalized_bf16)
        self.assertEqual(response["logits"], reference.logits_bits)
        self.assertEqual(response["greedy"], reference.greedy_token)

    def test_finish_head_overflow_is_a_runtime_failure(self):
        residual = (bf16(1), bf16(1), bf16(0), bf16(0),
                    bf16(0), bf16(0), bf16(0), bf16(0))
        pre = (fp32(1), fp32(0), fp32(0), fp32(0))
        norm = (MAX_BF16, MAX_BF16)
        head = (MAX_BF16, MAX_BF16, 0, 0)
        with self.assertRaises(ValueError):
            expected_finish(residual, pre, norm, head, 2, 2)
        with self.assertRaises(ValueError):
            impl.finish(residual, pre, norm, head, dim=2, vocabulary=2)
        response = execute([request("finish", 2,
                                    (residual, pre, norm, head),
                                    vocab=2)])[0]
        self.assertIn(response.get("error"), ERROR_KINDS, response)
        self.assertNotIn("logits", response)


MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz",
               "overflow_unmasked")
MXCSR_STATUSES = ("0", "3f")


class EnvironmentTests(unittest.TestCase):
    def test_finish_under_eight_mxcsr_modes(self):
        flat_head = tuple(value for row in FIN_HEAD for value in row)
        reference = impl.finish(FIN_RESIDUAL, FIN_PRE, FIN_NORM, flat_head,
                                dim=FIN_D, vocabulary=FIN_V)
        line = request("finish", FIN_D,
                       (FIN_RESIDUAL, FIN_PRE, FIN_NORM, flat_head),
                       vocab=FIN_V)
        for mode in MXCSR_MODES:
            for status in MXCSR_STATUSES:
                with self.subTest(mode=mode, status=status):
                    response = execute([line], mxcsr=mode, status=status)[0]
                    self.assertNotIn("error", response)
                    self.assertEqual(response["mxcsr_changed"], 0)
                    self.assertEqual(response["collapsed"],
                                     reference.collapsed_bf16)
                    self.assertEqual(response["normalized"],
                                     reference.normalized_bf16)
                    self.assertEqual(response["logits"],
                                     reference.logits_bits)
                    self.assertEqual(response["greedy"],
                                     reference.greedy_token)


SUITES = {
    "parity": (ParityTests,),
    "environment": (EnvironmentTests,),
}


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(
        description="P0078 model first/last numeric acceptance")
    parser.add_argument("--exe", required=True, action="append", type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="parity")
    arguments = parser.parse_args(argv)
    loader = unittest.TestLoader()
    passed = True
    total = 0
    for executable in arguments.exe:
        EXE = executable
        suite = unittest.TestSuite(loader.loadTestsFromTestCase(case)
                                   for case in SUITES[arguments.suite])
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        passed = passed and result.wasSuccessful() and result.testsRun > 0
        total += result.testsRun
    return 0 if passed and total else 1


if __name__ == "__main__":
    sys.exit(main())
