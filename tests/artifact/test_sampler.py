#!/usr/bin/env python3
"""P0088 synthetic-logits parity and independent D0065 sampling assertions."""

import argparse
from pathlib import Path
import struct
import subprocess
import sys
import unittest

sys.dont_write_bytecode = True
from test_model_serve_stdio import ref_sample


def bits(values):
    return [struct.unpack("<I", struct.pack("<f", value))[0] for value in values]


class SamplerTests(unittest.TestCase):
    exe: Path

    def sample(self, rows, *, temperature, top_p=1.0, top_k=0, seed=0,
               greedy=None):
        encoded = [bits(row) for row in rows]
        if greedy is None:
            greedy = [max(range(len(row)), key=lambda i: (row[i], -i))
                      for row in rows]
        request = [f"{temperature!r} {top_p!r} {top_k} {seed} {len(rows)}"]
        request.extend(" ".join(map(str, [token, len(row), *row]))
                       for token, row in zip(greedy, encoded))
        result = subprocess.run([str(self.exe)], input="\n".join(request) + "\n",
                                capture_output=True, text=True, check=True)
        actual = [int(line) for line in result.stdout.splitlines()]
        expected, state = [], seed
        for row in encoded:
            token, state = ref_sample(row, temperature=temperature, top_p=top_p,
                                      top_k=top_k, state=state)
            expected.append(token)
        if temperature == 0.0 or top_k == 1:
            self.assertEqual(state, seed)
            self.assertEqual(actual, greedy)
        else:
            self.assertEqual(actual, expected)
            self.assertEqual(state, (seed + len(rows) * 0x9E3779B97F4A7C15) &
                             0xFFFFFFFFFFFFFFFF)
        return actual

    def test_unique_maximum_overflow(self):
        for temperature in (1e-310, 5e-324):
            for row, winner in (([1.0, 3.0, 2.0], 1),
                                ([-2.0, -1.0, -3.0], 1),
                                ([0.0, -3.0, -1.0], 0),
                                ([-3.0, 2.0, -1.0], 1)):
                with self.subTest(temperature=temperature, row=row):
                    self.assertEqual(self.sample([row] * 12, temperature=temperature),
                                     [winner] * 12)

    def test_extreme_fp32_difference_and_negative_overflow(self):
        largest = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]
        for row, winner in (([-largest, largest, 0.0], 1),
                            ([-largest, 1.0, 0.0], 1),
                            ([-largest, 0.0, 0.0], None)):
            with self.subTest(row=row):
                actual = self.sample([row] * 12, temperature=1e-300)
                self.assertEqual(actual, [winner] * 12 if winner is not None else
                                 [2, 1, 1, 2, 1, 1, 1, 2, 1, 2, 1, 2])

    def test_tied_maxima_remain_random(self):
        for row in ([4.0, 4.0, -1.0, 4.0], [-1.0, -1.0, -4.0, -1.0]):
            with self.subTest(row=row):
                self.assertEqual(self.sample([row] * 12, temperature=5e-324),
                                 [3, 1, 0, 3, 0, 0, 0, 3, 0, 3, 1, 3])

    def test_top_k_top_p_ties_and_crossing_point(self):
        row = [4.0, 4.0, -1.0, 4.0]
        for top_k, top_p, expected in (
                (2, 1.0, [1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1]),
                (0, 0.5, [1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1]),
                (2, 0.5, [0] * 12),
                (0, 0.1, [0] * 12),
                (99, 1.0, [3, 1, 0, 3, 0, 0, 0, 3, 0, 3, 1, 3])):
            with self.subTest(top_k=top_k, top_p=top_p):
                self.assertEqual(self.sample([row] * 12, temperature=1e-310,
                                             top_k=top_k, top_p=top_p), expected)

    def test_overflow_and_finite_steps_share_one_rng_stream(self):
        rows = [[1e38, 0.0, -1e38], [0.0, 0.0, 0.0],
                [1e38, 1e38, 1e38], [0.0, 0.0, 0.0]] * 3
        self.assertEqual(self.sample(rows, temperature=1e-300),
                         [0, 1, 0, 2, 0, 0, 0, 2, 0, 2, 1, 2])
        self.sample(rows, temperature=1e-300, seed=0xFFFFFFFFFFFFFFFF)
        rows = [[1e38, 1e38, 0.0], [1e38, 1e38, 1e38]] * 6
        self.assertEqual(self.sample(rows, temperature=1e-300, top_p=0.5),
                         [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1])

    def test_finite_path_existing_sequences(self):
        rows = [[0.25, -1.0, 2.0, 2.0, 0.0]] * 12
        self.assertEqual(self.sample(rows, temperature=1.3, seed=42),
                         [3, 2, 2, 2, 2, 0, 2, 0, 2, 3, 2, 3])
        self.assertEqual(self.sample(rows, temperature=1.3, top_p=0.9,
                                     top_k=3, seed=42),
                         [3, 2, 2, 2, 2, 3, 2, 3, 2, 3, 2, 3])

    def test_greedy_forwards_token_without_rng_mutation(self):
        rows = [[2.0, 1.0, -3.0]] * 12
        greedy = [1, 2, 0] * 4
        self.sample(rows, temperature=0.0, seed=42, greedy=greedy)
        self.sample(rows, temperature=5e-324, top_k=1, seed=42, greedy=greedy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path)
    args = parser.parse_args()
    SamplerTests.exe = args.exe.absolute()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SamplerTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
