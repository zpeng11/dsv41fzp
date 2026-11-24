#!/usr/bin/env python3
"""P0079 directed acceptance for the integer Engram row reference.

Expected row numbers are literal, derived from inference/engram.py's rule
(blocked look-back accumulates, pad fills the blocked token, rolling XOR over
token * multiplier, each column modulo its own prime plus its segment offset).
The uniform-prime fixture keeps the arithmetic visible; the distinct-prime
fixture covers per-(n-gram, head) moduli and non-zero offsets.

Run: python3 tests/attn/test_engram_lookup_reference.py
"""

import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ref.engram_lookup import (  # noqa: E402
    DEAD,
    LookupState,
    Tables,
    compress,
    select,
)


# token_map[2] is the pad class (compressed 1); raw 1 also maps to it.
UNIFORM = Tables(
    token_map=(0, 1, 1, 2, 3, 4, 5, 6),
    multipliers=((1, 3, 5, 7), (9, 11, 13, 15)),
    primes=((5,) * 24, (7,) * 24),
)

DISTINCT_PRIMES = (
    (101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157,
     163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227),
    (229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283,
     293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359, 367),
)
DISTINCT = Tables(
    token_map=(3, 1, 1, 4, 0, 5, 2, 6),
    multipliers=((1, 3, 5, 7), (9, 11, 13, 15)),
    primes=DISTINCT_PRIMES,
)


class Patterns(unittest.TestCase):
    def test_sequence_start_blocks_lookback(self):
        # history empty, raw 0 -> compressed 0.  Columns: 2-gram, 3-gram, 4-gram
        # x heads 0..7.  layer 0 pad=1: 2-gram 0^1*3=3; 3-gram 3^(1*5)=6 -> 6%5=1;
        # 4-gram 6^(1*7)=1 -> 1%5=1.  Offsets 5*column for uniform prime 5.
        self.assertEqual(select(UNIFORM, (), 0), (
            (3, 8, 13, 18, 23, 28, 33, 38,
             41, 46, 51, 56, 61, 66, 71, 76,
             81, 86, 91, 96, 101, 106, 111, 116),
            (4, 11, 18, 25, 32, 39, 46, 53,
             62, 69, 76, 83, 90, 97, 104, 111,
             114, 121, 128, 135, 142, 149, 156, 163),
        ))

    def test_dead_blocks_every_spanning_ngram(self):
        # history (5, DEAD, 2), current compressed 0.  The 2-gram (2, 0) is
        # clean; the 3-gram and 4-gram span DEAD and use pad for it and every
        # farther look-back.
        self.assertEqual(select(UNIFORM, (5, DEAD, 2), 0), (
            (1, 6, 11, 16, 21, 26, 31, 36,
             43, 48, 53, 58, 63, 68, 73, 78,
             84, 89, 94, 99, 104, 109, 114, 119),
            (1, 8, 15, 22, 29, 36, 43, 50,
             62, 69, 76, 83, 90, 97, 104, 111,
             118, 125, 132, 139, 146, 153, 160, 167),
        ))

    def test_dead_outside_longest_window_does_not_block(self):
        # history (DEAD, 5, 2, 0), current compressed 1.  DEAD sits four
        # positions back, outside the 4-gram window (5, 2, 0, 1), so nothing is
        # blocked.
        self.assertEqual(select(UNIFORM, (DEAD, 5, 2, 0), 1), (
            (1, 6, 11, 16, 21, 26, 31, 36,
             41, 46, 51, 56, 61, 66, 71, 76,
             80, 85, 90, 95, 100, 105, 110, 115),
            (2, 9, 16, 23, 30, 37, 44, 51,
             61, 68, 75, 82, 89, 96, 103, 110,
             116, 123, 130, 137, 144, 151, 158, 165),
        ))

    def test_inactive_token_is_dead(self):
        # Every look-back, including the current token, becomes pad.  All-pad
        # 2-gram is 1^3=2; 3-gram 2^5=7; 4-gram 7^7=0 in layer 0.
        self.assertEqual(select(UNIFORM, (), 0, active=False), (
            (2, 7, 12, 17, 22, 27, 32, 37,
             42, 47, 52, 57, 62, 67, 72, 77,
             80, 85, 90, 95, 100, 105, 110, 115),
            (2, 9, 16, 23, 30, 37, 44, 51,
             57, 64, 71, 78, 85, 92, 99, 106,
             112, 119, 126, 133, 140, 147, 154, 161),
        ))

    def test_distinct_primes_and_offsets(self):
        # history (4, 0), current raw 6 -> compressed 2.  layer 0: 2-gram
        # rolling 2 -> 2%101+0, 2%103+101, ...; 3-gram 2^(4*5)=22; 4-gram
        # 22^(1*7)=17 after the start-of-sequence pad.
        self.assertEqual(select(DISTINCT, (4, 0), 6), (
            (2, 103, 206, 313, 422, 535, 662, 793,
             950, 1089, 1238, 1389, 1546, 1709, 1876, 2049,
             2223, 2404, 2595, 2788, 2985, 3184, 3395, 3618),
            (18, 247, 480, 719, 960, 1211, 1468, 1731,
             2020, 2291, 2568, 2849, 3132, 3425, 3732, 4043,
             4359, 4676, 5007, 5344, 5691, 6040, 6393, 6752),
        ))

    def test_distinct_primes_with_dead(self):
        # history (4, DEAD, 0), current raw 3 -> compressed 4.
        self.assertEqual(select(DISTINCT, (4, DEAD, 0), 3), (
            (4, 105, 208, 315, 424, 537, 664, 795,
             929, 1068, 1217, 1368, 1525, 1688, 1855, 2028,
             2212, 2393, 2584, 2777, 2974, 3173, 3384, 3607),
            (36, 265, 498, 737, 978, 1229, 1486, 1749,
             2023, 2294, 2571, 2852, 3135, 3428, 3735, 4046,
             4356, 4673, 5004, 5341, 5688, 6037, 6390, 6749),
        ))


class Mapping(unittest.TestCase):
    def test_pad_class_is_the_compressed_pad(self):
        self.assertEqual(UNIFORM.pad_id, 1)
        self.assertEqual(DISTINCT.pad_id, 1)
        self.assertEqual(compress(UNIFORM, 2), 1)
        self.assertEqual(select(UNIFORM, (), 1), select(UNIFORM, (), 2))

    def test_history_is_not_mutated(self):
        history = [4, 0]
        select(DISTINCT, history, 6)
        self.assertEqual(history, [4, 0])


class State(unittest.TestCase):
    def test_step_matches_select_and_advances_history(self):
        state = LookupState(DISTINCT)
        sequence = [(7, True), (3, True), (2, False), (1, True)]
        for token_id, active in sequence:
            expected = select(DISTINCT, state.history, token_id, active)
            self.assertEqual(state.step(token_id, active), expected)
        self.assertEqual(state.history, (6, 4, DEAD, 1))

    def test_reset(self):
        state = LookupState(UNIFORM)
        state.step(3)
        state.reset()
        self.assertEqual(state.history, ())
        self.assertEqual(state.step(0), select(UNIFORM, (), 0))


if __name__ == "__main__":
    unittest.main()
