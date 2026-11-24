#!/usr/bin/env python3
"""P0079 Engram table generator acceptance.

The default run is dependency-free: artifact layout/round-trip and the prime
layout rule.  ``--official`` additionally builds the real three tables once,
compares them with functions ast-extracted from the read-only official
``engram.py`` (real numpy, minimal torch adapter, no mirror import), checks row
selection against an independent numpy transcription of the official forward
rule, and records hashes/timings to ``--evidence``.

Run:
    python3 tests/tools/test_engram_tables.py
    scratch/p0079-draft/table-env/bin/python tests/tools/test_engram_tables.py \
        --official --output scratch/p0079-validation/engram_tables.bin \
        --evidence scratch/p0079-validation/tables-official.json
"""

import argparse
import ast
import dataclasses
import hashlib
import json
import struct
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ref.engram_lookup import DEAD, LookupState, Tables  # noqa: E402
from tools import gen_engram_tables as gen  # noqa: E402

OFFICIAL_SOURCE = ROOT / "third_party" / "reference" / "inference" / "engram.py"
TOKENIZER = ROOT / "third_party" / "reference" / "tokenizer.json"
CONFIG = ROOT / "third_party" / "reference" / "inference" / "config.json"

# select_primes((1, 14), 4, 8, 100): first unused primes above 99, 24 per layer.
SMALL_PRIMES = (
    (101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179,
     181, 191, 193, 197, 199, 211, 223, 227),
    (229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313,
     317, 331, 337, 347, 349, 353, 359, 367),
)

# select_primes(gen.LAYER_IDS, 4, 8, 16_000_000); the sums are the two table sizes.
MODEL_PRIMES = (
    (16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
     16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
     16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463),
    (16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
     16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
     16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889),
)

# numpy default_rng(10007 * layer) with compressed vocab 99092.
EXPECTED_MULTIPLIERS = (
    (76632096046245, 4839876093313, 35959672319349, 73987337458391),
    (67716810739261, 51510806800915, 30921347202721, 82619226485591),
)

FIXTURE = Tables(
    token_map=(0, 1, 1, 2, 3, 4, 5, 6),
    multipliers=((1, 3, 5, 7), (9, 11, 13, 15)),
    primes=((5,) * 24, (7,) * 24),
)


def _trial_prime(value: int) -> bool:
    if value < 2:
        return False
    divisor = 2
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 1
    return True


class PrimeLayout(unittest.TestCase):
    def test_small_layout(self):
        self.assertEqual(gen.select_primes((1, 14), 4, 8, 100), SMALL_PRIMES)

    def test_model_layout(self):
        primes = gen.select_primes()
        self.assertEqual(primes, MODEL_PRIMES)
        self.assertEqual(tuple(sum(layer) for layer in primes), gen.NUM_EMBEDDINGS)

    def test_primes_are_disjoint_and_ordered(self):
        flat = [prime for layer in gen.select_primes() for prime in layer]
        self.assertEqual(len(flat), 48)
        self.assertEqual(len(set(flat)), 48)
        self.assertEqual(flat, sorted(flat))
        self.assertTrue(all(_trial_prime(prime) for prime in flat))
        self.assertGreater(flat[0], gen.ENGRAM_VOCAB_SIZE - 1)


class BinaryArtifact(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "engram_tables.bin"

    def tearDown(self):
        self.directory.cleanup()

    def test_roundtrip_and_header(self):
        digest = gen.write_tables(self.path, FIXTURE)
        payload = self.path.read_bytes()
        self.assertEqual(payload[:8], b"DFENGR01")
        self.assertEqual(len(payload), 32 + (len(FIXTURE.token_map) + 8 + 48) * 8)
        self.assertEqual(struct.unpack_from("<QQQ", payload, 8), (8, 7, 2))
        self.assertEqual(digest, hashlib.sha256(payload).hexdigest())
        self.assertEqual(gen.read_tables(self.path), FIXTURE)

    def test_little_endian_token_map(self):
        tables = Tables(token_map=(0x0102030405060708,),
                        multipliers=FIXTURE.multipliers, primes=FIXTURE.primes,
                        pad_token_id=0)
        gen.write_tables(self.path, tables)
        payload = self.path.read_bytes()
        self.assertEqual(payload[32:40], b"\x08\x07\x06\x05\x04\x03\x02\x01")
        self.assertEqual(gen.read_tables(self.path), tables)

    def test_rejects_bad_magic_and_size(self):
        self.path.write_bytes(b"nope" + bytes(128))
        with self.assertRaises(gen.GenerationError):
            gen.read_tables(self.path)
        gen.write_tables(self.path, FIXTURE)
        self.path.write_bytes(self.path.read_bytes()[:-8])
        with self.assertRaises(gen.GenerationError):
            gen.read_tables(self.path)


def _official_namespace():
    """Execute the official pure functions in isolation; numpy plus identity torch adapters."""
    import numpy

    tree = ast.parse(OFFICIAL_SOURCE.read_text())
    wanted = {"find_next_prime", "build_compressed_token_map", "compute_hash_multipliers", "EngramLayout"}
    body = [node for node in tree.body
            if getattr(node, "name", None) in wanted
            and isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    module = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "np": numpy,
        "torch": types.SimpleNamespace(tensor=numpy.asarray,
                                       stack=lambda rows: numpy.stack([numpy.asarray(row) for row in rows]),
                                       Tensor=numpy.ndarray),
        "isprime": _trial_prime,
        "dataclass": dataclasses.dataclass,
    }
    exec(compile(module, str(OFFICIAL_SOURCE), "exec"), namespace)
    return namespace


class _TokenizersView:
    """The ``len`` + ``backend_tokenizer`` surface the official builder expects."""

    def __init__(self, tokenizer):
        self.backend_tokenizer = tokenizer

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


def _vector_rows(tables, tokens, active):
    """Independent numpy transcription of official NgramHashState.forward."""
    import numpy

    cache = numpy.array([tables.token_map[token] if live else DEAD
                         for token, live in zip(tokens, active)], dtype=numpy.int64)
    pad = tables.pad_id
    positions = numpy.arange(len(tokens))
    blocked = numpy.zeros(len(tokens), dtype=bool)
    shifted = []
    for shift in range(4):
        source = cache[numpy.maximum(positions - shift, 0)]
        blocked = blocked | (positions < shift) | (source == DEAD)
        shifted.append(numpy.where(blocked, pad, source))
    values = numpy.stack(shifted, axis=-1)
    multipliers = numpy.array(tables.multipliers, dtype=numpy.int64)
    flat_primes = numpy.array(tables.primes, dtype=numpy.int64)
    grouped_primes = flat_primes.reshape(flat_primes.shape[0], 3, 8)
    offsets = numpy.cumsum(
        numpy.concatenate([numpy.zeros((flat_primes.shape[0], 1), dtype=numpy.int64),
                           flat_primes], axis=1),
        axis=1)[:, :24]
    products = values[:, None, :] * multipliers[None, :, :]
    rolling = products[..., 0]
    hashes = []
    for step in range(1, 4):
        rolling = rolling ^ products[..., step]
        hashes.append(rolling[..., None] % grouped_primes[None, :, step - 1, :])
    return (numpy.concatenate(hashes, axis=-1) + offsets[None]).tolist()


class Official(unittest.TestCase):
    args = None
    checks = {}

    @classmethod
    def setUpClass(cls):
        import numpy
        import tokenizers
        from tokenizers import Tokenizer

        cls.started = time.monotonic()
        cls.workdir = tempfile.TemporaryDirectory(prefix="p0079-engram-")
        cls.output = (Path(cls.args.output) if cls.args.output
                      else Path(cls.workdir.name) / "engram_tables.bin")
        cls.manifest = gen.generate(cls.args.tokenizer, cls.output, cls.args.config)
        cls.tables = gen.read_tables(cls.output)

        cls.config = json.loads(Path(cls.args.config).read_text())
        cls.tokenizer = Tokenizer.from_file(str(cls.args.tokenizer))
        namespace = _official_namespace()
        official_map, official_vocab = namespace["build_compressed_token_map"](
            _TokenizersView(cls.tokenizer))
        cls.official_map = official_map
        cls.official_vocab = official_vocab
        cls.official_multipliers = namespace["compute_hash_multipliers"](
            (1, 14), 4, official_vocab)
        cls.layout = namespace["EngramLayout"].from_args(types.SimpleNamespace(
            engram_layer_ids=tuple(cls.config["engram_layer_ids"]),
            engram_max_ngram_size=cls.config["engram_max_ngram_size"],
            engram_n_heads=cls.config["engram_n_heads"],
            engram_vocab_size=cls.config["engram_vocab_size"],
            engram_num_embeddings=cls.config["engram_num_embeddings"],
            engram_head_dim=cls.config["engram_head_dim"]))
        cls.versions = {"python": sys.version.split()[0], "numpy": numpy.__version__,
                        "tokenizers": tokenizers.__version__}

    @classmethod
    def tearDownClass(cls):
        if cls.args.evidence:
            payload = cls.output.read_bytes()
            checks = dict(cls.checks)
            evidence = {
                "artifact": {"path": str(cls.output), "bytes": len(payload),
                             "sha256": hashlib.sha256(payload).hexdigest()},
                "manifest": str(cls.output.with_suffix(".json")),
                "repo": gen._repo_state(),
                "sources": {
                    "generator_sha256": gen._sha256_file(Path(gen.__file__)),
                    "tokenizer_sha256": gen._sha256_file(Path(cls.args.tokenizer)),
                    "config_sha256": gen._sha256_file(Path(cls.args.config)),
                    "official_module": str(OFFICIAL_SOURCE),
                    "official_module_sha256": gen._sha256_file(OFFICIAL_SOURCE),
                },
                "environment": cls.versions,
                "checks": checks,
                "pass": set(checks) == {"token_map", "multipliers", "primes_and_rows",
                                        "artifact", "forward_rows"},
                "timing_seconds": {"generate": cls.manifest["elapsed_seconds"],
                                   "official_total": round(time.monotonic() - cls.started, 3)},
            }
            Path(cls.args.evidence).parent.mkdir(parents=True, exist_ok=True)
            Path(cls.args.evidence).write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        cls.workdir.cleanup()

    def test_compressed_token_map(self):
        self.assertEqual(self.official_vocab, self.tables.compressed_vocab_size)
        self.assertEqual(self.official_vocab, self.config["engram_compressed_vocab_size"])
        self.assertEqual(self.official_map, list(self.tables.token_map))
        self.assertEqual(self.tables.pad_id,
                         self.official_map[self.config.get("engram_pad_id", 2)])
        self.__class__.checks["token_map"] = True

    def test_multipliers(self):
        official = tuple(tuple(int(value) for value in row)
                         for row in self.official_multipliers)
        self.assertEqual(official, EXPECTED_MULTIPLIERS)
        self.assertEqual(self.tables.multipliers, EXPECTED_MULTIPLIERS)
        self.__class__.checks["multipliers"] = True

    def test_primes_and_rows(self):
        official = tuple(tuple(prime for sizes in layer for prime in sizes)
                         for layer in self.layout.primes)
        self.assertEqual(self.tables.primes, official)
        rows = tuple(sum(layer) for layer in self.tables.primes)
        self.assertEqual(rows, tuple(self.layout.num_embeddings))
        self.assertEqual(rows, gen.NUM_EMBEDDINGS)
        self.__class__.checks["primes_and_rows"] = True

    def test_artifact_and_manifest(self):
        payload = self.output.read_bytes()
        self.assertEqual(len(payload), 32 + (129_280 + 8 + 48) * 8)
        self.assertEqual(self.manifest["artifact"]["sha256"],
                         hashlib.sha256(payload).hexdigest())
        self.assertEqual(self.manifest["tables"]["token_count"], 129_280)
        self.assertEqual(self.manifest["tables"]["compressed_vocab"], 99_092)
        self.assertEqual(self.manifest["environment"]["numpy"], self.versions["numpy"])
        self.assertEqual(self.manifest["environment"]["tokenizers"], self.versions["tokenizers"])
        self.assertEqual(self.manifest["sources"]["tokenizer"]["sha256"],
                         gen._sha256_file(Path(self.args.tokenizer)))
        self.__class__.checks["artifact"] = True

    def test_forward_rows_match_reference(self):
        sequences = [
            ([5, 2, 100, 7, 9], [True] * 5),
            ([5, 2, 100, 7, 9], [True, True, False, True, True]),
            ([129_279, 0, 2, 63, 64, 65, 66, 67], [True] * 8),
        ]
        for tokens, active in sequences:
            state = LookupState(self.tables)
            ours = [[list(layer) for layer in state.step(token, live)]
                    for token, live in zip(tokens, active)]
            self.assertEqual(ours, _vector_rows(self.tables, tokens, active))
        self.__class__.checks["forward_rows"] = True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--official", action="store_true",
                        help="run the real three-table and official-rule comparison")
    parser.add_argument("--tokenizer", default=str(TOKENIZER))
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--output", default=None, help="artifact path (default: temp dir)")
    parser.add_argument("--evidence", default=None, help="write the run report JSON here")
    args, _ = parser.parse_known_args(argv)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in (PrimeLayout, BinaryArtifact):
        suite.addTests(loader.loadTestsFromTestCase(case))
    if args.official:
        Official.args = args
        suite.addTests(loader.loadTestsFromTestCase(Official))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
