#!/usr/bin/env python3
"""P0079 offline generator for the Engram selection tables.

Produces the three tables of docs/MODEL.md §2.6 -- compressed token map, hash
multipliers and bucket primes -- as the little-endian artifact below.  The
tokenizer is only needed here; the engine and ref/engram_lookup.py consume the
binary and never depend on `tokenizers`.

    b"DFENGR01"
    u64 token_count, u64 compressed_vocab, u64 pad_token_id
    u64 token_map[token_count]
    u64 multipliers[2][4]          # [layer][lookback]
    u64 primes[2][24]              # [layer][(ngram - 2) * 8 + head]

Offsets are prefix sums of the primes and are computed at runtime.  Layer ids
[1, 14] and the 8-head / 4-gram layout are model facts from
third_party/reference/inference/config.json.

Usage:
    python3 tools/gen_engram_tables.py \
        --tokenizer third_party/reference/tokenizer.json \
        --config third_party/reference/inference/config.json \
        --output build/engram_tables.bin

The manifest defaults to the output path with a .json suffix.
"""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
from array import array
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ref.engram_lookup import MAX_NGRAM_SIZE, N_HEADS, Tables

MAGIC = b"DFENGR01"
GENERATOR_VERSION = "P0079.1"

LAYER_IDS = (1, 14)
HEAD_DIM = 256
ENGRAM_VOCAB_SIZE = 16_000_000
PAD_TOKEN_ID = 2
COMPRESSED_VOCAB_SIZE = 99_092
NUM_EMBEDDINGS = (384_006_168, 384_016_682)

HEADER_BYTES = 8 + 3 * 8
N_COLUMNS = (MAX_NGRAM_SIZE - 1) * N_HEADS


class GenerationError(Exception):
    """Generator input or consistency failure, with a stable category."""

    def __init__(self, code, detail):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, str(detail)


def _is_prime(value: int) -> bool:
    """Deterministic Miller-Rabin for 64-bit integers (matches sympy.isprime on this range)."""
    if value < 2:
        return False
    for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if value % prime == 0:
            return value == prime
    odd = value - 1
    shifts = 0
    while odd % 2 == 0:
        odd //= 2
        shifts += 1
    for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if base % value == 0:
            continue
        witness = pow(base % value, odd, value)
        if witness in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            witness = witness * witness % value
            if witness == value - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen_primes: set) -> int:
    """Smallest prime above ``start`` not handed out yet; same rule as inference/engram.py."""
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def select_primes(layer_ids=LAYER_IDS, max_ngram_size=MAX_NGRAM_SIZE,
                  n_heads=N_HEADS, vocab_size=ENGRAM_VOCAB_SIZE):
    """Bucket primes per layer, n-gram size and head; globally unique across layers."""
    primes, seen = [], set()
    for _ in layer_ids:
        per_ngram = []
        for _ in range(max_ngram_size - 1):
            sizes, current = [], vocab_size - 1
            for _ in range(n_heads):
                current = find_next_prime(current, seen)
                seen.add(current)
                sizes.append(current)
            per_ngram.append(tuple(sizes))
        primes.append(tuple(prime for sizes in per_ngram for prime in sizes))
    return tuple(primes)


def hash_multipliers(layer_ids=LAYER_IDS, max_ngram_size=MAX_NGRAM_SIZE,
                     compressed_vocab=COMPRESSED_VOCAB_SIZE):
    """Odd multipliers from default_rng(10007 * layer), bounded against int64 overflow."""
    import numpy as np

    bound = max(1, (int(np.iinfo(np.int64).max) // compressed_vocab) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(low=0, high=bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append(tuple(int(value) * 2 + 1 for value in values))
    return tuple(rows)


def _tokenizer_parts(tokenizer):
    """Raw Rust tokenizer and token count for both tokenizers.Tokenizer and HF wrappers."""
    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    if hasattr(tokenizer, "__len__"):
        count = len(tokenizer)
    else:
        count = tokenizer.get_vocab_size(with_added_tokens=True)
    return backend, count


def build_compressed_token_map(tokenizer):
    """Collapse tokens that normalize alike; key partial-byte tokens by their raw form."""
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])

    backend, count = _tokenizer_parts(tokenizer)
    key_to_new: dict[str, int] = {}
    lookup = [0] * count
    for token_id in range(count):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def build_tables(tokenizer, layer_ids=LAYER_IDS, max_ngram_size=MAX_NGRAM_SIZE,
                 n_heads=N_HEADS, vocab_size=ENGRAM_VOCAB_SIZE, pad_token_id=PAD_TOKEN_ID):
    """All three tables for the fixed model layout."""
    if tuple(layer_ids) != LAYER_IDS:
        raise GenerationError("layers", f"{tuple(layer_ids)} != model {LAYER_IDS}")
    if (max_ngram_size, n_heads) != (MAX_NGRAM_SIZE, N_HEADS):
        raise GenerationError("layout", f"unsupported {max_ngram_size}-gram x {n_heads} heads")
    token_map, compressed_vocab = build_compressed_token_map(tokenizer)
    return Tables(
        token_map=tuple(token_map),
        multipliers=hash_multipliers(layer_ids, max_ngram_size, compressed_vocab),
        primes=select_primes(layer_ids, max_ngram_size, n_heads, vocab_size),
        pad_token_id=pad_token_id,
    )


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        handle.write(payload)
        handle.close()
        os.replace(handle.name, path)
    except BaseException:
        handle.close()
        Path(handle.name).unlink(missing_ok=True)
        raise


def write_tables(path, tables: Tables) -> str:
    """Serialize the artifact and return its SHA-256."""
    values = array("Q")
    values.extend(tables.token_map)
    for layer in tables.multipliers:
        values.extend(layer)
    for layer in tables.primes:
        values.extend(layer)
    if sys.byteorder != "little":
        values.byteswap()
    body = struct.pack("<QQQ", len(tables.token_map),
                       max(tables.token_map) + 1 if tables.token_map else 0,
                       tables.pad_token_id) + values.tobytes()
    payload = MAGIC + body
    _atomic_write(Path(path), payload)
    return hashlib.sha256(payload).hexdigest()


def read_tables(path) -> Tables:
    """Load an artifact written by ``write_tables``; shape is the fixed model layout."""
    data = Path(path).read_bytes()
    if data[:8] != MAGIC:
        raise GenerationError("magic", f"{path}: not a {MAGIC.decode()} artifact")
    if len(data) < HEADER_BYTES:
        raise GenerationError("size", f"{path}: truncated header")
    token_count, compressed_vocab, pad_token_id = struct.unpack_from("<QQQ", data, 8)
    per_layer = MAX_NGRAM_SIZE + N_COLUMNS
    expected = HEADER_BYTES + (token_count + len(LAYER_IDS) * per_layer) * 8
    if len(data) != expected:
        raise GenerationError("size", f"{path}: {len(data)} bytes, expected {expected}")
    values = array("Q")
    values.frombytes(data[HEADER_BYTES:])
    if sys.byteorder != "little":
        values.byteswap()
    if len(values) != token_count + len(LAYER_IDS) * per_layer:
        raise GenerationError("size", f"{path}: value count mismatch")
    token_map = tuple(values[:token_count])
    if token_map and max(token_map) + 1 != compressed_vocab:
        raise GenerationError("compressed", f"{path}: header says {compressed_vocab}")
    if not 0 <= pad_token_id < token_count:
        raise GenerationError("pad", f"{path}: pad token {pad_token_id} out of range")
    multipliers = tuple(tuple(values[token_count + layer * MAX_NGRAM_SIZE:
                                     token_count + (layer + 1) * MAX_NGRAM_SIZE])
                        for layer in range(len(LAYER_IDS)))
    base = token_count + len(LAYER_IDS) * MAX_NGRAM_SIZE
    primes = tuple(tuple(values[base + layer * N_COLUMNS:base + (layer + 1) * N_COLUMNS])
                   for layer in range(len(LAYER_IDS)))
    return Tables(token_map=token_map, multipliers=multipliers, primes=primes,
                  pad_token_id=pad_token_id)


def _repo_state() -> dict:
    version = (ROOT / "VERSION").read_text().strip()
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                             capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, check=True,
                                    capture_output=True, text=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        sha, dirty = None, None
    label = version + ("+dirty" if dirty else "")
    return {"version": label, "git_sha": sha, "dirty": dirty}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path) -> dict:
    return json.loads(Path(path).read_text())


def _params(config: dict) -> dict:
    pad = config.get("engram_pad_id", config.get("engram_pad_token_id", PAD_TOKEN_ID))
    return {
        "layer_ids": tuple(config.get("engram_layer_ids", LAYER_IDS)),
        "max_ngram_size": config.get("engram_max_ngram_size", MAX_NGRAM_SIZE),
        "n_heads": config.get("engram_n_heads", N_HEADS),
        "head_dim": config.get("engram_head_dim", HEAD_DIM),
        "vocab_size": config.get("engram_vocab_size", ENGRAM_VOCAB_SIZE),
        "pad_token_id": pad,
    }


def _validate(tables: Tables, config: dict, params: dict) -> dict:
    token_count = len(tables.token_map)
    compressed = tables.compressed_vocab_size
    rows = [sum(layer) for layer in tables.primes]
    reported = {"token_count": token_count, "compressed_vocab": compressed,
                "pad_id": tables.pad_id, "rows": rows}
    if token_count != 129_280:
        raise GenerationError("token_count", f"{token_count} != model 129280")
    if params["head_dim"] != HEAD_DIM:
        raise GenerationError("layout", f"head_dim {params['head_dim']} != model {HEAD_DIM}")
    if "vocab_size" in config and token_count != config["vocab_size"]:
        raise GenerationError("token_count", f"{token_count} != config {config['vocab_size']}")
    if "engram_compressed_vocab_size" in config and compressed != config["engram_compressed_vocab_size"]:
        raise GenerationError("compressed", f"{compressed} != config {config['engram_compressed_vocab_size']}")
    if "engram_num_embeddings" in config and rows != list(config["engram_num_embeddings"]):
        raise GenerationError("rows", f"{rows} != config {config['engram_num_embeddings']}")
    if rows != list(NUM_EMBEDDINGS):
        raise GenerationError("rows", f"{rows} != model {list(NUM_EMBEDDINGS)}")
    if compressed != COMPRESSED_VOCAB_SIZE:
        raise GenerationError("compressed", f"{compressed} != model {COMPRESSED_VOCAB_SIZE}")
    if params["pad_token_id"] != PAD_TOKEN_ID:
        raise GenerationError("pad", f"pad token {params['pad_token_id']} != model {PAD_TOKEN_ID}")
    return reported


def generate(tokenizer_path, output, config_path, manifest_path=None) -> dict:
    """Build, validate, write the artifact and its manifest; returns the manifest."""
    from tokenizers import Tokenizer

    config = load_config(config_path)
    params = _params(config)
    started = time.monotonic()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tables = build_tables(tokenizer, layer_ids=params["layer_ids"],
                          max_ngram_size=params["max_ngram_size"],
                          n_heads=params["n_heads"], vocab_size=params["vocab_size"],
                          pad_token_id=params["pad_token_id"])
    reported = _validate(tables, config, params)
    output = Path(output)
    binary_sha = write_tables(output, tables)
    elapsed = time.monotonic() - started

    import numpy
    import tokenizers

    manifest = {
        "format": MAGIC.decode(),
        "artifact": {"path": output.name, "bytes": output.stat().st_size, "sha256": binary_sha},
        "generator": {"tool": "tools/gen_engram_tables.py", "version": GENERATOR_VERSION,
                      "sha256": _sha256_file(Path(__file__))},
        "sources": {"tokenizer": {"path": str(tokenizer_path),
                                  "sha256": _sha256_file(tokenizer_path)},
                    "config": {"path": str(config_path),
                               "sha256": _sha256_file(config_path)}},
        "params": dict(params),
        "tables": {**reported, "prime_start": params["vocab_size"] - 1},
        "environment": {"python": sys.version.split()[0],
                        "numpy": numpy.__version__, "tokenizers": tokenizers.__version__,
                        "python_unicode": unicodedata.unidata_version},
        "repo": _repo_state(),
        "elapsed_seconds": round(elapsed, 3),
    }
    manifest_path = Path(manifest_path) if manifest_path else output.with_suffix(".json")
    _atomic_write(manifest_path,
                  (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", required=True, help="tokenizer.json")
    parser.add_argument("--config", required=True, help="inference/config.json")
    parser.add_argument("--output", required=True, help="artifact path")
    parser.add_argument("--manifest", default=None, help="default: <output>.json")
    args = parser.parse_args(argv)
    try:
        manifest = generate(args.tokenizer, args.output, args.config, args.manifest)
    except GenerationError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    target = args.manifest or str(Path(args.output).with_suffix(".json"))
    print(json.dumps({"artifact": str(args.output), "manifest": target,
                      "sha256": manifest["artifact"]["sha256"],
                      "bytes": manifest["artifact"]["bytes"],
                      "elapsed_seconds": manifest["elapsed_seconds"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
