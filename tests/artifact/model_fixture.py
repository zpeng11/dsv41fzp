#!/usr/bin/env python3
"""P0080 synthetic artifact fixture for the small model.

The checkpoint is real safetensors: one ordinary shard plus one sparse shard per
Engram table. Engram row counts and C/J stay at the model values, so the public
Engram lookup needs no slicing; only rows reachable through the three token
classes are written. The selection artifact keeps the official
multipliers and primes, making its header and row sums model exact.

P0083 adds a character tokenizer whose pieces spell ``PROMPT_TEXT`` so the text
entry can drive the same fixture without a real vocabulary.

The fixture is created here, in tests/artifact; tools only consume the
checkpoint directory and ``workdir/engram_tables.bin``.
"""

import itertools
import json
import os
import random
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "tools", ROOT / "tests" / "quant",
               ROOT / "tests" / "core", ROOT / "tests" / "attn",
               ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ckpt_synth  # noqa: E402
from ref.engram_lookup import LookupState, Tables  # noqa: E402
from tools import ckpt_lib, gen_engram_tables as gen  # noqa: E402
from tools.ckpt_specs import model_runner  # noqa: E402

TEST_SHAPE = (32, 32, 2, 64, 2, 32, 2, 64, 32, 8, 24, 256, 32)
DECODER_SHAPE = TEST_SHAPE[:10]
# P0083: two prompt tokens, then two greedy feedback steps. Selection depends
# only on compressed ids (the served classes below), so frozen rows cover every
# four-step history.
PROMPT_TOKENS = (3, 2)
PROMPT_TEXT = "AB"
GENERATE = 2
STEPS = len(PROMPT_TOKENS) + GENERATE
ENGRAM_LAYERS = (1, 14)
ENGRAM_ROWS = {1: 384_006_168, 14: 384_016_682}
C, J = TEST_SHAPE[10], TEST_SHAPE[11]
SCALE = J // 32
VOCABULARY = TEST_SHAPE[12]
# docs/MODEL.md §2.6: bucket layout is a model fact; row sums equal the tables.
MODEL_PRIMES = (
    (16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133,
     16000183, 16000189, 16000207, 16000211, 16000253, 16000277, 16000289,
     16000307, 16000321, 16000339, 16000381, 16000393, 16000399, 16000403,
     16000409, 16000447, 16000463),
    (16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609,
     16000627, 16000667, 16000669, 16000693, 16000697, 16000711, 16000729,
     16000759, 16000769, 16000781, 16000799, 16000813, 16000819, 16000841,
     16000877, 16000879, 16000889),
)
MULTIPLIERS = (
    (76632096046245, 4839876093313, 35959672319349, 73987337458391),
    (67716810739261, 51510806800915, 30921347202721, 82619226485591),
)
TOKEN_CLASSES = (2, 3, 0)
SPARSE_BYTES = 1 << 28
INDEX = "model.safetensors.index.json"
NORMAL_SHARD = "model-00001-of-00003.safetensors"
ENGRAM_SHARD = {1: "model-00002-of-00003.safetensors",
                14: "model-00003-of-00003.safetensors"}


def layout(shape=TEST_SHAPE):
    """Use the model_runner spec layout so the fixture and the checker bind
    exactly the same names."""
    result = dict(model_runner.layout(shape))
    for layer in ENGRAM_LAYERS:
        weight = result[f"layers.{layer}.engram.embed.weight"]
        scale = result[f"layers.{layer}.engram.embed.scale"]
        if weight[1] != (ENGRAM_ROWS[layer], J):
            raise AssertionError(f"engram layer {layer} weight {weight[1]}")
        if scale[1] != (ENGRAM_ROWS[layer], SCALE):
            raise AssertionError(f"engram layer {layer} scale {scale[1]}")
    return result


def _shard(name):
    for layer in ENGRAM_LAYERS:
        if name.startswith(f"layers.{layer}.engram."):
            return ENGRAM_SHARD[layer]
    return NORMAL_SHARD


def _write_shard(path, tensors):
    ordered = sorted(tensors.items(),
                     key=lambda item: (-ckpt_lib.DTYPE_BYTES[item[1][0][0]],
                                       item[0]))
    entries, cursor, plan = {}, 0, []
    for name, (dtypes, shape) in ordered:
        dtype = dtypes[0]
        count = 1
        for extent in shape:
            count *= extent
        length = count * ckpt_lib.DTYPE_BYTES[dtype]
        entries[name] = {"dtype": dtype, "shape": list(shape),
                         "data_offsets": [cursor, cursor + length]}
        plan.append((name, dtype, count, cursor, length))
        cursor += length
    header = json.dumps(entries, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    with open(path, "wb") as out:
        out.write(struct.pack("<Q", len(header)))
        out.write(header)
        base = out.tell()
        for name, dtype, count, offset, length in plan:
            if length > SPARSE_BYTES:
                continue
            out.seek(base + offset)
            out.write(ckpt_synth._payload(name, dtype, count))
        out.truncate(base + cursor)
    return cursor


def write_checkpoint(root, tensor_layout):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    groups = {}
    for name in tensor_layout:
        groups.setdefault(_shard(name), {})[name] = tensor_layout[name]
    weight_map, total = {}, 0
    for shard_name, tensors in groups.items():
        total += _write_shard(root / shard_name, tensors)
        weight_map.update({name: shard_name for name in tensors})
    (root / INDEX).write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}))
    return root


def write_tables(path):
    token_map = [2] * 129_280
    token_map[2], token_map[3] = 0, 1
    token_map[-1] = 99_091
    tables = Tables(token_map=tuple(token_map),
                    multipliers=MULTIPLIERS, primes=MODEL_PRIMES,
                    pad_token_id=2)
    gen.write_tables(Path(path), tables)
    return tables


def _selected_rows(tables, steps):
    """Cover the three token classes and every history needed by the lookup."""
    union = (set(), set())
    for tokens in itertools.product(TOKEN_CLASSES, repeat=min(steps, 4)):
        state = LookupState(tables)
        for token in tokens:
            rows = state.step(token)
            for index in range(2):
                union[index].update(rows[index])
    return union


def _row_bytes(name, layer, row):
    rng = random.Random((layer << 40) ^ (row * 0x9E3779B1) ^
                        (0x5A5A if name == "scale" else 0))
    if name == "scale":
        return bytes(120 + rng.randrange(8) for _ in range(SCALE))
    return bytes((rng.getrandbits(1) << 7) | (rng.randint(1, 6) << 3) |
                 rng.getrandbits(3) for _ in range(J))


def _pwrite(path, offset, payload):
    handle = os.open(path, os.O_WRONLY)
    try:
        if os.pwrite(handle, payload, offset) != len(payload):
            raise OSError("short Engram fixture write")
    finally:
        os.close(handle)


def write_selected_rows(checkpoint, tensor_layout, tables, steps=8):
    tensors = ckpt_lib.bind(checkpoint, tensor_layout)
    union = _selected_rows(tables, steps)
    for index, layer in enumerate(ENGRAM_LAYERS):
        weight = tensors[f"layers.{layer}.engram.embed.weight"]
        scale = tensors[f"layers.{layer}.engram.embed.scale"]
        for row in sorted(union[index]):
            _pwrite(weight.path, weight.offset + row * J,
                    _row_bytes("weight", layer, row))
            _pwrite(scale.path, scale.offset + row * SCALE,
                    _row_bytes("scale", layer, row))


def prepare(workdir, shape=TEST_SHAPE, steps=8):
    """Create checkpoint, selection artifact and the selected Engram rows."""
    workdir = Path(workdir)
    tensor_layout = layout(shape)
    checkpoint = write_checkpoint(workdir / "ckpt", tensor_layout)
    tables = write_tables(workdir / "engram_tables.bin")
    write_selected_rows(checkpoint, tensor_layout, tables, steps)
    return {"checkpoint": checkpoint, "tables": workdir / "engram_tables.bin",
            "layout": tensor_layout}


def write_tokenizer(path):
    """Character-level tokenizer mapping PROMPT_TEXT to PROMPT_TOKENS.

    Ids 0..31 all carry a piece, so every greedy token produced by the test
    shape decodes; the text entry only needs encode/decode over that vocabulary.
    ``token_text`` spells the same pieces independently of the tokenizer.
    """
    import tokenizers
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    if tokenizers.__version__ != "0.22.1":
        raise RuntimeError("the artifact text consumer requires tokenizers==0.22.1")
    pieces = {token: piece for piece, token in zip(PROMPT_TEXT, PROMPT_TOKENS)}
    vocab = {pieces.get(index, f"T{index}"): index
             for index in range(VOCABULARY)}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tokenizer.decoder = decoders.Fuse()
    tokenizer.save(str(path))
    return Path(path)


def probe_bytes(checkpoint, tensor_layout, name="embed.weight", length=16):
    tensor = ckpt_lib.bind(checkpoint, tensor_layout)[name]
    handle = os.open(tensor.path, os.O_RDONLY)
    try:
        return os.pread(handle, length, tensor.offset)
    finally:
        os.close(handle)


def copy_index(source, destination, mutate):
    """Copy the index and hard-link every shard as a loader-error variant."""
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    index = json.loads((source / INDEX).read_text())
    mutate(index["weight_map"])
    (destination / INDEX).write_text(json.dumps(index))
    for shard in set(index["weight_map"].values()):
        if not (destination / shard).exists():
            os.link(source / shard, destination / shard)
    return destination


def token_text(ids):
    """Expected decode from the fixture pieces, independent of the tokenizer."""
    pieces = {token: piece for piece, token in zip(PROMPT_TEXT, PROMPT_TOKENS)}
    return "".join(pieces.get(index, f"T{index}") for index in ids)


__all__ = (
    "C", "TOKEN_CLASSES", "DECODER_SHAPE", "ENGRAM_LAYERS", "ENGRAM_ROWS",
    "GENERATE", "J", "PROMPT_TEXT", "PROMPT_TOKENS", "SCALE", "STEPS",
    "TEST_SHAPE", "VOCABULARY", "copy_index", "layout", "prepare",
    "probe_bytes", "token_text", "write_checkpoint", "write_tables",
    "write_tokenizer",
)
