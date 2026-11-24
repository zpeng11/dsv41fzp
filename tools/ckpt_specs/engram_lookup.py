"""P0079 real-checkpoint Engram lookup parity.

The executor takes ``tables.bin`` from ``ctx.workdir`` and reads only the rows
its public lookup selects.  Expected ids come from ``ref/engram_lookup.py``;
expected code/scale bytes are read independently from the bound checkpoint
tensors with ``os.pread``, and BF16 comes from ``ref/dequant``.  Every executor
is compared against the same expected set.

Manual entry (workdir must already contain ``engram_tables.bin`` from
``tools/gen_engram_tables.py``; this spec is never run on the synthetic small
checkpoint path because the tables are the real 202 GB sparse extents):

    python3 -m tools.ckpt_lib engram_lookup --checkpoint DIR \
        --exe build/cpu-release/tests/attn/df_engram_lookup_exec \
        --workdir DIR_WITH_ENGRAM_TABLES
"""

import hashlib
import os

from ref import dequant as ref_dequant
from ref import engram_lookup as ref_lookup
from tools import ckpt_lib as lib
from tools import gen_engram_tables as gen

NAME = "engram_lookup"
MODEL_SHAPE = (256, 384_006_168, 384_016_682)
TEST_SHAPE = MODEL_SHAPE
DEFAULT_STEPS = 5
TOKENS = (3, 9, 99095, 2, 129279)
LAYERS = (1, 14)
J, C = 256, 24
SCALE = J // 32
ARTIFACT = "engram_tables.bin"
VERSION = "engram-lookup-v1"


def layout(shape):
    j = shape[0]
    result = {}
    for layer, rows in ((1, shape[1]), (14, shape[2])):
        prefix = f"layers.{layer}.engram.embed"
        result[f"{prefix}.weight"] = (("F8_E4M3",), (rows, j))
        result[f"{prefix}.scale"] = (("F8_E8M0",), (rows, j // 32))
    return result


def _row(tensor, row):
    width = tensor.length // tensor.shape[0]
    handle = os.open(tensor.path, os.O_RDONLY)
    try:
        data = os.pread(handle, width, tensor.offset + row * width)
    finally:
        os.close(handle)
    if len(data) != width:
        raise lib.CheckFailure("short_read", f"{tensor.name} row {row}")
    return data


def _bf16(codes, scales):
    return ref_dequant.dequantize_engram(
        ref_dequant.Tensor(tuple(codes), (C, J)),
        ref_dequant.Tensor(tuple(scales), (C, SCALE)), output="bf16").data


def _expected(ctx, tokens):
    artifact = ctx.workdir / ARTIFACT
    try:
        tables = gen.read_tables(artifact)
    except gen.GenerationError as error:
        raise lib.CheckFailure("artifact", str(error)) from None
    if len(tables.token_map) != 129_280 or tables.pad_token_id != 2:
        raise lib.CheckFailure("artifact", "token map or pad token differs")
    state = ref_lookup.LookupState(tables)
    steps = []
    for token in tokens:
        if not 0 <= token < len(tables.token_map):
            raise lib.CheckFailure("token", f"{token} outside the artifact map")
        selected = state.step(token, True)
        layers = []
        for index, layer in enumerate(LAYERS):
            ids = tuple(selected[index])
            weight = ctx.tensors[f"layers.{layer}.engram.embed.weight"]
            scale = ctx.tensors[f"layers.{layer}.engram.embed.scale"]
            if weight.path != scale.path:
                raise lib.CheckFailure("binding", f"layer {layer} spans two shards")
            if any(not 0 <= row < weight.shape[0] for row in ids):
                raise lib.CheckFailure("row", f"layer {layer} row outside the table")
            codes = b"".join(_row(weight, row) for row in ids)
            scales = b"".join(_row(scale, row) for row in ids)
            layers.append((ids, codes, scales, _bf16(codes, scales)))
        steps.append(tuple(layers))
    return steps


def _compare(text, expected):
    lines = text.splitlines()
    if len(lines) != len(expected):
        raise lib.CheckFailure("protocol", "response line count")
    total = 0
    for index, (line, wanted) in enumerate(zip(lines, expected)):
        prefix, fields = lib.parse_fields(line)
        if prefix != f"{VERSION} step={index}":
            raise lib.CheckFailure("protocol", f"step {index} framing")
        if fields.get("position") != str(index + 1) or fields.get("token") != str(TOKENS[index]) \
                or fields.get("active") != "1":
            raise lib.CheckFailure("protocol", f"step {index} state")
        for layer_index, layer in enumerate(LAYERS):
            suffix = str(layer)
            ids, codes, scales, bf16 = wanted[layer_index]
            actual_ids = lib.parse_hex(fields[f"ids{suffix}"], 8, f"ids{suffix}")
            actual_codes = bytes(lib.parse_hex(fields[f"codes{suffix}"], 1,
                                               f"codes{suffix}"))
            actual_scales = bytes(lib.parse_hex(fields[f"scales{suffix}"], 1,
                                                f"scales{suffix}"))
            actual_bf16 = lib.parse_hex(fields[f"bf16_{suffix}"], 2,
                                        f"bf16_{suffix}")
            total += lib.compare(f"step {index}.ids{suffix}", ids, actual_ids)
            total += lib.compare(f"step {index}.codes{suffix}", tuple(codes),
                                 tuple(actual_codes))
            total += lib.compare(f"step {index}.scales{suffix}", tuple(scales),
                                 tuple(actual_scales))
            total += lib.compare(f"step {index}.bf16_{suffix}", bf16, actual_bf16)
    return total


def _arguments(ctx):
    artifact = ctx.workdir / ARTIFACT
    arguments = [str(artifact.absolute())]
    for layer in LAYERS:
        weight = ctx.tensors[f"layers.{layer}.engram.embed.weight"]
        scale = ctx.tensors[f"layers.{layer}.engram.embed.scale"]
        arguments += [weight.path, str(weight.offset), str(scale.offset)]
    return arguments


def check(ctx):
    if not 1 <= ctx.steps <= len(TOKENS):
        raise lib.CheckFailure("argument", "steps must be within 1..5")
    tokens = TOKENS[:ctx.steps]
    expected = _expected(ctx, tokens)
    stdin = "".join(f"{token} 1\n" for token in tokens)
    arguments = _arguments(ctx)
    total = 0
    for index, exe in enumerate(ctx.exes):
        text = lib.execute(exe, arguments, stdin=stdin)
        (ctx.workdir / f"response-{index}.txt").write_text(text)
        total += _compare(text, expected)
    ctx.coverage = {
        "tokens": list(tokens),
        "layers": list(LAYERS),
        "columns": C,
        "row_payload_bytes": len(tokens) * len(LAYERS) * C * (J + SCALE),
        "tables_sha256": hashlib.sha256(
            (ctx.workdir / ARTIFACT).read_bytes()).hexdigest(),
    }
    return total
