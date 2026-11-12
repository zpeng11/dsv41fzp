#!/usr/bin/env python3
"""P0057 layer.20 ratio-1 main-KV / index-K checkpoint fixture.

Only the four BF16 weights owned by [docs/ATTENTION.md section 7.2] are written: the Compressor
``wkv``/``norm`` and the Indexer ``wk``/``k_norm``.  The synthetic safetensors
shards, config pair, raw offsets and the accepted artificial BF16 token recipe
are reused from ``ckpt_reindex_fixture``; no query, history, wgate or main
attention material is constructed.

Expectations are one fresh call of ``ref/ratio1_kv.py`` per position, followed
by the accepted ``ref/dequant.py`` reconstruction.  Nothing here imports the
tool under test; the child process in the test loads its source only.
"""

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import ckpt_reindex_fixture as support  # noqa: E402
from ref import dequant as ref_dequant  # noqa: E402
from ref import ratio1_kv as ref_ratio1  # noqa: E402

PLAN = "P0057"
PROTOCOL = "ratio1-kv-ckpt-v1"
LAYER = 20
MODEL_SHAPE = (5120, 512, 128)
SHAPE = (32, 96, 64)
ALT_SHAPE = (32, 128, 96)
SMALL_SHAPES = (SHAPE, ALT_SHAPE)
STEPS = 5
MIN_STEPS, MAX_STEPS = 1, 63

WKV = "layers.20.attn.compressor.wkv.weight"
NORM = "layers.20.attn.compressor.norm.weight"
WK = "layers.20.attn.indexer.wk.weight"
KNORM = "layers.20.attn.indexer.k_norm.weight"
TENSOR_ORDER = (WKV, NORM, WK, KNORM)
SHORT = {WKV: "wkv", NORM: "norm", WK: "wk", KNORM: "knorm"}
SHORT_ORDER = tuple(SHORT[name] for name in TENSOR_ORDER)
STORAGE = {name: "BF16" for name in TENSOR_ORDER}
WIRE = {"BF16": "bf16"}

FORMAL_FIELDS = ("main_packed", "main_scales", "index_packed", "index_scales")
TRACE_FIELDS = ("latent_bf16", "main_rotated_bf16", "index_projected_bf16",
                "index_normalized_bf16", "index_rotated_bf16")
RECONSTRUCTED_FIELDS = ("main_reconstructed_bf16", "index_reconstructed_bf16")
FIELD_WIDTH = {"main_packed": 1, "main_scales": 1, "index_packed": 1,
               "index_scales": 1, "latent_bf16": 2, "main_rotated_bf16": 2,
               "index_projected_bf16": 2, "index_normalized_bf16": 2,
               "index_rotated_bf16": 2, "main_reconstructed_bf16": 2,
               "index_reconstructed_bf16": 2}

SEED = {name: 101 + 53 * index for index, name in enumerate(TENSOR_ORDER)}
VALID_BF16 = support.VALID_BF16

_HEX = re.compile(r"[0-9a-f]*")
_HEAD = re.compile(
    rf"{re.escape(PROTOCOL)} (?:head|response) op=run test=([01]) "
    rf"d=(\d+) l=(\d+) i=(\d+) steps=(\d+) trace=([01]) layer=(\d+)")
_ECHO = re.compile(
    rf"{re.escape(PROTOCOL)} tensor key=(\S+) name=(\S+) dtype=bf16 "
    rf"file=(\d+) offset=(\d+) length=(\d+)")
_STEP = re.compile(
    rf"{re.escape(PROTOCOL)} step=(\d+) position=(\d+)(.*)")

# Generic raw-process, payload and token support is the accepted P0056 helper.
process = support.process
configure = support.configure
RecordingResult = support.RecordingResult
product = support.product
payload_for = support.payload_for
tokens_for = support.tokens_for
raw_offsets = support.raw_offsets


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _values(payload):
    return tuple(int.from_bytes(payload[index:index + 2], "little")
                 for index in range(0, len(payload), 2))


def widened(payload):
    return b"".join((value << 16).to_bytes(4, "little")
                    for value in _values(payload))


def _shape(shape=SHAPE):
    try:
        dimensions = tuple(shape)
    except TypeError as error:
        raise AssertionError("shape must contain D, L, I") from error
    if len(dimensions) != 3:
        raise AssertionError("shape must contain D, L, I")
    dim, head, index = dimensions
    for name, value in (("D", dim), ("L", head), ("I", index)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise AssertionError(f"{name} must be a positive integer")
    if head < 64 or head % 16 or head > 1 << 24:
        raise AssertionError("L must be at least 64, a multiple of 16")
    if index < 64 or index % 32 or index > 1 << 24:
        raise AssertionError("I must be at least 64 and a multiple of 32")
    return dim, head, index


def layout(shape=SHAPE):
    """Independent (runtime, shape, storage, bytes) for the four fixed names."""
    dim, head, index = _shape(shape)
    return {
        WKV: ("bfloat16", (head, dim), "BF16", head * dim * 2),
        NORM: ("bfloat16", (head,), "BF16", head * 2),
        WK: ("bfloat16", (index, head), "BF16", index * head * 2),
        KNORM: ("bfloat16", (index,), "BF16", index * 2),
    }


def _config(shape):
    dim, head, index = shape
    ratios = [0, 0] + [2] * 18 + [1]
    return {
        "vocab_size": 16, "dim": dim, "head_dim": head, "n_layers": 21,
        "n_mtp_layers": 0, "n_heads": 2, "n_routed_experts": 2,
        "n_shared_experts": 1, "n_activated_experts": 1, "moe_inter_dim": 8,
        "q_lora_rank": 32, "rope_head_dim": 64, "o_groups": 2,
        "o_lora_rank": 8, "kv_source_layers": [2, 8, 14, 20],
        "index_source_layers": [2, 8, 14, 20], "compress_ratios": ratios,
        "hc_mult": 1, "index_n_heads": 2, "index_head_dim": index,
        "engram_layer_ids": [], "engram_num_embeddings": [],
        "engram_max_ngram_size": 1, "engram_n_heads": 1, "engram_head_dim": 1,
        "dspark_block_size": 0, "dspark_target_layer_ids": [],
        "dspark_markov_rank": 1, "dspark_n_routed_experts": 0,
        "vision_n_layers": 0, "vision_dim": 1, "vision_inter_dim": 1,
        "vision_patch_size": 1, "vision_downsample_ratio": 1,
        "dtype": "bf16", "expert_dtype": "bf16",
    }


def build_checkpoint(root, shape=SHAPE, mutate=None, truncate_role=None,
                     index_mutate=None, extras=(), alias_offsets=False,
                     sparse=False, isolate_extras=False):
    """Write exactly the four selected tensors plus caller-supplied decoys."""
    root = Path(root)
    reference = root / "reference"
    checkpoint = root / "ckpt"
    config = json.dumps(_config(shape))
    for base in (reference, checkpoint):
        (base / "inference").mkdir(parents=True, exist_ok=True)
        (base / "config.json").write_text(config)
        (base / "inference" / "config.json").write_text(config)

    def make_payload(storage, dims, seed):
        if sparse:
            return b"\0" * (product(dims) * 2)
        return payload_for(storage, dims, seed)

    tensors = layout(shape)
    entries = {}
    for name, storage, dims, seed in extras:
        if name in tensors:
            raise AssertionError(f"decoy reuses a selected name: {name}")
        entries[name] = {"dtype": storage, "shape": tuple(dims),
                         "payload": make_payload(storage, dims, seed)}
    for name in TENSOR_ORDER:
        storage, dims = tensors[name][2], tensors[name][1]
        entries[name] = {"dtype": storage, "shape": dims,
                         "payload": make_payload(storage, dims, SEED[name])}
    if mutate is not None:
        entries = mutate(entries)
        if entries is None:
            raise AssertionError("fixture mutation must return entries")

    selected = [name for name in TENSOR_ORDER if name in entries]
    extras_left = [name for name in entries if name not in TENSOR_ORDER]
    if isolate_extras:
        groups = [selected[index::3] for index in range(3)]
        prefixes = [f"model-{index + 1:05d}-of-00003" for index in range(3)]
        if extras_left:
            groups.append(extras_left)
            prefixes.append("model-extra")
    else:
        ordered = extras_left + [name for name in selected]
        even = [name for name in ordered
                if len(entries[name]["payload"]) % 2 == 0]
        odd = [name for name in ordered
               if len(entries[name]["payload"]) % 2 == 1]
        groups = [[], [], []]
        for index, name in enumerate(even):
            groups[index % 3].append(name)
        for index, name in enumerate(odd):
            groups[index % 3].append(name)
        prefixes = [f"model-{index + 1:05d}-of-00003" for index in range(3)]

    truth = {}
    for file_index, (names, prefix) in enumerate(zip(groups, prefixes)):
        if not names:
            continue
        path = checkpoint / f"{prefix}.safetensors"
        header, blocks, begin = {}, [], 0
        for name in names:
            entry = entries[name]
            data = entry["payload"]
            offsets = tuple(entry.get("header_offsets",
                                      (begin, begin + len(data))))
            if alias_offsets and name == KNORM:
                offsets = (0, len(data))
            header[name] = {"dtype": entry["dtype"],
                            "shape": list(entry["shape"]),
                            "data_offsets": list(offsets)}
            blocks.append(data)
            begin += len(data)
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * ((-len(raw)) % 8)
        prefix_bytes = len(raw).to_bytes(8, "little") + raw
        if sparse:
            with path.open("wb") as output:
                output.write(prefix_bytes)
                output.truncate(8 + len(raw) + sum(
                    len(entries[name]["payload"]) for name in names))
        else:
            path.write_bytes(prefix_bytes + b"".join(blocks))
        data_start = 8 + len(raw)
        begin = 0
        for name in names:
            data = entries[name]["payload"]
            truth[name] = {"name": name, "shard": path, "file": file_index,
                           "offset": data_start + begin, "length": len(data),
                           "dtype": entries[name]["dtype"],
                           "shape": tuple(entries[name]["shape"]),
                           "payload": data}
            begin += len(data)

    weight_map = {name: truth[name]["shard"].name
                  for name in entries if name in truth}
    if index_mutate is not None:
        index_mutate(weight_map)
    total = sum(len(entry["payload"]) for entry in entries.values())
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}))

    if truncate_role is not None:
        path = truth[truncate_role]["shard"]
        blob = path.read_bytes()
        header_length = int.from_bytes(blob[:8], "little")
        path.write_bytes(blob[:8 + header_length])
    return checkpoint, reference, truth


def _params(truth):
    return ref_ratio1.Ratio1KvParams(
        _values(truth[WKV]["payload"]),
        _values(truth[NORM]["payload"]),
        _values(truth[WK]["payload"]),
        _values(truth[KNORM]["payload"]))


def _trace(token, position, params, shape):
    dim, head, index = _shape(shape)
    if tuple(shape) == MODEL_SHAPE:
        return ref_ratio1.trace_ratio1_kv(tuple(token), position, params)
    return ref_ratio1._ratio1_kv(
        tuple(token), position, params, dim=dim, head_dim=head,
        index_head_dim=index, observe=True)


def _reconstruct(record, shape):
    _, head, index = _shape(shape)
    results = {}
    for prefix, length, group, decoder in (
            ("main", head, 16, ref_dequant.dequantize_main_kv),
            ("index", index, 32, ref_dequant.dequantize_index_k)):
        results[prefix + "_reconstructed_bf16"] = decoder(
            ref_dequant.Tensor(record[prefix + "_packed"], (length // 2,)),
            ref_dequant.Tensor(record[prefix + "_scales"],
                               (length // group,)), output="bf16").data
    return results


def reference_steps(tokens, truth, shape=SHAPE):
    """One fresh reference call per position, then accepted reconstruction."""
    _shape(shape)
    if not tokens:
        raise AssertionError("at least one input row is required")
    params = _params(truth)
    records = []
    for position, token in enumerate(tokens):
        if len(token) != shape[0]:
            raise AssertionError("token width differs from D")
        trace = _trace(token, position, params, shape)
        output = trace.output
        if output.position != position:
            raise AssertionError("reference position differs")
        record = {"position": position}
        for name in FORMAL_FIELDS:
            record[name] = tuple(getattr(output, name))
        for name in TRACE_FIELDS:
            record[name] = tuple(getattr(trace, name))
        record.update(_reconstruct(record, shape))
        counts = field_count(shape)
        for name in FORMAL_FIELDS + TRACE_FIELDS + RECONSTRUCTED_FIELDS:
            if len(record[name]) != counts[name]:
                raise AssertionError(f"{name} length differs from shape")
        records.append(record)
    return records


def field_count(shape=SHAPE):
    _, head, index = _shape(shape)
    return {
        "main_packed": head // 2, "main_scales": head // 16,
        "index_packed": index // 2, "index_scales": index // 32,
        "latent_bf16": head, "main_rotated_bf16": head,
        "index_projected_bf16": index, "index_normalized_bf16": index,
        "index_rotated_bf16": index,
        "main_reconstructed_bf16": head, "index_reconstructed_bf16": index,
    }


def build_request(truth, tokens, steps=STEPS, trace=0, test_shape=False,
                  shape=SHAPE):
    dim, head, index = _shape(shape)
    if trace not in (0, 1) or not MIN_STEPS <= steps <= MAX_STEPS:
        raise AssertionError("invalid request steps/trace")
    if len(tokens) != steps:
        raise AssertionError("input line count differs from steps")
    lines = [f"{PROTOCOL} head op=run test={int(bool(test_shape))} d={dim} "
             f"l={head} i={index} steps={steps} trace={int(trace)} "
             f"layer={LAYER}"]
    for number, name in enumerate(TENSOR_ORDER):
        lines.append(f"file {number} "
                     f"{os.fsencode(str(truth[name]['shard'].absolute())).hex()}")
    for number, name in enumerate(TENSOR_ORDER):
        tensor = truth[name]
        lines.append(f"{SHORT[name]} bf16 {name} {number} "
                     f"{tensor['offset']} {tensor['length']}")
    for position, token in enumerate(tokens):
        if len(token) != dim:
            raise AssertionError("token width differs from D")
        lines.append(f"input {position} "
                     + " ".join(f"{code:04x}" for code in token))
    return "\n".join(lines) + "\n"


def _pairs(tokens, context):
    fields = {}
    for token in tokens:
        if (not token or token != token.strip() or " " in token
                or "\t" in token or token.count("=") != 1):
            raise AssertionError(f"{context}: malformed field {token!r}")
        name, value = token.split("=", 1)
        if not name or name in fields:
            raise AssertionError(f"{context}: duplicate or empty field {name!r}")
        fields[name] = value
    return fields


def _canonical(value, name):
    if value != "0" and value.startswith("0"):
        raise AssertionError(f"{name}: non-canonical decimal {value!r}")
    return int(value)


def _decode(value, name, count, context):
    digits = FIELD_WIDTH[name] * 2
    if len(value) != count * digits or _HEX.fullmatch(value) is None:
        raise AssertionError(
            f"{context}.{name}: expected {count} {digits}-digit lowercase hex")
    return tuple(int(value[index:index + digits], 16)
                 for index in range(0, len(value), digits))


def parse_response(text, truth, steps=STEPS, trace=0, test_shape=False,
                   shape=SHAPE):
    """Parse the locked wire protocol locally; never call the tool parser."""
    dim, head, index = _shape(shape)
    if not text.endswith("\n") or text.endswith("\n\n") or "\r" in text:
        raise AssertionError("response must end with exactly one LF")
    lines = text[:-1].split("\n")
    if any(not line or line != line.strip() for line in lines):
        raise AssertionError("response has an empty or padded line")
    if len(lines) != 5 + steps:
        raise AssertionError(f"response line count {len(lines)} != {5 + steps}")
    header = _HEAD.fullmatch(lines[0])
    if header is None:
        raise AssertionError(f"bad response header: {lines[0]!r}")
    got = tuple(_canonical(value, "header") for value in header.groups())
    wanted = (int(bool(test_shape)), dim, head, index, steps, int(trace), LAYER)
    if got != wanted:
        raise AssertionError(f"response header mismatch: {lines[0]!r}")

    echoes = {}
    for line in lines[1:5]:
        match = _ECHO.fullmatch(line)
        if match is None:
            raise AssertionError(f"bad tensor echo: {line!r}")
        key, name, file, offset, length = match.groups()
        if key in echoes:
            raise AssertionError(f"duplicate tensor echo: {key}")
        echoes[key] = {"name": name, "dtype": "bf16",
                       "file": _canonical(file, "file"),
                       "offset": _canonical(offset, "offset"),
                       "length": _canonical(length, "length")}
    if tuple(echoes) != SHORT_ORDER:
        raise AssertionError(f"tensor echo order {tuple(echoes)}")
    for number, name in enumerate(TENSOR_ORDER):
        echo = echoes[SHORT[name]]
        tensor = truth[name]
        if (echo["name"] != name or echo["file"] != number
                or echo["offset"] != tensor["offset"]
                or echo["length"] != tensor["length"]):
            raise AssertionError(f"tensor echo differs: {name}")

    counts = field_count(shape)
    names = list(FORMAL_FIELDS) + (list(TRACE_FIELDS) if trace else [])
    records = []
    for position, line in enumerate(lines[5:]):
        match = _STEP.fullmatch(line)
        if match is None:
            raise AssertionError(f"bad step line: {line!r}")
        step, where, rest = match.groups()
        step = _canonical(step, "step")
        where = _canonical(where, "position")
        if (step, where) != (position, position):
            raise AssertionError(f"step {position}: progression mismatch")
        if not rest.startswith(" ; ") or rest.endswith(" "):
            raise AssertionError(f"step {position}: bad field separator")
        parts = rest.split(" ; ")
        if parts[0] or any(not part for part in parts[1:]):
            raise AssertionError(f"step {position}: empty segment")
        fields = _pairs(parts[1:], f"step{position}")
        if tuple(fields) != tuple(names):
            raise AssertionError(
                f"step {position}: fields {tuple(fields)} != {tuple(names)}")
        record = {"position": position}
        for name in names:
            record[name] = _decode(fields[name], name, counts[name],
                                   f"step{position}")
        records.append(record)
    return {"header": {"test": got[0], "trace": got[5], "layer": got[6]},
            "echoes": echoes, "steps": records}


def compare_records(parsed, expected, trace=0, shape=SHAPE):
    """Compare formal/trace wire fields and the accepted reconstruction."""
    records = parsed["steps"] if isinstance(parsed, dict) else parsed
    if len(records) != len(expected):
        raise AssertionError("comparison step count mismatch")
    total = 0
    fields = {}
    for got, want in zip(records, expected):
        if got["position"] != want["position"]:
            raise AssertionError("position differs")
        stage = {}
        names = list(FORMAL_FIELDS) + (list(TRACE_FIELDS) if trace else [])
        for name in names:
            if got[name] != want[name]:
                raise AssertionError(f"step {want['position']}.{name} differs")
            stage[name] = {"elements": len(want[name]), "equal": True}
        rebuilt = _reconstruct(got, shape)
        for name in RECONSTRUCTED_FIELDS:
            if rebuilt[name] != want[name]:
                raise AssertionError(f"step {want['position']}.{name} differs")
            stage[name] = {"elements": len(want[name]), "equal": True}
        total += sum(item["elements"] for item in stage.values())
        fields[str(want["position"])] = stage
    return total, fields


def _file_info(path):
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "missing": True}
    return {"path": str(path), "sha256": _sha(path.read_bytes()),
            "bytes": path.stat().st_size}


def summarize(marker, result, script, tool, exec_source, executables,
              artifacts=None):
    failures = {test.id() for test, _ in result.failures}
    errors = {test.id() for test, _ in result.errors}
    skipped = {test.id() for test, _ in result.skipped}
    subtest = getattr(result, "subtest_status", {})
    tests = []
    for identifier, elapsed in result.records:
        status = ("error" if identifier in errors or
                  subtest.get(identifier) == "error" else
                  "fail" if identifier in failures or
                  subtest.get(identifier) == "fail" else
                  "skip" if identifier in skipped else "pass")
        tests.append({"id": identifier, "status": status,
                      "duration": round(elapsed, 6)})
    passed = sum(1 for item in tests if item["status"] == "pass")
    success = (not result.failures and not result.errors and not result.skipped
               and all(item["status"] == "pass" for item in tests))
    sources = {
        "test": _file_info(script),
        "tool": _file_info(tool),
        "executor_source": _file_info(exec_source),
        "reference": [_file_info(path) for path in (
            ROOT / "ref" / "ratio1_kv.py",
            ROOT / "ref" / "dequant.py",
            ROOT / "ref" / "rope.py",
            ROOT / "ref" / "fp4_act_quant.py",
            ROOT / "ref" / "mhc.py",
            ROOT / "ref" / "bf16_grouped_linear.py")],
    }
    return {
        "marker": marker,
        "cases": len(tests),
        "passed": passed,
        "success": bool(success),
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "tests": tests,
        "executables": [_file_info(path) for path in executables],
        "artifacts": None if artifacts is None else {
            "path": str(artifacts), "files": sorted(
                item.name for item in artifacts.iterdir() if item.is_file())
            if artifacts.is_dir() else []},
        "sources": sources,
    }


__all__ = (
    "ALT_SHAPE", "FORMAL_FIELDS", "FIELD_WIDTH", "KNORM", "LAYER", "MAX_STEPS",
    "MIN_STEPS", "MODEL_SHAPE", "NORM", "PLAN", "PROTOCOL", "RECONSTRUCTED_FIELDS",
    "RecordingResult", "SEED", "SHAPE", "SHORT", "SHORT_ORDER", "SMALL_SHAPES",
    "STEPS", "STORAGE", "TENSOR_ORDER", "TRACE_FIELDS", "VALID_BF16", "WIRE",
    "WK", "WKV", "build_checkpoint", "build_request", "compare_records",
    "configure", "field_count", "layout", "parse_response", "payload_for",
    "process", "product", "raw_offsets", "reference_steps", "summarize",
    "tokens_for", "widened", "_sha", "_shape", "_values",
)
