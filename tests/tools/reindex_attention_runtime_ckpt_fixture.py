#!/usr/bin/env python3
"""P0062 independent fixture for the Reindex runtime checkpoint protocol.

Checkpoint bytes, the thirty-six selected raw tensors, both raw ``wo_a``
conversions and the two artificial finite BF16 input recipes are reused from
the accepted P0059 fixture.  This module owns only the new runtime surface:

* the ``P62SEQ01`` interleaved source/consumer input stream and the
  ``p0062-...-v1`` descriptor;
* the minimal response grammar carrying the complete committed Full runtime
  state, the complete committed Reindex runtime state, both formal products
  and the two optional ``qr`` observations;
* one expectation composed from accepted ``ref/`` levels only.  The source
  layer advances the accepted upper-level ``ref/ratio1_attention_runtime``
  composition from its canonical empty state and publishes its own dual rows
  and formal pool.  The consumer layer consumes that unchanged pool with the
  accepted single-step ``ref/reindex_attention`` core while this fixture owns
  the consumer window (append the current local row, keep the last ``W-1``
  rows).  ``ref/reindex_attention_runtime.py`` is never imported or called as
  an expectation.

No tool output or tool parser is used as truth.  This module imports only the
standard library plus ``ref/`` and the accepted checkpoint fixture.
"""

import io
import os
import sys
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "tools", ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ckpt_reindex_attention_fixture as base  # noqa: E402
from ref import reindex_attention as ref_reindex_attention  # noqa: E402
from ref import ratio1_attention_runtime as ref_full_runtime  # noqa: E402
from ref.full_indexer import FullIndexerHistory  # noqa: E402

PLAN = "P0062"
PROTOCOL = "p0062-reindex-attention-runtime-ckpt-v1"
MAGIC = b"P62SEQ01"
SOURCE_LAYER = 20
CONSUMER_LAYER = 24
LAYER = SOURCE_LAYER

MODEL_SHAPE = base.MODEL_SHAPE
SHAPE = base.SHAPE
WIDE_SHAPE = base.WIDE_SHAPE
SMALL_SHAPES = (SHAPE, WIDE_SHAPE)
STEPS = 9
WIDE_STEPS = 5
MIN_STEPS, MAX_STEPS = 1, 63
STEPS_BY_SHAPE = {SHAPE: STEPS, WIDE_SHAPE: WIDE_STEPS}
WINDOW = base.WINDOW
TOPK = base.TOPK
BLOCK_SIZE = base.BLOCK_SIZE
TOPK_BLOCKS = base.TOPK_BLOCKS

TENSOR_ORDER = base.TENSOR_ORDER
SHORT = base.SHORT
SHORT_ORDER = base.SHORT_ORDER
SHORT_TO_NAME = base.SHORT_TO_NAME
SOURCE_ORDER = base.SOURCE_ORDER
CONSUMER_ORDER = base.CONSUMER_ORDER
STORAGE = base.STORAGE
WIRE = base.WIRE
ELEMENT_BYTES = base.ELEMENT_BYTES
WOA, WOA_SCALE = base.WOA, base.WOA_SCALE
CWKV, CNORM = base.CWKV, base.CNORM
IWK, IKNORM = base.IWK, base.IKNORM

build_checkpoint = base.build_checkpoint
layout = base.layout
raw_offsets = base.raw_offsets
conversion_layout = base.conversion_layout
convert_wo_a_bytes = base.convert_wo_a_bytes
conversion_expectation = base.conversion_expectation
tokens_for = base.tokens_for
consumer_tokens = base.consumer_tokens
widened = base.widened
geometry = base.geometry
RecordingResult = base.RecordingResult
_product = base._product
_shape = base._shape
_sha = base._sha
_values = base._values

# Locked wire order shared by the parser, comparator and expectations.
META_FIELDS = ("next",)
FULL_STATE_FIELDS = ("main_packed", "main_scales", "index_packed",
                     "index_scales", "swa_bf16")
FULL_FORMAL_FIELDS = ("hidden_bf16", "current_kv_bf16", "selected",
                      "candidate_blocks", "pool_position", "pool_visible")
REINDEX_META = ("c_next",)
REINDEX_STATE_FIELDS = ("c_swa_bf16",)
REINDEX_FORMAL_FIELDS = ("c_hidden_bf16", "c_current_kv_bf16")
REINDEX_SELECTION_FIELDS = ("c_selected", "c_selection_position",
                            "c_selection_visible")
STEP_ORDER = (META_FIELDS + FULL_STATE_FIELDS + FULL_FORMAL_FIELDS
              + REINDEX_META + REINDEX_STATE_FIELDS + REINDEX_FORMAL_FIELDS
              + REINDEX_SELECTION_FIELDS)
TRACE_FIELDS = ("qr_bf16", "c_qr_bf16")
HEADER_FIELDS = ("op", "source", "consumer", "d", "r", "a", "l", "g", "o",
                 "h", "i", "steps", "trace")
SCALAR_FIELDS = frozenset(("next", "pool_position", "pool_visible", "c_next",
                           "c_selection_position", "c_selection_visible"))
NAN_CLASS_FIELDS = frozenset(("hidden_bf16", "c_hidden_bf16"))
FIELD_WIDTH = {
    "next": 4, "pool_position": 4, "pool_visible": 4,
    "main_packed": 1, "main_scales": 1, "index_packed": 1,
    "index_scales": 1, "swa_bf16": 2,
    "hidden_bf16": 2, "current_kv_bf16": 2,
    "selected": 4, "candidate_blocks": 4,
    "c_next": 4, "c_swa_bf16": 2,
    "c_hidden_bf16": 2, "c_current_kv_bf16": 2,
    "c_selection_position": 4, "c_selection_visible": 4, "c_selected": 4,
    "qr_bf16": 2, "c_qr_bf16": 2,
}

ROLES = ("source", "consumer")
CONVERT_OPS = {"source": "convert-source-woa",
               "consumer": "convert-consumer-woa"}
_ARTIFACTS = None
_EXPECTATION_CACHE = {}


def configure(artifacts=None):
    """Keep raw evidence private: directory 0700 and files 0600."""
    global _ARTIFACTS
    _ARTIFACTS = None if artifacts is None else Path(artifacts)
    base.configure(_ARTIFACTS)
    if _ARTIFACTS is not None:
        os.chmod(_ARTIFACTS, 0o700)


def process(argv, **kwargs):
    record = base.process(argv, **kwargs)
    if _ARTIFACTS is not None and _ARTIFACTS.is_dir():
        for item in _ARTIFACTS.iterdir():
            if item.is_file():
                os.chmod(item, 0o600)
    return record


def steps_for(shape):
    return STEPS_BY_SHAPE[tuple(shape)]


# ------------------------------------------------------------------ fields #
def field_count(shape, position):
    """Exact wire element count of one committed step."""
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    del heads, groups, o_rank, index_heads
    geo = geometry(position)
    rows = position + 1
    window_rows = min(rows, WINDOW - 1)
    return {
        "next": 1, "pool_position": 1, "pool_visible": 1,
        "main_packed": rows * head_dim // 2,
        "main_scales": rows * head_dim // 16,
        "index_packed": rows * index_dim // 2,
        "index_scales": rows * index_dim // 32,
        "swa_bf16": window_rows * head_dim,
        "hidden_bf16": dim,
        "current_kv_bf16": head_dim,
        "selected": geo["selected_rows"],
        "candidate_blocks": geo["pool_blocks"],
        "c_next": 1,
        "c_swa_bf16": window_rows * head_dim,
        "c_hidden_bf16": dim,
        "c_current_kv_bf16": head_dim,
        "c_selection_position": 1,
        "c_selection_visible": 1,
        "c_selected": geo["selected_rows"],
        "qr_bf16": q_rank,
        "c_qr_bf16": q_rank,
        "rows": rows,
        "window_rows": window_rows,
    }


# ------------------------------------------------------------- input stream #
def inputs_bytes(source, consumer, steps=None):
    """Frozen P62SEQ01: magic, u32 steps, zero, interleaved source/consumer."""
    if steps is None:
        steps = len(source)
    if len(source) != steps or len(consumer) != steps:
        raise AssertionError("token count differs from steps")
    width = len(source[0]) if source else 0
    if any(len(row) != width for row in (*source, *consumer)):
        raise AssertionError("token width differs between roles")
    header = MAGIC + int(steps).to_bytes(4, "little") + b"\0\0\0\0"
    body = bytearray()
    for source_row, consumer_row in zip(source, consumer):
        for code in source_row:
            body += int(code).to_bytes(2, "little")
        for code in consumer_row:
            body += int(code).to_bytes(2, "little")
    expected = 16 + steps * width * 4
    if len(header) + len(body) != expected:
        raise AssertionError("input stream length differs from protocol")
    return bytes(header) + bytes(body)


def _write_exclusive(path, data):
    target = Path(path).absolute()
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with io.FileIO(descriptor, "wb", closefd=True) as output:
            output.write(data)
            output.flush()
    except BaseException:
        try:
            os.unlink(target)
        except OSError:
            pass
        raise
    return {"path": str(target), "bytes": len(data), "sha256": _sha(data)}


def write_inputs(path, source, consumer):
    record = _write_exclusive(path, inputs_bytes(source, consumer))
    record["steps"] = len(source)
    return record


def write_descriptor(path, text):
    return _write_exclusive(path, text.encode("utf-8"))


def write_converted_wo_a(path, truth, shape=SHAPE, role="source"):
    record = _write_exclusive(path, convert_wo_a_bytes(truth, shape, role))
    record["role"] = role
    return record


# --------------------------------------------------------------- descriptor #
def _path_hex(path):
    return os.fsencode(str(Path(path).absolute())).hex()


def _head_line(op, shape, steps, trace):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    return (f"head {PROTOCOL} op={op} source={SOURCE_LAYER} "
            f"consumer={CONSUMER_LAYER} d={dim} r={q_rank} a={heads} "
            f"l={head_dim} g={groups} o={o_rank} h={index_heads} "
            f"i={index_dim} steps={steps} trace={int(trace)}")


def _row_line(key, dtype, dims, path, offset, length):
    shape = ",".join(str(value) for value in dims)
    return (f"row {key} {dtype} {shape} {_path_hex(path)} "
            f"{offset} {length}")


def build_descriptor(truth, shape=SHAPE, steps=STEPS, trace=0):
    """Run descriptor: head plus the thirty-six fixed raw checkpoint rows."""
    lines = [_head_line("run", shape, steps, trace)]
    for name in TENSOR_ORDER:
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], WIRE[name], row["shape"], row["shard"],
            row["offset"], row["length"]))
    return "\n".join(lines) + "\n"


def conversion_descriptor(truth, output, shape=SHAPE, role="source"):
    """Convert descriptor: head, that layer's two raw ``wo_a`` rows, output."""
    if role == "source":
        names = (WOA, WOA_SCALE)
    elif role == "consumer":
        names = (CONSUMER_ORDER[6], CONSUMER_ORDER[7])
    else:
        raise AssertionError(f"unknown conversion role: {role}")
    lines = [_head_line(CONVERT_OPS[role], shape, 1, 0)]
    for name in names:
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], WIRE[name], row["shape"], row["shard"],
            row["offset"], row["length"]))
    lines.append(f"output {_path_hex(output)}")
    return "\n".join(lines) + "\n"


def descriptor_text(truth, shape=SHAPE, steps=STEPS, trace=0):
    return build_descriptor(truth, shape, steps, trace)


# -------------------------------------------------------------- expectation #
def _kv_params(truth):
    return base.ref_ratio1_kv.Ratio1KvParams(
        _values(truth[CWKV]["payload"]), _values(truth[CNORM]["payload"]),
        _values(truth[IWK]["payload"]), _values(truth[IKNORM]["payload"]))


def full_params(truth, shape=SHAPE):
    return ref_full_runtime.Ratio1AttentionRuntimeParams(
        _kv_params(truth), base._source_attention_params(truth, shape))


def reindex_params(truth, shape=SHAPE):
    return base._consumer_attention_params(truth, shape)


@dataclass(frozen=True)
class _WindowState:
    """Fixture-owned consumer state: progress plus the visible local window."""

    next_position: int
    swa_bf16: tuple


def _full_state(position=0):
    return ref_full_runtime.Ratio1AttentionRuntimeState(0, (), (), (), (), ())


def _reindex_state(position=0):
    return _WindowState(0, ())


def reference_steps(source, consumer, truth, shape=SHAPE, cache=True):
    """Two runtimes advance continuously from their canonical empty states.

    Source uses the accepted upper-level Full runtime composition; the consumer
    uses the accepted single-step Reindex core with a fixture-owned window.
    """
    shape = _shape(shape)
    key = None
    if cache:
        key = (shape, tuple(tuple(row) for row in source),
               tuple(tuple(row) for row in consumer),
               tuple((name, _sha(truth[name]["payload"]))
                     for name in sorted(truth)))
        if key in _EXPECTATION_CACHE:
            return _EXPECTATION_CACHE[key]
    if not source or len(source) != len(consumer):
        raise AssertionError("source and consumer must have equal steps")
    if len(source) != len({tuple(row) for row in source}):
        raise AssertionError("source input rows must be independent")
    if len(consumer) != len({tuple(row) for row in consumer}):
        raise AssertionError("consumer input rows must be independent")
    dim, _, _, head_dim, _, _, _, _ = shape
    full = _full_state()
    reindex = _reindex_state()
    source_params = full_params(truth, shape)
    consumer_params = reindex_params(truth, shape)
    records = []
    for position, (source_token, consumer_token) in enumerate(
            zip(source, consumer)):
        if len(source_token) != dim or len(consumer_token) != dim:
            raise AssertionError("token width differs from D")
        full_trace = ref_full_runtime._evaluate(
            tuple(source_token), position, full, source_params,
            shape=shape, observe=True)
        full_output = full_trace.output
        full = full_output.state
        attention = full_output.attention
        pool = attention.selection.pool
        if full.next_position != position + 1:
            raise AssertionError("Full runtime state progress differs")
        if pool.position != position or pool.visible_rows != position + 1:
            raise AssertionError("Full formal pool metadata differs")
        shared = FullIndexerHistory(full.index_packed, full.index_scales)
        history = ref_reindex_attention.ReindexAttentionHistory(
            reindex.swa_bf16, full.main_packed, full.main_scales, shared)
        reindex_trace = ref_reindex_attention._reindex_attention(
            tuple(consumer_token), position, history, pool, consumer_params,
            shape=shape, trace=True)
        consumer_output = reindex_trace.output
        selection = consumer_output.selection
        if selection.position != position:
            raise AssertionError("Reindex selection position differs")
        if selection.visible_rows != position + 1:
            raise AssertionError("Reindex selection visible rows differ")
        window = (reindex.swa_bf16 + tuple(consumer_output.current_kv_bf16))[
            -(WINDOW - 1) * head_dim:]
        reindex = _WindowState(position + 1, window)
        record = {
            "position": position,
            "next": full.next_position,
            "pool_position": pool.position,
            "pool_visible": pool.visible_rows,
            "main_packed": tuple(full.main_packed),
            "main_scales": tuple(full.main_scales),
            "index_packed": tuple(full.index_packed),
            "index_scales": tuple(full.index_scales),
            "swa_bf16": tuple(full.swa_bf16),
            "hidden_bf16": tuple(attention.hidden_bf16),
            "current_kv_bf16": tuple(attention.current_kv_bf16),
            "selected": tuple(value & 0xFFFFFFFF
                              for value in attention.selection.selected),
            "candidate_blocks": tuple(value & 0xFFFFFFFF
                                      for value in pool.blocks),
            "c_next": reindex.next_position,
            "c_swa_bf16": tuple(reindex.swa_bf16),
            "c_hidden_bf16": tuple(consumer_output.hidden_bf16),
            "c_current_kv_bf16": tuple(consumer_output.current_kv_bf16),
            "c_selection_position": selection.position,
            "c_selection_visible": selection.visible_rows,
            "c_selected": tuple(value & 0xFFFFFFFF
                                for value in selection.selected),
            "qr_bf16": tuple(full_trace.qr_bf16),
            "c_qr_bf16": tuple(reindex_trace.qr_bf16),
        }
        _check_record(record, shape, position)
        records.append(record)
    if cache:
        _EXPECTATION_CACHE[key] = records
    return records


def _check_record(record, shape, position):
    counts = field_count(shape, position)
    dim, _, _, head_dim, _, _, _, _ = shape
    if record["next"] != position + 1 or record["c_next"] != position + 1:
        raise AssertionError("runtime state progress differs")
    if record["pool_position"] != position:
        raise AssertionError("pool position differs")
    if record["pool_visible"] != position + 1:
        raise AssertionError("pool visible rows differ")
    if record["c_selection_position"] != position:
        raise AssertionError("Reindex selection position differs")
    if record["c_selection_visible"] != position + 1:
        raise AssertionError("Reindex selection visible rows differ")
    for name in STEP_ORDER + TRACE_FIELDS:
        if name in SCALAR_FIELDS:
            continue
        if len(record[name]) != counts[name]:
            raise AssertionError(
                f"{name} length {len(record[name])} != {counts[name]}")
    if len(record["c_swa_bf16"]) % head_dim:
        raise AssertionError("Reindex window is not row aligned")
    if tuple(record["c_selected"]) != tuple(sorted(set(
            record["c_selected"]))):
        raise AssertionError("Reindex selection is not sorted unique")
    if any(value >= position + 1 for value in record["c_selected"]):
        raise AssertionError("Reindex selection is outside the visible pool")
    if record["c_swa_bf16"][-head_dim:] != record["c_current_kv_bf16"]:
        raise AssertionError("Reindex window does not end with the current row")
    _ = dim


# ------------------------------------------------------------ wire decoding #
def _decimal(text, name):
    if not text or any(character not in "0123456789"
                       for character in text):
        raise AssertionError(f"{name}: non-canonical decimal {text!r}")
    return int(text)


def _decode(value, name, count, context):
    if count == 0:
        if value:
            raise AssertionError(f"{context}.{name}: expected empty list")
        return ()
    tokens = value.split(" ")
    digits = FIELD_WIDTH[name] * 2
    if len(tokens) != count:
        raise AssertionError(
            f"{context}.{name}: expected {count} values, got {len(tokens)}")
    if any(len(token) != digits
           or any(character not in "0123456789abcdef" for character in token)
           for token in tokens):
        raise AssertionError(f"{context}.{name}: wrong width or encoding")
    return tuple(int(token, 16) for token in tokens)


def _pairs(tokens, names, context):
    if len(tokens) != len(names):
        raise AssertionError(f"{context}: field count {len(tokens)}")
    fields = {}
    for token, name in zip(tokens, names):
        prefix = name + "="
        if not token.startswith(prefix):
            raise AssertionError(f"{context}: field order at {name}")
        if name in fields:
            raise AssertionError(f"{context}: duplicate {name}")
        fields[name] = token[len(prefix):]
    return fields


def _header(text, steps, trace, shape):
    words = text.split(" ")
    if len(words) != len(HEADER_FIELDS) + 2 or \
            words[:2] != [PROTOCOL, "response"]:
        raise AssertionError(f"bad response header: {text!r}")
    fields = _pairs(words[2:], HEADER_FIELDS, "header")
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    wanted = {
        "op": "run", "source": SOURCE_LAYER, "consumer": CONSUMER_LAYER,
        "d": dim, "r": q_rank, "a": heads, "l": head_dim, "g": groups,
        "o": o_rank, "h": index_heads, "i": index_dim, "steps": steps,
        "trace": int(trace),
    }
    for name in HEADER_FIELDS:
        observed = fields[name]
        if name == "op":
            if observed != wanted[name]:
                raise AssertionError("response op mismatch")
        elif _decimal(observed, name) != wanted[name]:
            raise AssertionError(f"response header {name} mismatch")
    return {"op": "run", "source": SOURCE_LAYER,
            "consumer": CONSUMER_LAYER, "trace": int(trace)}


def parse_response(text, steps=STEPS, trace=0, shape=SHAPE):
    """Parse the frozen response with local code; never call the tool parser."""
    if not text.endswith("\n") or text.endswith("\n\n") or "\r" in text:
        raise AssertionError("response must end with exactly one LF")
    lines = text[:-1].split("\n")
    if any(not line or line != line.strip() for line in lines):
        raise AssertionError("response has an empty or padded line")
    if len(lines) != steps + 1:
        raise AssertionError(
            f"response line count {len(lines)} != {steps + 1}")
    header = _header(lines[0], steps, trace, shape)
    names = list(STEP_ORDER) + (list(TRACE_FIELDS) if trace else [])
    records = []
    for position in range(steps):
        line = lines[position + 1]
        parts = line.split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 3 or words[:2] != [PROTOCOL, "step"]:
            raise AssertionError(f"bad step line: {line!r}")
        if _decimal(words[2], "step") != position:
            raise AssertionError(f"step {position}: step number mismatch")
        fields = _pairs(parts[1:], names, f"step{position}")
        counts = field_count(shape, position)
        record = {"position": position}
        for name in SCALAR_FIELDS:
            record[name] = _decimal(fields[name], name)
        expected_meta = {
            "next": position + 1, "pool_position": position,
            "pool_visible": position + 1, "c_next": position + 1,
            "c_selection_position": position,
            "c_selection_visible": position + 1,
        }
        for name, expected in expected_meta.items():
            if record[name] != expected:
                raise AssertionError(f"step {position}: {name} mismatch")
        for name in STEP_ORDER:
            if name in SCALAR_FIELDS:
                continue
            record[name] = _decode(fields[name], name, counts[name],
                                   f"step{position}")
        if tuple(record["c_selected"]) != tuple(sorted(set(
                record["c_selected"]))):
            raise AssertionError(f"step {position}: c_selected not sorted")
        if any(value >= position + 1 for value in record["c_selected"]):
            raise AssertionError(f"step {position}: c_selected out of range")
        if trace:
            for name in TRACE_FIELDS:
                record[name] = _decode(fields[name], name, counts[name],
                                       f"step{position}")
        records.append(record)
    return {"header": header, "steps": records}


def _is_nan_bf16(value):
    return (value & 0x7FFF) > 0x7F80


def _is_finite_bf16(value):
    return (value & 0x7F80) != 0x7F80


def _valid_bits(name, value):
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return 0 <= value < (1 << (8 * FIELD_WIDTH[name]))


def _same(name, left, right):
    if left == right:
        return True
    if name in NAN_CLASS_FIELDS:
        return _is_nan_bf16(left) and _is_nan_bf16(right)
    return False


def compare_records(parsed, expected, trace=0, shape=SHAPE):
    """Compare both committed states, formal products and trace seams.

    Only the two final hidden products compare NaN by class.  Current KV rows,
    both windows, shared rows, selections and every trace seam remain finite and
    bit-exact.
    """
    del shape
    records = parsed["steps"] if isinstance(parsed, dict) else parsed
    if len(records) != len(expected):
        raise AssertionError("comparison step count mismatch")
    total, fields = 0, {}
    for got, want in zip(records, expected):
        if got["position"] != want["position"]:
            raise AssertionError("position differs")
        stage = {}
        names = list(STEP_ORDER)
        if trace:
            names += list(TRACE_FIELDS)
        for name in names:
            if isinstance(want[name], (list, tuple)):
                if (len(got[name]) != len(want[name])
                        or not all(_valid_bits(name, value)
                                   for value in (*got[name], *want[name]))):
                    raise AssertionError(
                        f"step {want['position']}.{name} differs")
                if name not in NAN_CLASS_FIELDS and FIELD_WIDTH[name] == 2:
                    for value in (*got[name], *want[name]):
                        if not _is_finite_bf16(value):
                            raise AssertionError(
                                f"step {want['position']}.{name} is not finite")
                if not all(_same(name, left, right)
                           for left, right in zip(got[name], want[name])):
                    raise AssertionError(
                        f"step {want['position']}.{name} differs")
                elements = len(want[name])
            else:
                if str(got[name]) != str(want[name]):
                    raise AssertionError(
                        f"step {want['position']}.{name} differs")
                elements = 1
            stage[name] = {"elements": elements, "equal": True}
        total += sum(item["elements"] for item in stage.values())
        fields[str(want["position"])] = stage
    return total, fields


def primary_file_mode(path):
    return Path(path).stat().st_mode & 0o777


# --------------------------------------------------------------- harness #
def _file_info(path):
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "missing": True}
    return {"path": str(path), "sha256": _sha(path.read_bytes()),
            "bytes": path.stat().st_size}


def summarize(marker, result, script, tool, exec_source, executables,
              artifacts=None, fixture=None):
    """Extend the accepted recorder with this fixture's mandatory identity."""
    summary = base.summarize(marker, result, script, tool, exec_source,
                             executables, artifacts)
    summary["sources"]["fixture"] = _file_info(
        Path(__file__) if fixture is None else fixture)
    summary["plan"] = PLAN
    summary["protocol"] = PROTOCOL
    summary["steps_by_shape"] = {
        str(list(shape)): steps for shape, steps in STEPS_BY_SHAPE.items()}
    return summary


__all__ = (
    "BLOCK_SIZE", "CONSUMER_LAYER", "CONSUMER_ORDER", "CONVERT_OPS",
    "ELEMENT_BYTES", "FIELD_WIDTH", "FULL_FORMAL_FIELDS",
    "FULL_STATE_FIELDS", "HEADER_FIELDS", "MAGIC", "MAX_STEPS", "META_FIELDS",
    "MIN_STEPS", "MODEL_SHAPE", "NAN_CLASS_FIELDS", "PLAN", "PROTOCOL",
    "REINDEX_FORMAL_FIELDS", "REINDEX_META", "REINDEX_SELECTION_FIELDS",
    "REINDEX_STATE_FIELDS", "ROLES", "SCALAR_FIELDS", "SHAPE", "SHORT",
    "SHORT_ORDER", "SHORT_TO_NAME", "SMALL_SHAPES", "SOURCE_LAYER",
    "SOURCE_ORDER", "STEP_ORDER", "STEPS", "STEPS_BY_SHAPE", "STORAGE",
    "TENSOR_ORDER", "TOPK", "TOPK_BLOCKS", "TRACE_FIELDS", "WIDE_SHAPE",
    "WIDE_STEPS", "WINDOW", "WIRE", "WOA", "WOA_SCALE", "build_checkpoint",
    "build_descriptor", "compare_records", "configure", "consumer_tokens",
    "conversion_descriptor", "conversion_expectation", "conversion_layout",
    "convert_wo_a_bytes", "descriptor_text", "field_count", "full_params",
    "geometry", "inputs_bytes", "layout", "parse_response",
    "primary_file_mode", "process", "raw_offsets", "reference_steps",
    "reindex_params", "steps_for", "summarize", "tokens_for", "widened",
    "write_converted_wo_a", "write_descriptor", "write_inputs",
)
