#!/usr/bin/env python3
"""P0063 independent fixture for the Reuse runtime checkpoint protocol.

The forty-nine selected raw tensors, the three raw ``wo_a`` conversions and the
three artificial finite BF16 input recipes are inherited unchanged from the
accepted P0060 fixture.  This module owns only the new runtime surface:

* the ``P63SEQ01`` interleaved source/consumer/reuse stream and the
  ``p0063-...-v1`` descriptor (fixed header with no trace field);
* the response grammar carrying the complete committed Full and Reindex
  runtime states, the complete committed Reuse runtime state, all formal
  products and the final Reuse selection metadata;
* one expectation composed from accepted ``ref/`` levels only.  The source
  layer advances the accepted ``ref/ratio1_attention_runtime`` composition from
  its canonical empty state and publishes its global prefix and formal pool.
  The consumer layer consumes that unchanged pool with the accepted
  single-step ``ref/reindex_attention`` core while this fixture owns the
  consumer window.  The reuse layer consumes the same unchanged global prefix
  and the adapted formal selection with the accepted stateless
  ``ref/ratio1_reuse_attention`` core while this fixture owns the reuse window
  (append the current local row, keep the last ``W-1`` rows).

``ref/ratio1_reuse_attention_runtime.py`` is never imported or called here, and
no tool output or tool parser is used as truth.  This module imports only the
standard library plus ``ref/`` and the accepted checkpoint fixtures.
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
import ckpt_ratio1_reuse_attention_fixture as layer  # noqa: E402
import reindex_attention_runtime_ckpt_fixture as upstream  # noqa: E402
from ref import ratio1_attention_runtime as ref_full_runtime  # noqa: E402
from ref import ratio1_reuse_attention as ref_reuse  # noqa: E402
from ref import reindex_attention as ref_reindex_attention  # noqa: E402
from ref.full_indexer import FullIndexerHistory  # noqa: E402

PLAN = "P0063"
PROTOCOL = "p0063-ratio1-reuse-attention-runtime-ckpt-v1"
MAGIC = b"P63SEQ01"
SOURCE_LAYER = 20
CONSUMER_LAYER = 24
REUSE_LAYER = 25
LAYER = SOURCE_LAYER
ROLES = ("source", "consumer", "reuse")

MODEL_SHAPE = base.MODEL_SHAPE
SHAPE = base.SHAPE
WIDE_SHAPE = base.WIDE_SHAPE
SMALL_SHAPES = (SHAPE, WIDE_SHAPE)
STEPS = 9
WIDE_STEPS = 5
MIN_STEPS, MAX_STEPS = base.MIN_STEPS, base.MAX_STEPS
STEPS_BY_SHAPE = {SHAPE: STEPS, WIDE_SHAPE: WIDE_STEPS}
WINDOW = base.WINDOW
TOPK = base.TOPK
BLOCK_SIZE = base.BLOCK_SIZE
TOPK_BLOCKS = base.TOPK_BLOCKS

TENSOR_ORDER = layer.TENSOR_ORDER
SHORT = layer.SHORT
SHORT_ORDER = layer.SHORT_ORDER
SHORT_TO_NAME = layer.SHORT_TO_NAME
SOURCE_ORDER = layer.SOURCE_ORDER
CONSUMER_ORDER = layer.CONSUMER_ORDER
REUSE_ORDER = layer.REUSE_ORDER
MAIN_SOURCE_ORDER = layer.MAIN_SOURCE_ORDER
LAYER_ORDERS = layer.LAYER_ORDERS
SOURCE_PREFIX = layer.SOURCE_PREFIX
CONSUMER_PREFIX = layer.CONSUMER_PREFIX
REUSE_PREFIX = layer.REUSE_PREFIX
STORAGE = layer.STORAGE
WIRE = layer.WIRE
ELEMENT_BYTES = layer.ELEMENT_BYTES
WOA, WOA_SCALE = base.WOA, base.WOA_SCALE
CWKV, CNORM = base.CWKV, base.CNORM
IWK, IKNORM = base.IWK, base.IKNORM
CONVERT_OPS = {"source": "convert-source-woa",
               "consumer": "convert-consumer-woa",
               "reuse": "convert-reuse-woa"}

build_checkpoint = layer.build_checkpoint
layout = layer.layout
raw_offsets = layer.raw_offsets
conversion_layout = layer.conversion_layout
convert_wo_a_bytes = layer.convert_wo_a_bytes
conversion_expectation = layer.conversion_expectation
role_names = layer.role_names
tokens_for = layer.source_tokens
consumer_tokens = layer.consumer_tokens
reuse_tokens = layer.reuse_tokens
widened = layer.widened
geometry = layer.geometry
RecordingResult = base.RecordingResult
_product = layer.product
_shape = layer._shape
_sha = layer._sha
_values = layer._values
private_write = layer._private_write

# Locked wire order: the accepted P0062 state/formal block followed by the
# seven new Reuse runtime fields.  There is no trace block.
FULL_STATE_FIELDS = upstream.FULL_STATE_FIELDS
FULL_FORMAL_FIELDS = upstream.FULL_FORMAL_FIELDS
REINDEX_META = upstream.REINDEX_META
REINDEX_STATE_FIELDS = upstream.REINDEX_STATE_FIELDS
REINDEX_FORMAL_FIELDS = upstream.REINDEX_FORMAL_FIELDS
REINDEX_SELECTION_FIELDS = upstream.REINDEX_SELECTION_FIELDS
REUSE_STEP_FIELDS = (
    "r_next", "r_swa_bf16", "r_hidden_bf16", "r_current_kv_bf16",
    "r_selection_position", "r_selection_visible", "r_selected")
STEP_ORDER = upstream.STEP_ORDER + REUSE_STEP_FIELDS
TRACE_FIELDS = ()
HEADER_FIELDS = ("op", "source", "consumer", "reuse", "d", "r", "a", "l",
                 "g", "o", "h", "i", "steps")
SCALAR_FIELDS = frozenset(upstream.SCALAR_FIELDS) | frozenset((
    "r_next", "r_selection_position", "r_selection_visible"))
NAN_CLASS_FIELDS = frozenset(upstream.NAN_CLASS_FIELDS) | frozenset((
    "r_hidden_bf16",))
FIELD_WIDTH = dict(upstream.FIELD_WIDTH)
FIELD_WIDTH.update({
    "r_next": 4, "r_swa_bf16": 2, "r_hidden_bf16": 2,
    "r_current_kv_bf16": 2, "r_selection_position": 4,
    "r_selection_visible": 4, "r_selected": 4,
})

_ARTIFACTS = None
_EXPECTATION_CACHE = {}


def configure(artifacts=None):
    """Keep raw evidence private: directory 0700, exclusive 0600 writers."""
    global _ARTIFACTS
    _ARTIFACTS = None if artifacts is None else Path(artifacts)
    layer.configure(_ARTIFACTS)
    if _ARTIFACTS is not None:
        os.chmod(_ARTIFACTS, 0o700)


def process(argv, **kwargs):
    """Delegate to the accepted P0060 exclusive 0600 evidence writer."""
    return layer.process(argv, **kwargs)


def steps_for(shape):
    return STEPS_BY_SHAPE[tuple(_shape(shape))]


# ------------------------------------------------------------------ fields #
def field_count(shape, position):
    """Exact wire element count of one committed three-runtime step."""
    counts = dict(upstream.field_count(shape, position))
    dim, _, _, head_dim, _, _, _, _ = _shape(shape)
    counts.update({
        "r_next": 1, "r_swa_bf16": counts["window_rows"] * head_dim,
        "r_hidden_bf16": dim, "r_current_kv_bf16": head_dim,
        "r_selection_position": 1, "r_selection_visible": 1,
        "r_selected": counts["selected"],
    })
    return counts


# ------------------------------------------------------------- input stream #
def inputs_bytes(source, consumer, reuse, steps=None):
    """Frozen P63SEQ01: magic, u32 steps, zero, interleaved three roles."""
    if steps is None:
        steps = len(source)
    if len(source) != steps or len(consumer) != steps or len(reuse) != steps:
        raise AssertionError("token count differs from steps")
    width = len(source[0]) if source else 0
    if any(len(row) != width for row in (*source, *consumer, *reuse)):
        raise AssertionError("token width differs between roles")
    header = MAGIC + int(steps).to_bytes(4, "little") + b"\0\0\0\0"
    body = bytearray()
    for source_row, consumer_row, reuse_row in zip(source, consumer, reuse):
        for row in (source_row, consumer_row, reuse_row):
            for code in row:
                body += int(code).to_bytes(2, "little")
    expected = 16 + steps * width * 6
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


def write_inputs(path, source, consumer, reuse):
    record = _write_exclusive(path, inputs_bytes(source, consumer, reuse))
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


def _head_line(op, shape, steps):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    return (f"head {PROTOCOL} op={op} source={SOURCE_LAYER} "
            f"consumer={CONSUMER_LAYER} reuse={REUSE_LAYER} d={dim} "
            f"r={q_rank} a={heads} l={head_dim} g={groups} o={o_rank} "
            f"h={index_heads} i={index_dim} steps={steps}")


def _row_line(key, dtype, dims, path, offset, length):
    shape = ",".join(str(value) for value in dims)
    return (f"row {key} {dtype} {shape} {_path_hex(path)} "
            f"{offset} {length}")


def build_descriptor(truth, shape=SHAPE, steps=STEPS):
    """Run descriptor: head plus the forty-nine fixed raw checkpoint rows."""
    lines = [_head_line("run", shape, steps)]
    for name in TENSOR_ORDER:
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], WIRE[name], row["shape"], row["shard"],
            row["offset"], row["length"]))
    return "\n".join(lines) + "\n"


def conversion_descriptor(truth, output, shape=SHAPE, role="source"):
    """Convert descriptor: head, that layer's two raw ``wo_a`` rows, output."""
    if role not in ROLES:
        raise AssertionError(f"unknown conversion role: {role}")
    lines = [_head_line(CONVERT_OPS[role], shape, 1)]
    for name in role_names(role):
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], WIRE[name], row["shape"], row["shard"],
            row["offset"], row["length"]))
    lines.append(f"output {_path_hex(output)}")
    return "\n".join(lines) + "\n"


def descriptor_text(truth, shape=SHAPE, steps=STEPS):
    return build_descriptor(truth, shape, steps)


# -------------------------------------------------------------- expectation #
def full_params(truth, shape=SHAPE):
    return upstream.full_params(truth, shape)


def reindex_params(truth, shape=SHAPE):
    return upstream.reindex_params(truth, shape)


def reuse_params(truth, shape=SHAPE):
    return layer._reuse_attention_params(truth, shape)


@dataclass(frozen=True)
class _WindowState:
    """Fixture-owned local state: progress plus the visible local window."""

    next_position: int
    swa_bf16: tuple


def _full_state(position=0):
    return ref_full_runtime.Ratio1AttentionRuntimeState(0, (), (), (), (), ())


def _reindex_state(position=0):
    return _WindowState(0, ())


def _reuse_state(position=0):
    return _WindowState(0, ())


def _cache_key(source, consumer, reuse, truth, shape):
    return (tuple(shape), tuple(tuple(row) for row in source),
            tuple(tuple(row) for row in consumer),
            tuple(tuple(row) for row in reuse),
            tuple((name, _sha(truth[name]["payload"]))
                  for name in sorted(truth)))


def _ensure_independent(name, rows):
    if len(rows) != len({tuple(row) for row in rows}):
        raise AssertionError(f"{name} input rows must be independent")


def reference_steps(source, consumer, reuse, truth, shape=SHAPE, cache=True):
    """Three runtimes advance continuously from their canonical empty states.

    Full uses the accepted upper-level runtime composition.  Reindex uses the
    accepted single-step core with a fixture-owned window.  Reuse uses the
    accepted stateless core with a fixture-owned window and the adapted formal
    selection.  No P0063 runtime reference and no tool code is used as truth.
    """
    shape = _shape(shape)
    key = None
    if cache:
        key = _cache_key(source, consumer, reuse, truth, shape)
        if key in _EXPECTATION_CACHE:
            return _EXPECTATION_CACHE[key]
    if not source or len(source) != len(consumer) or len(source) != len(reuse):
        raise AssertionError("source, consumer and reuse must have equal steps")
    _ensure_independent("source", source)
    _ensure_independent("consumer", consumer)
    _ensure_independent("reuse", reuse)
    dim, _, _, head_dim, _, _, _, _ = shape
    source_params = full_params(truth, shape)
    consumer_params = reindex_params(truth, shape)
    reuse_attention_params = reuse_params(truth, shape)
    full = _full_state()
    reindex = _reindex_state()
    reuse_state = _reuse_state()
    records = []
    for position, (source_token, consumer_token, reuse_token) in enumerate(
            zip(source, consumer, reuse)):
        if any(len(token) != dim
               for token in (source_token, consumer_token, reuse_token)):
            raise AssertionError("token width differs from D")

        # Accepted Full runtime: its returned state is the next call's state.
        full_output = ref_full_runtime._evaluate(
            tuple(source_token), position, full, source_params,
            shape=shape, observe=False)
        full = full_output.state
        attention = full_output.attention
        pool = attention.selection.pool
        if full.next_position != position + 1:
            raise AssertionError("Full runtime state progress differs")
        if pool.position != position or pool.visible_rows != position + 1:
            raise AssertionError("Full formal pool metadata differs")

        # The accepted Full runtime state is the upstream truth; its row
        # correctness is inherited evidence, not recomputed here.
        main_packed = tuple(full.main_packed)
        main_scales = tuple(full.main_scales)
        index_packed = tuple(full.index_packed)
        index_scales = tuple(full.index_scales)

        # Accepted single-step Reindex core with a fixture-owned window.
        shared = FullIndexerHistory(index_packed, index_scales)
        reindex_history = ref_reindex_attention.ReindexAttentionHistory(
            reindex.swa_bf16, main_packed, main_scales, shared)
        consumer_output = ref_reindex_attention._reindex_attention(
            tuple(consumer_token), position, reindex_history, pool,
            consumer_params, shape=shape, trace=False)
        selection = consumer_output.selection
        if selection.position != position:
            raise AssertionError("Reindex selection position differs")
        if selection.visible_rows != position + 1:
            raise AssertionError("Reindex selection visible rows differ")
        consumer_window = (
            reindex.swa_bf16 + tuple(consumer_output.current_kv_bf16)
        )[-(WINDOW - 1) * head_dim:]
        reindex = _WindowState(position + 1, consumer_window)

        # Accepted stateless Reuse core with the formal selection adaptation and
        # a fixture-owned window.  This is the independent consumer expectation.
        reuse_selection = ref_reuse.make_ratio1_reuse_selection(consumer_output)
        if (reuse_selection.position != selection.position
                or reuse_selection.visible_rows != selection.visible_rows
                or tuple(reuse_selection.selected)
                != tuple(selection.selected)):
            raise AssertionError("formal selection adaptation differs")
        reuse_history = ref_reuse.Ratio1ReuseAttentionHistory(
            reuse_state.swa_bf16, main_packed, main_scales)
        reuse_output = ref_reuse._evaluate(
            tuple(reuse_token), position, reuse_history, reuse_selection,
            reuse_attention_params, shape=layer._reuse_shape(shape),
            observe=False)
        reuse_window = (
            reuse_state.swa_bf16 + tuple(reuse_output.current_kv_bf16)
        )[-(WINDOW - 1) * head_dim:]
        reuse_state = _WindowState(position + 1, reuse_window)

        record = {
            "position": position,
            "next": full.next_position,
            "pool_position": pool.position,
            "pool_visible": pool.visible_rows,
            "main_packed": main_packed,
            "main_scales": main_scales,
            "index_packed": index_packed,
            "index_scales": index_scales,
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
            "r_next": reuse_state.next_position,
            "r_swa_bf16": tuple(reuse_state.swa_bf16),
            "r_hidden_bf16": tuple(reuse_output.hidden_bf16),
            "r_current_kv_bf16": tuple(reuse_output.current_kv_bf16),
            "r_selection_position": reuse_selection.position,
            "r_selection_visible": reuse_selection.visible_rows,
            "r_selected": tuple(value & 0xFFFFFFFF
                                for value in reuse_selection.selected),
        }
        _check_record(record, shape, position)
        records.append(record)
    if cache:
        _EXPECTATION_CACHE[key] = records
    return records


def _check_record(record, shape, position):
    counts = field_count(shape, position)
    dim, _, _, head_dim, _, _, _, _ = shape
    rows = position + 1
    for name in STEP_ORDER:
        if name in SCALAR_FIELDS:
            continue
        if len(record[name]) != counts[name]:
            raise AssertionError(
                f"{name} length {len(record[name])} != {counts[name]}")
    for name in ("next", "c_next", "r_next"):
        if record[name] != rows:
            raise AssertionError(f"{name} state progress differs")
    for name in ("pool_position", "c_selection_position",
                 "r_selection_position"):
        if record[name] != position:
            raise AssertionError(f"{name} position differs")
    for name in ("pool_visible", "c_selection_visible",
                 "r_selection_visible"):
        if record[name] != rows:
            raise AssertionError(f"{name} visible rows differ")
    if len(record["main_packed"]) != rows * head_dim // 2:
        raise AssertionError("global main prefix does not grow by one row")
    if len(record["main_scales"]) != rows * head_dim // 16:
        raise AssertionError("global main scale prefix does not grow")
    for name in ("swa_bf16", "c_swa_bf16", "r_swa_bf16"):
        if len(record[name]) % head_dim:
            raise AssertionError(f"{name} is not row aligned")
    if record["r_swa_bf16"] and record["r_swa_bf16"][-head_dim:] != \
            record["r_current_kv_bf16"]:
        raise AssertionError("Reuse window does not end with the current row")
    for name in ("c_selected", "r_selected"):
        if tuple(record[name]) != tuple(sorted(set(record[name]))):
            raise AssertionError(f"{name} is not sorted unique")
        if any(value >= rows for value in record[name]):
            raise AssertionError(f"{name} is outside the visible slots")
    if record["r_selected"] != record["c_selected"]:
        raise AssertionError("Reuse selection did not borrow the formal one")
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


def _header(text, steps, shape):
    words = text.split(" ")
    if len(words) != len(HEADER_FIELDS) + 2 or \
            words[:2] != [PROTOCOL, "response"]:
        raise AssertionError(f"bad response header: {text!r}")
    fields = _pairs(words[2:], HEADER_FIELDS, "header")
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    wanted = {
        "op": "run", "source": SOURCE_LAYER, "consumer": CONSUMER_LAYER,
        "reuse": REUSE_LAYER, "d": dim, "r": q_rank, "a": heads,
        "l": head_dim, "g": groups, "o": o_rank, "h": index_heads,
        "i": index_dim, "steps": steps,
    }
    for name in HEADER_FIELDS:
        observed = fields[name]
        if name == "op":
            if observed != wanted[name]:
                raise AssertionError("response op mismatch")
        elif _decimal(observed, name) != wanted[name]:
            raise AssertionError(f"response header {name} mismatch")
    return {"op": "run", "source": SOURCE_LAYER,
            "consumer": CONSUMER_LAYER, "reuse": REUSE_LAYER}


def parse_response(text, steps=STEPS, shape=SHAPE):
    """Parse the frozen response with local code; never call the tool parser."""
    if not text.endswith("\n") or text.endswith("\n\n") or "\r" in text:
        raise AssertionError("response must end with exactly one LF")
    lines = text[:-1].split("\n")
    if any(not line or line != line.strip() for line in lines):
        raise AssertionError("response has an empty or padded line")
    if len(lines) != steps + 1:
        raise AssertionError(
            f"response line count {len(lines)} != {steps + 1}")
    header = _header(lines[0], steps, shape)
    records = []
    for position in range(steps):
        line = lines[position + 1]
        parts = line.split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 3 or words[:2] != [PROTOCOL, "step"]:
            raise AssertionError(f"bad step line: {line!r}")
        if _decimal(words[2], "step") != position:
            raise AssertionError(f"step {position}: step number mismatch")
        fields = _pairs(parts[1:], STEP_ORDER, f"step{position}")
        counts = field_count(shape, position)
        rows = position + 1
        record = {"position": position}
        for name in SCALAR_FIELDS:
            record[name] = _decimal(fields[name], name)
        expected_meta = {
            "next": rows, "pool_position": position, "pool_visible": rows,
            "c_next": rows, "c_selection_position": position,
            "c_selection_visible": rows, "r_next": rows,
            "r_selection_position": position, "r_selection_visible": rows,
        }
        for name, expected in expected_meta.items():
            if record[name] != expected:
                raise AssertionError(f"step {position}: {name} mismatch")
        for name in STEP_ORDER:
            if name in SCALAR_FIELDS:
                continue
            record[name] = _decode(fields[name], name, counts[name],
                                   f"step{position}")
        if tuple(record["r_selected"]) != tuple(sorted(set(
                record["r_selected"]))):
            raise AssertionError(f"step {position}: r_selected not sorted")
        if any(value >= rows for value in record["r_selected"]):
            raise AssertionError(f"step {position}: r_selected out of range")
        if len(record["r_swa_bf16"]) % shape[3]:
            raise AssertionError(f"step {position}: r_swa unaligned")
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


def compare_records(parsed, expected, shape=SHAPE):
    """Compare all three committed states and formal products.

    Only the final hidden products compare NaN by class.  Current KV rows,
    all three windows, shared rows and every selection remain finite and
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
        for name in STEP_ORDER:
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


_REFERENCE_SOURCES = (
    "ref/ratio1_attention_runtime.py", "ref/reindex_attention.py",
    "ref/ratio1_reuse_attention.py", "ref/ratio1_kv.py",
    "ref/reindex_indexer.py", "ref/candidate_indexer.py",
    "ref/dequant.py", "ref/fp8_linear.py", "ref/bf16_grouped_linear.py",
    "ref/full_indexer.py", "ref/rope.py")


def summarize(marker, result, script, tool, exec_source, executables,
              artifacts=None, fixture=None):
    """Extend the accepted recorder with this fixture's mandatory identity."""
    summary = upstream.summarize(
        marker, result, script, tool, exec_source, executables, artifacts,
        fixture=Path(__file__) if fixture is None else fixture)
    summary["plan"] = PLAN
    summary["protocol"] = PROTOCOL
    summary["layers"] = {"source": SOURCE_LAYER, "consumer": CONSUMER_LAYER,
                         "reuse": REUSE_LAYER}
    summary["roles"] = list(ROLES)
    summary["steps_by_shape"] = {
        str(list(shape)): steps for shape, steps in STEPS_BY_SHAPE.items()}
    summary["sources"]["reference"] = [
        _file_info(ROOT / relative) for relative in _REFERENCE_SOURCES]
    return summary


__all__ = (
    "BLOCK_SIZE", "CONSUMER_LAYER", "CONSUMER_ORDER", "CONVERT_OPS",
    "CWKV", "CNORM", "ELEMENT_BYTES", "FIELD_WIDTH", "FULL_FORMAL_FIELDS",
    "FULL_STATE_FIELDS", "HEADER_FIELDS", "IWK", "IKNORM", "LAYER",
    "LAYER_ORDERS", "MAGIC", "MAIN_SOURCE_ORDER", "MAX_STEPS",
    "MIN_STEPS", "MODEL_SHAPE", "NAN_CLASS_FIELDS", "PLAN", "PROTOCOL",
    "REINDEX_FORMAL_FIELDS", "REINDEX_META", "REINDEX_SELECTION_FIELDS",
    "REINDEX_STATE_FIELDS", "REUSE_LAYER", "REUSE_ORDER", "REUSE_STEP_FIELDS",
    "ROLES", "SCALAR_FIELDS", "SHAPE", "SHORT", "SHORT_ORDER",
    "SHORT_TO_NAME", "SMALL_SHAPES", "SOURCE_LAYER", "SOURCE_ORDER",
    "SOURCE_PREFIX", "CONSUMER_PREFIX", "REUSE_PREFIX",
    "STEP_ORDER", "STEPS", "STEPS_BY_SHAPE", "STORAGE", "TENSOR_ORDER",
    "TOPK", "TOPK_BLOCKS", "TRACE_FIELDS", "WIDE_SHAPE", "WIDE_STEPS",
    "WINDOW", "WIRE", "WOA", "WOA_SCALE", "build_checkpoint",
    "build_descriptor", "compare_records", "configure", "consumer_tokens",
    "conversion_descriptor", "conversion_expectation", "conversion_layout",
    "convert_wo_a_bytes", "descriptor_text", "field_count", "full_params",
    "geometry", "inputs_bytes", "layout", "parse_response",
    "primary_file_mode", "process", "raw_offsets", "reference_steps",
    "reindex_params", "reuse_params", "reuse_tokens", "role_names",
    "steps_for", "summarize", "tokens_for", "widened",
    "write_converted_wo_a", "write_descriptor", "write_inputs",
)
