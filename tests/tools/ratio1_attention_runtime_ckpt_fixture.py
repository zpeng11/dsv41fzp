#!/usr/bin/env python3
"""P0061 independent fixture for the ratio-1 runtime checkpoint protocol.

The checkpoint, raw row layout, ``wo_a`` conversion bytes and artificial input
rows are reused from the accepted P0058 fixture.  This module owns only the new
runtime surface:

* the ``P61SEQ01`` binary input stream and the ``p0061-...-v1`` descriptor;
* the minimal response grammar (metadata, five committed state prefixes, four
  formal products and the optional ``qr_bf16`` observation);
* one expectation for the L64 wire shape built exclusively from the accepted
  independent expectation modules ``ratio1_kv_expected`` and
  ``ratio1_attention_expected`` through
  ``ratio1_attention_runtime_expected.expected_step``;
* one accepted upper-level ``ref/ratio1_attention_runtime`` chain for the L96
  wire shape, whose non-square head width the directed independent sparse
  evaluator does not certify.  That fallback is disclosed by
  ``oracle_kind`` and is not claimed to be an independent component oracle.

No tool output or tool parser is used as truth; the fixture only constructs
parameter objects from the frozen checkpoint bytes.  The canonical empty state
at ``p=0`` is the first input state; each returned state is threaded directly
into the next step.
"""

import io
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "tools", ROOT / "tests" / "quant",
               ROOT / "tests" / "core", ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ckpt_ratio1_attention_fixture as base  # noqa: E402
import ratio1_attention_runtime_expected as expected  # noqa: E402
from ref.bf16_grouped_linear import Bf16GroupedMatrix  # noqa: E402
from ref.full_indexer import FullIndexerParams  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

PLAN = "P0061"
PROTOCOL = "p0061-ratio1-attention-runtime-ckpt-v1"
MAGIC = b"P61SEQ01"
LAYER = 20
MODEL_SHAPE = base.MODEL_SHAPE
SHAPE = base.SHAPE
WIDE_SHAPE = base.WIDE_SHAPE
SMALL_SHAPES = (SHAPE, WIDE_SHAPE)
STEPS = base.STEPS
MIN_STEPS, MAX_STEPS = base.MIN_STEPS, base.MAX_STEPS
WINDOW = expected.WINDOW
TOPK = expected.TOPK
BLOCK_SIZE = base.BLOCK_SIZE
TOPK_BLOCKS = base.TOPK_BLOCKS
CONTEXT = expected.CONTEXT

STATE_FIELDS = expected.STATE_FIELDS[1:]
FORMAL_FIELDS = ("hidden_bf16", "current_kv_bf16", "selected",
                 "candidate_blocks")
TRACE_FIELDS = ("qr_bf16",)
STEP_ORDER = ("next", "pool_position", "pool_visible") + STATE_FIELDS + \
    FORMAL_FIELDS
HEADER_FIELDS = ("op", "layer", "d", "r", "a", "l", "g", "o", "h", "i",
                 "steps", "trace")
FIELD_WIDTH = {
    "next": 4, "pool_position": 4, "pool_visible": 4,
    "main_packed": 1, "main_scales": 1, "index_packed": 1,
    "index_scales": 1, "swa_bf16": 2,
    "hidden_bf16": 2, "current_kv_bf16": 2,
    "selected": 4, "candidate_blocks": 4, "qr_bf16": 2,
}
HASH_FIELDS = ()

# The accepted P0058 fixture owns checkpoint bytes, raw offsets, row order,
# conversion bytes and the artificial finite input rows.
DESCRIPTOR_ORDER = base.DESCRIPTOR_ORDER
MAIN_ORDER = base.MAIN_ORDER
RETRIEVAL_ORDER = base.RETRIEVAL_ORDER
UPSTREAM_ORDER = base.UPSTREAM_ORDER
TENSOR_ORDER = base.TENSOR_ORDER
SHORT = base.SHORT
SHORT_ORDER = base.SHORT_ORDER
SHORT_TO_NAME = base.SHORT_TO_NAME
STORAGE = base.STORAGE
WIRE = base.WIRE
ELEMENT_BYTES = base.ELEMENT_BYTES
VALID_BF16 = base.VALID_BF16
FP8_CODES = base.FP8_CODES
E8M0_CODES = base.E8M0_CODES
SINK_BITS = base.SINK_BITS
WQA, WQA_SCALE = base.WQA, base.WQA_SCALE
WQB, WQB_SCALE = base.WQB, base.WQB_SCALE
WKV, WKV_SCALE = base.WKV, base.WKV_SCALE
WOA, WOA_SCALE = base.WOA, base.WOA_SCALE
WOB, WOB_SCALE = base.WOB, base.WOB_SCALE
QNORM, KVNORM, SINK = base.QNORM, base.KVNORM, base.SINK
IWQB, IWQB_SCALE = base.IWQB, base.IWQB_SCALE
IWPROJ, IWK, IKNORM = base.IWPROJ, base.IWK, base.IKNORM
CWKV, CNORM = base.CWKV, base.CNORM
CWGATE = base.CWGATE

_product = base._product
_shape = base._shape
_sha = base._sha
_values = base._values
build_checkpoint = base.build_checkpoint
layout = base.layout
raw_offsets = base.raw_offsets
conversion_layout = base.conversion_layout
convert_wo_a_bytes = base.convert_wo_a_bytes
conversion_expectation = base.conversion_expectation
tokens_for = base.tokens_for
widened = base.widened
RecordingResult = base.RecordingResult
summarize = base.summarize
geometry = base.geometry

_ARTIFACTS = None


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


# ---------------------------------------------------------------- parameter #
def params(truth, shape=SHAPE):
    """Build parameter descriptions from the frozen checkpoint raw bytes."""
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    converted = _values(convert_wo_a_bytes(truth, shape))
    from ref import ratio1_attention as ref_attention
    from ref import ratio1_kv as ref_kv
    from ref import ratio1_attention_runtime as ref_runtime

    kv_params = ref_kv.Ratio1KvParams(
        _values(truth[CWKV]["payload"]), _values(truth[CNORM]["payload"]),
        _values(truth[IWK]["payload"]), _values(truth[IKNORM]["payload"]))
    attention_params = ref_attention.Ratio1AttentionParams(
        wq_a=FP8Matrix(q_rank, dim, _values(truth[WQA]["payload"], 1),
                       _values(truth[WQA_SCALE]["payload"], 1)),
        q_norm_weight_bf16=_values(truth[QNORM]["payload"]),
        wq_b=FP8Matrix(heads * head_dim, q_rank,
                       _values(truth[WQB]["payload"], 1),
                       _values(truth[WQB_SCALE]["payload"], 1)),
        wkv=FP8Matrix(head_dim, dim, _values(truth[WKV]["payload"], 1),
                      _values(truth[WKV_SCALE]["payload"], 1)),
        kv_norm_weight_bf16=_values(truth[KVNORM]["payload"]),
        indexer=FullIndexerParams(
            FP8Matrix(index_heads * index_dim, q_rank,
                      _values(truth[IWQB]["payload"], 1),
                      _values(truth[IWQB_SCALE]["payload"], 1)),
            _values(truth[IWPROJ]["payload"])),
        wo_a=Bf16GroupedMatrix(groups, o_rank, heads * head_dim // groups,
                               converted),
        wo_b=FP8Matrix(dim, groups * o_rank,
                       _values(truth[WOB]["payload"], 1),
                       _values(truth[WOB_SCALE]["payload"], 1)),
        sink_bits=_values(truth[SINK]["payload"], 4),
    )
    return ref_runtime.Ratio1AttentionRuntimeParams(
        kv=kv_params, attention=attention_params)


def empty_state(shape=SHAPE):
    """Canonical ``p=0`` state with every valid history prefix empty."""
    return expected.empty_state(shape)


# ------------------------------------------------------------------- fields #
def field_count(shape, position):
    """Expected wire elements for one committed step."""
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    del heads, groups, o_rank, index_heads
    geo = geometry(position)
    rows = position + 1
    local_rows = min(position, WINDOW - 1)
    columns = min(rows, WINDOW - 1)
    return {
        "next": 1, "pool_position": 1, "pool_visible": 1,
        "main_packed": rows * head_dim // 2,
        "main_scales": rows * head_dim // 16,
        "index_packed": rows * index_dim // 2,
        "index_scales": rows * index_dim // 32,
        "swa_bf16": columns * head_dim,
        "hidden_bf16": dim,
        "current_kv_bf16": head_dim,
        "selected": geo["selected_rows"],
        "candidate_blocks": geo["pool_blocks"],
        "qr_bf16": q_rank,
        "local_rows": local_rows,
        "rows": rows,
    }


# ------------------------------------------------------------- input stream #
def sequence_payload(tokens, shape=SHAPE):
    """Frozen ``P61SEQ01``: magic, u32 steps, u32 zero, steps*D BF16LE."""
    dim = _shape(shape)[0]
    for token in tokens:
        if len(token) != dim:
            raise AssertionError("token width differs from D")
    header = MAGIC + len(tokens).to_bytes(4, "little") + b"\0\0\0\0"
    body = b"".join(int(code).to_bytes(2, "little")
                    for token in tokens for code in token)
    return header + body


def _write_exclusive(path, data):
    target = Path(path).absolute()
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with io.FileIO(fd, "wb", closefd=True) as output:
            output.write(data)
            output.flush()
    except BaseException:
        try:
            os.unlink(target)
        except OSError:
            pass
        raise
    return {"path": str(target), "bytes": len(data), "sha256": _sha(data)}


def write_sequence(path, tokens, shape=SHAPE):
    record = _write_exclusive(path, sequence_payload(tokens, shape))
    record["steps"] = len(tokens)
    return record


def write_descriptor(path, text):
    return _write_exclusive(path, text.encode("utf-8"))


def write_inputs(path, tokens):
    return write_sequence(path, tokens)


def write_converted_wo_a(path, truth, shape=SHAPE):
    return _write_exclusive(path, convert_wo_a_bytes(truth, shape))


# --------------------------------------------------------------- descriptor #
def _path_hex(path):
    return os.fsencode(str(Path(path).absolute())).hex()


def _head_line(op, shape, steps, trace):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    return (f"head {PROTOCOL} op={op} layer={LAYER} d={dim} r={q_rank} "
            f"a={heads} l={head_dim} g={groups} o={o_rank} h={index_heads} "
            f"i={index_dim} steps={steps} trace={int(trace)}")


def _row_line(key, dtype, dims, path, offset, length):
    shape = ",".join(str(value) for value in dims)
    return (f"row {key} {dtype} {shape} {_path_hex(path)} "
            f"{offset} {length}")


def build_descriptor(truth, shape=SHAPE, steps=STEPS, trace=0):
    """Run descriptor: head plus the twenty fixed raw checkpoint rows."""
    lines = [_head_line("run", shape, steps, trace)]
    for name in DESCRIPTOR_ORDER:
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], WIRE[name], row["shape"], row["shard"],
            row["offset"], row["length"]))
    return "\n".join(lines) + "\n"


def conversion_descriptor(truth, output, shape=SHAPE):
    """Convert descriptor: head, the two raw ``wo_a`` rows and the output."""
    lines = [_head_line("convert-woa", shape, 1, 0)]
    for name in (WOA, WOA_SCALE):
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], WIRE[name], row["shape"], row["shard"],
            row["offset"], row["length"]))
    lines.append(f"output {_path_hex(output)}")
    return "\n".join(lines) + "\n"


def descriptor_text(truth, shape=SHAPE, steps=STEPS, trace=0):
    return build_descriptor(truth, shape, steps, trace)


# -------------------------------------------------------------- expectation #
def oracle_kind(shape=SHAPE):
    """Name the accepted validation level used for this shape.

    The directed independent sparse evaluator certifies only square head
    widths, so the L96 wire shape uses the accepted upper-level ``ref`` runtime
    chain instead of inventing an uncertified scale.  The L64 shape always uses
    the independent expectation modules.
    """
    width = _shape(shape)[3]
    root = math.isqrt(width)
    return "independent" if root * root == width else "reference"


def _field(value, name):
    if isinstance(value, dict):
        return value[name]
    return getattr(value, name)


def _record(position, committed, attention, qr):
    selection = _field(attention, "selection")
    pool = _field(selection, "pool")
    return {
        "position": position,
        "next": committed.next_position,
        "pool_position": _field(pool, "position"),
        "pool_visible": _field(pool, "visible_rows"),
        "main_packed": tuple(committed.main_packed),
        "main_scales": tuple(committed.main_scales),
        "index_packed": tuple(committed.index_packed),
        "index_scales": tuple(committed.index_scales),
        "swa_bf16": tuple(committed.swa_bf16),
        "hidden_bf16": tuple(_field(attention, "hidden_bf16")),
        "current_kv_bf16": tuple(_field(attention, "current_kv_bf16")),
        "selected": tuple(_field(selection, "selected")),
        "candidate_blocks": tuple(_field(pool, "blocks")),
        "qr_bf16": tuple(qr),
    }


def _check_record(record, shape, position):
    counts = field_count(shape, position)
    if record["next"] != position + 1:
        raise AssertionError("expected next position differs")
    if record["pool_position"] != position:
        raise AssertionError("expected pool position differs")
    if record["pool_visible"] != position + 1:
        raise AssertionError("expected pool visible row count differs")
    for name in STEP_ORDER + TRACE_FIELDS:
        if not isinstance(record.get(name), tuple):
            continue
        if len(record[name]) != counts[name]:
            raise AssertionError(f"{name} length differs from geometry")


def _independent_steps(tokens, parameters, shape):
    state = empty_state(shape)
    records = []
    for position, token in enumerate(tokens):
        wanted = expected.expected_step(
            tuple(token), position, state, parameters, shape=shape,
            observe=True)
        records.append(_record(
            position, wanted["state"], wanted["attention"]["output"],
            wanted["qr_bf16"]))
        state = wanted["state"]
    return records


def _reference_steps(tokens, parameters, shape):
    """Accepted upper-level chain, only where the directed oracle cannot run."""
    from ref import ratio1_attention_runtime as ref_runtime

    state = ref_runtime.Ratio1AttentionRuntimeState(0, (), (), (), (), ())
    records = []
    for position, token in enumerate(tokens):
        trace = ref_runtime._evaluate(
            tuple(token), position, state, parameters, shape=shape,
            observe=True)
        records.append(_record(
            position, trace.output.state, trace.output.attention,
            trace.qr_bf16))
        state = trace.output.state
    return records


def reference_steps(tokens, truth, shape=SHAPE):
    """Thread the canonical empty state through the selected expectation.

    L64 is an independent component expectation; L96 is the accepted
    upper-level runtime chain because the directed sparse oracle certifies
    only square head widths.
    """
    if not tokens:
        raise AssertionError("at least one input row is required")
    if len(tokens) != len({tuple(token) for token in tokens}):
        raise AssertionError("input rows must be independent")
    parameters = params(truth, shape)
    if oracle_kind(shape) == "independent":
        records = _independent_steps(tokens, parameters, shape)
    else:
        records = _reference_steps(tokens, parameters, shape)
    for position, record in enumerate(records):
        _check_record(record, shape, position)
    return records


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
        "op": "run", "layer": LAYER, "d": dim, "r": q_rank, "a": heads,
        "l": head_dim, "g": groups, "o": o_rank, "h": index_heads,
        "i": index_dim, "steps": steps, "trace": int(trace),
    }
    for name in HEADER_FIELDS:
        observed = fields[name]
        if name == "op":
            if observed != wanted[name]:
                raise AssertionError("response op mismatch")
        elif _decimal(observed, name) != wanted[name]:
            raise AssertionError(f"response header {name} mismatch")
    return {"op": "run", "trace": int(trace), "layer": LAYER}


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
        for name in ("next", "pool_position", "pool_visible"):
            record[name] = _decimal(fields[name], name)
        if record["next"] != position + 1:
            raise AssertionError(f"step {position}: next position differs")
        if record["pool_position"] != position:
            raise AssertionError(f"step {position}: pool position differs")
        if record["pool_visible"] != position + 1:
            raise AssertionError(f"step {position}: pool visible differs")
        for name in STATE_FIELDS + FORMAL_FIELDS:
            record[name] = _decode(
                fields[name], name, counts[name], f"step{position}")
        if trace:
            record["qr_bf16"] = _decode(
                fields["qr_bf16"], "qr_bf16", counts["qr_bf16"],
                f"step{position}")
        records.append(record)
    return {"header": header, "steps": records}


def _is_nan_bf16(value):
    return (value & 0x7FFF) > 0x7F80


def _valid_bits(name, value):
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return 0 <= value < (1 << (8 * FIELD_WIDTH[name]))


def _same(name, left, right):
    if left == right:
        return True
    if name == "hidden_bf16":
        return _is_nan_bf16(left) and _is_nan_bf16(right)
    return False


def compare_records(parsed, expected_records, trace=0, shape=SHAPE):
    """Compare metadata, all committed state prefixes and formal products."""
    records = parsed["steps"] if isinstance(parsed, dict) else parsed
    if len(records) != len(expected_records):
        raise AssertionError("comparison step count mismatch")
    total, fields = 0, {}
    for got, want in zip(records, expected_records):
        if got["position"] != want["position"]:
            raise AssertionError("position differs")
        stage = {}
        names = list(STEP_ORDER) + (list(TRACE_FIELDS) if trace else [])
        for name in names:
            if isinstance(want[name], (list, tuple)):
                if (len(got[name]) != len(want[name])
                        or not all(_valid_bits(name, value)
                                   for value in (*got[name], *want[name]))
                        or not all(_same(name, left, right)
                                   for left, right in zip(got[name],
                                                          want[name]))):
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
    del shape
    return total, fields


def primary_file_mode(path):
    """Return the mode bits used by tests for private evidence files."""
    return Path(path).stat().st_mode & 0o777


__all__ = (
    "BLOCK_SIZE", "CONTEXT", "CWGATE", "DESCRIPTOR_ORDER", "ELEMENT_BYTES",
    "FIELD_WIDTH", "FORMAL_FIELDS", "FP8_CODES", "HEADER_FIELDS", "LAYER",
    "MAGIC", "MAIN_ORDER", "MAX_STEPS", "MIN_STEPS", "MODEL_SHAPE", "PLAN",
    "PROTOCOL", "RETRIEVAL_ORDER", "SHAPE", "SHORT", "SHORT_ORDER",
    "SHORT_TO_NAME", "SMALL_SHAPES", "STATE_FIELDS", "STEP_ORDER", "STEPS",
    "STORAGE", "TENSOR_ORDER", "TOPK", "TOPK_BLOCKS", "TRACE_FIELDS",
    "UPSTREAM_ORDER", "WIDE_SHAPE", "WINDOW", "WIRE", "build_checkpoint",
    "build_descriptor", "compare_records", "configure", "conversion_descriptor",
    "conversion_expectation", "conversion_layout", "convert_wo_a_bytes",
    "descriptor_text", "empty_state", "field_count", "geometry", "layout",
    "oracle_kind", "params", "parse_response", "primary_file_mode", "process",
    "raw_offsets",
    "reference_steps", "sequence_payload", "summarize", "tokens_for",
    "widened", "write_converted_wo_a", "write_descriptor", "write_inputs",
    "write_sequence",
)
