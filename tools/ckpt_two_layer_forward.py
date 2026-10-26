#!/usr/bin/env python3
"""P0047 fixed layer.0 -> layer.1 real-weight checkpoint parity.

The accepted P0044 and P0046 loaders own both layers' `attn`/mHC/norm/FFN
bindings, the complete expert tables, the production `wo_a` conversion and the
source/checkpoint identity closure. This orchestrator joins them under one
snapshot: `layers.0` is bound as layer.0, while the real `layers.1` entries
(including the six Engram tensors and the selected table rows) are bound as
layer.1. Neither the table nor any whole shard is mapped.

One artificial finite residual, explicit non-default incoming pre, position and
two distinguishable histories enter `ref/two_layer_forward.py` once. That trace
is shared by the ordinary/trace outputs of every `--exe`. Both production
`wo_a` conversions are checked word-by-word against `ref/dequant.py` before the
same converted files are reused by every executor. Public snapshot evidence
requires a committed clean checkout. `stage="worktree"` and `test_shape=True`
are internal, explicitly non-formal modes; they can never report `formal_clean`.
Exit: 0 pass, 1 validation/parity failure, 2 argument, I/O, dirty-checkout, or
identity failure; never skip.
"""

import argparse
import contextlib
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The accepted layer.1 tool owns the fresh-process gate for the complete
# layer.1 closure. Its import must happen here, before any new module enters.
_PRELOADED_MODULES = frozenset(sys.modules)
_TWO_LAYER_RELATIVE = "ref/two_layer_forward.py"
_TWO_LAYER_PATH = (ROOT / _TWO_LAYER_RELATIVE).resolve()
_REQUIRED_FRESH_TOOL_MODULES = frozenset({
    "tools.ckpt_layer1_block", "tools.ckpt_swa_block",
    "tools.ckpt_swa_sublayer", "tools.ckpt_swa_attention",
    "tools.ckpt_attention_output_projection",
    "tools.ckpt_attention_projection", "tools.ckpt_sparse_attention",
    "tools.ckpt_ffn", "tools.ckpt_full_moe", "tools.ckpt_shared_expert",
    "tools.ckpt_expert", "tools.ckpt_inventory",
    "ref.two_layer_forward",
})
_PRELOADED_REQUIRED = sorted(_REQUIRED_FRESH_TOOL_MODULES & _PRELOADED_MODULES)
if _PRELOADED_REQUIRED:
    raise RuntimeError(
        "required two-layer modules were loaded before this tool; run the "
        "verifier in a fresh process: " + ", ".join(_PRELOADED_REQUIRED))
_TWO_LAYER_SHA = hashlib.sha256(_TWO_LAYER_PATH.read_bytes()).hexdigest()

_LOADER_SOURCES = {}
for _name in sorted(_REQUIRED_FRESH_TOOL_MODULES):
    if not _name.startswith("tools."):
        continue
    _path = (ROOT / (_name.replace(".", "/") + ".py")).resolve()
    if not _path.is_file():
        raise RuntimeError(f"required tool loader source is missing: {_name}")
    _LOADER_SOURCES[_name] = (
        _path, hashlib.sha256(_path.read_bytes()).hexdigest())
del _name, _path


class _SourceOnlyLoader(importlib.abc.Loader):
    """Compile the captured source directly; never consult a pyc."""

    def __init__(self, fullname, path, expected_sha):
        self.fullname = fullname
        self.path = path
        self.expected_sha = expected_sha

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        source = self.path.read_bytes()
        if hashlib.sha256(source).hexdigest() != self.expected_sha:
            raise RuntimeError(f"source bytes changed before execution: {self.path}")
        code = compile(source, str(self.path), "exec", dont_inherit=True)
        module.__file__ = str(self.path)
        module.__loader__ = self
        exec(code, module.__dict__)


class _SourceOnlyFinder(importlib.abc.MetaPathFinder):
    def __init__(self, sources):
        self.sources = dict(sources)

    def find_spec(self, fullname, path=None, target=None):
        entry = self.sources.get(fullname)
        if entry is None:
            return None
        source_path, source_sha = entry
        loader = _SourceOnlyLoader(fullname, source_path, source_sha)
        return importlib.machinery.ModuleSpec(
            fullname, loader, origin=str(source_path))


_ALL_SOURCES = dict(_LOADER_SOURCES)
_ALL_SOURCES["ref.two_layer_forward"] = (_TWO_LAYER_PATH, _TWO_LAYER_SHA)
_SOURCE_ONLY_FINDER = _SourceOnlyFinder(_ALL_SOURCES)
sys.meta_path.insert(0, _SOURCE_ONLY_FINDER)
try:
    from tools import ckpt_layer1_block as lb  # noqa: E402

    import ref.two_layer_forward as ref_two  # noqa: E402
finally:
    sys.meta_path.remove(_SOURCE_ONLY_FINDER)

for _name, (_path, _sha) in _LOADER_SOURCES.items():
    _module = sys.modules.get(_name)
    if _module is None or getattr(_module, "__file__", None) is None:
        raise RuntimeError(f"required tool loader was not imported: {_name}")
    if Path(_module.__file__).resolve() != _path:
        raise RuntimeError(f"tool loader origin differs: {_name}")
    if hashlib.sha256(_path.read_bytes()).hexdigest() != _sha:
        raise RuntimeError(f"{_path.relative_to(ROOT)} changed during import")
del _name, _path, _sha, _module

if Path(ref_two.__file__).resolve() != _TWO_LAYER_PATH:
    raise RuntimeError(
        "imported ref.two_layer_forward origin differs from the closure")
if hashlib.sha256(_TWO_LAYER_PATH.read_bytes()).hexdigest() != _TWO_LAYER_SHA:
    raise RuntimeError("ref/two_layer_forward.py changed during its import window")

sb = lb.sb
ConsumptionError = lb.ConsumptionError
EvidenceError = lb.EvidenceError
inv = lb.inv
TensorDescriptor = lb.TensorDescriptor
PREFIX0 = "layers.0"
PREFIX1 = "layers.1"
PROTOCOL = "two-layer-forward-v1"
H = lb.H
MODEL_SHAPE = lb.MODEL_SHAPE
MODEL_FFN_SHAPE = lb.MODEL_FFN_SHAPE
MODEL_ENGRAM_SHAPE = lb.MODEL_ENGRAM_SHAPE
TEST_SHAPE = lb.TEST_SHAPE
TEST_FFN_SHAPE = lb.TEST_FFN_SHAPE
TEST_ENGRAM_SHAPE = (TEST_SHAPE[0], 3, 32)
TABLE_ROWS = lb.TABLE_ROWS
COPIES = lb.COPIES
DEFAULT_POSITION = lb.DEFAULT_POSITION
EXECUTOR_TIMEOUT = lb.EXECUTOR_TIMEOUT
DTYPE_TOKEN = lb.DTYPE_TOKEN
EMBED_WEIGHT = lb.EMBED_WEIGHT
EMBED_SCALE = lb.EMBED_SCALE
_read_descriptor = lb._read_descriptor
_MappedInterval = lb._MappedInterval

RESPONSE_WIDTHS = {
    "ordinary_output_bf16": 4,
    "ordinary_next_pre": 8,
    "ordinary_layer0_current_kv_bf16": 4,
    "ordinary_layer1_current_kv_bf16": 4,
    "trace_output_bf16": 4,
    "trace_next_pre": 8,
    "trace_layer0_current_kv_bf16": 4,
    "trace_layer1_current_kv_bf16": 4,
    "trace_layer0_residual_bf16": 4,
    "trace_layer0_next_pre": 8,
}
EXPECTATION_FIELDS = (
    "output_bf16", "next_pre_bits", "layer0_current_kv_bf16",
    "layer1_current_kv_bf16", "layer0_residual_bf16",
    "layer0_next_pre_bits",
)
_INPUT_RECIPE = {
    "residual": sb.sub._INPUT_RECIPE["residual"],
    "incoming_pre_fp32_bits": sb.sub._INPUT_RECIPE["incoming_pre_fp32_bits"],
    "layer0_history": sb.sub._INPUT_RECIPE["history"],
    "layer1_history": "same finite recipe with +1 row/channel salt; distinct "
                      "from layer.0 history and never swapped",
    "hash_ids": "explicit ordered table rows; repeats preserved; range [0,T)",
    "encoding": "row-major [H,D] BF16 uint16, H raw FP32 uint32, [row,L] BF16 "
                "histories and selected [C,J]/[C,J/32] Engram rows; "
                "little-endian",
}
_SOURCE_EXPLICIT = (
    "include/df/block/two_layer_forward.h",
    "src/block/two_layer_forward.cpp",
    "src/block/two_layer_forward_detail.h",
    "tools/ckpt_two_layer_forward.py",
    "ref/two_layer_forward.py",
    "tests/block/two_layer_forward_ckpt_exec.cpp",
    "tests/block/two_layer_forward_ckpt_support.h",
    "tests/tools/test_ckpt_two_layer_forward.py",
)


@dataclass(frozen=True)
class Case:
    position: int
    residual_bf16: tuple
    incoming_pre_bits: tuple
    layer0_history_bf16: tuple
    layer1_history_bf16: tuple
    history_rows: int


def _shape(shape):
    return sb.sub._shape(shape)


def _engram_shape(shape):
    return lb._engram_shape(shape)


def _descriptor_map(descriptors):
    return lb._descriptor_map(descriptors)


def _expected_lengths(shape=MODEL_SHAPE):
    d, _, _, head_dim, _, _ = _shape(shape)
    return {
        "output_bf16": H * d,
        "next_pre_bits": H,
        "layer0_current_kv_bf16": head_dim,
        "layer1_current_kv_bf16": head_dim,
        "layer0_residual_bf16": H * d,
        "layer0_next_pre_bits": H,
    }


def tensor_descriptors(snapshot, shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE,
                       engram_shape=MODEL_ENGRAM_SHAPE):
    """Bind the real layers.0 block and the real layers.1 Engram+block."""
    layer0 = tuple(sb.tensor_descriptors(snapshot, shape, ffn_shape))
    layer1, _engram_view, _engram_mapping = lb.tensor_descriptors(
        snapshot, shape, ffn_shape, engram_shape)
    layer1 = tuple(layer1)
    if any(not item.name.startswith(PREFIX0 + ".") for item in layer0):
        raise ConsumptionError("descriptor", "layer.0 binding mixed other keys")
    if tuple(item.name for item in layer1[:len(lb.ENGRAM_ORDER)]) != lb.ENGRAM_ORDER:
        raise ConsumptionError("descriptor", "layer.1 Engram order mismatch")
    if any(not item.name.startswith(PREFIX1 + ".") for item in layer1):
        raise ConsumptionError("descriptor", "layer.1 binding mixed other keys")
    names0 = {item.name for item in layer0}
    names1 = {item.name for item in layer1}
    if names0 & names1:
        raise ConsumptionError("descriptor", "the two layer bindings overlap")
    return layer0, layer1


def verify_descriptors(snapshot, layer0, layer1, shape=MODEL_SHAPE,
                       ffn_shape=MODEL_FFN_SHAPE,
                       engram_shape=MODEL_ENGRAM_SHAPE):
    """Check each binding against its own real layer raw index/header."""
    records0 = sb.verify_descriptors(snapshot, layer0, shape, ffn_shape)
    records1 = lb.verify_descriptors(snapshot, layer1, shape, ffn_shape,
                                     engram_shape)
    if len(records0) != len(layer0) or len(records1) != len(layer1):
        raise ConsumptionError("descriptor", "binding record count mismatch")
    return ([{**record, "layer": 0,
              "source": "real layers.0 " + record["source"]}
             for record in records0],
            [{**record, "layer": 1} for record in records1])


def read_rows(snapshot, layer1_descriptors, engram_shape=MODEL_ENGRAM_SHAPE,
              hash_ids=None):
    """Read exactly the selected table rows; the table is never traversed."""
    return lb.read_rows(snapshot, layer1_descriptors[:len(lb.ENGRAM_ORDER)],
                        engram_shape, hash_ids)


def _default_hash_ids(count):
    return lb._default_hash_ids(count)


def _checked_hash_ids(hash_ids, count):
    return lb._checked_hash_ids(hash_ids, count)


def _parse_hash_ids(text, count):
    return lb._parse_hash_ids(text, count)


def input_case(shape=MODEL_SHAPE, position=DEFAULT_POSITION):
    """One residual/pre plus two distinct finite histories of the same window."""
    case = sb.input_case(shape, position)
    head_dim = _shape(shape)[3]
    rows = min(position, sb.sub.WINDOW - 1)
    layer1_history = tuple(
        (int((row + channel + 1) % 5 == 0) << 15)
        | ((121 + (3 * row + channel // 32 + 1) % 7) << 7)
        | ((17 * channel + 23 * row + 7) % 128)
        for row in range(rows) for channel in range(head_dim))
    if len(layer1_history) != rows * head_dim:
        raise ConsumptionError("input", "layer.1 history length mismatch")
    if layer1_history == case.history_bf16:
        raise ConsumptionError("input", "the two histories are not distinct")
    return Case(case.position, case.residual_bf16, case.incoming_pre_bits,
                case.history_bf16, layer1_history, rows)


def build_conversion_request(descriptors, output, layer, shape=MODEL_SHAPE,
                             test_shape=False):
    """The production wo_a conversion request for one real layer."""
    d, r, heads, head_dim, groups, o_rank = _shape(shape)
    prefix = PREFIX0 if layer == 0 else PREFIX1
    by_name = _descriptor_map(descriptors)
    weight = by_name[f"{prefix}.attn.wo_a.weight"]
    scale = by_name[f"{prefix}.attn.wo_a.scale"]
    paths = []
    for descriptor in (weight, scale):
        if descriptor.path not in paths:
            paths.append(descriptor.path)
    lines = [
        f"head op=convert protocol={PROTOCOL} rows={groups * o_rank} "
        f"cols={heads * head_dim // groups} test={int(test_shape)}",
        *sb.sub._file_lines(paths),
    ]
    for descriptor, key, dtype in ((weight, "wo_a_weight", "f8_e4m3"),
                                   (scale, "wo_a_scale", "f8_e8m0")):
        lines.append(f"{key} {dtype} {paths.index(descriptor.path)} "
                     f"{descriptor.offset} {descriptor.length}")
    lines.append(f"output {sb.sub._path_hex(str(Path(output).absolute()))}")
    return "\n".join(lines) + "\n"


def _converted_descriptor(name, converted, shape):
    return TensorDescriptor(name, str(Path(converted).absolute()), 0,
                            os.path.getsize(converted), "BF16", shape)


def _layer_run_descriptors(descriptors, prefix, converted, shape):
    """Replace wo_a with the verified converted file and drop its scale."""
    by_name = _descriptor_map(descriptors)
    selected = []
    for descriptor in descriptors:
        if descriptor.name == f"{prefix}.attn.wo_a.weight":
            selected.append(_converted_descriptor(
                descriptor.name, converted, descriptor.shape))
        elif descriptor.name == f"{prefix}.attn.wo_a.scale":
            continue
        else:
            selected.append(descriptor)
    if f"{prefix}.attn.wo_a.weight" not in by_name:
        raise ConsumptionError("descriptor", f"missing {prefix} wo_a weight")
    return selected


def _run_key(name, prefix):
    if prefix == PREFIX1:
        if not name.startswith(PREFIX1 + "."):
            raise ConsumptionError("descriptor", f"unexpected layer.1 tensor {name}")
        name = PREFIX0 + name[len(PREFIX1):]
    return sb._run_key(name)


def build_run_request(layer0_descriptors, layer1_descriptors, converted0,
                      converted1, case, rows, hash_ids,
                      shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE,
                      engram_shape=MODEL_ENGRAM_SHAPE, test_shape=False):
    d, r, heads, head_dim, groups, o_rank = _shape(shape)
    inter, count = ffn_shape
    dc, c, j = _engram_shape(engram_shape)
    if dc != d:
        raise ConsumptionError("input", "Engram D differs from Block D")
    if len(case.residual_bf16) != H * d:
        raise ConsumptionError("input", "residual length does not equal H*D")
    if len(case.incoming_pre_bits) != H:
        raise ConsumptionError("input", "incoming pre length does not equal H")
    expected_history = case.history_rows * head_dim
    if (len(case.layer0_history_bf16) != expected_history
            or len(case.layer1_history_bf16) != expected_history):
        raise ConsumptionError("input", "history length does not equal h*L")

    by_l1 = _descriptor_map(layer1_descriptors)
    selected0 = _layer_run_descriptors(
        layer0_descriptors, PREFIX0, converted0, shape)
    selected1_block = _layer_run_descriptors(
        [item for item in layer1_descriptors
         if item.name.startswith(PREFIX1 + ".") and item.name not in lb.ENGRAM_ORDER],
        PREFIX1, converted1, shape)
    engram_selected = []
    for name in (lb.WKV_WEIGHT, lb.WKV_SCALE, lb.Q_WEIGHT, lb.K_WEIGHT):
        engram_selected.append(by_l1[name])

    paths = []
    for descriptor in selected0 + engram_selected + selected1_block:
        if descriptor.path not in paths:
            paths.append(descriptor.path)
    for read in rows.reads:
        for part in ("weight", "scale"):
            if read[part]["path"] not in paths:
                paths.append(read[part]["path"])

    lines = [
        f"head op=run protocol={PROTOCOL} d={d} r={r} a={heads} l={head_dim} "
        f"g={groups} o={o_rank} n={count} i={inter} c={c} j={j} "
        f"position={case.position} trace=1 test={int(test_shape)}",
        *sb.sub._file_lines(paths),
        "residual " + " ".join(f"{value:04x}" for value in case.residual_bf16),
        "pre " + " ".join(f"{value:08x}" for value in case.incoming_pre_bits),
        "history0 " + " ".join(f"{value:04x}"
                              for value in case.layer0_history_bf16),
        "history1 " + " ".join(f"{value:04x}"
                              for value in case.layer1_history_bf16),
    ]
    for read in rows.reads:
        weight, scale = read["weight"], read["scale"]
        lines.append(
            f"row {read['column']} {read['hash_id']} f8_e4m3 "
            f"{paths.index(weight['path'])} {weight['offset']} {weight['length']} "
            f"f8_e8m0 {paths.index(scale['path'])} {scale['offset']} {scale['length']}")
    for descriptor, key in ((by_l1[lb.WKV_WEIGHT], "engram_wkv_weight"),
                            (by_l1[lb.WKV_SCALE], "engram_wkv_scale"),
                            (by_l1[lb.Q_WEIGHT], "engram_q_weight"),
                            (by_l1[lb.K_WEIGHT], "engram_k_weight")):
        lines.append(f"layer1 {key} {DTYPE_TOKEN[descriptor.dtype]} "
                     f"{paths.index(descriptor.path)} {descriptor.offset} "
                     f"{descriptor.length}")
    for prefix, selected in ((PREFIX0, selected0), (PREFIX1, selected1_block)):
        layer = "layer0" if prefix == PREFIX0 else "layer1"
        for descriptor in selected:
            token = DTYPE_TOKEN[descriptor.dtype]
            lines.append(f"{layer} {_run_key(descriptor.name, prefix)} {token} "
                         f"{paths.index(descriptor.path)} {descriptor.offset} "
                         f"{descriptor.length}")
    return "\n".join(lines) + "\n"


def _execute(executable, request, context, env=None):
    return lb._execute(executable, request, context, env=env)


def parse_response(response, context):
    if response.startswith("err "):
        kind = next((token[5:] for token in response.split()
                     if token.startswith("kind=")), "executor")
        raise ConsumptionError(kind, f"{context}: {response}")
    if not response.startswith("ok ; "):
        raise ConsumptionError(
            "protocol", f"{context}: unexpected response {response[:64]!r}")
    fields = {}
    for chunk in response[len("ok ; "):].split(" ; "):
        if not chunk or chunk != chunk.strip() or chunk.count("=") != 1:
            raise ConsumptionError("protocol", f"{context}: malformed response chunk")
        name, values = chunk.split("=", 1)
        if name not in RESPONSE_WIDTHS:
            raise ConsumptionError(
                "protocol", f"{context}: unexpected response field {name!r}")
        if name in fields:
            raise ConsumptionError(
                "protocol", f"{context}: duplicate response field {name!r}")
        tokens = values.split(" ")
        width = RESPONSE_WIDTHS[name]
        if not tokens or any(not token or len(token) != width
                             or not sb.sub.base._HEX.fullmatch(token)
                             for token in tokens):
            raise ConsumptionError(
                "protocol", f"{context}: field {name!r} is not {width}-digit "
                            "lowercase hex")
        fields[name] = [int(token, 16) for token in tokens]
    if set(fields) != set(RESPONSE_WIDTHS):
        raise ConsumptionError(
            "protocol", f"{context}: response fields "
                        f"missing={sorted(set(RESPONSE_WIDTHS) - set(fields))} "
                        f"extra={sorted(set(fields) - set(RESPONSE_WIDTHS))}")
    return fields


def compare_case(fields, expectation, shape=MODEL_SHAPE):
    pairs = (
        ("ordinary_output_bf16", "output_bf16", 16),
        ("ordinary_next_pre", "next_pre_bits", 32),
        ("ordinary_layer0_current_kv_bf16", "layer0_current_kv_bf16", 16),
        ("ordinary_layer1_current_kv_bf16", "layer1_current_kv_bf16", 16),
        ("trace_output_bf16", "output_bf16", 16),
        ("trace_next_pre", "next_pre_bits", 32),
        ("trace_layer0_current_kv_bf16", "layer0_current_kv_bf16", 16),
        ("trace_layer1_current_kv_bf16", "layer1_current_kv_bf16", 16),
        ("trace_layer0_residual_bf16", "layer0_residual_bf16", 16),
        ("trace_layer0_next_pre", "layer0_next_pre_bits", 32),
    )
    compared, stages = 0, {}
    for actual_name, expected_name, width in pairs:
        want = expectation[expected_name]
        got = fields.get(actual_name)
        compared += sb.sub.base.values_equal(want, got, width, actual_name)
        stages[actual_name] = sb.sub.base._stage_record(want, got, width)
    for ordinary, traced, width in (
            ("ordinary_output_bf16", "trace_output_bf16", 16),
            ("ordinary_next_pre", "trace_next_pre", 32),
            ("ordinary_layer0_current_kv_bf16",
             "trace_layer0_current_kv_bf16", 16),
            ("ordinary_layer1_current_kv_bf16",
             "trace_layer1_current_kv_bf16", 16)):
        want, got = fields[ordinary], fields[traced]
        compared += sb.sub.base.values_equal(
            want, got, width, f"{ordinary} vs {traced}")
        stages[f"{ordinary}_vs_{traced}"] = sb.sub.base._stage_record(
            want, got, width)
    sb.sub._finite_or_inf_bf16(fields["ordinary_output_bf16"],
                               "ordinary_output_bf16")
    sb.sub._finite_or_inf_bf16(fields["trace_output_bf16"], "trace_output_bf16")
    for name in ("ordinary_next_pre", "trace_next_pre", "trace_layer0_next_pre"):
        sb.sub._finite_fp32(fields[name], name)
    for name in ("ordinary_layer0_current_kv_bf16",
                 "ordinary_layer1_current_kv_bf16",
                 "trace_layer0_current_kv_bf16",
                 "trace_layer1_current_kv_bf16",
                 "trace_layer0_residual_bf16"):
        sb.sub._finite_bf16(fields[name], name)
    lengths = _expected_lengths(shape)
    trace_fields = {
        "output_bf16": "trace_output_bf16",
        "next_pre_bits": "trace_next_pre",
        "layer0_current_kv_bf16": "trace_layer0_current_kv_bf16",
        "layer1_current_kv_bf16": "trace_layer1_current_kv_bf16",
        "layer0_residual_bf16": "trace_layer0_residual_bf16",
        "layer0_next_pre_bits": "trace_layer0_next_pre",
    }
    for name, expected in lengths.items():
        actual = fields[trace_fields[name]]
        if len(actual) != expected:
            raise ConsumptionError("mismatch", f"{name}: response length mismatch")
    return compared, stages


def _validate_expectation(expectation, shape):
    lengths = _expected_lengths(shape)
    widths = {"output_bf16": 16, "next_pre_bits": 32,
              "layer0_current_kv_bf16": 16, "layer1_current_kv_bf16": 16,
              "layer0_residual_bf16": 16, "layer0_next_pre_bits": 32}
    for name, length in lengths.items():
        values = expectation.get(name)
        if not isinstance(values, tuple) or len(values) != length:
            raise ConsumptionError("oracle", f"{name}: unexpected value count")
        for index, value in enumerate(values):
            if (not isinstance(value, int) or isinstance(value, bool)
                    or not 0 <= value < (1 << widths[name])):
                raise ConsumptionError(
                    "oracle", f"{name}[{index}]: invalid raw value")
    sb.sub._finite_or_inf_bf16(expectation["output_bf16"], "output_bf16")
    sb.sub._finite_fp32(expectation["next_pre_bits"], "next_pre_bits")
    sb.sub._finite_bf16(expectation["layer0_current_kv_bf16"],
                        "layer0_current_kv_bf16")
    sb.sub._finite_bf16(expectation["layer1_current_kv_bf16"],
                        "layer1_current_kv_bf16")
    sb.sub._finite_bf16(expectation["layer0_residual_bf16"],
                        "layer0_residual_bf16")
    sb.sub._finite_fp32(expectation["layer0_next_pre_bits"],
                        "layer0_next_pre_bits")


def _build_block_params(attn_payloads, attn_hc, sink_bits, wo_a, codes, scales,
                        gate, experts, shared, ffn_hc, shape, ffn_shape):
    """Layer.0 parameter group; the layer.1 equivalent is the accepted helper."""
    d, r, heads, head_dim, groups, o_rank = _shape(shape)
    count, _, inter = ffn_shape[1], d, ffn_shape[0]
    q_count = heads * head_dim
    middle = groups * o_rank
    matrices = {short: sb.sub._matrix(attn_payloads.matrices[short])
                for short in sb.sub.base.front.MATRIX_ORDER}
    grouped = sb.sub.base.ref_grouped.Bf16GroupedMatrix(
        groups, o_rank, q_count // groups, wo_a)
    fp8 = sb.sub.base.ref_fp8.FP8Matrix(d, middle, codes, scales)
    attention_hc = sb.sub.base.ref_mhc.HcParams(
        d, attn_hc.fn, attn_hc.scale, attn_hc.base)
    gate_matrix, routed, shared_matrices, ffn_hc_params = sb._build_ffn_params(
        gate, experts, shared, ffn_hc, count, d, inter)
    attention_params = sb.ref_block.SwaBlockAttentionParams(
        attention_hc, attn_hc.norm, matrices["wq_a"], tuple(attn_payloads.q_norm),
        matrices["wq_b"], matrices["wkv"], tuple(attn_payloads.kv_norm),
        grouped, fp8, tuple(sink_bits))
    ffn_params = sb.ref_block.SwaBlockFfnParams(
        ffn_hc_params, ffn_hc.norm, gate_matrix, tuple(gate.bias), routed,
        shared_matrices[0], shared_matrices[1], shared_matrices[2], False, None)
    return sb.ref_block.SwaBlockParams(attention_params, ffn_params)


def _engram_params(rows, hash_ids, wkv_weight_owner, wkv_scale_owner,
                   q_values, k_values, engram_shape):
    d, c, j = _engram_shape(engram_shape)
    private = lb.ref_engram._Shape(COPIES, d, c, j, TABLE_ROWS)
    n, k = (COPIES + 1) * d, c * j
    matrix = lb.ref_fp8_linear.FP8Matrix(
        n, k, wkv_weight_owner.view, wkv_scale_owner.view)
    return lb.ref_engram.EngramParams(
        lb.ref_engram.EngramRows(hash_ids, rows.w_codes, rows.scales),
        matrix, q_values, k_values), private


_ORACLE_INVOCATIONS = 0


def _oracle(case, layer0_params, layer1_params, private_engram, shape,
            ffn_shape):
    global _ORACLE_INVOCATIONS
    _ORACLE_INVOCATIONS += 1
    params = ref_two.TwoLayerForwardParams(layer0_params, layer1_params)
    try:
        with sb.sub.base._bounded_reference(), sb.sub._sublayer_bounded():
            trace = ref_two._evaluate(
                case.residual_bf16, case.incoming_pre_bits, case.position,
                case.layer0_history_bf16, case.layer1_history_bf16, params,
                observe=True, shape=shape, ffn_shape=ffn_shape,
                engram_shape=private_engram)
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise ConsumptionError("oracle", str(exc)) from None
    output = trace.output
    return {
        "output_bf16": tuple(output.output_bf16),
        "next_pre_bits": tuple(output.next_pre_bits),
        "layer0_current_kv_bf16": tuple(output.layer0_current_kv_bf16),
        "layer1_current_kv_bf16": tuple(output.layer1_current_kv_bf16),
        "layer0_residual_bf16": tuple(trace.layer0_residual_bf16),
        "layer0_next_pre_bits": tuple(trace.layer0_next_pre_bits),
    }


def _actual_payloads(layer0_descriptors, layer1_descriptors):
    records0 = [{**sb.sub.base.descriptor_identity(item), "layer": 0}
                for item in layer0_descriptors]
    records1 = [{**item, "layer": 1}
                for item in lb._actual_payloads(layer1_descriptors)]
    return records0 + records1


def _source_paths():
    paths = set(lb._source_paths())
    for relative in _SOURCE_EXPLICIT:
        path = (ROOT / relative).resolve()
        if not path.is_file():
            raise ConsumptionError("io", f"required source file is missing: {relative}")
        paths.add(path)
    for item in IMPORT_MODULE_IDENTITIES.values():
        paths.add(Path(item["origin"]).resolve())
    return tuple(sorted(paths, key=str))


def _source_records():
    return [{"relative": path.relative_to(ROOT).as_posix(),
             **sb._file_identity(path)} for path in _source_paths()]


_LOADER_MODULES = tuple(sorted(_LOADER_SOURCES))
_SELF_KEY = "tools.ckpt_two_layer_forward"
_SELF_MODULE = sys.modules[__name__]


def _module_identities():
    identities = {name: dict(item)
                  for name, item in lb.IMPORT_MODULE_IDENTITIES.items()}
    module = sys.modules.get("ref.two_layer_forward")
    if module is None or getattr(module, "__file__", None) is None:
        raise RuntimeError("required two-layer module was not imported")
    origin = Path(module.__file__).resolve()
    if origin != _TWO_LAYER_PATH:
        raise RuntimeError("required two-layer module origin differs")
    identities["ref.two_layer_forward"] = {
        "origin": str(origin), "source_sha256": _TWO_LAYER_SHA,
        "preloaded_before_import": "ref.two_layer_forward" in _PRELOADED_MODULES,
        "capture": "fresh source-only loader",
    }
    for name in _LOADER_MODULES:
        module = sys.modules.get(name)
        path = None if module is None else getattr(module, "__file__", None)
        if path is None:
            raise RuntimeError(f"required tool loader was not imported: {name}")
        resolved = Path(path).resolve()
        source_path, source_sha = _LOADER_SOURCES[name]
        if resolved != source_path:
            raise RuntimeError(f"tool loader origin differs: {name}")
        try:
            resolved.relative_to(ROOT)
        except ValueError:
            raise RuntimeError(
                f"tool loader origin is outside the repository: {name}") from None
        inherited = identities.get(name)
        if inherited is not None and inherited["source_sha256"] != source_sha:
            raise RuntimeError(f"inherited loader source differs: {name}")
        identities[name] = {
            "origin": str(resolved), "source_sha256": source_sha,
            "preloaded_before_import": name in _PRELOADED_MODULES,
            "capture": "inherited accepted closure" if inherited is not None
                       else "fresh source-only tool loader",
        }
    self_path = Path(__file__).resolve()
    self_sha = hashlib.sha256(self_path.read_bytes()).hexdigest()
    identities[_SELF_KEY] = {
        "origin": str(self_path), "source_sha256": self_sha,
        "preloaded_before_import": False,
        "capture": "fresh self module",
    }
    return identities


IMPORT_MODULE_IDENTITIES = _module_identities()
_MODULE_LOOKUP = {name: name for name in IMPORT_MODULE_IDENTITIES}
_MODULE_LOOKUP[_SELF_KEY] = __name__
_IMPORTED_MODULES = {
    name: sys.modules.get(_MODULE_LOOKUP[name])
    for name in IMPORT_MODULE_IDENTITIES}
_IMPORTED_LOADER_STATE = {}
for _name, _module in _IMPORTED_MODULES.items():
    if _module is None:
        raise RuntimeError(f"required module is absent after import: {_name}")
    _spec = getattr(_module, "__spec__", None)
    _IMPORTED_LOADER_STATE[_name] = (
        getattr(_module, "__loader__", None), _spec,
        getattr(_spec, "loader", None))
del _name, _module, _spec


def _verify_module_sources(sources):
    by_relative = {record["relative"]: record["sha256"] for record in sources}
    for name, item in IMPORT_MODULE_IDENTITIES.items():
        origin = Path(item["origin"]).resolve()
        try:
            relative = origin.relative_to(ROOT).as_posix()
        except ValueError:
            raise ConsumptionError(
                "identity", f"module source is outside the repository: {name}") from None
        if by_relative.get(relative) != item["source_sha256"]:
            raise ConsumptionError(
                "identity", f"module source changed after import: {name} ({relative})")
    return len(IMPORT_MODULE_IDENTITIES)


def _verify_live_modules():
    """Reject a swapped module object, loader, origin, or loaded source."""
    lb._verify_live_modules()
    for name, item in IMPORT_MODULE_IDENTITIES.items():
        module = sys.modules.get(_MODULE_LOOKUP[name])
        if module is None or module is not _IMPORTED_MODULES[name]:
            raise ConsumptionError(
                "identity", f"module object changed after import: {name}")
        loader, spec, spec_loader = _IMPORTED_LOADER_STATE[name]
        if (getattr(module, "__loader__", None) is not loader
                or getattr(module, "__spec__", None) is not spec
                or getattr(spec, "loader", None) is not spec_loader):
            raise ConsumptionError(
                "identity", f"module loader or spec changed after import: {name}")
        origin = getattr(module, "__file__", None)
        if origin is None or Path(origin).resolve() != Path(item["origin"]).resolve():
            raise ConsumptionError(
                "identity", f"module origin changed after import: {name}")
        source = Path(item["origin"]).resolve()
        if (not source.is_file()
                or hashlib.sha256(source.read_bytes()).hexdigest()
                != item["source_sha256"]):
            raise ConsumptionError(
                "identity", f"module loaded source changed after import: {name}")
    return len(IMPORT_MODULE_IDENTITIES)


def _identity(checkpoint, executables, reference):
    sources = _source_records()
    _verify_module_sources(sources)
    _verify_live_modules()
    return {
        "git": sb.sub.base.bounded._source_identity(),
        "sources": sources,
        "modules": IMPORT_MODULE_IDENTITIES,
        "binaries": [sb._file_identity(executable) for executable in executables],
        "checkpoint": sb._checkpoint_metadata_identity(checkpoint, reference),
    }


def _check_git(require_clean, identity, point):
    if require_clean and identity["git"]["dirty"]:
        raise ConsumptionError("dirty", f"evidence {point} snapshot is dirty")


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE, *,
        shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE,
        engram_shape=MODEL_ENGRAM_SHAPE, test_shape=False, stage="formal",
        position=DEFAULT_POSITION, hash_ids=None, executor_env=None,
        progress=None):
    """Run the fixed two-layer composition on the selected real materials."""
    if stage not in ("formal", "worktree"):
        raise ConsumptionError("argument", "stage must be formal or worktree")
    d, c, j = _engram_shape(engram_shape)
    ffn_shape = sb._validate_ffn_shape(ffn_shape)
    if stage == "formal" and test_shape:
        raise ConsumptionError(
            "argument", "synthetic shape cannot be used as formal evidence")
    if stage == "formal" and (tuple(shape) != MODEL_SHAPE
                              or tuple(ffn_shape) != MODEL_FFN_SHAPE
                              or (d, c, j) != MODEL_ENGRAM_SHAPE):
        raise ConsumptionError(
            "argument", "formal evidence fixes the complete model shape")
    evidence_class = ("formal_clean" if stage == "formal" else
                      "synthetic_nonformal" if test_shape else
                      "stage_worktree_nonformal")
    require_clean = stage == "formal"
    shape = _shape(shape)
    if shape[0] != d:
        raise ConsumptionError("structure", "Engram D differs from Block D")

    def note(phase, **detail):
        if progress is not None:
            progress(phase, detail)

    owners = contextlib.ExitStack()
    report = {"plan": "P0047", "pass": False, "evidence_class": evidence_class,
              "stage": stage, "test_shape": bool(test_shape), "processes": [],
              "executors": [], "protocol": PROTOCOL,
              "environment_contract": "ENV-A",
              "environment": {"platform": platform.platform(),
                              "machine": platform.machine(),
                              "python": platform.python_version(),
                              "byteorder": sys.byteorder}}
    current_stage = "arguments"
    try:
        if isinstance(executables, (str, os.PathLike)):
            executables = [executables]
        executables = [Path(executable).absolute() for executable in executables]
        if not executables:
            raise ConsumptionError("argument", "at least one --exe is required")
        if any(not executable.is_file() for executable in executables):
            raise ConsumptionError("io", "executor is not a file")
        env_by_path = {}
        for key, value in (executor_env or {}).items():
            env_by_path[str(Path(key).absolute())] = dict(value)
        if hash_ids is None:
            hash_ids = _default_hash_ids(c)
            hash_source = "tool default explicit recipe"
        else:
            hash_ids = _checked_hash_ids(tuple(hash_ids), c)
            hash_source = "caller supplied"
        case = input_case(shape, position)
        note("arguments", shape=[*shape], ffn_shape=list(ffn_shape),
             engram_shape=[d, c, j], executors=len(executables),
             test_shape=bool(test_shape))

        current_stage = "identity_initial"
        initial = _identity(checkpoint, executables, reference)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        _check_git(require_clean, initial, "initial")
        note("identity_initial", dirty=initial["git"]["dirty"])

        current_stage = "checkpoint_inspection"
        snapshot = sb.sub.base.bounded.inspect_checkpoint(checkpoint, reference)
        layer0_descriptors, layer1_descriptors = tensor_descriptors(
            snapshot, shape, ffn_shape, engram_shape)
        binding0, binding1 = verify_descriptors(
            snapshot, layer0_descriptors, layer1_descriptors, shape, ffn_shape,
            engram_shape)
        binding = binding0 + binding1
        count, d0, inter = lb._observed_ffn_shape(snapshot)
        if (inter, count) != tuple(ffn_shape) or d0 != shape[0]:
            raise ConsumptionError("structure", "observed FFN shape differs")
        report.update({
            "checkpoint": str(snapshot.root), "revision": snapshot.revision,
            "shape": {"d": shape[0], "r": shape[1], "a": shape[2],
                      "l": shape[3], "g": shape[4], "o": shape[5]},
            "ffn_shape": {"i": inter, "n": count},
            "engram_shape": {"d": d, "c": c, "j": j,
                             "table_rows": TABLE_ROWS},
            "tensor_count": len(layer0_descriptors) + len(layer1_descriptors),
            "layer0_tensor_count": len(layer0_descriptors),
            "layer1_engram_tensor_count": len(lb.ENGRAM_ORDER),
            "layer1_block_tensor_count": len(layer1_descriptors) - len(lb.ENGRAM_ORDER),
            "binding": binding,
            "layers": {
                "layer0": {"prefix": PREFIX0,
                           "tensors": [item.name for item in layer0_descriptors]},
                "layer1": {"prefix": PREFIX1,
                           "engram": [item.name for item in
                                      layer1_descriptors[:len(lb.ENGRAM_ORDER)]],
                           "block": [item.name for item in
                                     layer1_descriptors[len(lb.ENGRAM_ORDER):]]}},
            "identity_names": {
                "sources": [relative for relative in _SOURCE_EXPLICIT],
                "modules": sorted(IMPORT_MODULE_IDENTITIES),
                "executables": [str(executable) for executable in executables]},
        })
        note("binding", tensors=len(binding), layer0=len(layer0_descriptors),
             layer1=len(layer1_descriptors))

        current_stage = "identity_start"
        start = _identity(snapshot.root, executables, reference)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding metadata "
                            "changed during checkpoint inspection")
        _check_git(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        current_stage = "payload_read"
        engram_descriptors = layer1_descriptors[:len(lb.ENGRAM_ORDER)]
        layer1_block_descriptors = layer1_descriptors[len(lb.ENGRAM_ORDER):]
        rows = read_rows(snapshot, layer1_descriptors, engram_shape, hash_ids)
        by_l0 = _descriptor_map(layer0_descriptors)
        by_l1 = _descriptor_map(layer1_descriptors)

        attn0 = sb.sub._build_payloads(snapshot, shape)
        sink0_bits, sink0_payload = sb.sub.base.read_sink(
            by_l0[sb.sub.base.SINK_TENSOR])
        hc0 = sb.sub.read_hc(snapshot, shape[0])
        gate0 = sb.ffn.full.read_gate(snapshot, count, shape[0])
        ffn_hc0 = sb.ffn.read_hc(snapshot, shape[0])
        experts0 = sb.ffn.full.read_experts(snapshot, range(count), inter, shape[0])
        shared0 = sb.ffn.full.shared_payloads(snapshot, inter, shape[0])

        view1, mapping1 = lb._layer_view(snapshot, sb.tensor_order(ffn_shape[1]))
        attn1 = sb.sub._build_payloads(view1, shape)
        sink1_bits, sink1_payload = sb.sub.base.read_sink(
            _descriptor_map(sb.tensor_descriptors(view1, shape, ffn_shape))[
                sb.sub.base.SINK_TENSOR])
        hc1 = sb.sub.read_hc(view1, shape[0])
        gate1 = sb.ffn.full.read_gate(view1, count, shape[0])
        ffn_hc1 = sb.ffn.read_hc(view1, shape[0])
        experts1 = sb.ffn.full.read_experts(view1, range(count), inter, shape[0])
        shared1 = sb.ffn.full.shared_payloads(view1, inter, shape[0])

        wkv_weight = by_l1[lb.WKV_WEIGHT]
        wkv_scale = by_l1[lb.WKV_SCALE]
        wkv_weight_owner = lb._MappedInterval(wkv_weight)
        owners.callback(wkv_weight_owner.close)
        wkv_scale_owner = lb._MappedInterval(wkv_scale)
        owners.callback(wkv_scale_owner.close)
        q_data, q_read = lb._read_pair(engram_descriptors, lb.Q_WEIGHT)
        k_data, k_read = lb._read_pair(engram_descriptors, lb.K_WEIGHT)
        q_values = tuple(int.from_bytes(q_data[index:index + 2], "little")
                         for index in range(0, len(q_data), 2))
        k_values = tuple(int.from_bytes(k_data[index:index + 2], "little")
                         for index in range(0, len(k_data), 2))

        raw_payloads = _actual_payloads(layer0_descriptors, layer1_descriptors)
        raw_by_name = {item["tensor"]: item for item in raw_payloads}
        for descriptor, owner in ((wkv_weight, wkv_weight_owner),
                                  (wkv_scale, wkv_scale_owner)):
            if owner.sha256 != raw_by_name[descriptor.name]["sha256"]:
                raise ConsumptionError(
                    "identity", f"Engram mapped payload differs: {descriptor.name}")
        raw_payloads0 = [item for item in raw_payloads if item["layer"] == 0]
        reads0 = sb._collect_reads(attn0, hc0, sink0_payload, gate0, ffn_hc0,
                                   experts0, shared0)
        sb._check_all_reads(raw_payloads0, reads0, count, shared0)
        if sink0_payload["sha256"] != raw_by_name[sink0_payload["tensor"]]["sha256"]:
            raise ConsumptionError("identity", "layer.0 sink read differs")
        view_records = [sb.sub.base.descriptor_identity(TensorDescriptor(
            accepted, by_l1[actual].path, by_l1[actual].offset,
            by_l1[actual].length, by_l1[actual].dtype, by_l1[actual].shape))
            for accepted, actual in mapping1.items()]
        view_by_name = {item["tensor"]: item for item in view_records}
        view_sink_payload = {**sink1_payload,
                             "tensor": sb.sub.base.SINK_TENSOR}
        reads1 = sb._collect_reads(attn1, hc1, view_sink_payload, gate1, ffn_hc1,
                                   experts1, shared1)
        sb._check_all_reads(view_records, reads1, count, shared1)
        for read in rows.reads:
            for part in ("weight", "scale"):
                record = read[part]
                actual = raw_by_name[record["tensor"]]
                if (record["path"] != actual["path"]
                        or record["offset"] < actual["offset"]
                        or record["length"] < 0
                        or record["offset"] + record["length"]
                        > actual["offset"] + actual["length"]):
                    raise ConsumptionError(
                        "identity", f"Engram row read leaves its tensor: "
                                    f"{record['tensor']}")
        for record in (q_read, k_read):
            actual = raw_by_name[record["tensor"]]
            if (record["offset"], record["length"], record["path"],
                    record["sha256"]) != (
                    actual["offset"], actual["length"], actual["path"],
                    actual["sha256"]):
                raise ConsumptionError(
                    "identity", f"Engram payload read differs: {record['tensor']}")
        if sink1_payload["sha256"] != raw_by_name[lb._layer_name(
                sb.sub.base.SINK_TENSOR)]["sha256"]:
            raise ConsumptionError("identity", "layer.1 sink read differs")
        for accepted, actual in mapping1.items():
            record = view_by_name[accepted]
            truth = raw_by_name[actual]
            if (record["sha256"], record["offset"], record["length"]) != (
                    truth["sha256"], truth["offset"], truth["length"]):
                raise ConsumptionError(
                    "identity", f"layer view read differs from real layers.1: {actual}")
        report.update({
            "sink": {"layer0": sink0_payload,
                     "layer1": {**sink1_payload,
                                "tensor": lb._layer_name(sink1_payload["tensor"])}},
            "hc": {
                "layer0": {
                    "attention": {
                        "reads": _normalized_reads(hc0.reads, {}),
                        "storage": hc0.storage,
                        **_hc_codes(hc0)},
                    "ffn": {"reads": _normalized_reads(ffn_hc0.reads, {}),
                            "storage": ffn_hc0.storage,
                            **_hc_codes(ffn_hc0)}},
                "layer1": {
                    "attention": {
                        "reads": _normalized_reads(hc1.reads, mapping1),
                        "storage": hc1.storage,
                        **_hc_codes(hc1)},
                    "ffn": {
                        "reads": _normalized_reads(ffn_hc1.reads, mapping1),
                        "storage": ffn_hc1.storage,
                        **_hc_codes(ffn_hc1)}}},
            "gate": {"layer0": {"n": count, "d": shape[0],
                                "reads": list(gate0.reads),
                                "weight_sha256": sb._sequence_sha(gate0.weight, 2),
                                "bias_sha256": sb._sequence_sha(gate0.bias, 4)},
                     "layer1": {"n": count, "d": shape[0],
                                "reads": _normalized_reads(gate1.reads, mapping1),
                                "weight_sha256": sb._sequence_sha(gate1.weight, 2),
                                "bias_sha256": sb._sequence_sha(gate1.bias, 4)}},
            "expert_table": {
                "layer0": {"routed_experts": count, "intermediate": inter,
                           "scope": "complete table bound and preflighted"},
                "layer1": {"routed_experts": count, "intermediate": inter,
                           "scope": "complete table bound and preflighted"}},
            "hash_ids": {"source": hash_source, "values": list(hash_ids),
                         "count": len(hash_ids), "table_rows": TABLE_ROWS,
                         "repeats": sorted({value for value in hash_ids
                                            if hash_ids.count(value) > 1})},
            "rows": list(rows.reads),
            "input_recipe": _INPUT_RECIPE,
            "case": {"position": case.position,
                     "history_rows": case.history_rows,
                     "residual": {"elements": len(case.residual_bf16),
                                  **_fingerprint(case.residual_bf16, 2)},
                     "incoming_pre": {"elements": len(case.incoming_pre_bits),
                                      **_fingerprint(case.incoming_pre_bits, 4)},
                     "layer0_history": {
                         "elements": len(case.layer0_history_bf16),
                         **_fingerprint(case.layer0_history_bf16, 2)},
                     "layer1_history": {
                         "elements": len(case.layer1_history_bf16),
                         **_fingerprint(case.layer1_history_bf16, 2)},
                     "histories_distinct": (
                         case.layer0_history_bf16 != case.layer1_history_bf16)},
            "raw_payloads": raw_payloads,
            "sources": start["sources"], "modules": start["modules"],
            "binaries": start["binaries"]})
        note("payload_read", tensors=len(raw_payloads), rows=len(rows.reads))

        with sb.sub._temporary_directory(checkpoint, "p0047-wo-a-") as directory:
            converted0 = Path(directory) / "layer0_wo_a.bf16"
            converted1 = Path(directory) / "layer1_wo_a.bf16"
            conversions = {}
            for layer, descriptors, converted in (
                    (0, layer0_descriptors, converted0),
                    (1, layer1_descriptors, converted1)):
                current_stage = f"conversion_execute:{layer}"
                request = build_conversion_request(
                    descriptors, converted, layer, shape, test_shape)
                try:
                    response, process = _execute(
                        executables[0], request, f"convert layer{layer}")
                except EvidenceError as exc:
                    if exc.report and "process" in exc.report:
                        report["processes"].append(exc.report["process"])
                    raise
                report["processes"].append(process)
                note("conversion_execute", layer=layer,
                     returncode=process["returncode"])
                current_stage = f"conversion_protocol:{layer}"
                try:
                    converted_bytes = sb.sub.base.back.parse_conversion_response(
                        response, f"convert layer{layer}")
                except ConsumptionError as exc:
                    raise EvidenceError(exc.code, exc.detail,
                                        {"process": process}) from None
                if converted_bytes != os.path.getsize(converted):
                    raise EvidenceError(
                        "protocol", f"layer{layer} converted byte count mismatch",
                        {"process": process})
                current_stage = f"conversion_compare:{layer}"
                if layer == 0:
                    view_attention = [item for item in descriptors
                                      if item.name.startswith(
                                          f"{PREFIX0}.attn.")]
                else:
                    view_attention = [TensorDescriptor(
                        "layers.0" + item.name[len(PREFIX1):], item.path,
                        item.offset, item.length, item.dtype, item.shape)
                        for item in descriptors
                        if item.name.startswith(f"{PREFIX1}.attn.")]
                conversion = sb.sub.base.back.verify_conversion(
                    view_attention, converted, sb.sub.base._back_shape(shape))
                converted_start = sb._file_identity(converted)
                if converted_start["sha256"] != conversion["sha256"]:
                    raise ConsumptionError(
                        "identity", "converted fingerprint differs from verification")
                conversions[layer] = {"start": converted_start,
                                      "verification": conversion}
                note("conversion_compare", layer=layer,
                     elements=conversion["elements"],
                     sha256=conversion["sha256"])

            current_stage = "oracle"
            by_l0 = _descriptor_map(layer0_descriptors)
            by_l1 = _descriptor_map(layer1_descriptors)
            owner_b0 = lb._MappedInterval(
                by_l0[f"{PREFIX0}.attn.wo_b.weight"])
            owners.callback(owner_b0.close)
            owner_scale0 = lb._MappedInterval(
                by_l0[f"{PREFIX0}.attn.wo_b.scale"])
            owners.callback(owner_scale0.close)
            owner_b1 = lb._MappedInterval(
                by_l1[f"{PREFIX1}.attn.wo_b.weight"])
            owners.callback(owner_b1.close)
            owner_scale1 = lb._MappedInterval(
                by_l1[f"{PREFIX1}.attn.wo_b.scale"])
            owners.callback(owner_scale1.close)
            for descriptor, owner in (
                    (by_l0[f"{PREFIX0}.attn.wo_b.weight"], owner_b0),
                    (by_l0[f"{PREFIX0}.attn.wo_b.scale"], owner_scale0),
                    (by_l1[f"{PREFIX1}.attn.wo_b.weight"], owner_b1),
                    (by_l1[f"{PREFIX1}.attn.wo_b.scale"], owner_scale1)):
                if owner.sha256 != raw_by_name[descriptor.name]["sha256"]:
                    raise ConsumptionError(
                        "identity", f"wo_b mapped payload differs: {descriptor.name}")
            owner_a0 = sb.sub.base.back.MappedU16(converted0)
            owners.callback(owner_a0.close)
            owner_a1 = sb.sub.base.back.MappedU16(converted1)
            owners.callback(owner_a1.close)

            layer0_params = _build_block_params(
                attn0, hc0, sink0_bits, owner_a0, owner_b0.view,
                owner_scale0.view, gate0, experts0, shared0, ffn_hc0, shape,
                ffn_shape)
            engram_params, private_engram = _engram_params(
                rows, hash_ids, wkv_weight_owner, wkv_scale_owner, q_values,
                k_values, engram_shape)
            layer1_block_params = lb._build_block_params(
                attn1, hc1, sink1_bits, owner_a1, owner_b1.view,
                owner_scale1.view, gate1, experts1, shared1, ffn_hc1, shape,
                ffn_shape)
            layer1_params = lb.ref_layer1.Layer1BlockParams(
                engram_params, layer1_block_params)

            oracle_before = _ORACLE_INVOCATIONS
            try:
                expectation = _oracle(case, layer0_params, layer1_params,
                                      private_engram, shape, ffn_shape)
                _validate_expectation(expectation, shape)
            finally:
                report.setdefault("oracle", {})["invocations"] = (
                    _ORACLE_INVOCATIONS - oracle_before)
            report["oracle"] = {
                "source": "ref/two_layer_forward.py::_evaluate(observe=True)",
                "calls": 1,
                "invocations": _ORACLE_INVOCATIONS - oracle_before,
                "reuse": "same result shared by every executor and all "
                         "ordinary/trace results",
                "fields": {name: {"elements": len(values), **_fingerprint(
                    values, 4 if name.endswith("bits") else 2)}
                    for name, values in expectation.items()},
            }
            note("oracle_done",
                 elements=sum(len(value) for value in expectation.values()))

            total = 0
            for executable in executables:
                record = {"path": str(executable),
                          "sha256": sb.sub.base.bounded._file_sha256(executable),
                          "pass": False}
                report["executors"].append(record)
                current_stage = f"run_execute:{executable}"
                request = build_run_request(
                    layer0_descriptors, layer1_descriptors, converted0,
                    converted1, case, rows, hash_ids, shape, ffn_shape,
                    engram_shape, test_shape)
                try:
                    response, process = _execute(
                        executable, request, f"run {executable}",
                        env=env_by_path.get(str(executable)))
                except EvidenceError as exc:
                    if exc.report and "process" in exc.report:
                        record["process"] = exc.report["process"]
                        report["processes"].append(exc.report["process"])
                    raise
                record["process"] = process
                report["processes"].append(process)
                note("executor", path=str(executable),
                     returncode=process["returncode"])
                current_stage = f"run_protocol:{executable}"
                try:
                    fields = parse_response(response, f"run {executable}")
                except ConsumptionError as exc:
                    raise EvidenceError(exc.code, exc.detail,
                                        {"process": process}) from None
                current_stage = f"run_compare:{executable}"
                try:
                    comparisons, stages = compare_case(fields, expectation, shape)
                except ConsumptionError as exc:
                    raise EvidenceError(exc.code, exc.detail,
                                        {"process": process}) from None
                total += comparisons
                record.update({"comparisons": comparisons, "stages": stages,
                               "pass": True})

            for layer, converted in ((0, converted0), (1, converted1)):
                converted_end = sb._file_identity(converted)
                conversions[layer]["end"] = converted_end
                if conversions[layer]["start"] != converted_end:
                    raise ConsumptionError(
                        "identity", f"layer{layer} converted payload drifted")
            report["converted"] = {"layer0": conversions[0],
                                   "layer1": conversions[1]}

        current_stage = "identity_end"
        end_raw = _actual_payloads(layer0_descriptors, layer1_descriptors)
        sb.sub.base._require_same_payloads(raw_payloads, end_raw)
        end = _identity(snapshot.root, executables, reference)
        report["evidence_window"]["end"] = end
        _check_git(require_clean, end, "end")
        if start != end:
            raise ConsumptionError(
                "identity", "source, executor, or checkpoint identity drifted")
        command = [sys.executable, str(Path(__file__).resolve()), str(snapshot.root)]
        for executable in executables:
            command += ["--exe", str(executable)]
        command += ["--reference", str(Path(reference).absolute())]
        if hash_source == "caller supplied":
            command += ["--hash-ids", ",".join(str(value) for value in hash_ids)]
        report.update({"pass": True, **start["git"], "comparisons": {"total": total},
                       "command": command})
        report["evidence_window"]["stable"] = True
        note("done", comparisons=total, evidence_class=evidence_class)
        return report
    except ConsumptionError as exc:
        raise EvidenceError(exc.code, exc.detail,
                            sb._failure_report(report, exc, current_stage)) from None
    except OSError as exc:
        wrapped = ConsumptionError("io", str(exc))
        raise EvidenceError("io", str(exc),
                            sb._failure_report(report, wrapped, current_stage)) from None
    finally:
        owners.close()


def _hc_codes(hc):
    return {"fn_fp32": sb._fingerprint_codes(hc.fn, 4),
            "base_fp32": sb._fingerprint_codes(hc.base, 4),
            "scale_fp32": sb._fingerprint_codes(hc.scale, 4),
            "norm_bf16": sb._fingerprint_codes(hc.norm, 2)}


def _fingerprint(values, width):
    return sb._fingerprint_codes(values, width)


def _normalized_reads(reads, mapping):
    return [{**read, "tensor": mapping.get(read["tensor"], read["tensor"])}
            for read in reads]


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0047 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0] +
        " Public evidence requires a committed clean checkout.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], type=Path, required=True)
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--hash-ids", default=None,
                        help="ordered decimal ids separated by commas/space or a JSON list")
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = sb._validate_report_target(args.checkpoint, args.json_path)
        hash_ids = None if args.hash_ids is None else _parse_hash_ids(
            args.hash_ids, MODEL_ENGRAM_SHAPE[1])
        report = run(args.checkpoint, args.exe, args.reference,
                     stage="formal", hash_ids=hash_ids, progress=_progress)
        report["command"] += ["--json", str(target)]
        sb._write_report(target, report)
    except ConsumptionError as exc:
        report = exc.report if isinstance(exc, EvidenceError) and exc.report else {
            "plan": "P0047", "pass": False,
            "failure": {"code": exc.code, "detail": exc.detail, "stage": "main"}}
        report.setdefault("command", [sys.executable, str(Path(__file__).resolve()),
                                      str(args.checkpoint)])
        for executable in args.exe:
            report["command"] += ["--exe", str(Path(executable).absolute())]
        report["command"] += ["--reference", str(Path(args.reference).absolute()),
                              "--json", str(Path(args.json_path).absolute())]
        if target is not None:
            try:
                sb._write_report(target, report)
            except OSError as write_error:
                print(f"RESULT FAIL {exc}; report write failed: {write_error}",
                      file=sys.stderr)
                return 2
        print(f"RESULT FAIL {exc}", file=sys.stderr)
        return 2 if exc.code in ("argument", "io", "dirty", "cache") else 1
    except OSError as exc:
        if target is not None:
            failure = {"plan": "P0047", "pass": False,
                       "failure": {"code": "io", "detail": str(exc), "stage": "main"}}
            try:
                sb._write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {exc}", file=sys.stderr)
        return 2
    print(f"P0047 checkpoint {report['revision']}: "
          f"{report['tensor_count']} tensors; "
          f"{len(report['executors'])} executor(s); "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
