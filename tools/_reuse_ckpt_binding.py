"""P0054 checkpoint binding for the layer.2 Full -> layer.3 Reuse handoff.

The layer.2 source layout and every bounded-read, source-only and conversion
primitive come from the accepted checkpoint tools.  This module adds only the
layer.3 consumer tensors, the merged identity snapshot and the two independent
wo_a conversions needed by the new composition.
"""

import hashlib
import os
from pathlib import Path
import struct

from ref import compressed_attention_runtime as ref_runtime
from ref import reuse_compressed_attention as ref_reuse
from tools import ckpt_compressed_attention as previous

ckv = previous.ckv
base = previous.base
inv = previous.inv
ConsumptionError = previous.ConsumptionError
EvidenceError = previous.EvidenceError

PROTOCOL = "p0054-reuse-compressed-attention-ckpt-v1"
PROGRAM = "reuse_compressed_attention_ckpt_exec"
MAGIC = b"P54SEQ01"
SOURCE_LAYER = 2
REUSE_LAYER = 3

DEFAULT_STEPS = 5
MIN_STEPS, MAX_STEPS = 5, 63
MODEL_SHAPE = previous.MODEL_SHAPE
SMALL_SHAPES = previous.SMALL_SHAPES
WINDOW, TOPK, RATIO = previous.WINDOW, previous.TOPK, previous.RATIO

L3_PREFIX = "layers.3.attn"
L3_WQA = f"{L3_PREFIX}.wq_a.weight"
L3_WQA_SCALE = f"{L3_PREFIX}.wq_a.scale"
L3_WQB = f"{L3_PREFIX}.wq_b.weight"
L3_WQB_SCALE = f"{L3_PREFIX}.wq_b.scale"
L3_WKV = f"{L3_PREFIX}.wkv.weight"
L3_WKV_SCALE = f"{L3_PREFIX}.wkv.scale"
L3_WOA = f"{L3_PREFIX}.wo_a.weight"
L3_WOA_SCALE = f"{L3_PREFIX}.wo_a.scale"
L3_WOB = f"{L3_PREFIX}.wo_b.weight"
L3_WOB_SCALE = f"{L3_PREFIX}.wo_b.scale"
L3_QNORM = f"{L3_PREFIX}.q_norm.weight"
L3_KVNORM = f"{L3_PREFIX}.kv_norm.weight"
L3_SINK = f"{L3_PREFIX}.attn_sink"

L3_TENSOR_ORDER = (
    L3_WQA, L3_WQA_SCALE, L3_WQB, L3_WQB_SCALE, L3_WKV, L3_WKV_SCALE,
    L3_WOA, L3_WOA_SCALE, L3_WOB, L3_WOB_SCALE, L3_QNORM, L3_KVNORM, L3_SINK,
)

_L3_FROM_L2 = {
    L3_WQA: previous.WQA, L3_WQA_SCALE: previous.WQA_SCALE,
    L3_WQB: previous.WQB, L3_WQB_SCALE: previous.WQB_SCALE,
    L3_WKV: previous.WKV, L3_WKV_SCALE: previous.WKV_SCALE,
    L3_WOA: previous.WOA, L3_WOA_SCALE: previous.WOA_SCALE,
    L3_WOB: previous.WOB, L3_WOB_SCALE: previous.WOB_SCALE,
    L3_QNORM: previous.QNORM, L3_KVNORM: previous.KVNORM, L3_SINK: previous.SINK,
}

L3_RUN_KEYS = {
    L3_WQA: "reuse_wqa_weight", L3_WQA_SCALE: "reuse_wqa_scale",
    L3_WQB: "reuse_wqb_weight", L3_WQB_SCALE: "reuse_wqb_scale",
    L3_WKV: "reuse_wkv_weight", L3_WKV_SCALE: "reuse_wkv_scale",
    L3_WOA: "reuse_woa_weight", L3_WOB: "reuse_wob_weight",
    L3_WOB_SCALE: "reuse_wob_scale", L3_QNORM: "reuse_qnorm_weight",
    L3_KVNORM: "reuse_kvnorm_weight", L3_SINK: "reuse_sink",
}

ALL_TENSOR_ORDER = (*previous.TENSOR_ORDER, *L3_TENSOR_ORDER)


def shape(value):
    """Validate the fixed eight-dimensional shape against both consumers."""
    values = previous._shape(value)
    try:
        ref_reuse._shape(values[:6])
    except (TypeError, ValueError) as error:
        raise ConsumptionError("argument", str(error)) from None
    return values


def layer3_layout(model_shape=MODEL_SHAPE):
    """Return the layer.3 consumer layout by substituting the source prefix."""
    source = previous.expected_layout(model_shape)
    return {name: source[source_name] for name, source_name in _L3_FROM_L2.items()}


def _bounded_name(value):
    if (not isinstance(value, str) or not value
            or Path(value).name != value or value in (".", "..")):
        raise ConsumptionError("index_json", f"unsafe shard name: {value!r}")
    return value


def selected_snapshot(checkpoint, reference=inv.DEFAULT_REFERENCE, model_shape=MODEL_SHAPE):
    """Bind the accepted 21 layer.2 tensors plus the 13 layer.3 consumers."""
    model_shape = shape(model_shape)
    root, revision, descriptors = previous._selected_snapshot(
        checkpoint, reference, model_shape)
    try:
        index_entry = previous._json_load(root / inv.INDEX_NAME)
        weight_map = index_entry.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ConsumptionError("index_json", "weight_map must be an object")
        layout = layer3_layout(model_shape)
        headers = {}

        def shard_header(name):
            name = _bounded_name(name)
            if name not in headers:
                headers[name] = inv.read_header(root / name)
            return headers[name]

        for name in L3_TENSOR_ORDER:
            shard_name = weight_map.get(name)
            if shard_name is None:
                raise ConsumptionError("matrix", f"missing {name}")
            shard = shard_header(shard_name)
            entries = [entry for entry in shard.entries if entry.name == name]
            if len(entries) != 1:
                raise ConsumptionError("matrix", f"missing unique {name}")
            entry = entries[0]
            _, wanted_shape, storage, wanted_bytes = layout[name]
            if (entry.dtype != storage or tuple(entry.shape) != wanted_shape
                    or entry.end - entry.begin != wanted_bytes):
                raise ConsumptionError(
                    "matrix", f"{name}: dtype, shape or byte length mismatch")
            descriptors[name] = ckv.TensorDescriptor(
                name, str(Path(shard.path).absolute()),
                shard.data_start + entry.begin, wanted_bytes, entry.dtype,
                tuple(entry.shape))
        expected = set(ALL_TENSOR_ORDER)
        if set(descriptors) != expected or len(descriptors) != len(expected):
            raise ConsumptionError("descriptor", "selected tensor set mismatch")
    except ConsumptionError:
        raise
    except inv.CheckError as error:
        raise ConsumptionError(error.code, error.detail) from None
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ConsumptionError("structure", str(error)) from None
    return root, revision, descriptors


def load_bindings(checkpoint, reference=inv.DEFAULT_REFERENCE, model_shape=MODEL_SHAPE):
    """Read all 34 selected tensors once and validate their encoded domains."""
    model_shape = shape(model_shape)
    root, revision, descriptors = selected_snapshot(checkpoint, reference, model_shape)
    tensors = {}
    for name in ALL_TENSOR_ORDER:
        descriptor = descriptors[name]
        data, read = base._read_interval(descriptor)
        if descriptor.dtype == "BF16":
            codes = base._codes_from_bytes(data, name)
            if len(codes) != previous._product(descriptor.shape):
                raise ConsumptionError("row_layout", f"{name}: element count mismatch")
            _, widened_sha = base._widen_bf16(codes, name)
        elif descriptor.dtype == "F32":
            if len(data) % 4:
                raise ConsumptionError(
                    "row_layout", f"{name}: F32 payload is not 4-byte aligned")
            codes = tuple(int.from_bytes(data[index:index + 4], "little")
                          for index in range(0, len(data), 4))
            if len(codes) != previous._product(descriptor.shape):
                raise ConsumptionError("row_layout", f"{name}: element count mismatch")
            if any((code & 0x7F800000) == 0x7F800000 for code in codes):
                raise ConsumptionError("payload", f"{name}: non-finite F32 payload")
            widened_sha = None
        else:
            codes = tuple(data)
            if len(codes) != previous._product(descriptor.shape):
                raise ConsumptionError("row_layout", f"{name}: byte count mismatch")
            if descriptor.dtype == "F8_E4M3" and any(
                    code in (0x7F, 0xFF) for code in codes):
                raise ConsumptionError(
                    "payload", f"{name}: NaN weight code is not accepted")
            if descriptor.dtype == "F8_E8M0" and 0xFF in codes:
                raise ConsumptionError(
                    "payload", f"{name}: NaN scale code is not accepted")
            widened_sha = None
        tensors[name] = ckv.TensorBinding(
            descriptor.name, descriptor.path, descriptor.offset, descriptor.length,
            descriptor.dtype, descriptor.shape, codes,
            hashlib.sha256(data).hexdigest(), widened_sha, read)
    return base.Binding(root, revision, model_shape, tensors)


def binding_report(binding):
    """Report every selected tensor, its bounded read and payload identity."""
    items = {}
    for name in ALL_TENSOR_ORDER:
        tensor = binding.tensors[name]
        item = {"name": name, "layer": SOURCE_LAYER if name in previous.TENSOR_ORDER
                else REUSE_LAYER,
                "path": tensor.path, "offset": tensor.offset,
                "length": tensor.length, "dtype": tensor.dtype,
                "shape": list(tensor.shape), "elements": len(tensor.codes),
                "payload": {"sha256": tensor.payload_sha256,
                            "storage": tensor.dtype},
                "reads": [tensor.read]}
        if tensor.dtype == "BF16":
            item["widening"] = {"fp32_sha256": tensor.widened_sha256, "pass": True}
        items[name] = item
    return items


def payload_digests(binding):
    return {name: binding.tensors[name].payload_sha256 for name in ALL_TENSOR_ORDER}


def verify_payloads(binding, digests):
    for name in ALL_TENSOR_ORDER:
        _, read = base._read_interval(binding.tensors[name], f"{name} identity")
        if read["sha256"] != digests[name]:
            raise ConsumptionError("identity", f"payload changed during the run: {name}")


def layer2_runtime_params(binding, converted, model_shape=MODEL_SHAPE):
    return ref_runtime.CompressedAttentionRuntimeParams(
        previous._compressor_params(binding),
        previous._compressed_params(binding),
        previous._attention_params(binding, converted, model_shape))


def layer3_params(binding, converted, model_shape=MODEL_SHAPE):
    """Build the Reuse parameter set without any Indexer or Compressor fields."""
    dim, rank, heads, head_dim, groups, o_rank, _, _ = shape(model_shape)
    q_rows = heads * head_dim
    o_rows = groups * o_rank

    def matrix(name, scale_name, rows, columns):
        return previous.ref_fp8_linear.FP8Matrix(
            rows, columns, tuple(binding.tensors[name].codes),
            tuple(binding.tensors[scale_name].codes))

    return ref_reuse.ReuseCompressedAttentionParams(
        wq_a=matrix(L3_WQA, L3_WQA_SCALE, rank, dim),
        q_norm_weight_bf16=tuple(binding.tensors[L3_QNORM].codes),
        wq_b=matrix(L3_WQB, L3_WQB_SCALE, q_rows, rank),
        wkv=matrix(L3_WKV, L3_WKV_SCALE, head_dim, dim),
        kv_norm_weight_bf16=tuple(binding.tensors[L3_KVNORM].codes),
        wo_a=previous.ref_bf16_grouped.Bf16GroupedMatrix(
            groups, o_rank, q_rows // groups, tuple(converted.codes)),
        wo_b=matrix(L3_WOB, L3_WOB_SCALE, dim, o_rows),
        sink_bits=tuple(binding.tensors[L3_SINK].codes),
    )


def default_tokens(steps, model_shape=MODEL_SHAPE):
    """Two explicitly distinct deterministic finite BF16 sequences."""
    dim = shape(model_shape)[0]
    source = previous.input_tokens(steps, model_shape)
    reuse = []
    for position in range(steps):
        row = []
        for index in range(dim):
            exponent = 118 + ((index * 7 + position * 5) % 7)
            fraction = (53 * index + 17 * position + 29) % 128
            sign = int((index * 3 + position) % 7 == 0)
            row.append((sign << 15) | (exponent << 7) | fraction)
        reuse.append(tuple(row))
    return tuple(source), tuple(reuse)


def normalize_tokens(value, steps, model_shape=MODEL_SHAPE):
    """Accept None or an explicit (source, reuse) pair of token sequences."""
    dim = shape(model_shape)[0]
    if value is None:
        return default_tokens(steps, model_shape)
    if isinstance(value, dict):
        if set(value) != {"source", "reuse"}:
            raise ConsumptionError(
                "argument", "input_tokens mapping needs source and reuse")
        pair = (value["source"], value["reuse"])
    else:
        try:
            pair = tuple(value)
        except TypeError:
            pair = ()
        if len(pair) != 2:
            raise ConsumptionError(
                "argument", "input_tokens must be None or a (source, reuse) pair")
    result = []
    for role, tokens in zip(("source", "reuse"), pair):
        try:
            rows = tuple(tuple(token) for token in tokens)
        except TypeError:
            raise ConsumptionError(
                "input", f"{role} sequence is not a sequence of tokens") from None
        if len(rows) != steps:
            raise ConsumptionError(
                "input", f"{role} sequence length differs from steps")
        for position, row in enumerate(rows):
            if len(row) != dim:
                raise ConsumptionError(
                    "input", f"{role}[{position}] width differs from D")
            for code in row:
                if not isinstance(code, int) or isinstance(code, bool) or not 0 <= code <= 0xFFFF:
                    raise ConsumptionError(
                        "input", f"{role}[{position}] is not a raw uint16")
            base._widen_bf16(row, f"{role}[{position}]")
        result.append(rows)
    return tuple(result)


def sequence_payload(tokens, model_shape=MODEL_SHAPE):
    dim = shape(model_shape)[0]
    if any(len(token) != dim for token in tokens):
        raise ConsumptionError("input", "token width differs from D")
    body = b"".join(int(code).to_bytes(2, "little")
                    for token in tokens for code in token)
    return MAGIC + struct.pack("<II", len(tokens), 0) + body


def write_sequence(path, tokens, model_shape=MODEL_SHAPE):
    payload = sequence_payload(tokens, model_shape)
    target = Path(path).absolute()
    with target.open("xb") as output:
        output.write(payload)
    return {"path": str(target), "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(), "steps": len(tokens)}


def head_line(op, model_shape=MODEL_SHAPE, steps=DEFAULT_STEPS, trace=0,
              layer=SOURCE_LAYER):
    model_shape = shape(model_shape)
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = model_shape
    return (f"head {PROTOCOL} op={op} layer={layer} "
            f"d={dim} r={rank} a={heads} l={head_dim} g={groups} o={o_rank} "
            f"h={index_heads} i={index_dim} steps={steps} trace={int(trace)}")


def row_line(key, dtype, tensor_shape, path, offset, length):
    return previous._row_line(key, dtype, tensor_shape, path, offset, length)


def path_hex(path):
    return previous._path_hex(path)


def woa_names(layer):
    if layer == SOURCE_LAYER:
        return previous.WOA, previous.WOA_SCALE
    if layer == REUSE_LAYER:
        return L3_WOA, L3_WOA_SCALE
    raise ConsumptionError("argument", "conversion layer must be 2 or 3")


def conversion_descriptor(binding, layer, output, model_shape=MODEL_SHAPE):
    model_shape = shape(model_shape)
    weight_name, scale_name = woa_names(layer)
    weight = binding.tensors[weight_name]
    scale = binding.tensors[scale_name]
    lines = [
        head_line("convert-woa", model_shape, DEFAULT_STEPS, 0, layer),
        row_line("woa_weight", "f8e4m3", weight.shape, weight.path,
                 weight.offset, weight.length),
        row_line("woa_scale", "f8e8m0", scale.shape, scale.path,
                 scale.offset, scale.length),
        f"output {path_hex(output)}",
    ]
    return "\n".join(lines) + "\n"


def verify_conversion(binding, layer, converted, model_shape=MODEL_SHAPE):
    """Independently stream one raw wo_a pair through the dequant reference."""
    model_shape = shape(model_shape)
    dim, rank, heads, head_dim, groups, o_rank, _, _ = model_shape
    rows = groups * o_rank
    cols = heads * head_dim // groups
    weight_name, scale_name = woa_names(layer)
    weight = binding.tensors[weight_name]
    scale = binding.tensors[scale_name]
    expected_bytes = rows * cols * 2
    if os.path.getsize(converted) != expected_bytes:
        raise ConsumptionError(
            "conversion", f"layer.{layer} converted payload byte length mismatch")
    digest = hashlib.sha256()
    comparisons = 0
    try:
        weight_fd = os.open(weight.path, os.O_RDONLY)
        scale_fd = os.open(scale.path, os.O_RDONLY)
        converted_fd = os.open(converted, os.O_RDONLY)
        try:
            scale_cols = cols // previous.BLOCK
            for row in range(0, rows, previous.BLOCK):
                weight_raw = os.pread(
                    weight_fd, previous.BLOCK * cols, weight.offset + row * cols)
                scale_raw = os.pread(
                    scale_fd, scale_cols,
                    scale.offset + (row // previous.BLOCK) * scale_cols)
                actual = os.pread(
                    converted_fd, 2 * previous.BLOCK * cols, 2 * row * cols)
                if (len(weight_raw), len(scale_raw), len(actual)) != (
                        previous.BLOCK * cols, scale_cols,
                        2 * previous.BLOCK * cols):
                    raise ConsumptionError(
                        "short_read", f"layer.{layer} wo_a conversion band row={row}")
                try:
                    expected = previous.ref_dequant.dequantize_fp8_weights(
                        previous.ref_dequant.Tensor(
                            weight_raw, (previous.BLOCK, cols)),
                        previous.ref_dequant.Tensor(
                            scale_raw, (1, scale_cols)),
                        output="bf16").data
                except (TypeError, ValueError, ArithmeticError) as error:
                    raise ConsumptionError(
                        "oracle",
                        f"layer.{layer} wo_a conversion row={row}: {error}") from None
                for index, value in enumerate(expected):
                    offset = 2 * index
                    got = actual[offset] | (actual[offset + 1] << 8)
                    if value != got:
                        raise ConsumptionError(
                            "conversion_mismatch",
                            f"layer.{layer} wo_a row={row + index // cols} "
                            f"col={index % cols}: {value:#06x} != {got:#06x}")
                comparisons += len(expected)
                digest.update(actual)
        finally:
            os.close(weight_fd)
            os.close(scale_fd)
            os.close(converted_fd)
    except ConsumptionError:
        raise
    except OSError as error:
        raise ConsumptionError(
            "io", f"layer.{layer} conversion verification: {error}") from None
    return {"layer": layer, "weight": weight_name, "scale": scale_name,
            "elements": comparisons, "bytes": expected_bytes,
            "sha256": digest.hexdigest(), "pass": True,
            "reference": "ref/dequant.py::dequantize_fp8_weights(output='bf16')",
            "bands": rows // previous.BLOCK, "block": previous.BLOCK}


def convert_layer(executable, binding, layer, workdir, environment,
                  model_shape=MODEL_SHAPE, execute=None, progress=None):
    """Run one offline wo_a conversion and verify its complete payload."""
    model_shape = shape(model_shape)
    execute = execute or previous._execute_cli
    output = Path(workdir) / f"layer{layer}-wo_a.bf16"
    descriptor_path = Path(workdir) / f"layer{layer}-wo_a.descriptor"
    text = conversion_descriptor(binding, layer, output, model_shape)
    descriptor = previous.write_descriptor(descriptor_path, text)
    previous._artifact_guard(descriptor, f"layer.{layer} convert descriptor")
    if progress is not None:
        progress("conversion", layer=layer, executor=str(executable))
    process = execute(
        executable, ["convert-woa", "--descriptor", str(descriptor_path)],
        f"convert-woa:layer{layer}", environment=environment, identity=descriptor)
    try:
        previous._artifact_guard(
            descriptor, f"layer.{layer} convert descriptor after")
        if not output.is_file():
            raise ConsumptionError(
                "conversion",
                f"executor did not create the layer.{layer} converted payload")
        declared = previous._parse_conversion(process["stdout"])
        if declared != output.stat().st_size:
            raise ConsumptionError(
                "conversion", "declared and actual byte lengths differ")
        verification = verify_conversion(
            binding, layer, output, model_shape)
        return previous._load_converted(
            output, binding, process, verification, model_shape)
    except EvidenceError:
        raise
    except ConsumptionError as error:
        raise EvidenceError(error.code, error.detail,
                            {"process": process}) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        raise EvidenceError(wrapped.code, wrapped.detail,
                            {"process": process}) from None
