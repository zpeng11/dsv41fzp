#!/usr/bin/env python3
"""P0034: offline fixed-layer full-MoE checkpoint parity through the production CPU entries.

Reads the real `layers.0.ffn` Gate weight/bias, the full N-row real expert table, and the
FP8 shared expert's W1/W2/W3 payloads (reusing the P0033 reader).  A test-only executor
maps the files read-only and binds every tensor from an explicit descriptor, so the
production union preflight sees the complete real table while only the selected experts are
consumed numerically.  The reference is the direct `ref/full_moe.py` entry over the full
materialized table (no reconstruction), and the routing compared against production comes
from that same independent full-N run.  Artificial finite BF16 inputs validate the CPU
contract, not model quality or GPU parity.  Exit: 0 pass, 1 validation failure, 2 argument
or I/O error; never skip.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
from tools import ckpt_expert as bounded
from tools import ckpt_shared_expert as shared_reader
from ref.expert import FP4Matrix
from ref.full_moe import trace_moe as ref_trace_moe
from ref.moe import FP4Expert
from ref.router import GateMatrix
from ref.shared_expert import FP8Matrix

ConsumptionError = bounded.ConsumptionError
inv = bounded.inv
PREFIX = "layers.0.ffn"
GATE_PREFIX = f"{PREFIX}.gate"
EXPERTS_PREFIX = f"{PREFIX}.experts"
SHARED_PREFIX = f"{PREFIX}.shared_experts"
# Reference and executor order is W1, W2, W3; the executor slot number is its 1-based index.
MATRICES = ("w1", "w2", "w3")
INPUT_RECIPE = bounded.INPUT_RECIPE
EXECUTOR_TIMEOUT = 3600


@dataclass(frozen=True)
class Tensor:
    name: str
    path: str
    offset: int
    length: int


@dataclass(frozen=True)
class Gate:
    n: int
    d: int
    weight: tuple
    bias: tuple
    reads: tuple


@dataclass(frozen=True)
class OracleCase:
    name: str
    input_bf16: tuple
    trace: object
    output: tuple


def _fingerprint(data):
    return {"length": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _input_bytes(values):
    return b"".join(value.to_bytes(2, "little") for value in values)


def matrix_shape(matrix, h, d):
    return (d, h) if matrix == "w2" else (h, d)


def _dimensions(snapshot):
    gate = snapshot.expected.get(f"{GATE_PREFIX}.weight")
    if gate is None or len(gate.shape) != 2:
        raise ConsumptionError("structure", "missing independent gate.weight expectation")
    n, d = gate.shape
    expert = snapshot.expected.get(f"{EXPERTS_PREFIX}.0.w1.weight")
    if expert is None or len(expert.shape) != 2:
        raise ConsumptionError("structure", "missing independent expert w1 expectation")
    h, packed = expert.shape
    if packed * 2 != d:
        raise ConsumptionError("structure", f"expert w1 packed K {packed} does not match D {d}")
    return n, d, h


def _select(snapshot, name, runtime, shape):
    expected = snapshot.expected.get(name)
    actual = snapshot.tensors.get(name)
    if expected is None or actual is None:
        raise ConsumptionError("matrix", f"{name}: no independent expectation or observed entry")
    if expected.name != name or expected.runtime != runtime or tuple(expected.shape) != tuple(shape):
        raise ConsumptionError("matrix", f"{name}: unsupported independent expectation")
    bounded._checked(inv.compare({name: expected}, {name: actual})[0])
    return actual


def _read_exact(pair, context):
    """One bounded absolute read via pread, retaining the interval and fingerprint."""
    shard, entry = pair
    length = entry.end - entry.begin
    offset = shard.data_start + entry.begin
    if not isinstance(length, int) or length <= 0 or not isinstance(offset, int) or offset < 0:
        raise ConsumptionError("row_layout", f"{context}: invalid interval")
    chunks = []
    try:
        fd = os.open(shard.path, os.O_RDONLY)
        try:
            position, remaining = offset, length
            while remaining:
                buf = os.pread(fd, remaining, position)
                if not buf:
                    break
                chunks.append(buf)
                position += len(buf)
                remaining -= len(buf)
        finally:
            os.close(fd)
    except OSError as exc:
        raise ConsumptionError("io", f"{context}: {exc}") from None
    data = b"".join(chunks)
    if len(data) != length:
        raise ConsumptionError("short_read", f"{context}: {len(data)} != {length}")
    read = {"tensor": entry.name, "shard": str(Path(shard.path).absolute()), "offset": offset,
            "length": length, "sha256": hashlib.sha256(data).hexdigest()}
    return data, read


def _bf16_codes(data):
    return tuple(int.from_bytes(data[i:i + 2], "little") for i in range(0, len(data), 2))


def _fp32_codes(data):
    return tuple(int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4))


def read_gate(snapshot, n, d):
    """Read the whole real gate.weight [N,D] BF16 and gate.bias [N] FP32."""
    weight_pair = _select(snapshot, f"{GATE_PREFIX}.weight", "bfloat16", (n, d))
    bias_pair = _select(snapshot, f"{GATE_PREFIX}.bias", "float32", (n,))
    weight_bytes, weight_read = _read_exact(weight_pair, f"{GATE_PREFIX}.weight")
    bias_bytes, bias_read = _read_exact(bias_pair, f"{GATE_PREFIX}.bias")
    if len(weight_bytes) != n * d * 2 or len(bias_bytes) != n * 4:
        raise ConsumptionError("row_layout", "gate payload length mismatch")
    return Gate(n, d, _bf16_codes(weight_bytes), _fp32_codes(bias_bytes),
                (weight_read, bias_read))


def read_matrix(snapshot, expert_id, matrix, h, d):
    """Read one full real FP4 expert matrix (packed weight and E8M0 scale)."""
    name = f"{EXPERTS_PREFIX}.{expert_id}.{matrix}"
    rows, cols = matrix_shape(matrix, h, d)
    weight_pair = _select(snapshot, name + ".weight", "float4_e2m1fn_x2", (rows, cols // 2))
    scale_pair = _select(snapshot, name + ".scale", "float8_e8m0fnu",
                         (rows, cols // inv.FP4_BLOCK))
    weight_bytes, weight_read = _read_exact(weight_pair, name + ".weight")
    scale_bytes, scale_read = _read_exact(scale_pair, name + ".scale")
    if len(weight_bytes) != rows * (cols // 2) or len(scale_bytes) != rows * (cols // inv.FP4_BLOCK):
        raise ConsumptionError("row_layout", f"{name}: payload length mismatch")
    return {"matrix": matrix, "n": rows, "k": cols, "packed": weight_bytes, "scale": scale_bytes,
            "reads": [weight_read, scale_read]}


def read_experts(snapshot, indices, h, d):
    """Read the full real three matrices of every requested expert."""
    experts = {}
    for index in indices:
        payloads = {matrix: read_matrix(snapshot, index, matrix, h, d) for matrix in MATRICES}
        reads = tuple(read for matrix in MATRICES for read in payloads[matrix]["reads"])
        experts[index] = (index, h, d, payloads, reads)
    return experts


def tensor_descriptors(snapshot, n, d, h):
    """Absolute (path, offset, length) for every tensor the executor must bind.

    Uses only the validated header view, so the full expert table is described without
    reading its payloads.
    """
    descriptors = []

    def add(name, shape):
        actual = snapshot.tensors.get(name)
        if actual is None:
            raise ConsumptionError("structure", f"{name}: missing observed entry")
        shard, entry = actual
        if tuple(entry.shape) != tuple(shape):
            raise ConsumptionError("shape", f"{name}: {list(entry.shape)} != {list(shape)}")
        descriptors.append(Tensor(name, str(Path(shard.path).absolute()),
                                  shard.data_start + entry.begin, entry.end - entry.begin))

    add(f"{GATE_PREFIX}.weight", (n, d))
    add(f"{GATE_PREFIX}.bias", (n,))
    for expert_id in range(n):
        for matrix in MATRICES:
            rows, cols = matrix_shape(matrix, h, d)
            name = f"{EXPERTS_PREFIX}.{expert_id}.{matrix}"
            add(name + ".weight", (rows, cols // 2))
            add(name + ".scale", (rows, cols // inv.FP4_BLOCK))
    for matrix in MATRICES:
        rows, cols = matrix_shape(matrix, h, d)
        name = f"{SHARED_PREFIX}.{matrix}"
        add(name + ".weight", (rows, cols))
        add(name + ".scale", (rows // inv.FP8_BLOCK, cols // inv.FP8_BLOCK))
    return descriptors


def verify_descriptors(snapshot, descriptors):
    """Every binding must equal the validated header: name, file, absolute offset, length."""
    for tensor in descriptors:
        actual = snapshot.tensors.get(tensor.name)
        if actual is None:
            raise ConsumptionError("descriptor", f"{tensor.name}: no observed entry")
        shard, entry = actual
        expected = (str(Path(shard.path).absolute()), shard.data_start + entry.begin,
                    entry.end - entry.begin)
        if (tensor.path, tensor.offset, tensor.length) != expected:
            raise ConsumptionError(
                "descriptor",
                f"{tensor.name}: ({tensor.path}, {tensor.offset}, {tensor.length}) != {expected}")
    return len(descriptors)


def build_request(n, d, h, input_bits, descriptors):
    """One executor request: header, input, and one descriptor line per bound tensor."""
    by_name = {tensor.name: tensor for tensor in descriptors}
    file_index = {}
    files = []
    lines = [f"head n={n} k={d} h={h} trace=1"]

    def file_of(path):
        if path not in file_index:
            file_index[path] = len(files)
            files.append(path)
            lines.append(f"file {file_index[path]} {path}")
        return file_index[path]

    def emit(keyword, name):
        tensor = by_name[name]
        lines.append(f"{keyword} {file_of(tensor.path)} {tensor.offset} {tensor.length}")

    lines.append("input " + " ".join(f"{value:04x}" for value in input_bits))
    emit("gate.weight", f"{GATE_PREFIX}.weight")
    emit("gate.bias", f"{GATE_PREFIX}.bias")
    for slot, matrix in enumerate(MATRICES, start=1):
        emit(f"shared {slot} w", f"{SHARED_PREFIX}.{matrix}.weight")
        emit(f"shared {slot} s", f"{SHARED_PREFIX}.{matrix}.scale")
    for expert_id in range(n):
        for slot, matrix in enumerate(MATRICES, start=1):
            name = f"{EXPERTS_PREFIX}.{expert_id}.{matrix}"
            emit(f"expert {expert_id} {slot} w", name + ".weight")
            emit(f"expert {expert_id} {slot} s", name + ".scale")
    return "\n".join(lines) + "\n", files


def parse_response(response, context):
    if response.startswith("err "):
        kind = "executor"
        for token in response[len("err "):].split(" "):
            if token.startswith("kind="):
                kind = token[len("kind="):]
        raise ConsumptionError(kind, f"{context}: {response}")
    if not response.startswith("ok"):
        raise ConsumptionError("protocol", f"{context}: unexpected response {response[:64]!r}")
    fields = {}
    for chunk in response[len("ok"):].split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, _, values = chunk.partition("=")
        name = name.strip()
        if not name or name in fields:
            raise ConsumptionError("protocol", f"{context}: duplicate or empty response field {name!r}")
        fields[name] = [int(token, 16) for token in values.split()]
    return fields


def _run_executor(executable, request, context):
    try:
        proc = subprocess.run([str(executable)], input=request, capture_output=True, text=True,
                              timeout=EXECUTOR_TIMEOUT)
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise ConsumptionError("executor", f"{context}: {exc}") from None
    if proc.returncode != 0:
        raise ConsumptionError("executor",
                               f"{context}: executor exited {proc.returncode}: {proc.stderr.strip()[-500:]}")
    lines = proc.stdout.splitlines()
    if len(lines) != 1:
        raise ConsumptionError("protocol", f"{context}: expected one response line, got {len(lines)}")
    return parse_response(lines[0], context)


def _expert_matrix(payload):
    return FP4Matrix(payload["n"], payload["k"], payload["packed"], payload["scale"])


def _shared_matrix(payload):
    return FP8Matrix(payload["n"], payload["k"], payload["w_codes"], payload["scale_b"])


def shared_payloads(snapshot, h, d):
    """Reuse the P0033 FP8 shared-expert reader for the three real matrices."""
    payloads = shared_reader.read_expert(snapshot)
    result = {}
    for matrix in MATRICES:
        payload = payloads[matrix]
        rows, cols = matrix_shape(matrix, h, d)
        if (payload.n, payload.k) != (rows, cols):
            raise ConsumptionError("matrix", f"shared {matrix}: unexpected {payload.n}x{payload.k}")
        result[matrix] = {"n": payload.n, "k": payload.k, "w_codes": payload.w_codes,
                          "scale_b": payload.scale_b, "rows": payload.rows}
    return result


def _expert(payloads):
    return FP4Expert(_expert_matrix(payloads["w1"]), _expert_matrix(payloads["w2"]),
                     _expert_matrix(payloads["w3"]))


def oracle_cases(gate, experts, shared, inputs):
    """The direct `ref/full_moe.py` entry over the full materialized real expert table.

    Routing, selection, accumulation, the shared branch and the join all come from the
    single trace entry point (whose ordinary and observed cores are already unified by
    P0031); the unselected experts are still fully materialized so no reconstructed
    computation stands in for the direct previous level.
    """
    full = GateMatrix(gate.n, gate.d, gate.weight)
    bias = tuple(gate.bias)
    routed = tuple(_expert(experts[index][3]) for index in range(gate.n))
    shared_matrices = tuple(_shared_matrix(shared[matrix]) for matrix in MATRICES)
    cases = []
    for name, bits in inputs.items():
        try:
            trace = ref_trace_moe(tuple(bits), full, bias, routed, *shared_matrices)
        except (TypeError, ValueError, ArithmeticError) as exc:
            raise ConsumptionError("oracle", f"input={name}: {exc}") from None
        cases.append(OracleCase(name, tuple(bits), trace, tuple(trace.output_bf16)))
    return cases


def _nan(value, width):
    return ((value & 0x7FFFFFFF) > 0x7F800000) if width == 32 else ((value & 0x7FFF) > 0x7F80)


def values_equal(want, got, width, context):
    """Finite/Inf/signed-zero bit-exact; NaN compared by class, per the existing contract.

    Every compared value must fit its declared width, so a malformed or over-wide response
    is a rejection rather than a silently truncated comparison.
    """
    limit = 1 << width
    if got is None or len(want) != len(got):
        raise ConsumptionError("mismatch",
                               f"{context}: length {None if got is None else len(got)} != {len(want)}")
    for index, (expected, actual) in enumerate(zip(want, got)):
        if not isinstance(actual, int) or isinstance(actual, bool) or not 0 <= actual < limit:
            raise ConsumptionError("protocol", f"{context}[{index}]: {width}-bit value out of range: {actual!r}")
        if not 0 <= expected < limit:
            raise ConsumptionError("mismatch", f"{context}[{index}]: expected value out of range: {expected!r}")
        if expected != actual and not (_nan(expected, width) and _nan(actual, width)):
            raise ConsumptionError("mismatch",
                                   f"{context}[{index}]: expected {expected:#x}, got {actual:#x}")
    return len(want)


def _expectation_dict(case):
    """Serialize one oracle case's compared boundaries so an executor can be re-verified
    without recomputing the multi-hour reference."""
    trace = case.trace
    route = trace.routed.route
    return {"name": case.name, "input": list(case.input_bf16),
            "routed_bits": list(trace.routed.output_bits),
            "shared_output": list(trace.shared.output_bf16),
            "merged": list(trace.merged_bits), "out": list(case.output),
            "routed_out": list(trace.routed.output_bits),
            "partial_sums": [list(slot) for slot in trace.routed.partial_sums_bits],
            "route": {"indices": list(route.indices), "weights_bits": list(route.weights_bits),
                      "linear_bits": list(route.linear_bits), "temp_bits": list(route.temp_bits),
                      "softplus_bits": list(route.softplus_bits), "score_bits": list(route.score_bits),
                      "selection_bits": list(route.selection_bits)}}


def compare_case(fields, expectation, d):
    """Compare production fields against the direct reference entry at every boundary."""
    route = expectation["route"]
    top_k = len(route["indices"])
    for name in ("route_indices", "route_order", "route_weights"):
        if fields.get(name) is None or len(fields[name]) != top_k:
            raise ConsumptionError("mismatch", f"{name} length differs from kRouterTopK={top_k}")
    # The observed routed trace reports the top-k order and the ascending index table;
    # both are compared in their original order and cannot be collapsed by a sorted zip.
    if fields["route_order"] != list(route["indices"]):
        raise ConsumptionError("mismatch", f"route_order {fields['route_order']} != {list(route['indices'])}")
    values_equal(list(route["weights_bits"]), fields["route_weights"], 32, "route_weights")
    ordered = sorted(route["indices"])
    if fields["route_indices"] != ordered:
        raise ConsumptionError("mismatch", f"route_indices {fields['route_indices']} != {ordered}")
    for name in ("linear", "temp", "softplus", "score", "selection"):
        values_equal(list(route[name + "_bits"]), fields.get("router_" + name), 32, f"router_{name}")
    values_equal(expectation["routed_bits"], fields.get("routed_bits"), 32, "routed_bits")
    values_equal(expectation["shared_output"], fields.get("shared_output"), 16, "shared_output")
    values_equal(expectation["merged"], fields.get("merged"), 32, "merged")
    values_equal(expectation["out"], fields.get("out"), 16, "out")
    for traced, ordinary, width in (("trace_routed", "routed_bits", 32),
                                    ("trace_shared", "shared_output", 16),
                                    ("trace_merged", "merged", 32),
                                    ("trace_out", "out", 16)):
        values_equal(fields.get(ordinary, []), fields.get(traced), width, f"{traced} vs {ordinary}")
    values_equal(expectation["routed_out"], fields.get("routed_out"), 32, "routed_out")
    partials = fields.get("partial_sums", [])
    slots = expectation["partial_sums"]
    if len(partials) != len(slots) * d:
        raise ConsumptionError("mismatch", "partial_sums length differs from 6*D")
    for index, want in enumerate(slots):
        values_equal(list(want), partials[index * d:(index + 1) * d], 32, f"partial_sums[{index}]")
    return sum(len(fields.get(name, [])) for name in
               ("routed_bits", "shared_output", "merged", "out", "trace_routed", "trace_shared",
                "trace_merged", "trace_out", "route_indices", "route_order", "route_weights",
                "router_linear", "router_temp", "router_softplus", "router_score",
                "router_selection", "routed_out", "partial_sums"))


def verify(n, d, h, expectations, descriptors, executables):
    records, total = [], 0
    for executable in executables:
        try:
            executable_sha = bounded._file_sha256(executable)
        except OSError as exc:
            raise ConsumptionError("executor", f"executor {executable}: {exc}") from None
        record = {"path": str(executable), "sha256": executable_sha, "cases": []}
        for expectation in expectations:
            request, files = build_request(n, d, h, expectation["input"], descriptors)
            context = f"exe={executable} input={expectation['name']}"
            fields = _run_executor(executable, request, context)
            comparisons = compare_case(fields, expectation, d)
            total += comparisons
            record["cases"].append({"case": expectation["name"], "files": files,
                                    "comparisons": comparisons,
                                    "route_indices": fields.get("route_indices"),
                                    "route_order": fields.get("route_order"),
                                    "route_weights": fields.get("route_weights"), "pass": True})
        records.append(record)
    return records, total


def _fresh_evidence(snapshot, n, d, h, descriptors):
    """Compute the direct-reference evidence once and return (base_fields, expectations)."""
    gate = read_gate(snapshot, n, d)
    inputs = bounded.input_cases(d)
    experts = read_experts(snapshot, range(n), h, d)
    shared = shared_payloads(snapshot, h, d)
    cases = oracle_cases(gate, experts, shared, inputs)
    selected = sorted({index for case in cases for index in case.trace.routed.expert_indices})
    lengths = {tensor.name: tensor.length for tensor in descriptors}
    gate_names = [f"{GATE_PREFIX}.weight", f"{GATE_PREFIX}.bias"]
    shared_names = [f"{SHARED_PREFIX}.{matrix}.{part}" for matrix in MATRICES
                    for part in ("weight", "scale")]

    def expert_tensors(indices):
        return [f"{EXPERTS_PREFIX}.{index}.{matrix}.{part}" for index in indices
                for matrix in MATRICES for part in ("weight", "scale")]

    files = {}
    for tensor in descriptors:
        files.setdefault(tensor.path, os.path.getsize(tensor.path))
    request_bytes = sum(read["length"] for read in gate.reads)
    request_bytes += sum(read["length"] for index in range(n) for read in experts[index][4])
    request_bytes += sum(read["length"] for matrix in MATRICES for row in shared[matrix]["rows"]
                         for read in row["reads"])
    base = {
        "environment_contract": "ENV-A",
        "environment": {"platform": platform.platform(), "machine": platform.machine(),
                        "python": platform.python_version(), "byteorder": sys.byteorder},
        "checkpoint": str(snapshot.root), "revision": snapshot.revision,
        "reference_entry": "ref/full_moe.py::trace_moe over the full materialized table",
        "inputs_recipe": INPUT_RECIPE,
        "inputs": [{"case": case.name, "d": len(case.input_bf16),
                    **_fingerprint(_input_bytes(case.input_bf16)),
                    "encoding": "BF16 little-endian uint16"} for case in cases],
        "gate": {"n": n, "d": d, "reads": list(gate.reads),
                 "weight_sha256": hashlib.sha256(_input_bytes(gate.weight)).hexdigest(),
                 "bias_sha256": hashlib.sha256(
                     b"".join(value.to_bytes(4, "little") for value in gate.bias)).hexdigest()},
        "expert_table": {"routed_experts": n, "hidden": h, "descriptors": len(descriptors),
                         "bound_tensor_bytes": sum(tensor.length for tensor in descriptors),
                         "selected": selected,
                         "table_scope": "all N experts described and bound; only selected consumed"},
        "mapping": {"files": [{"path": path, "mmap_bytes": size} for path, size in sorted(files.items())],
                    "file_mmap_bytes": sum(files.values()),
                    "bound_tensor_bytes": sum(tensor.length for tensor in descriptors),
                    "oracle_payload_bytes": sum(lengths[name] for name in
                                                expert_tensors(range(n)) + shared_names + gate_names),
                    "numeric_payload_bytes": sum(lengths[name] for name in
                                                 expert_tensors(selected) + shared_names + gate_names),
                    "request_bytes": request_bytes},
        "selected_experts": [
            {"index": index, "reads": list(experts[index][4]),
             "payloads": {matrix: dict(_fingerprint(experts[index][3][matrix]["packed"]),
                                       scale=_fingerprint(experts[index][3][matrix]["scale"]))
                          for matrix in MATRICES}}
            for index in selected],
        "shared": {matrix: {"n": shared[matrix]["n"], "k": shared[matrix]["k"],
                            "payloads": {"w_codes": _fingerprint(shared[matrix]["w_codes"]),
                                         "scale_b": _fingerprint(shared[matrix]["scale_b"])},
                            "rows": list(shared[matrix]["rows"])}
                   for matrix in MATRICES},
    }
    return base, [_expectation_dict(case) for case in cases]


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE):
    """Return evidence only after independent reads and every production comparison passes."""
    if isinstance(executables, (str, os.PathLike)):
        executables = [executables]
    executables = [Path(path).absolute() for path in executables]
    if not executables:
        raise ConsumptionError("argument", "at least one executor is required")
    for executable in executables:
        if not executable.is_file():
            raise ConsumptionError("io", f"executor is not a file: {executable}")

    snapshot = bounded.inspect_checkpoint(checkpoint, reference)
    identity = bounded._source_identity()
    n, d, h = _dimensions(snapshot)
    descriptors = tensor_descriptors(snapshot, n, d, h)
    verify_descriptors(snapshot, descriptors)
    base, expectations = _fresh_evidence(snapshot, n, d, h, descriptors)

    executor_records, comparisons = verify(n, d, h, expectations, descriptors, executables)
    command = [sys.executable, str(Path(__file__).resolve()), str(snapshot.root)]
    for executable in executables:
        command += ["--exe", str(executable)]
    command += ["--reference", str(Path(reference).absolute())]
    return {"plan": "P0034", "decision": "D0026", "pass": True, **identity, **base,
            "oracle": {"source": "computed"}, "executors": executor_records,
            "comparison_policy": "finite/Inf/signed-zero bit-exact; NaN by stage numeric class",
            "coverage": "file mapping = whole files; preflight = full real table; numeric = "
                        "selected experts and shared only",
            "comparisons": {"total": comparisons}, "command": command}


def _validate_report_target(checkpoint, json_path):
    target = json_path.absolute()
    if os.path.lexists(target):
        raise ConsumptionError("argument", f"report target already exists: {target}")
    try:
        inside = target.resolve().is_relative_to(checkpoint.resolve())
    except OSError as exc:
        raise ConsumptionError("io", f"cannot resolve report target: {exc}") from None
    if inside:
        raise ConsumptionError("argument", f"report target is inside checkpoint: {target}")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", required=True, action="append", type=Path,
                        help="file-mapping executor; repeat for Debug/Release while sharing one in-memory oracle")
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--json", dest="json_path", type=Path)
    args = parser.parse_args(argv)
    try:
        target = _validate_report_target(args.checkpoint, args.json_path) if args.json_path else None
        report = run(args.checkpoint, args.exe, args.reference)
        if target:
            report["command"] += ["--json", str(target)]
            with target.open("x", encoding="utf-8") as output:
                output.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    except ConsumptionError as exc:
        print(f"RESULT FAIL {exc}", file=sys.stderr)
        return 2 if exc.code in ("argument", "io") else 1
    except OSError as exc:
        print(f"RESULT FAIL I/O error: {exc}", file=sys.stderr)
        return 2
    print(f"P0034 checkpoint {report['revision']}: N={report['gate']['n']} D={report['gate']['d']} "
          f"selected={report['expert_table']['selected']}; {len(report['executors'])} executor(s); "
          f"{report['comparisons']['total']} comparisons (finite bit-exact, NaN class); RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
