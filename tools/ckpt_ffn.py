#!/usr/bin/env python3
"""P0037 fixed-layer FFN checkpoint parity through the production CPU entry.

The tool validates the checkpoint headers, binds every layer-0 routed expert plus the
shared expert, mHC, RMSNorm and gate tensors, and evaluates an artificial finite BF16
residual with an explicit non-identity incoming pre.  The complete reference result is
computed exactly once and reused for ordinary/trace comparisons across every --exe.
Exit: 0 pass, 1 validation failure, 2 argument or I/O error; never skip.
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

from ref.ffn import trace_ffn as ref_trace_ffn
from ref.mhc import HcParams, _H
from ref.router import GateMatrix, trace_route
from tools import ckpt_full_moe as full

ConsumptionError = full.ConsumptionError
inv = full.inv
PREFIX = "layers.0"
HC_PREFIX = f"{PREFIX}.hc_ffn"
NORM_NAME = f"{PREFIX}.ffn_norm.weight"
INPUT_RECIPE = {
    "residual": "copy=0..H-1,column=0..D-1; sign=((column+2*copy)%5==0); "
                "exponent=120+((column//32+copy)%6); fraction=(29*column+17*copy+3)%128",
    "incoming_pre_fp32_bits": [0x3F000000, 0xBE800000, 0x3FA00000, 0x3F400000],
    "encoding": "row-major [H,D] BF16 uint16 and H raw FP32 uint32, little-endian fingerprints",
}
EXECUTOR_TIMEOUT = 3600


@dataclass(frozen=True)
class HcPayload:
    fn: tuple
    base: tuple
    scale: tuple
    norm: tuple
    reads: tuple
    storage: dict


@dataclass(frozen=True)
class OracleCase:
    name: str
    residual: tuple
    incoming_pre: tuple
    trace: object
    route: object


def _fingerprint(data):
    return {"length": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _codes_bytes(values, width):
    return b"".join(value.to_bytes(width, "little") for value in values)


def _dimensions(snapshot):
    n, d, inter = full._dimensions(snapshot)
    expected = {
        f"{HC_PREFIX}_fn": ((2 + _H) * _H, _H * d),
        f"{HC_PREFIX}_base": ((2 + _H) * _H,),
        f"{HC_PREFIX}_scale": (3,),
        NORM_NAME: (d,),
    }
    for name, shape in expected.items():
        item = snapshot.expected.get(name)
        if item is None or tuple(item.shape) != tuple(shape):
            raise ConsumptionError("structure", f"{name}: missing or unsupported independent expectation")
    return n, d, inter


def _select(snapshot, name, runtime, shape):
    expected = snapshot.expected.get(name)
    actual = snapshot.tensors.get(name)
    if expected is None or actual is None:
        raise ConsumptionError("matrix", f"{name}: no independent expectation or observed entry")
    if expected.name != name or expected.runtime != runtime or tuple(expected.shape) != tuple(shape):
        raise ConsumptionError("matrix", f"{name}: unsupported independent expectation")
    full.bounded._checked(inv.compare({name: expected}, {name: actual})[0])
    return actual


def _decode_fp32_parameter(data, dtype, name):
    if dtype == "F32":
        if len(data) % 4:
            raise ConsumptionError("row_layout", f"{name}: F32 payload is not element aligned")
        return full._fp32_codes(data)
    if dtype == "BF16":
        if len(data) % 2:
            raise ConsumptionError("row_layout", f"{name}: BF16 payload is not element aligned")
        return tuple(code << 16 for code in full._bf16_codes(data))
    raise ConsumptionError("matrix", f"{name}: unsupported storage dtype {dtype}")


def read_hc(snapshot, d):
    """Read layer-0 mHC and RMSNorm payloads with actual storage-dtype widening."""
    shapes = {
        f"{HC_PREFIX}_fn": ((2 + _H) * _H, _H * d),
        f"{HC_PREFIX}_base": ((2 + _H) * _H,),
        f"{HC_PREFIX}_scale": (3,),
    }
    values, reads, storage = {}, [], {}
    for name, shape in shapes.items():
        pair = _select(snapshot, name, "float32", shape)
        shard, entry = pair
        data, read = full._read_exact(pair, name)
        decoded = _decode_fp32_parameter(data, entry.dtype, name)
        if len(decoded) != _element_count(shape):
            raise ConsumptionError("row_layout", f"{name}: decoded element count mismatch")
        read = {**read, "dtype": entry.dtype, "decoded_fp32_sha256":
                hashlib.sha256(_codes_bytes(decoded, 4)).hexdigest()}
        values[name] = decoded
        reads.append(read)
        storage[name] = entry.dtype
    norm_pair = _select(snapshot, NORM_NAME, "bfloat16", (d,))
    _, norm_entry = norm_pair
    norm_data, norm_read = full._read_exact(norm_pair, NORM_NAME)
    if norm_entry.dtype != "BF16" or len(norm_data) != d * 2:
        raise ConsumptionError("row_layout", f"{NORM_NAME}: payload mismatch")
    norm = full._bf16_codes(norm_data)
    reads.append({**norm_read, "dtype": norm_entry.dtype})
    storage[NORM_NAME] = norm_entry.dtype
    return HcPayload(values[f"{HC_PREFIX}_fn"], values[f"{HC_PREFIX}_base"],
                     values[f"{HC_PREFIX}_scale"], norm, tuple(reads), storage)


def _element_count(shape):
    result = 1
    for value in shape:
        result *= value
    return result


def tensor_descriptors(snapshot, n, d, inter):
    descriptors = list(full.tensor_descriptors(snapshot, n, d, inter))

    def add(name, shape):
        actual = snapshot.tensors.get(name)
        if actual is None:
            raise ConsumptionError("structure", f"{name}: missing observed entry")
        shard, entry = actual
        if tuple(entry.shape) != tuple(shape):
            raise ConsumptionError("shape", f"{name}: {list(entry.shape)} != {list(shape)}")
        descriptors.append(full.Tensor(name, str(Path(shard.path).absolute()),
                                       shard.data_start + entry.begin, entry.end - entry.begin))

    add(f"{HC_PREFIX}_fn", ((2 + _H) * _H, _H * d))
    add(f"{HC_PREFIX}_base", ((2 + _H) * _H,))
    add(f"{HC_PREFIX}_scale", (3,))
    add(NORM_NAME, (d,))
    return descriptors


def verify_descriptors(snapshot, descriptors):
    return full.verify_descriptors(snapshot, descriptors)


def input_case(d):
    residual = []
    for copy in range(_H):
        for column in range(d):
            sign = int((column + 2 * copy) % 5 == 0)
            exponent = 120 + ((column // inv.FP4_BLOCK + copy) % 6)
            fraction = (29 * column + 17 * copy + 3) % 128
            residual.append((sign << 15) | (exponent << 7) | fraction)
    incoming = tuple(INPUT_RECIPE["incoming_pre_fp32_bits"])
    if len(incoming) != _H:
        raise ConsumptionError("input", "incoming pre recipe does not match fixed H")
    return {"mixed_residual": (tuple(residual), incoming)}


def _dtype_token(snapshot, name):
    actual = snapshot.tensors.get(name)
    if actual is None:
        raise ConsumptionError("structure", f"{name}: missing observed entry")
    dtype = actual[1].dtype
    if dtype not in ("F32", "BF16"):
        raise ConsumptionError("matrix", f"{name}: unsupported storage dtype {dtype}")
    return dtype.lower()


def build_request(snapshot, n, d, inter, residual, incoming_pre, descriptors):
    by_name = {tensor.name: tensor for tensor in descriptors}
    if len(by_name) != len(descriptors):
        raise ConsumptionError("descriptor", "duplicate tensor descriptor")
    file_index, files = {}, []
    lines = [f"head n={n} k={d} h={inter} trace=1"]

    def file_of(path):
        if path not in file_index:
            file_index[path] = len(files)
            files.append(path)
            lines.append(f"file {file_index[path]} {os.fsencode(path).hex()}")
        return file_index[path]

    def emit(keyword, name, dtype=None):
        tensor = by_name.get(name)
        if tensor is None:
            raise ConsumptionError("descriptor", f"missing descriptor for {name}")
        prefix = f"{keyword} {dtype}" if dtype is not None else keyword
        lines.append(f"{prefix} {file_of(tensor.path)} {tensor.offset} {tensor.length}")

    lines.append("residual " + " ".join(f"{value:04x}" for value in residual))
    lines.append("pre " + " ".join(f"{value:08x}" for value in incoming_pre))
    emit("hc.fn", f"{HC_PREFIX}_fn", _dtype_token(snapshot, f"{HC_PREFIX}_fn"))
    emit("hc.base", f"{HC_PREFIX}_base", _dtype_token(snapshot, f"{HC_PREFIX}_base"))
    emit("hc.scale", f"{HC_PREFIX}_scale", _dtype_token(snapshot, f"{HC_PREFIX}_scale"))
    emit("norm", NORM_NAME)
    emit("gate.weight", f"{full.GATE_PREFIX}.weight")
    emit("gate.bias", f"{full.GATE_PREFIX}.bias")
    for slot, matrix in enumerate(full.MATRICES, start=1):
        emit(f"shared {slot} w", f"{full.SHARED_PREFIX}.{matrix}.weight")
        emit(f"shared {slot} s", f"{full.SHARED_PREFIX}.{matrix}.scale")
    for expert_id in range(n):
        for slot, matrix in enumerate(full.MATRICES, start=1):
            name = f"{full.EXPERTS_PREFIX}.{expert_id}.{matrix}"
            emit(f"expert {expert_id} {slot} w", name + ".weight")
            emit(f"expert {expert_id} {slot} s", name + ".scale")
    return "\n".join(lines) + "\n", files


def parse_response(response, context):
    return full.parse_response(response, context)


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


def oracle_cases(gate, experts, shared, hc, inputs):
    gate_matrix = GateMatrix(gate.n, gate.d, gate.weight)
    routed = tuple(full._expert(experts[index][3]) for index in range(gate.n))
    shared_matrices = tuple(full._shared_matrix(shared[matrix]) for matrix in full.MATRICES)
    params = HcParams(gate.d, hc.fn, hc.scale, hc.base)
    cases = []
    for name, (residual, incoming) in inputs.items():
        try:
            trace = ref_trace_ffn(residual, incoming, params, hc.norm, gate_matrix,
                                  tuple(gate.bias), routed, *shared_matrices)
            route = trace_route(trace.normalized_bf16, gate_matrix, tuple(gate.bias))
        except (TypeError, ValueError, ArithmeticError) as exc:
            raise ConsumptionError("oracle", f"input={name}: {exc}") from None
        cases.append(OracleCase(name, residual, incoming, trace, route))
    return cases


def _expectation(case):
    trace = case.trace
    return {
        "name": case.name,
        "residual": list(case.residual),
        "incoming_pre": list(case.incoming_pre),
        "out": list(trace.output.output_bf16),
        "next_pre": list(trace.output.next_pre_bits),
        "post": list(trace.post_bits),
        "comb": list(trace.comb_bits),
        "collapsed": list(trace.collapsed_bf16),
        "normalized": list(trace.normalized_bf16),
        "moe": list(trace.moe_bf16),
        "route_indices": list(case.route.indices),
        "route_weights": list(case.route.weights_bits),
    }


def _stage_record(expected, actual, width):
    return {"elements": len(expected),
            "expected_sha256": hashlib.sha256(_codes_bytes(expected, width // 8)).hexdigest(),
            "actual_sha256": hashlib.sha256(_codes_bytes(actual, width // 8)).hexdigest(),
            "pass": True}


def compare_case(fields, expectation):
    compared = 0
    stages = {}
    pairs = (
        ("ordinary_out", "out", 16),
        ("ordinary_next_pre", "next_pre", 32),
        ("ordinary_collapsed", "collapsed", 16),
        ("ordinary_normalized", "normalized", 16),
        ("ordinary_moe", "moe", 16),
        ("trace_out", "out", 16),
        ("trace_next_pre", "next_pre", 32),
        ("trace_post", "post", 32),
        ("trace_comb", "comb", 32),
        ("trace_collapsed", "collapsed", 16),
        ("trace_normalized", "normalized", 16),
        ("trace_moe", "moe", 16),
    )
    for actual, expected, width in pairs:
        expected_values = expectation[expected]
        actual_values = fields.get(actual)
        compared += full.values_equal(expected_values, actual_values, width, actual)
        stages[actual] = _stage_record(expected_values, actual_values, width)
    for ordinary, traced, width in (
        ("ordinary_out", "trace_out", 16),
        ("ordinary_next_pre", "trace_next_pre", 32),
        ("ordinary_collapsed", "trace_collapsed", 16),
        ("ordinary_normalized", "trace_normalized", 16),
        ("ordinary_moe", "trace_moe", 16),
    ):
        ordinary_values = fields.get(ordinary, [])
        traced_values = fields.get(traced)
        compared += full.values_equal(ordinary_values, traced_values, width,
                                      f"{ordinary} vs {traced}")
        stages[f"{ordinary}_vs_{traced}"] = _stage_record(
            ordinary_values, traced_values, width)
    return compared, stages


def verify(snapshot, n, d, inter, expectations, descriptors, executables):
    records, total = [], 0
    for executable in executables:
        try:
            executable_sha = full.bounded._file_sha256(executable)
        except OSError as exc:
            raise ConsumptionError("executor", f"executor {executable}: {exc}") from None
        record = {"path": str(executable), "sha256": executable_sha, "cases": []}
        for expectation in expectations:
            request, files = build_request(snapshot, n, d, inter, expectation["residual"],
                                           expectation["incoming_pre"], descriptors)
            context = f"exe={executable} input={expectation['name']}"
            fields = _run_executor(executable, request, context)
            comparisons, stages = compare_case(fields, expectation)
            total += comparisons
            record["cases"].append({"case": expectation["name"], "files": files,
                                    "comparisons": comparisons, "stages": stages,
                                    "pass": True})
        records.append(record)
    return records, total


def _source_files():
    paths = (Path(__file__).resolve(), ROOT / "ref" / "ffn.py",
             ROOT / "src" / "core" / "ffn.cpp",
             ROOT / "tests" / "core" / "ffn_ckpt_exec.cpp")
    return [{"path": str(path), "sha256": full.bounded._file_sha256(path)} for path in paths]


def _fresh_evidence(snapshot, n, d, inter, descriptors):
    gate = full.read_gate(snapshot, n, d)
    hc = read_hc(snapshot, d)
    experts = full.read_experts(snapshot, range(n), inter, d)
    shared = full.shared_payloads(snapshot, inter, d)
    cases = oracle_cases(gate, experts, shared, hc, input_case(d))
    expectations = [_expectation(case) for case in cases]
    selected = sorted({index for case in cases for index in case.route.indices})
    files = {}
    for tensor in descriptors:
        files.setdefault(tensor.path, os.path.getsize(tensor.path))
    all_reads = list(gate.reads) + list(hc.reads)
    all_reads += [read for index in range(n) for read in experts[index][4]]
    all_reads += [read for matrix in full.MATRICES for row in shared[matrix]["rows"]
                  for read in row["reads"]]
    return {
        "environment_contract": "ENV-A",
        "environment": {"platform": platform.platform(), "machine": platform.machine(),
                        "python": platform.python_version(), "byteorder": sys.byteorder},
        "checkpoint": str(snapshot.root),
        "revision": snapshot.revision,
        "reference_entry": "ref/ffn.py::trace_ffn once per artificial input",
        "sources": _source_files(),
        "inputs_recipe": INPUT_RECIPE,
        "inputs": [{"case": case.name, "residual": _fingerprint(_codes_bytes(case.residual, 2)),
                    "incoming_pre": _fingerprint(_codes_bytes(case.incoming_pre, 4)),
                    "h": _H, "d": d, "route_indices": list(case.route.indices),
                    "route_weights": list(case.route.weights_bits)} for case in cases],
        "hc": {"reads": list(hc.reads), "storage": hc.storage,
               "fn_fp32": _fingerprint(_codes_bytes(hc.fn, 4)),
               "base_fp32": _fingerprint(_codes_bytes(hc.base, 4)),
               "scale_fp32": _fingerprint(_codes_bytes(hc.scale, 4)),
               "norm_bf16": _fingerprint(_codes_bytes(hc.norm, 2))},
        "gate": {"n": n, "d": d, "reads": list(gate.reads)},
        "expert_table": {"routed_experts": n, "intermediate": inter,
                         "descriptors": len(descriptors), "selected": selected,
                         "scope": "all experts bound and preflighted; normalized FFN input routes"},
        "mapping": {"files": [{"path": path, "mmap_bytes": size}
                               for path, size in sorted(files.items())],
                    "file_mmap_bytes": sum(files.values()),
                    "bound_tensor_bytes": sum(tensor.length for tensor in descriptors),
                    "oracle_pread_bytes": sum(read["length"] for read in all_reads),
                    "read_intervals": all_reads},
        "shared": {matrix: {"n": shared[matrix]["n"], "k": shared[matrix]["k"],
                            "payloads": {"w_codes": _fingerprint(shared[matrix]["w_codes"]),
                                         "scale_b": _fingerprint(shared[matrix]["scale_b"])},
                            "rows": list(shared[matrix]["rows"])}
                   for matrix in full.MATRICES},
    }, expectations


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE):
    if isinstance(executables, (str, os.PathLike)):
        executables = [executables]
    executables = [Path(path).absolute() for path in executables]
    if not executables:
        raise ConsumptionError("argument", "at least one executor is required")
    for executable in executables:
        if not executable.is_file():
            raise ConsumptionError("io", f"executor is not a file: {executable}")

    snapshot = full.bounded.inspect_checkpoint(checkpoint, reference)
    identity = full.bounded._source_identity()
    n, d, inter = _dimensions(snapshot)
    descriptors = tensor_descriptors(snapshot, n, d, inter)
    verify_descriptors(snapshot, descriptors)
    evidence, expectations = _fresh_evidence(snapshot, n, d, inter, descriptors)
    executor_records, comparisons = verify(snapshot, n, d, inter, expectations, descriptors,
                                           executables)
    command = [sys.executable, str(Path(__file__).resolve()), str(snapshot.root)]
    for executable in executables:
        command += ["--exe", str(executable)]
    command += ["--reference", str(Path(reference).absolute())]
    return {"plan": "P0037", "decision": "D0029", "pass": True, **identity, **evidence,
            "oracle": {"source": "computed", "calls": len(expectations),
                       "reuse": "ordinary, trace and every executor share each case"},
            "executors": executor_records,
            "comparison_policy": "finite/Inf/signed-zero bit-exact; NaN by stage numeric class",
            "comparisons": {"total": comparisons}, "command": command}


def _validate_report_target(checkpoint, json_path):
    target = json_path.absolute()
    if os.path.lexists(target):
        raise ConsumptionError("argument", f"report target already exists: {target}")
    try:
        inside = target.resolve().is_relative_to(Path(checkpoint).resolve())
    except OSError as exc:
        raise ConsumptionError("io", f"cannot resolve report target: {exc}") from None
    if inside:
        raise ConsumptionError("argument", f"report target is inside checkpoint: {target}")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", required=True, action="append", type=Path,
                        help="file-mapping FFN executor; repeat while sharing one oracle")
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
    print(f"P0037 checkpoint {report['revision']}: N={report['gate']['n']} D={report['gate']['d']} "
          f"selected={report['expert_table']['selected']}; {len(report['executors'])} executor(s); "
          f"{report['comparisons']['total']} comparisons; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
