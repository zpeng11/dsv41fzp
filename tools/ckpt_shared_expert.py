#!/usr/bin/env python3
"""P0033: offline FP8 shared-expert checkpoint parity through production CPU entries.

Read only the fixed layers.0.ffn.shared_experts W1/W3/W2 payloads at full shape,
with E4M3FN weights and E8M0 scale_b laid out as [N/32, K/32]. Artificial finite
BF16 inputs validate the CPU contract, not model quality or GPU parity. One oracle
trace per input is reused by the ordinary and traced production entries and by every
executor. Exit: 0 pass, 1 validation failure, 2 argument or I/O error; never skip.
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
from ref.shared_expert import FP8Matrix, trace_shared_expert

ConsumptionError = bounded.ConsumptionError
inv = bounded.inv
PREFIX = "layers.0.ffn.shared_experts"
MATRIX_ORDER = ("w1", "w3", "w2")
PAYLOAD_ORDER = ("input", "w1codes", "w1scale", "w2codes", "w2scale",
                 "w3codes", "w3scale")
INPUT_RECIPE = {**bounded.INPUT_RECIPE, "block": inv.FP8_BLOCK}
ORDINARY_FIELDS = (
    ("input_codes", "input_codes", "raw8"),
    ("input_scales", "input_scales", "raw8"),
    ("gate_bf16", "gate_bf16", "bf16"),
    ("up_bf16", "up_bf16", "bf16"),
    ("bridge.bf16_bits", "hidden_bf16", "bf16"),
    ("hidden_codes", "hidden_codes", "raw8"),
    ("hidden_scales", "hidden_scales", "raw8"),
    ("output_bf16", "output_bf16", "bf16"),
)
TRACE_FIELDS = ORDINARY_FIELDS[:4] + (
    ("bridge.gate_bits", "gate_bits", "fp32"),
    ("bridge.up_bits", "up_bits", "fp32"),
    ("bridge.silu_bits", "silu_bits", "fp32"),
    ("bridge.gated_bits", "gated_bits", "fp32"),
    ("bridge.weighted_bits", "weighted_bits", "fp32"),
) + ORDINARY_FIELDS[4:]


def _fixed_names():
    return tuple(f"{PREFIX}.{short}" for short in MATRIX_ORDER)


@dataclass(frozen=True)
class Matrix:
    name: str
    n: int
    k: int
    weight: tuple
    scale: tuple


@dataclass(frozen=True)
class Row:
    matrix: str
    index: int
    k: int
    weight: bytes
    scale: bytes
    reads: list


@dataclass(frozen=True)
class MatrixPayload:
    name: str
    n: int
    k: int
    w_codes: bytes
    scale_b: bytes
    rows: tuple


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


def select_matrix(snapshot, matrix):
    """Select only the fixed shared expert, validating against independent Expected."""
    if matrix not in MATRIX_ORDER:
        raise ConsumptionError("matrix", f"unsupported shared-expert matrix {matrix!r}")
    name = f"{PREFIX}.{matrix}"
    try:
        wn, sn = name + ".weight", name + ".scale"
        ew, es = snapshot.expected[wn], snapshot.expected[sn]
        weight, scale = snapshot.tensors[wn], snapshot.tensors[sn]
        if (ew.name != wn or es.name != sn or ew.runtime != "float8_e4m3fn"
                or es.runtime != "float8_e8m0fnu" or len(ew.shape) != 2):
            raise ConsumptionError("matrix", f"{name}: unsupported independent expectation")
        bounded._checked(inv.compare({wn: ew, sn: es}, {wn: weight, sn: scale})[0])
        n, k = ew.shape
        selected = Matrix(name, n, k, weight, scale)
        _matrix_layout(selected)
        return selected
    except (KeyError, TypeError, ValueError) as exc:
        raise ConsumptionError("matrix", f"{name}: {exc}") from None


def _matrix_layout(matrix):
    """Revalidate FP8 descriptors so replaced or mismatched Matrix objects cannot read rows."""
    if (matrix.name not in _fixed_names() or not bounded._count(matrix.n)
            or not bounded._count(matrix.k) or matrix.n % inv.FP8_BLOCK
            or matrix.k % inv.FP8_BLOCK):
        raise ConsumptionError("row_layout", f"invalid matrix {matrix.name} dimensions")
    shapes = ((matrix.weight, ".weight", "F8_E4M3", (matrix.n, matrix.k)),
              (matrix.scale, ".scale", "F8_E8M0",
               (matrix.n // inv.FP8_BLOCK, matrix.k // inv.FP8_BLOCK)))
    for pair, suffix, dtype, shape in shapes:
        try:
            shard, entry = pair
            valid = (entry.name == matrix.name + suffix and entry.dtype == dtype
                     and entry.shape == shape and isinstance(entry.begin, int)
                     and entry.begin >= 0 and entry.end - entry.begin == shape[0] * shape[1]
                     and isinstance(shard.data_start, int) and shard.data_start >= 8)
        except (TypeError, AttributeError, ValueError):
            valid = False
        if not valid:
            raise ConsumptionError("row_layout", f"{matrix.name}: invalid {suffix} descriptor or pairing")


def _read_interval(pair, row, width, context):
    """Read exactly one bounded row interval with pread, keeping its absolute fingerprint."""
    shard, entry = pair
    offset = shard.data_start + entry.begin + row * width
    try:
        fd = os.open(shard.path, os.O_RDONLY)
        try:
            buf = os.pread(fd, width, offset)
        finally:
            os.close(fd)
    except OSError as exc:
        raise ConsumptionError("io", f"{context} row={row}: {exc}") from None
    if len(buf) != width:
        raise ConsumptionError("short_read", f"{entry.name} row={row} offset={offset}: {len(buf)} != {width}")
    read = {"tensor": entry.name, "shard": str(Path(shard.path).absolute()), "offset": offset,
            "length": width, "sha256": hashlib.sha256(buf).hexdigest()}
    return buf, read


def read_row(matrix, row):
    """Read one weight row and the scale row its 32-row band maps to, via pread."""
    _matrix_layout(matrix)
    if not isinstance(row, int) or isinstance(row, bool) or not 0 <= row < matrix.n:
        raise ConsumptionError("row_range", f"{matrix.name}: row {row!r} outside [0,{matrix.n})")
    context = matrix.name
    weight, weight_read = _read_interval(matrix.weight, row, matrix.k, context + ".weight")
    group = row // inv.FP8_BLOCK
    scale, scale_read = _read_interval(matrix.scale, group, matrix.k // inv.FP8_BLOCK,
                                       context + ".scale")
    return Row(matrix.name, row, matrix.k, weight, scale, [weight_read, scale_read])


def read_matrix(matrix):
    """Assemble one fixed full FP8 matrix solely through bounded row reads."""
    _matrix_layout(matrix)
    if matrix.name not in _fixed_names():
        raise ConsumptionError("matrix", f"not a fixed shared-expert matrix: {matrix.name}")
    weight, scale, rows = bytearray(), bytearray(), []
    for index in range(matrix.n):
        row = read_row(matrix, index)
        weight.extend(row.weight)
        if index % inv.FP8_BLOCK == 0:
            scale.extend(row.scale)
        rows.append({"index": index, "reads": row.reads})
    expected_scale = (matrix.n // inv.FP8_BLOCK) * (matrix.k // inv.FP8_BLOCK)
    if len(weight) != matrix.n * matrix.k or len(scale) != expected_scale:
        raise ConsumptionError("row_layout", f"{matrix.name}: assembled length mismatch")
    return MatrixPayload(matrix.name, matrix.n, matrix.k, bytes(weight), bytes(scale), tuple(rows))

def read_expert(snapshot):
    """Read exactly all rows of W1, W3 and W2, checking the shared-expert shape relation."""
    payloads = {short: read_matrix(select_matrix(snapshot, short)) for short in MATRIX_ORDER}
    w1, w3, w2 = (payloads[name] for name in MATRIX_ORDER)
    if (w3.n, w3.k) != (w1.n, w1.k) or (w2.n, w2.k) != (w1.k, w1.n):
        raise ConsumptionError(
            "matrix", f"expected w1/w3 H-by-D and w2 D-by-H; got "
            f"w1={w1.n}x{w1.k}, w3={w3.n}x{w3.k}, w2={w2.n}x{w2.k}")
    return payloads


def _matrix(payload):
    return FP8Matrix(payload.n, payload.k, payload.w_codes, payload.scale_b)


def _trace_stages(trace):
    """Assemble the adapter's ordered stage mapping from one already-computed ref trace."""
    if trace.bridge.weighted_bits != trace.bridge.gated_bits:
        raise ConsumptionError("oracle", "unweighted shared oracle applied a route multiplication")
    stages = {7: trace.input_codes, 8: trace.input_scales, 9: trace.gate_bf16,
              10: trace.up_bf16, 11: trace.bridge.bf16_bits, 12: trace.hidden_codes,
              13: trace.hidden_scales, 14: trace.output_bf16}
    fields = ("gate_bits", "up_bits", "silu_bits", "gated_bits", "weighted_bits")
    stages.update({index: getattr(trace.bridge, field)
                   for index, field in enumerate(fields, 15)})
    return stages


_CASE_TYPES = {}


def _reused_case_type(base):
    """Derive once a protocol case whose expectation flattens a supplied precomputed stage map.

    The fixed shared expert has exact capacities and no aliases or tails, so the base
    response layout is the concatenation of ``self.order``'s stages; overriding only the
    expectation avoids recomputing the reference trace or its Fraction fixtures.
    """
    derived = _CASE_TYPES.get(base)
    if derived is not None:
        return derived
    class ReusedTraceCase(base):
        """Adapter case reusing the caller's computed ref trace as its expectation."""
        def __init__(self, *args, stages, **kwargs):
            self._stages = stages
            super().__init__(*args, **kwargs)
        def expected(self):
            values = []
            for index in self.order:
                stage = self._stages[index]
                if len(stage) != self.counts[index]:
                    raise ValueError(f"stage {index} length {len(stage)} != capacity {self.counts[index]}")
                values.extend(stage)
            return values
    derived = _CASE_TYPES[base] = ReusedTraceCase
    return derived


def oracle_cases(payloads, inputs):
    """Compute one trace oracle for every input and reuse its output bytes."""
    matrices = {name: _matrix(payloads[name]) for name in MATRIX_ORDER}
    cases = []
    for input_name, values in inputs.items():
        if input_name not in ("mixed", "group_ramp"):
            raise ConsumptionError("input", f"unsupported input case {input_name!r}")
        try:
            trace = trace_shared_expert(tuple(values), matrices["w1"], matrices["w2"], matrices["w3"])
        except (TypeError, ValueError, ArithmeticError) as exc:
            raise ConsumptionError("oracle", f"input={input_name} stage=shared_expert: {exc}") from None
        cases.append(OracleCase(input_name, tuple(values), trace, tuple(trace.output_bf16)))
    return cases


def _expected_values(trace, traced):
    values, labels, kinds = [], [], []
    for path, stage, kind in TRACE_FIELDS if traced else ORDINARY_FIELDS:
        target = trace
        for component in path.split("."):
            target = getattr(target, component)
        values.extend(target)
        labels.extend(f"{stage}[{index}]" for index in range(len(target)))
        kinds.extend([kind] * len(target))
    return values, labels, kinds


def _load_protocol():
    """Load the production executor adapter supplied by the P0030 parity harness."""
    try:
        from test_shared_expert_parity import SharedExpertCase, execute
    except (ImportError, AttributeError) as exc:
        raise ConsumptionError(
            "protocol", f"P0030 SharedExpertCase adapter unavailable: {exc}") from None
    return SharedExpertCase, execute


def _construct_case(case_type, *, name, traced, payloads, oracle):
    """Construct the shared adapter from the fixed full matrices and reused oracle trace."""
    w1, w2, w3 = payloads["w1"], payloads["w2"], payloads["w3"]
    d, h = w1.k, w1.n
    matrices = (_matrix(w1), _matrix(w2), _matrix(w3))
    expected, labels, kinds = _expected_values(oracle.trace, traced)
    stages = _trace_stages(oracle.trace)
    try:
        case = _reused_case_type(case_type)(
            name, oracle.input_bf16, *matrices, stages=stages, traced=traced, cap=d,
            work_shape=(d, d // inv.FP8_BLOCK, h, h, h, h, h // inv.FP8_BLOCK),
            trace_shape=(h, h, h, h, h) if traced else None,
        )
    except (TypeError, ValueError, AttributeError) as exc:
        raise ConsumptionError("protocol", f"cannot construct SharedExpertCase: {exc}") from None
    return case, expected, labels, kinds


def _protocol_values(case, response):
    try:
        values = list(response[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ConsumptionError("protocol", f"cannot flatten SharedExpertCase response: {exc}") from None
    if len(values) != len(case.labels):
        raise ConsumptionError(
            "protocol", f"response length {len(values)} != adapter capacity {len(case.labels)}")
    return values


def _nan(bits, kind):
    if kind == "fp32":
        return (bits & 0x7FFFFFFF) > 0x7F800000
    if kind == "bf16":
        return (bits & 0x7FFF) > 0x7F80
    return False


def _compare(expected, actual, labels, kinds, context):
    if len(actual) != len(expected):
        raise ConsumptionError("protocol", f"{context}: response length {len(actual)} != {len(expected)}")
    limits = {"raw8": 0xFF, "bf16": 0xFFFF, "fp32": 0xFFFFFFFF}
    for want, got, label, kind in zip(expected, actual, labels, kinds):
        if not isinstance(got, int) or isinstance(got, bool) or not 0 <= got <= limits[kind]:
            raise ConsumptionError("protocol", f"{context} stage={label}: {kind} value out of range: {got!r}")
        if want != got and not (_nan(want, kind) and _nan(got, kind)):
            raise ConsumptionError("mismatch", f"{context} stage={label}: expected {want:#x}, got {got:#x}")
    return len(expected)


def _comparison_evidence(trace, traced, actual):
    """Fingerprint every compared stage without inflating reports with full vectors."""
    records, offset = [], 0
    widths = {"raw8": 1, "bf16": 2, "fp32": 4}
    for path, stage, kind in TRACE_FIELDS if traced else ORDINARY_FIELDS:
        target = trace
        for component in path.split("."):
            target = getattr(target, component)
        expected = list(target)
        observed = actual[offset:offset + len(expected)]
        width = widths[kind]
        encode = lambda values: b"".join(value.to_bytes(width, "little") for value in values)
        records.append({"stage": stage, "kind": kind, "comparisons": len(expected),
                        "expected": _fingerprint(encode(expected)),
                        "actual": _fingerprint(encode(observed)), "pass": True})
        offset += len(expected)
    if offset != len(actual):
        raise ConsumptionError("protocol", f"comparison evidence consumed {offset} of {len(actual)} values")
    return records


def verify(payloads, cases, executables):
    """Call ordinary and traced production shared-expert entries and compare every stage."""
    SharedExpertCase, execute = _load_protocol()
    records, totals = [], {"ordinary": 0, "trace": 0}
    for executable in executables:
        exe_totals = {"ordinary": 0, "trace": 0}
        try:
            executable_sha256 = bounded._file_sha256(executable)
        except OSError as exc:
            raise ConsumptionError("executor", f"executor {executable}: {exc}") from None
        exe_record = {"path": str(executable), "sha256": executable_sha256, "cases": []}
        for oracle in cases:
            record = {"case": oracle.name, "entries": {}}
            for traced, entry in ((False, "shared_expert_bf16"), (True, "shared_expert_trace")):
                context = f"exe={executable} input={oracle.name} entry={entry}"
                case, expected, labels, kinds = _construct_case(
                    SharedExpertCase, name=oracle.name, traced=traced, payloads=payloads, oracle=oracle)
                if getattr(case, "op", entry) != entry:
                    raise ConsumptionError("protocol", f"{context}: adapter op is {getattr(case, 'op', None)!r}")
                if list(case.expect[1]) != expected:
                    raise ConsumptionError("protocol", f"{context}: adapter expectation differs from local oracle order")
                try:
                    response = execute(executable, [case])[0]
                except (bounded.HarnessError, subprocess.TimeoutExpired, OSError, UnicodeError) as exc:
                    raise ConsumptionError("executor", f"{context}: {exc}") from None
                if response[0] != "ok":
                    raise ConsumptionError("executor", f"{context}: valid request rejected: {response[1]}")
                actual = _protocol_values(case, response)
                count = _compare(expected, actual, labels, kinds, context)
                category = "trace" if traced else "ordinary"
                totals[category] += count
                exe_totals[category] += count
                record["entries"][entry] = {
                    "comparisons": count,
                    "stages": _comparison_evidence(oracle.trace, traced, actual),
                    "pass": True,
                }
            exe_record["cases"].append(record)
        exe_record["comparisons"] = {**exe_totals, "total": sum(exe_totals.values())}
        records.append(exe_record)
    return records, {**totals, "total": sum(totals.values())}


def _matrix_report(payload):
    return {"name": payload.name, "n": payload.n, "k": payload.k,
            "layout": "contiguous row-major E4M3FN weights; E8M0 scale_b row-major [N/32,K/32]; "
                      "weight row r pairs with scale row r//32",
            "payloads": {"w_codes": _fingerprint(payload.w_codes),
                         "scale_b": _fingerprint(payload.scale_b)},
            "rows": list(payload.rows)}


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE):
    """Return evidence only after bounded reads and all production comparisons pass."""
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
    payloads = read_expert(snapshot)
    inputs = bounded.input_cases(payloads["w1"].k)
    cases = oracle_cases(payloads, inputs)
    executor_records, comparisons = verify(payloads, cases, executables)
    command = [sys.executable, str(Path(__file__).resolve()), str(snapshot.root)]
    for executable in executables:
        command += ["--exe", str(executable)]
    command += ["--reference", str(Path(reference).absolute())]
    return {"plan": "P0033", "decision": "D0025", "pass": True,
            "environment_contract": "ENV-A",
            "environment": {"platform": platform.platform(), "machine": platform.machine(),
                            "python": platform.python_version(), "byteorder": sys.byteorder},
            "checkpoint": str(snapshot.root), "revision": snapshot.revision,
            "reference": str(Path(reference).absolute()), **identity,
            "payload_order": list(PAYLOAD_ORDER), "inputs_recipe": INPUT_RECIPE,
            "inputs": [{"case": case.name, "d": len(case.input_bf16),
                        **_fingerprint(_input_bytes(case.input_bf16)),
                        "encoding": "BF16 little-endian uint16"} for case in cases],
            "matrices": [_matrix_report(payloads[name]) for name in MATRIX_ORDER],
            "executors": executor_records,
            "comparison_policy": "finite/Inf/signed-zero bit-exact; NaN by stage numeric class",
            "ordinary_stages": [stage for _, stage, _ in ORDINARY_FIELDS],
            "trace_stages": [stage for _, stage, _ in TRACE_FIELDS],
            "comparisons": comparisons, "command": command}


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
                        help="production executor; repeat for Debug/Release while sharing one in-memory oracle")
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
    dims = ", ".join(f"{m['name'].rsplit('.', 1)[1]}={m['n']}x{m['k']}" for m in report["matrices"])
    print(f"P0033 checkpoint {report['revision']}: {dims}; {len(report['executors'])} executor(s); "
          f"{report['comparisons']['total']} comparisons (finite bit-exact, NaN class); RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
