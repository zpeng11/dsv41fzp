#!/usr/bin/env python3
"""P0041 fixed layers.0.attn.attn_sink sparse-attention checkpoint parity.

The numeric oracle is always this repository's ref/sparse_attention.py.  --reference
selects only the read-only official config mirror used by ckpt_inventory; it cannot
replace the oracle.  The public CLI requires a clean checkout.  Exit: 0 pass,
1 validation/parity failure, 2 argument, I/O, or dirty-checkout failure; never skip.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ref import sparse_attention as ref_attention  # noqa: E402
from ref import _sparse_attention_math as ref_math  # noqa: E402
from tools import ckpt_expert as bounded  # noqa: E402

ConsumptionError = bounded.ConsumptionError
inv = bounded.inv
TENSOR = "layers.0.attn.attn_sink"
MODEL_SHAPE = (64, 512, 1_048_576 + 128, 128 + 512)
EXECUTOR_TIMEOUT = 3600
INPUT_RECIPE = {
    "q": "finite BF16: sign=(i+head)%7==0; exponent=119+(3*head+i//32)%7; fraction=(29*i+17*head+5)%128",
    "kv": "finite BF16: sign=(row+channel)%5==0; exponent=120+(2*row+channel//32)%6; fraction=(31*channel+19*row+7)%128",
    "indices": [0, 1, -1, 2, 1],
    "semantics": "given ordered candidates combining local rows, one masked slot, an artificial global row, and a duplicate",
    "encoding": "BF16 little-endian uint16; indices signed decimal",
}
TRACE_FIELDS = (
    "score_bits", "exp_bits", "weight_bf16", "max_bits", "rescale_bits",
    "block_sum_bits", "running_sum_bits", "numerator_bits", "normalized_bits",
    "sink_exp_bits", "normalizer_bits",
)
RESPONSE_WIDTHS = {
    "output_bf16": 4, "trace_output_bf16": 4,
    "score_bits": 8, "exp_bits": 8, "weight_bf16": 4,
    "max_bits": 8, "rescale_bits": 8, "block_sum_bits": 8,
    "running_sum_bits": 8, "numerator_bits": 8, "normalized_bits": 8,
    "sink_exp_bits": 8, "normalizer_bits": 8,
}
_HEX = re.compile(r"^[0-9a-f]+$")
_SOURCE_ROOTS = ("cmake/", "include/", "ref/", "src/", "tests/", "tools/")
_SOURCE_SUFFIXES = (".cmake", ".cpp", ".h", ".py")


@dataclass(frozen=True)
class TensorDescriptor:
    name: str
    path: str
    offset: int
    length: int
    dtype: str
    shape: tuple


class EvidenceError(ConsumptionError):
    def __init__(self, code, detail, report=None):
        super().__init__(code, detail)
        self.report = report


def _codes_bytes(values, width):
    return b"".join(int(value).to_bytes(width, "little", signed=False) for value in values)


def _fingerprint(data):
    return {"length": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _shape(shape):
    try:
        heads, head_dim, row_limit, slot_limit = tuple(shape)
    except (TypeError, ValueError) as exc:
        raise ConsumptionError("structure", "shape must be heads,head_dim,row_limit,slot_limit") from exc
    for name, value, positive in (("heads", heads, True), ("head_dim", head_dim, True),
                                  ("row_limit", row_limit, False),
                                  ("slot_limit", slot_limit, False)):
        if (not isinstance(value, int) or isinstance(value, bool)
                or value < (1 if positive else 0)):
            raise ConsumptionError("structure", f"invalid {name} {value!r}")
    return heads, head_dim, row_limit, slot_limit


def expected_layout(shape=MODEL_SHAPE):
    heads, _, _, _ = _shape(shape)
    return {TENSOR: ("float32", (heads,), "F32", heads * 4)}


def tensor_descriptor(snapshot, shape=MODEL_SHAPE):
    runtime, wanted_shape, storage, wanted_bytes = expected_layout(shape)[TENSOR]
    expected = snapshot.expected.get(TENSOR)
    actual = snapshot.tensors.get(TENSOR)
    if expected is None or actual is None:
        raise ConsumptionError("matrix", f"{TENSOR}: missing expectation or observed tensor")
    shard, entry = actual
    if (expected.name != TENSOR or expected.runtime != runtime
            or tuple(expected.shape) != wanted_shape or storage not in expected.storage):
        raise ConsumptionError("structure", f"{TENSOR}: independent expectation mismatch")
    bounded._checked(inv.compare({TENSOR: expected}, {TENSOR: actual})[0])
    if (entry.name != TENSOR or entry.dtype != storage or tuple(entry.shape) != wanted_shape
            or entry.end - entry.begin != wanted_bytes):
        raise ConsumptionError("matrix", f"{TENSOR}: wrong name, dtype, shape, or byte length")
    return TensorDescriptor(TENSOR, str(Path(shard.path).absolute()),
                            shard.data_start + entry.begin, wanted_bytes,
                            entry.dtype, tuple(entry.shape))


def _raw_binding_root(root):
    root = Path(root).absolute()
    try:
        with (root / inv.INDEX_NAME).open(encoding="utf-8") as source:
            index = json.load(source, object_pairs_hook=inv._reject_duplicates,
                              parse_constant=inv._reject_constant)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        shard_name = weight_map.get(TENSOR) if isinstance(weight_map, dict) else None
        if (not isinstance(shard_name, str) or not shard_name
                or Path(shard_name).name != shard_name or shard_name in (".", "..")):
            raise ConsumptionError("descriptor", f"raw index missing or unsafe {TENSOR}")
        path = (root / shard_name).absolute()
        with path.open("rb") as source:
            prefix = source.read(8)
            if len(prefix) != 8:
                raise ConsumptionError("descriptor", "short safetensors header prefix")
            header_length = int.from_bytes(prefix, "little")
            if header_length > inv.MAX_HEADER_BYTES:
                raise ConsumptionError("descriptor", "safetensors header too large")
            raw = source.read(header_length)
            if len(raw) != header_length:
                raise ConsumptionError("descriptor", "short safetensors header")
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=inv._reject_duplicates,
                            parse_constant=inv._reject_constant)
        entry = header.get(TENSOR) if isinstance(header, dict) else None
        if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
            raise ConsumptionError("descriptor", f"invalid raw header entry for {TENSOR}")
        dtype, tensor_shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        if (not isinstance(dtype, str) or not isinstance(tensor_shape, list)
                or not all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
                           for value in tensor_shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or not all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
                           for value in offsets) or offsets[1] < offsets[0]):
            raise ConsumptionError("descriptor", f"malformed raw metadata for {TENSOR}")
        return TensorDescriptor(TENSOR, str(path), 8 + header_length + offsets[0],
                                offsets[1] - offsets[0], dtype, tuple(tensor_shape))
    except ConsumptionError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError, KeyError, inv.CheckError) as exc:
        raise ConsumptionError("descriptor", f"raw metadata parse failed: {exc}") from None


def _raw_binding(snapshot):
    return _raw_binding_root(snapshot.root)


def verify_descriptor(snapshot, descriptor, shape=MODEL_SHAPE):
    parsed = _raw_binding(snapshot)
    _, wanted_shape, wanted_dtype, wanted_bytes = expected_layout(shape)[TENSOR]
    if (parsed.dtype != wanted_dtype or parsed.shape != wanted_shape
            or parsed.length != wanted_bytes):
        raise ConsumptionError("descriptor", "raw sink dtype, shape, or byte length mismatch")
    if descriptor != parsed:
        raise ConsumptionError("descriptor", "selected sink range differs from raw index/header binding")
    return {"tensor": TENSOR, "path": parsed.path, "offset": parsed.offset,
            "length": parsed.length, "dtype": parsed.dtype, "shape": list(parsed.shape),
            "source": "independent raw index and safetensors header parse", "pass": True}


def read_sink(descriptor):
    try:
        fd = os.open(descriptor.path, os.O_RDONLY)
        try:
            data = os.pread(fd, descriptor.length, descriptor.offset)
        finally:
            os.close(fd)
    except OSError as exc:
        raise ConsumptionError("io", f"{TENSOR}: {exc}") from None
    if len(data) != descriptor.length:
        raise ConsumptionError("short_read", f"{TENSOR}: {len(data)} != {descriptor.length}")
    if len(data) % 4:
        raise ConsumptionError("row_layout", "sink payload is not F32 aligned")
    bits = tuple(int.from_bytes(data[index:index + 4], "little")
                 for index in range(0, len(data), 4))
    if any((value & 0x7F800000) == 0x7F800000 for value in bits):
        raise ConsumptionError("payload", "sink payload contains a non-finite FP32 encoding")
    return bits, {"tensor": descriptor.name, "path": descriptor.path,
                  "offset": descriptor.offset, "length": descriptor.length,
                  "dtype": descriptor.dtype, "shape": list(descriptor.shape),
                  "sha256": hashlib.sha256(data).hexdigest()}


def artificial_case(shape=MODEL_SHAPE):
    heads, head_dim, row_limit, slot_limit = _shape(shape)
    rows = min(3, row_limit)
    if rows < 3 or slot_limit < 5:
        raise ConsumptionError("input", "verification shape needs at least three rows and five slots")
    q = tuple((int((channel + head) % 7 == 0) << 15)
              | ((119 + (3 * head + channel // 32) % 7) << 7)
              | ((29 * channel + 17 * head + 5) % 128)
              for head in range(heads) for channel in range(head_dim))
    kv = tuple((int((row + channel) % 5 == 0) << 15)
               | ((120 + (2 * row + channel // 32) % 6) << 7)
               | ((31 * channel + 19 * row + 7) % 128)
               for row in range(rows) for channel in range(head_dim))
    indices = tuple(INPUT_RECIPE["indices"])
    return q, kv, rows, indices


def oracle(q, kv, rows, indices, sink, shape=MODEL_SHAPE):
    try:
        if tuple(shape) == MODEL_SHAPE:
            ordinary = ref_attention.sparse_attention(q, kv, rows, indices, sink)
            trace = ref_attention.trace_sparse_attention(q, kv, rows, indices, sink)
        else:
            private = ref_attention._Shape(*_shape(shape))
            ordinary = ref_attention._evaluate(q, kv, rows, indices, sink,
                                                shape=private, trace=False)
            trace = ref_attention._evaluate(q, kv, rows, indices, sink,
                                             shape=private, trace=True)
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise ConsumptionError("oracle", str(exc)) from None
    if ordinary != trace.output_bf16:
        raise ConsumptionError("oracle", "ordinary and trace reference outputs differ")
    return {"output_bf16": tuple(ordinary), "trace_output_bf16": tuple(trace.output_bf16),
            **{name: tuple(getattr(trace, name)) for name in TRACE_FIELDS}}


def build_request(descriptor, q, kv, rows, indices, shape=MODEL_SHAPE, test_shape=False):
    heads, head_dim, _, _ = _shape(shape)
    if len(q) != heads * head_dim or len(kv) != rows * head_dim:
        raise ConsumptionError("input", "Q/KV length does not match request shape")
    if len(indices) > shape[3]:
        raise ConsumptionError("input", "indices exceed request slot capacity")
    head = f"head n={rows} s={len(indices)} trace=1 test={int(test_shape)}"
    if test_shape:
        head += f" a={heads} l={head_dim} scale={ref_math.scale_bits(head_dim):08x}"
    lines = [head, f"file 0 {os.fsencode(descriptor.path).hex()}",
             f"sink f32 0 {descriptor.offset} {descriptor.length}",
             "q " + " ".join(f"{value:04x}" for value in q),
             "kv " + " ".join(f"{value:04x}" for value in kv),
             "indices " + " ".join(str(value) for value in indices)]
    return "\n".join(lines) + "\n"


def _captured(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return bytes(value).decode("utf-8", errors="replace")


def _execute(executable, request, context):
    record = {"context": context, "path": str(executable), "returncode": None,
              "stdout": "", "stderr": "", "completed": False}
    try:
        proc = subprocess.run([str(executable)], input=request, capture_output=True,
                              text=True, timeout=EXECUTOR_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        record.update({"stdout": _captured(exc.stdout), "stderr": _captured(exc.stderr),
                       "failure": "timeout"})
        raise EvidenceError("executor", f"{context}: timed out", {"process": record}) from None
    except OSError as exc:
        record.update({"stderr": str(exc), "failure": "launch"})
        raise EvidenceError("executor", f"{context}: {exc}", {"process": record}) from None
    record.update({"returncode": proc.returncode, "stdout": proc.stdout,
                   "stderr": proc.stderr, "completed": True})
    if proc.returncode != 0:
        record["failure"] = "exit"
        raise EvidenceError("executor", f"{context}: executor exited {proc.returncode}",
                            {"process": record})
    lines = proc.stdout.splitlines()
    if len(lines) != 1:
        record["failure"] = "response_lines"
        raise EvidenceError("protocol", f"{context}: expected one stdout line, got {len(lines)}",
                            {"process": record})
    return lines[0], record


def parse_response(response, context):
    if response.startswith("err "):
        kind = next((token[5:] for token in response.split() if token.startswith("kind=")),
                    "executor")
        raise ConsumptionError(kind, f"{context}: {response}")
    if not response.startswith("ok ; "):
        raise ConsumptionError("protocol", f"{context}: unexpected response")
    fields = {}
    for chunk in response[len("ok ; "):].split(" ; "):
        if chunk.count("=") != 1 or chunk != chunk.strip():
            raise ConsumptionError("protocol", f"{context}: malformed field")
        name, encoded = chunk.split("=", 1)
        if name not in RESPONSE_WIDTHS or name in fields:
            raise ConsumptionError("protocol", f"{context}: unexpected/duplicate field {name}")
        width = RESPONSE_WIDTHS[name]
        tokens = encoded.split(" ")
        if not tokens or any(len(token) != width or not _HEX.fullmatch(token) for token in tokens):
            raise ConsumptionError("protocol", f"{context}: invalid {name} encoding")
        fields[name] = tuple(int(token, 16) for token in tokens)
    if set(fields) != set(RESPONSE_WIDTHS):
        raise ConsumptionError("protocol", f"{context}: incomplete response")
    return fields


def compare(fields, expected):
    records, total = {}, 0
    for name, digits in RESPONSE_WIDTHS.items():
        want, got = expected[name], fields.get(name)
        if got is None or len(got) != len(want):
            raise ConsumptionError("mismatch", f"{name}: length mismatch")
        for index, (left, right) in enumerate(zip(want, got)):
            if left != right:
                raise ConsumptionError("mismatch", f"{name}[{index}]: {left:#x} != {right:#x}")
        width = digits // 2
        records[name] = {"elements": len(want),
                         "expected_sha256": hashlib.sha256(_codes_bytes(want, width)).hexdigest(),
                         "actual_sha256": hashlib.sha256(_codes_bytes(got, width)).hexdigest(),
                         "pass": True}
        total += len(want)
    if fields["output_bf16"] != fields["trace_output_bf16"]:
        raise ConsumptionError("mismatch", "production ordinary and trace outputs differ")
    return total, records


def _stat(path):
    info = Path(path).stat()
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns,
            "ino": info.st_ino, "dev": info.st_dev}


def _file_identity(path):
    path = Path(path).absolute()
    return {"path": str(path), **_stat(path), "sha256": bounded._file_sha256(path)}


def _header_identity(path):
    path = Path(path).absolute()
    info = _stat(path)
    with path.open("rb") as source:
        prefix = source.read(8)
        if len(prefix) != 8:
            raise ConsumptionError("identity", f"short shard header: {path}")
        length = int.from_bytes(prefix, "little")
        if length > inv.MAX_HEADER_BYTES or 8 + length > info["size"]:
            raise ConsumptionError("identity", f"invalid shard header extent: {path}")
        header = prefix + source.read(length)
    if len(header) != 8 + length:
        raise ConsumptionError("identity", f"short shard header: {path}")
    return {"path": str(path), "header_length": length,
            "header_sha256": hashlib.sha256(header).hexdigest(), "stat": info}


def _controlled_source_relatives():
    """All tracked source/build files plus the three allowed untracked P0041 files."""
    try:
        tracked = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others",
             "--exclude-standard"], check=True, capture_output=True,
            timeout=30).stdout.split(b"\0")
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConsumptionError("io", f"cannot enumerate tracked source files: {exc}") from None
    relatives = {
        os.fsdecode(value) for value in tracked if value and (
            os.fsdecode(value) in ("CMakeLists.txt", "VERSION")
            or os.fsdecode(value).startswith(_SOURCE_ROOTS)
            and (os.fsdecode(value).endswith(_SOURCE_SUFFIXES)
                 or Path(os.fsdecode(value)).name == "CMakeLists.txt")
        )
    }
    relatives.update({
        "tools/ckpt_sparse_attention.py",
        "tests/tools/test_ckpt_sparse_attention.py",
        "tests/attn/sparse_attention_ckpt_exec.cpp",
    })
    return tuple(sorted(relatives))


def _source_records(root=ROOT, relatives=None):
    root = Path(root).resolve()
    records = []
    for relative in (_controlled_source_relatives() if relatives is None else tuple(relatives)):
        path = root / relative
        if not path.is_file():
            raise ConsumptionError("io", f"controlled source missing: {relative}")
        records.append({"relative": relative, **_file_identity(path)})
    return records


def _checkpoint_metadata_identity(root, reference):
    root = Path(root).absolute()
    configs = [_file_identity(root / relative) for relative in inv.CONFIG_FILES]
    reference_root = Path(reference).absolute()
    reference_configs = [_file_identity(reference_root / relative)
                         for relative in inv.CONFIG_FILES]
    index_path = root / inv.INDEX_NAME
    index_identity = _file_identity(index_path)
    try:
        with index_path.open(encoding="utf-8") as source:
            index = json.load(source, object_pairs_hook=inv._reject_duplicates,
                              parse_constant=inv._reject_constant)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ConsumptionError("identity", "checkpoint index weight_map is not an object")
        shard_names = set()
        for name in weight_map.values():
            if (not isinstance(name, str) or not name or Path(name).name != name
                    or name in (".", "..")):
                raise ConsumptionError("identity", "checkpoint index has an unsafe shard name")
            shard_names.add(name)
    except ConsumptionError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError, inv.CheckError) as exc:
        raise ConsumptionError("identity", f"cannot fingerprint checkpoint index metadata: {exc}") from None
    raw = _raw_binding_root(root)
    shards = [_header_identity(root / name) for name in sorted(shard_names)]
    return {"root": str(root), "revision": root.resolve().name,
            "index": index_identity, "configs": configs,
            "reference": {"root": str(reference_root), "configs": reference_configs},
            "raw_binding": {"name": raw.name, "path": raw.path, "offset": raw.offset,
                            "length": raw.length, "dtype": raw.dtype,
                            "shape": list(raw.shape)},
            "shards": shards}


def _checkpoint_identity(snapshot, descriptor, reference):
    identity = _checkpoint_metadata_identity(snapshot.root, reference)
    raw = identity["raw_binding"]
    if (descriptor.name != raw["name"] or descriptor.path != raw["path"]
            or descriptor.offset != raw["offset"] or descriptor.length != raw["length"]
            or descriptor.dtype != raw["dtype"] or list(descriptor.shape) != raw["shape"]):
        raise ConsumptionError("identity", "selected descriptor differs from identity raw binding")
    return identity


def _preinspection_identity(checkpoint, executables, reference):
    return {"git": bounded._source_identity(), "sources": _source_records(),
            "binaries": [_file_identity(executable) for executable in executables],
            "checkpoint": _checkpoint_metadata_identity(checkpoint, reference)}


def _identity(snapshot, descriptor, executables, reference):
    return {"git": bounded._source_identity(), "sources": _source_records(),
            "binaries": [_file_identity(executable) for executable in executables],
            "checkpoint": _checkpoint_identity(snapshot, descriptor, reference)}


def _failure_report(report, error, stage):
    result = dict(report)
    result.update({"pass": False, "failure": {"code": error.code,
                                               "detail": error.detail, "stage": stage}})
    if isinstance(error, EvidenceError) and error.report:
        process = error.report.get("process")
        if process is not None and process not in result.setdefault("processes", []):
            result["processes"].append(process)
    return result


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE, *, shape=MODEL_SHAPE,
        test_shape=False, require_clean=True):
    report = {"plan": "P0041", "pass": False, "processes": [], "executors": [],
              "environment_contract": "ENV-A",
              "environment": {"platform": platform.platform(), "machine": platform.machine(),
                              "python": platform.python_version(), "byteorder": sys.byteorder}}
    stage = "arguments"
    try:
        if isinstance(executables, (str, os.PathLike)):
            executables = [executables]
        executables = [Path(executable).absolute() for executable in executables]
        if not executables:
            raise ConsumptionError("argument", "at least one --exe is required")
        if any(not executable.is_file() for executable in executables):
            raise ConsumptionError("io", "executor is not a file")
        stage = "identity_initial"
        initial = _preinspection_identity(checkpoint, executables, reference)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        if require_clean and initial["git"]["dirty"]:
            raise ConsumptionError("dirty", "formal real-checkpoint evidence requires a clean checkout")

        stage = "checkpoint_inspection"
        snapshot = bounded.inspect_checkpoint(checkpoint, reference)
        descriptor = tensor_descriptor(snapshot, shape)
        binding = verify_descriptor(snapshot, descriptor, shape)
        report.update({"checkpoint": str(snapshot.root), "revision": snapshot.revision,
                       "shape": {"heads": shape[0], "head_dim": shape[1],
                                 "row_limit": shape[2], "slot_limit": shape[3]},
                       "binding": binding})
        stage = "identity_start"
        start = _identity(snapshot, descriptor, executables, reference)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding metadata changed "
                            "during checkpoint inspection")
        if require_clean and start["git"]["dirty"]:
            raise ConsumptionError("dirty", "formal evidence start snapshot is dirty")
        report["evidence_window"]["start"] = start

        stage = "sink_read"
        sink, payload = read_sink(descriptor)
        q, kv, rows, indices = artificial_case(shape)
        report.update({"sink": payload, "input_recipe": INPUT_RECIPE,
                       "inputs": {"q": {"elements": len(q), **_fingerprint(_codes_bytes(q, 2))},
                                  "kv": {"rows": rows, "elements": len(kv),
                                         **_fingerprint(_codes_bytes(kv, 2))},
                                  "indices": {"elements": len(indices),
                                              "values": list(indices),
                                              **_fingerprint(_codes_bytes(
                                                  [(value + (1 << 32)) % (1 << 32)
                                                   for value in indices], 4))}},
                       "sources": start["sources"], "binaries": start["binaries"]})

        stage = "oracle"
        expected = oracle(q, kv, rows, indices, sink, shape)
        report["oracle"] = {"source": "repository ref/sparse_attention.py",
                            "ordinary_calls": 1, "trace_calls": 1,
                            "external_oracle_selectable": False}
        request = build_request(descriptor, q, kv, rows, indices, shape, test_shape)
        total = 0
        for executable in executables:
            record = {"path": str(executable), "sha256": bounded._file_sha256(executable),
                      "pass": False}
            report["executors"].append(record)
            stage = f"execute:{executable}"
            try:
                response, process = _execute(executable, request, f"run {executable}")
            except EvidenceError as exc:
                if exc.report and "process" in exc.report:
                    report["processes"].append(exc.report["process"])
                    record["process"] = exc.report["process"]
                raise
            record["process"] = process
            report["processes"].append(process)
            stage = f"protocol:{executable}"
            try:
                fields = parse_response(response, str(executable))
            except ConsumptionError as exc:
                raise EvidenceError(exc.code, exc.detail, {"process": process}) from None
            stage = f"compare:{executable}"
            try:
                comparisons, stages = compare(fields, expected)
            except ConsumptionError as exc:
                raise EvidenceError(exc.code, exc.detail, {"process": process}) from None
            total += comparisons
            record.update({"comparisons": comparisons, "stages": stages, "pass": True})

        stage = "identity_end"
        sink_end, payload_end = read_sink(descriptor)
        if sink_end != sink or payload_end != payload:
            raise ConsumptionError("identity", "sink payload changed during verification")
        end = _identity(snapshot, descriptor, executables, reference)
        report["evidence_window"]["end"] = end
        if require_clean and end["git"]["dirty"]:
            raise ConsumptionError("dirty", "formal evidence end snapshot is dirty")
        if start != end:
            raise ConsumptionError("identity", "source, executor, or checkpoint identity drifted")
        command = [sys.executable, str(Path(__file__).resolve()), str(snapshot.root)]
        for executable in executables:
            command += ["--exe", str(executable)]
        command += ["--reference", str(Path(reference).absolute())]
        report.update({"pass": True, **start["git"], "comparisons": {"total": total},
                       "command": command,
                       "evidence_class": ("formal_clean" if require_clean else
                                          "dirty_stage_only_not_formal_acceptance")})
        report["evidence_window"]["stable"] = True
        return report
    except ConsumptionError as exc:
        raise EvidenceError(exc.code, exc.detail, _failure_report(report, exc, stage)) from None
    except OSError as exc:
        wrapped = ConsumptionError("io", str(exc))
        raise EvidenceError("io", str(exc), _failure_report(report, wrapped, stage)) from None


def _validate_report_target(checkpoint, target):
    target = Path(target).absolute()
    if os.path.lexists(target):
        raise ConsumptionError("argument", f"report target already exists: {target}")
    if target.resolve().is_relative_to(Path(checkpoint).resolve()):
        raise ConsumptionError("argument", "report target is inside checkpoint")
    return target


def _write_report(target, report):
    with target.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], type=Path, required=True)
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path,
                        help="official read-only config mirror for checkpoint inventory only")
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = _validate_report_target(args.checkpoint, args.json_path)
        report = run(args.checkpoint, args.exe, args.reference, require_clean=True)
        report["command"] += ["--json", str(target)]
        _write_report(target, report)
    except ConsumptionError as exc:
        report = exc.report if isinstance(exc, EvidenceError) and exc.report else {
            "plan": "P0041", "pass": False,
            "failure": {"code": exc.code, "detail": exc.detail, "stage": "main"}}
        report.setdefault("command", [sys.executable, str(Path(__file__).resolve()),
                                      str(args.checkpoint)])
        for executable in args.exe:
            report["command"] += ["--exe", str(Path(executable).absolute())]
        report["command"] += ["--reference", str(Path(args.reference).absolute()),
                              "--json", str(Path(args.json_path).absolute())]
        if target is not None:
            try:
                _write_report(target, report)
            except OSError as write_error:
                print(f"RESULT FAIL {exc}; report write failed: {write_error}", file=sys.stderr)
                return 2
        print(f"RESULT FAIL {exc}", file=sys.stderr)
        return 2 if exc.code in ("argument", "io", "dirty") else 1
    except OSError as exc:
        print(f"RESULT FAIL I/O error: {exc}", file=sys.stderr)
        return 2
    print(f"P0041 checkpoint {report['revision']}: {len(report['executors'])} executor(s); "
          f"{report['comparisons']['total']} comparisons; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
