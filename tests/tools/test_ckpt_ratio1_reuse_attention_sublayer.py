#!/usr/bin/env python3
"""P0066 layer.20 source -> layer.21 Reuse residual sublayer checkpoint gates.

The synthetic 37-tensor snapshot, ``P66SEQ01`` stream, response parser and
expectation live in ``ratio1_reuse_attention_sublayer_ckpt_fixture``.  Truth is
the reviewed source Full runtime followed by the reviewed new Reuse sublayer
core; the tool's binding selector, oracle, parser and report are never truth.

Run after ``df_ratio1_reuse_attention_sublayer_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_ratio1_reuse_attention_sublayer.py --exe <exe>
    python3 tests/tools/test_ckpt_ratio1_reuse_attention_sublayer.py \\
        --exe <debug> --exe <release> --exe <asan> --asan-exe <asan> \\
        --asan-preload <libasan.so> --artifacts <newdir> --json

Every case runs.  Missing material, protocol, identity, executor, sanitizer and
harness faults are non-zero; there is no skip path.  ``--case`` requires every
substring to match a method; duplicate or unmatched filters are argument
failures.
"""

import argparse
import ast
import copy
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT.parent))

import ratio1_reuse_attention_sublayer_ckpt_fixture as fx  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_ratio1_reuse_attention_sublayer.py"
SUPERVISOR = ROOT / "tools" / "_ratio1_reuse_sublayer_supervisor.py"
FIXTURE = SCRIPT.parent / "ratio1_reuse_attention_sublayer_ckpt_fixture.py"
EXEC_SOURCE = ROOT / "tests" / "attn" / "ratio1_reuse_attention_sublayer_ckpt_exec.cpp"
PROGRAM = fx.PROGRAM
MARKER = "P0066_CKPT_RATIO1_REUSE_ATTENTION_SUBLAYER_CASES"
SUMMARY_MARKER = MARKER + "_SUMMARY"
RUN_STEPS = 5

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
ENVS = {}
TOOL_ENVS = {}
ARTIFACTS = None

_DRIVER = r'''
import dataclasses
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, @ROOT@)
request = json.load(sys.stdin)
TOOL_NAME = "tools.ckpt_ratio1_reuse_attention_sublayer"
TOOL_PATH = Path(@ROOT@) / "tools/ckpt_ratio1_reuse_attention_sublayer.py"


def encode(value):
    if isinstance(value, (bytes, bytearray)):
        return value.hex()
    if dataclasses.is_dataclass(value):
        return {field.name: encode(getattr(value, field.name))
                for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(key): encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


class Loader(importlib.abc.Loader):
    def __init__(self, source):
        self.source = source
        self.digest = __import__("hashlib").sha256(source).hexdigest()

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if __import__("hashlib").sha256(
                TOOL_PATH.read_bytes()).hexdigest() != self.digest:
            raise RuntimeError("tool source changed before execution")
        module.__file__ = str(TOOL_PATH)
        exec(compile(self.source, str(TOOL_PATH), "exec",
                     dont_inherit=True), module.__dict__)


def load_tool():
    import tools  # noqa: F401
    source = TOOL_PATH.read_bytes()
    loader = Loader(source)
    spec = importlib.machinery.ModuleSpec(
        TOOL_NAME, loader, origin=str(TOOL_PATH))
    module = importlib.util.module_from_spec(spec)
    sys.modules[TOOL_NAME] = module
    try:
        loader.exec_module(module)
        if __import__("hashlib").sha256(
                TOOL_PATH.read_bytes()).hexdigest() != loader.digest:
            raise RuntimeError("tool source changed during execution")
    except BaseException:
        sys.modules.pop(TOOL_NAME, None)
        raise
    return module


def filtered(function, values):
    signature = inspect.signature(function)
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD
           for parameter in signature.parameters.values()):
        return values
    return {name: value for name, value in values.items()
            if name in signature.parameters}


try:
    tool = load_tool()
    action = request["action"]
    if action == "run":
        events = []
        def collect(phase, detail):
            events.append({"phase": phase, **detail})
        kwargs = filtered(tool.run, request.get("kwargs", {}))
        if request.get("progress"):
            kwargs["progress"] = collect
        report = tool.run(request["checkpoint"], request.get("reference"),
                          request["executables"], **kwargs)
        result = {"pass": bool(report.get("pass")),
                  "keys": sorted(report) if isinstance(report, dict) else [],
                  "report": encode(report)}
        if request.get("progress"):
            result["events"] = encode(events)
    elif action == "source_run":
        calls = {"_source_step": 0, "_reuse_step": 0, "oracle_steps": 0}
        targets = {}
        for name in calls:
            function = getattr(tool, name, None)
            if callable(function):
                targets[function.__code__] = name

        def profiler(frame, event, arg):
            if event == "call":
                name = targets.get(frame.f_code)
                if name is not None:
                    calls[name] += 1

        kwargs = filtered(tool.run, request.get("kwargs", {}))
        if request.get("require_source_evidence"):
            if "source_evidence" not in kwargs:
                raise AssertionError(
                    "run() does not accept source_evidence")
            if "source_evidence_sha256" not in kwargs:
                raise AssertionError(
                    "run() does not accept source_evidence_sha256")
        sys.setprofile(profiler)
        try:
            report = tool.run(request["checkpoint"], request.get("reference"),
                              request["executables"], **kwargs)
        finally:
            sys.setprofile(None)
        result = {"calls": calls,
                  "pass": bool(report.get("pass")),
                  "keys": sorted(report) if isinstance(report, dict) else [],
                  "report": encode(report)}
    elif action == "verify_probe":
        shape = list(request["shape"])
        reference = request.get("reference")
        binding = tool.load_bindings(
            request["checkpoint"], reference, shape=shape)
        _, _, descriptors = tool._selected_snapshot(
            request["checkpoint"], reference, shape)
        digests = tool._payload_digests(binding)
        converted = {}
        for role in ("source", "reuse"):
            path = Path(request["converted_" + role])
            data = path.read_bytes()
            digest = __import__("hashlib").sha256(data).hexdigest()
            codes = tuple(int.from_bytes(data[index:index + 2], "little")
                          for index in range(0, len(data), 2))
            _, widened = tool.base._widen_bf16(codes, "wo_a converted")
            verification = {"sha256": digest, "bytes": len(data),
                            "pass": True}
            converted[role] = tool.attention_tool.ConvertedWoA(
                str(path.absolute()), len(data), digest, codes, widened,
                {"argv": [request.get("executable", "fixture")]}, verification)
        mode = request.get("mode", "checks")
        checks = None
        if mode == "checks":
            checks = {"raw": {}, "converted": {},
                      "counts": {"raw_reads": 0, "raw_decodes": 0,
                                 "converted_reads": 0,
                                 "converted_decodes": 0}}
        converted_paths = {str(converted[role].path) for role in converted}
        counters = {"raw_reads": 0, "raw_decodes": 0,
                    "converted_reads": 0, "converted_widens": 0}
        original = (tool.base._read_interval,
                    tool.attention_tool._payload_codes,
                    tool.base._widen_bf16, Path.read_bytes)

        def spy_read_interval(*args, **kwargs):
            counters["raw_reads"] += 1
            return original[0](*args, **kwargs)

        def spy_payload_codes(*args, **kwargs):
            counters["raw_decodes"] += 1
            return original[1](*args, **kwargs)

        def spy_widen(*args, **kwargs):
            counters["converted_widens"] += 1
            return original[2](*args, **kwargs)

        def spy_read_bytes(self):
            data = original[3](self)
            if str(self) in converted_paths:
                counters["converted_reads"] += 1
            return data

        def raw_check():
            if mode == "checks":
                tool._verify_binding_codes(
                    binding, descriptors, digests, checks=checks)
            else:
                tool._verify_binding_codes(binding, descriptors, digests)

        def converted_check():
            for role in ("source", "reuse"):
                if mode == "checks":
                    tool._verify_converted_codes(
                        converted[role], binding, checks=checks)
                else:
                    tool._verify_converted_codes(
                        converted[role], binding, shape, checks=None)

        def step(function):
            before = dict(counters)
            try:
                function()
                outcome = {"ok": True}
            except BaseException as error:
                outcome = {"ok": False,
                           "error": {"type": type(error).__name__,
                                     "code": getattr(error, "code", None),
                                     "detail": str(error)}}
            after = dict(counters)
            outcome["spy"] = {key: after[key] - before[key] for key in counters}
            return outcome

        tool.base._read_interval = spy_read_interval
        tool.attention_tool._payload_codes = spy_payload_codes
        tool.base._widen_bf16 = spy_widen
        Path.read_bytes = spy_read_bytes
        try:
            steps = [step(raw_check), step(converted_check),
                     step(raw_check), step(converted_check)]
            mutated = None
            mutation = request.get("mutation")
            if mutation:
                tensor_name = request.get("tensor") or tool.TENSOR_ORDER[0]
                if mutation == "raw-bytes":
                    tensor = binding.tensors[tensor_name]
                    with open(tensor.path, "r+b") as stream:
                        stream.seek(tensor.offset)
                        byte = stream.read(1)
                        stream.seek(tensor.offset)
                        stream.write(bytes([byte[0] ^ 1]))
                elif mutation == "raw-object":
                    binding.tensors[tensor_name] = dataclasses.replace(
                        binding.tensors[tensor_name])
                elif mutation == "raw-codes":
                    object.__setattr__(
                        binding.tensors[tensor_name], "codes",
                        tuple(item for item in
                              binding.tensors[tensor_name].codes))
                elif mutation == "converted-bytes":
                    path = Path(converted["source"].path)
                    data = bytearray(path.read_bytes())
                    data[0] ^= 1
                    path.write_bytes(bytes(data))
                elif mutation == "converted-object":
                    item = converted["source"]
                    converted["source"] = tool.attention_tool.ConvertedWoA(
                        item.path, item.size, item.sha256, item.codes,
                        item.widened_sha256, item.process, item.verification)
                elif mutation == "converted-codes":
                    converted["source"].codes = tuple(
                        item for item in converted["source"].codes)
                elif mutation == "converted-verification":
                    converted["source"].verification = dict(
                        converted["source"].verification)
                elif mutation == "converted-size":
                    converted["source"].size += 2
                else:
                    raise AssertionError("unknown mutation " + str(mutation))
                target = raw_check if mutation.startswith("raw") else converted_check
                mutated = step(target)
        finally:
            (tool.base._read_interval, tool.attention_tool._payload_codes,
             tool.base._widen_bf16, Path.read_bytes) = original
        result = {
            "mode": mode, "steps": steps, "mutation": mutated,
            "counts": None if checks is None else dict(checks["counts"]),
            "raw_cache": 0 if checks is None else len(checks["raw"]),
            "converted_cache": 0 if checks is None else len(checks["converted"]),
            "spy_total": dict(counters)}
    elif action == "phase_probe":
        original = tool.ConsumptionError("identity", "original")
        caught = None

        def failing(phase, **detail):
            if detail.get("event") == "error":
                raise OSError("observer failed")

        try:
            with tool._Phase(failing, "phase-probe"):
                raise original
        except BaseException as error:
            caught = error

        def raising(phase, **detail):
            raise OSError("observer failed")

        observer = None
        try:
            with tool._Phase(raising, "phase-probe"):
                pass
        except BaseException as error:
            observer = type(error).__name__
        result = {"original": caught is original,
                  "code": getattr(caught, "code", None),
                  "observer_error": observer}
    elif action == "load_bindings":
        binding = tool.load_bindings(
            request["checkpoint"], request.get("reference"),
            shape=list(request["shape"]))
        result = {"root": str(binding.root),
                  "revision": getattr(binding, "revision", None),
                  "tensors": {
                      name: {"name": tensor.name,
                             "path": str(tensor.path),
                             "offset": tensor.offset,
                             "length": tensor.length,
                             "dtype": tensor.dtype,
                             "shape": list(tensor.shape),
                             "sha256": tensor.payload_sha256}
                      for name, tensor in binding.tensors.items()}}
    elif action == "sample":
        names = [name for name in (
            "sample", "run_sample", "sample_window", "sample_once")
            if callable(getattr(tool, name, None))]
        if not names:
            raise AssertionError("tool exposes no sampling supervisor")
        function = getattr(tool, names[0])
        kwargs = filtered(function, request.get("kwargs", {}))
        result = {"name": names[0], "result": encode(
            function(**kwargs))}
    elif action == "publication_guard":
        import contextlib
        import io
        final = Path(request["report"])
        candidate = request["candidate"]
        def fake_worker(command, timeout_seconds=None, **kwargs):
            pending = Path(command[-1])
            with pending.open("x") as stream:
                json.dump(candidate, stream)
            return {"stdout": "", "stderr": "",
                    "returncode": request["worker_returncode"],
                    "timed_out": False, "leaked_children": False,
                    "cleanup": None, "group_gone": True,
                    "elapsed_seconds": 0.0, "phase_timeline": [],
                    "last_phase": "fake-worker", "signal": None}
        original = tool._SUPERVISOR.run_supervised
        tool._SUPERVISOR.run_supervised = fake_worker
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                code = tool._supervised_entry([
                    "--checkpoint", request["checkpoint"], "--exe", "/bin/true",
                    "--report", str(final)])
        finally:
            tool._SUPERVISOR.run_supervised = original
        result = {"returncode": code, "report": json.loads(final.read_text())}
    elif action == "introspect":
        result = {"module": TOOL_NAME,
                  "callables": sorted(name for name in dir(tool)
                                      if callable(getattr(tool, name))
                                      and not name.startswith("_"))}
    else:
        raise AssertionError("unknown action " + action)
    print(json.dumps({"ok": True, "result": result}))
except BaseException as error:
    print(json.dumps({"ok": False, "error_type": type(error).__name__,
                      "code": getattr(error, "code", None),
                      "detail": str(error),
                      "report": encode(getattr(error, "report", None))}))
    sys.exit(2)
'''.replace("@ROOT@", repr(str(ROOT)))


class ToolFailure(Exception):
    def __init__(self, result):
        self.code = result.get("code")
        self.kind = result.get("error_type")
        self.detail = result.get("detail", "")
        self.report = result.get("report")
        super().__init__(f"{self.kind}({self.code}): {self.detail}")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def probe(action, timeout=1800, **payload):
    return fx.process([sys.executable, "-c", _DRIVER],
                      payload=json.dumps({"action": action, **payload}),
                      timeout=timeout)


def tool_call(action, timeout=1800, **payload):
    completed = probe(action, timeout=timeout, **payload)
    if completed["timed_out"]:
        raise AssertionError(f"tool action {action} timed out")
    if completed["returncode"] != 0:
        try:
            result = json.loads(completed["stdout"])
        except (TypeError, ValueError):
            raise AssertionError(
                f"tool action {action} exited {completed['returncode']}: "
                f"{completed['stderr']!r}") from None
        raise ToolFailure(result)
    try:
        result = json.loads(completed["stdout"])
    except (TypeError, ValueError):
        raise AssertionError(
            f"tool action {action}: non-JSON stdout {completed['stdout']!r}")
    if not result.get("ok"):
        raise ToolFailure(result)
    return result["result"]


def run_kwargs(shape, steps=RUN_STEPS, artifacts=None, executor_env=None,
               source_evidence=None, source_evidence_sha256=None):
    values = {"steps": steps, "stage": "worktree", "shape": list(shape),
              "test_shape": True,
              "asan_exes": [str(path) for path in ASAN_EXES],
              "asan_preload": (None if ASAN_PRELOAD is None
                               else str(ASAN_PRELOAD))}
    if artifacts is not None:
        values["artifacts"] = str(artifacts)
    if executor_env:
        values["executor_env"] = executor_env
    if source_evidence is not None:
        values["source_evidence"] = source_evidence
    if source_evidence_sha256 is not None:
        values["source_evidence_sha256"] = source_evidence_sha256
    return values


class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []
        self.subtest_status = {}
        self.subtest_failures = []
        self._started = None

    def startTest(self, test):
        self._started = time.perf_counter()
        super().startTest(test)

    def stopTest(self, test):
        elapsed = 0.0 if self._started is None else time.perf_counter() - self._started
        self.records.append((test.id(), elapsed))
        super().stopTest(test)

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            self.subtest_status[test.id()] = (
                "error" if issubclass(err[0], Exception)
                and not issubclass(err[0], AssertionError) else "fail")
            self.subtest_failures.append({
                "test": test.id(), "subtest": str(subtest),
                "error": self._exc_info_to_string(err, test)})


_SHARED_TEMP = tempfile.TemporaryDirectory(prefix="p0066-ckpt-sublayer-")
_SHARED_WITNESSES = {}


_SHARED_TEMP = tempfile.TemporaryDirectory(prefix="p0066-ckpt-sublayer-")
_SHARED_WITNESSES = {}


def _shared_witness(shape, hc_dtypes):
    key = (tuple(shape),
           None if hc_dtypes is None else tuple(sorted(hc_dtypes.items())))
    if key in _SHARED_WITNESSES:
        return _SHARED_WITNESSES[key]
    suffix = "f32" if hc_dtypes is None else "bf16"
    root = Path(_SHARED_TEMP.name) / f"shape-{shape[3]}-{suffix}" / "valid"
    checkpoint, reference, truth = fx.build_checkpoint(
        root, shape=shape, hc_dtypes=hc_dtypes)
    rows = fx.input_rows(RUN_STEPS, shape)
    witness = {
        "shape": shape, "checkpoint": checkpoint,
        "reference": reference, "truth": truth, "rows": rows,
        "hc_dtypes": hc_dtypes,
        "inputs": fx.write_inputs(root.parent / "inputs.bin", rows, shape),
        "converted_source": fx.write_converted_wo_a(
            root.parent / "source-wo-a.bf16", truth, shape, "source"),
        "converted_reuse": fx.write_converted_wo_a(
            root.parent / "reuse-wo-a.bf16", truth, shape, "reuse"),
        "descriptors": {}, "expected": None,
    }
    for trace in (0, 1):
        path = root.parent / f"run-trace{trace}.descriptor"
        witness["descriptors"][trace] = fx.write_descriptor(
            path, fx.build_descriptor(truth, shape, RUN_STEPS, trace))
    _SHARED_WITNESSES[key] = witness
    return witness


SOURCE_EVIDENCE_ORDER = fx.STATE_FIELDS + fx.FORMAL_FIELDS
SOURCE_EVIDENCE_META = ("position", "next", "rows", "selected_rows", "blocks",
                        "pool_blocks", "pool_position", "pool_visible")
SOURCE_EVIDENCE_PLAN = "P0061"


def _canonical_sha256(value):
    payload = {key: item for key, item in value.items()
               if key != "evidence_sha256"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _hex_values(values, width):
    return [format(int(value), f"0{width * 2}x") for value in values]


def _source_record(position, full_output, shape):
    """Only the reviewed Full surface; Reuse fields are never back-filled."""
    state = full_output.state
    attention = full_output.attention
    selection = attention.selection
    pool = selection.pool
    counts = fx.field_count(shape, position)
    geo = fx.geometry(position)
    record = {
        "position": position,
        "next": state.next_position,
        "rows": counts["rows"],
        "selected_rows": geo["selected_rows"],
        "blocks": geo["blocks"],
        "pool_blocks": counts["pool_blocks"],
        "pool_position": pool.position,
        "pool_visible": pool.visible_rows,
        "main_packed": tuple(state.main_packed),
        "main_scales": tuple(state.main_scales),
        "index_packed": tuple(state.index_packed),
        "index_scales": tuple(state.index_scales),
        "swa_bf16": tuple(state.swa_bf16),
        "hidden_bf16": tuple(attention.hidden_bf16),
        "current_kv_bf16": tuple(attention.current_kv_bf16),
        "selected": tuple(value & 0xFFFFFFFF
                          for value in selection.selected),
        "candidate_blocks": tuple(value & 0xFFFFFFFF for value in pool.blocks),
    }
    return record


def _serialized_source_record(record):
    payload = {name: record[name] for name in SOURCE_EVIDENCE_META}
    for name in SOURCE_EVIDENCE_ORDER:
        payload[name] = _hex_values(record[name], fx.FIELD_WIDTH[name])
    return payload


def _source_binding(truth, shape):
    _ = fx._shape(shape)
    tensors = {}
    for name in fx.SOURCE_ORDER:
        item = truth[name]
        dtype = item["dtype"]
        entry = {
            "name": name, "layer": fx.SOURCE_LAYER,
            "dtype": dtype, "offset": item["offset"],
            "length": item["length"], "shape": list(item["shape"]),
            "elements": fx._product(item["shape"]),
            "path": str(item["shard"]),
            "payload": {"sha256": fx._sha(item["payload"]),
                        "storage": dtype},
        }
        if dtype == "BF16":
            codes = tuple(int.from_bytes(item["payload"][index:index + 2],
                                         "little")
                          for index in range(0, len(item["payload"]), 2))
            widened = b"".join((code << 16).to_bytes(4, "little")
                               for code in codes)
            entry["widening"] = {
                "fp32_sha256": hashlib.sha256(widened).hexdigest(),
                "pass": True,
                "element_rule": "BF16 code << 16, verified exact round trip",
            }
        tensors[fx.SHORT[name]] = entry
    return {"revision": "p0066-synthetic", "layer": fx.SOURCE_LAYER,
            "tensors": tensors}


def _source_inputs(rows, shape):
    _ = fx._shape(shape)
    result = []
    for row in rows:
        codes = tuple(int(value) for value in row["source_bf16"])
        data = b"".join(value.to_bytes(2, "little") for value in codes)
        result.append({"position": row["position"],
                       "elements": len(codes),
                       "sha256": hashlib.sha256(data).hexdigest(),
                       "codes": [format(value, "04x") for value in codes]})
    return result


def _fixture_source_conversion(truth, shape):
    """Independently dequantize the source ``wo_a`` and hash the result."""
    dim, _, heads, head_dim, groups, o_rank, _, _ = fx._shape(shape)
    rows = groups * o_rank
    cols = heads * head_dim // groups
    block = 32
    scale_cols = cols // block
    weight = tuple(truth[fx.WOA]["payload"])
    scale = tuple(truth[fx.WOA_SCALE]["payload"])
    converted = fx.convert_wo_a_bytes(truth, shape, "source")
    digest = hashlib.sha256()
    comparisons = 0
    for row in range(0, rows, block):
        weight_block = weight[row * cols:(row + block) * cols]
        scale_block = scale[(row // block) * scale_cols:
                            (row // block + 1) * scale_cols]
        expected = fx.ref_dequant.dequantize_fp8_weights(
            fx.ref_dequant.Tensor(weight_block, (block, cols)),
            fx.ref_dequant.Tensor(scale_block, (1, scale_cols)),
            output="bf16").data
        actual = converted[2 * row * cols:2 * (row + block) * cols]
        if len(actual) != 2 * len(expected):
            raise AssertionError("source conversion band length differs")
        for index, value in enumerate(expected):
            offset = 2 * index
            got = actual[offset] | (actual[offset + 1] << 8)
            if got != value:
                raise AssertionError(
                    f"source conversion row={row + index // cols} "
                    f"col={index % cols}: {value:#06x} != {got:#06x}")
        comparisons += len(expected)
        digest.update(actual)
    verification = {
        "role": "source", "weight": fx.WOA, "scale": fx.WOA_SCALE,
        "elements": comparisons, "bytes": len(converted),
        "sha256": digest.hexdigest(), "pass": True,
        "reference": "ref/dequant.py::dequantize_fp8_weights(output='bf16')",
        "bands": rows // block, "block": block,
    }
    widened = b"".join((code << 16).to_bytes(4, "little")
                       for code in (converted[index] |
                                    (converted[index + 1] << 8)
                                    for index in range(0, len(converted), 2)))
    raw = {
        "weight": {"name": fx.WOA,
                   "path": str(truth[fx.WOA]["shard"]),
                   "offset": truth[fx.WOA]["offset"],
                   "length": truth[fx.WOA]["length"],
                   "payload_sha256": fx._sha(truth[fx.WOA]["payload"])},
        "scale": {"name": fx.WOA_SCALE,
                  "path": str(truth[fx.WOA_SCALE]["shard"]),
                  "offset": truth[fx.WOA_SCALE]["offset"],
                  "length": truth[fx.WOA_SCALE]["length"],
                  "payload_sha256": fx._sha(truth[fx.WOA_SCALE]["payload"])},
    }
    return converted, {
        "role": "source", "raw": raw,
        "converted": {"bytes": len(converted),
                      "sha256": hashlib.sha256(converted).hexdigest(),
                      "widened_sha256": hashlib.sha256(widened).hexdigest()},
        "verification": verification, "all_finite": True,
    }


def _source_fingerprints():
    paths = sorted(p for p in (ROOT / "ref").rglob("*.py") if p.is_file())
    paths += sorted(p for p in (ROOT / "tools").rglob("*.py") if p.is_file())
    result = []
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        if relative == "tools/_ratio1_reuse_sublayer_source.py":
            # The verifier is loaded by the tool that consumes this report;
            # fingerprinting itself would make every concurrent edit fatal.
            continue
        digest = _sha(path.read_bytes())
        result.append({"relative": relative,
                       "sha256": digest, "loaded_sha256": digest,
                       "bytes": path.stat().st_size})
    return result


def synthetic_source_evidence(witness, steps=RUN_STEPS):
    """Build one self-describing P0061-compatible Full source report.

    The truth is the fixture's reviewed source parameters and the accepted Full
    runtime ``_evaluate`` from its canonical empty state.  Neither the tool's
    ``_source_step``, loader, parser nor oracle contributes any value.
    """
    if steps != RUN_STEPS:
        raise AssertionError("synthetic source evidence fixes five steps")
    truth = witness["truth"]
    shape = tuple(witness["shape"])
    rows = tuple(witness["rows"])[:steps]
    if len(rows) != steps:
        raise AssertionError("synthetic source rows differ from steps")
    parameters = fx.source_params(truth, shape)
    state = fx.full_empty_state()
    records = []
    for position, row in enumerate(rows):
        output = fx.full_fixture.ref_full_runtime._evaluate(
            tuple(row["source_bf16"]), position, state, parameters,
            shape=shape, observe=False)
        state = output.state
        records.append(_serialized_source_record(
            _source_record(position, output, shape)))
    _, conversion = _fixture_source_conversion(truth, shape)
    sources = _source_fingerprints()
    revision = Path(witness["checkpoint"]).name
    if len(revision) != 40 or any(character not in "0123456789abcdef"
                                  for character in revision):
        raise AssertionError("source evidence needs a 40-hex revision")
    evidence = {
        "plan": SOURCE_EVIDENCE_PLAN,
        "kind": "ratio1_full_source_records",
        "layer": fx.SOURCE_LAYER,
        "revision": revision,
        "checkpoint": str(witness["checkpoint"]),
        "pass": True,
        "synthetic": True,
        "test_shape": True,
        "stage": "worktree",
        "requested_stage": "worktree",
        "formal_clean": False,
        "dirty": True,
        "evidence_class": "synthetic_nonformal",
        "shape": list(shape),
        "steps": steps,
        "source_layer": fx.SOURCE_LAYER,
        "binding": _source_binding(truth, shape)["tensors"],
        "inputs": _source_inputs(rows, shape),
        "conversion": conversion,
        "oracle": {"steps": steps, "records": records},
        "evidence_window": {"stable": False,
                            "start": {"sources": sources},
                            "end": {"sources": sources}},
    }
    evidence["evidence_sha256"] = _canonical_sha256(evidence)
    return evidence


def rehash_source_evidence(evidence):
    payload = copy.deepcopy(evidence)
    payload.pop("evidence_sha256", None)
    payload["evidence_sha256"] = _canonical_sha256(payload)
    return payload


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = _SHARED_TEMP
        cls.root = Path(cls.temp.name)
        cls.cases = {}
        for shape in fx.SMALL_SHAPES:
            cls.cases[shape] = _shared_witness(shape, None)
        cls.bf16 = _shared_witness(
            fx.SHAPE,
            {"hc_fn": "BF16", "hc_scale": "BF16",
             "hc_base": "BF16", "attn_norm": "BF16"})

    @classmethod
    def tearDownClass(cls):
        pass

    def witness(self, shape=None, hc="f32"):
        if hc == "bf16":
            return type(self).bf16
        return type(self).cases[fx.SHAPE if shape is None else shape]

    def expected(self, witness):
        if witness["expected"] is None:
            witness["expected"] = fx.reference_steps(
                witness["rows"], witness["truth"], witness["shape"])
        return witness["expected"]

    def source_evidence(self, witness):
        if witness.get("source_evidence") is None:
            witness["source_evidence"] = synthetic_source_evidence(witness)
        return copy.deepcopy(witness["source_evidence"])

    def source_witness(self, witness):
        """Relocate the synthetic checkpoint under its 40-hex source revision."""
        if witness.get("source_witness") is not None:
            return witness["source_witness"]
        revision = hashlib.sha256(
            (str(witness["checkpoint"]) + "|" + repr(tuple(witness["shape"])))
            .encode("utf-8")).hexdigest()[:40]
        target = type(self).root / "source-checkpoints" / revision
        if not target.is_dir():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(witness["checkpoint"], target)
        truth = {}
        for name, item in witness["truth"].items():
            relocated = dict(item)
            if "shard" in relocated:
                relative = Path(relocated["shard"]).relative_to(
                    witness["checkpoint"])
                relocated["shard"] = target / relative
            truth[name] = relocated
        clone = dict(witness)
        clone.update(checkpoint=target, truth=truth, expected=None,
                     source_evidence=None, source_witness=None)
        witness["source_witness"] = clone
        return clone

    def materialize_source_evidence(self, evidence):
        data = json.dumps(evidence, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
        digest = _sha(data)
        directory = type(self).root / "source-evidence"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{digest}.json"
        if not path.exists():
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                                 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(data)
        self.assertEqual(_sha(path.read_bytes()), digest)
        return str(path), digest

    def source_call(self, witness, evidence=None, sha256=None, steps=RUN_STEPS,
                    kwargs=None, timeout=1800):
        if isinstance(evidence, dict):
            evidence, digest = self.materialize_source_evidence(evidence)
            if sha256 is None:
                sha256 = digest
        values = run_kwargs(witness["shape"], steps,
                            source_evidence=evidence,
                            source_evidence_sha256=sha256)
        if kwargs:
            values.update(kwargs)
        payload = dict(checkpoint=str(witness["checkpoint"]),
                       reference=str(witness["reference"]),
                       executables=[str(EXES[0])], kwargs=values,
                       require_source_evidence=evidence is not None)
        result = tool_call("source_run", timeout=timeout, **payload)
        result["_source_evidence_sha256"] = sha256
        return result

    @staticmethod
    def decode_source_record(record):
        decoded = dict(record)
        for name in SOURCE_EVIDENCE_ORDER:
            decoded[name] = tuple(int(value, 16)
                                  for value in record[name])
        return decoded

    def assert_source_records(self, records, witness, position=None, steps=None):
        expected = self.expected(witness)
        if position is not None:
            expected = [expected[position]]
        if steps is not None:
            expected = expected[:steps]
        self.assertEqual(len(records), len(expected))
        for got, want in zip(records, expected):
            for name in SOURCE_EVIDENCE_META[1:]:
                if name in want:
                    self.assertEqual(int(got[name]), want[name])
                else:
                    self.assertGreater(int(got[name]), 0)
            for name in SOURCE_EVIDENCE_ORDER:
                self.assertEqual(
                    tuple(int(value, 16) for value in got[name]),
                    want[name], f"step {want['position']}.{name}")

    def assert_evidence_records(self, evidence, witness):
        records = [self.decode_source_record(record)
                   for record in evidence["oracle"]["records"]]
        expected = self.expected(witness)
        self.assertEqual(len(records), len(expected))
        for got, want in zip(records, expected):
            for name in SOURCE_EVIDENCE_META:
                if name == "position":
                    self.assertEqual(got[name], want[name])
                elif name in want:
                    self.assertEqual(got[name], want[name])
                else:
                    self.assertIs(type(got[name]), int)
            for name in SOURCE_EVIDENCE_ORDER:
                self.assertEqual(got[name], want[name],
                                 f"step {want['position']}.{name}")

    def assert_inherited(self, result, evidence, witness, steps=RUN_STEPS):
        self.assertTrue(result.get("pass"), result.get("report"))
        report = result["report"]
        oracle = report["oracle"]
        expected_sha = result["_source_evidence_sha256"]
        self.assertEqual(oracle["source_evaluation"], "inherited")
        self.assertEqual(oracle["source_runtime_calls"], 0)
        self.assertEqual(oracle["reuse_runtime_calls"], steps)
        self.assertEqual(oracle["steps"], steps)
        inheritance = report["source_inheritance"]
        self.assertEqual(inheritance["sha256"], expected_sha)
        self.assertIs(inheritance["synthetic"], True)
        self.assertEqual(inheritance["records"],
                         len(evidence["oracle"]["records"]))
        self.assertEqual(inheritance["source_rows"], steps)
        self.assertEqual(inheritance["input_rows_compared"], steps)
        self.assertEqual(result["calls"]["_source_step"], 0)
        self.assertEqual(result["calls"]["_reuse_step"], steps)
        self.assertEqual(result["calls"]["oracle_steps"], 1)
        self.assert_source_records(oracle["records"], witness, steps=steps)
        return report

    def run_tool(self, witness, executable=None, steps=RUN_STEPS,
                 artifacts=None, executables=None):
        paths = ([str(EXES[0])] if executables is None else
                 [str(item) for item in executables])
        if executable is not None:
            paths = [str(executable)]
        payload = dict(
            checkpoint=str(witness["checkpoint"]),
            reference=str(witness["reference"]),
            executables=paths,
            kwargs=run_kwargs(witness["shape"], steps, artifacts,
                              TOOL_ENVS))
        try:
            result = tool_call("run", **payload)
        except ToolFailure as error:
            self.fail(str(error))
        self.assertTrue(result.get("pass"), result)
        return result.get("report")

    def invoke(self, witness, executable=None, trace=0, descriptor=None,
               inputs=None, converted_source=None, converted_reuse=None,
               args=None):
        executable = Path(EXES[0] if executable is None else executable)
        environment = dict(ENVS.get(str(executable.absolute()), {}))
        command = ["run",
                   "--descriptor", str(descriptor or
                                       witness["descriptors"][trace]["path"]),
                   "--inputs", str(inputs or witness["inputs"]["path"]),
                   "--converted-source-wo-a",
                   str(converted_source or witness["converted_source"]["path"]),
                   "--converted-reuse-wo-a",
                   str(converted_reuse or witness["converted_reuse"]["path"]),
                   "--trace", str(trace)]
        return fx.process([executable, *(command if args is None else args)],
                          payload=None, timeout=1800, env=environment)

    def assert_ok(self, completed, witness, trace, shape=None):
        self.assertEqual(completed["returncode"], 0, completed["stderr"])
        self.assertEqual(completed["stderr"], b"")
        parsed = fx.parse_response(
            completed["stdout"].decode("utf-8"), RUN_STEPS, trace,
            witness["shape"] if shape is None else shape)
        total, fields = fx.compare_records(
            parsed, self.expected(witness), trace,
            witness["shape"] if shape is None else shape)
        self.assertGreater(total, 0)
        self.assertEqual(len(fields), RUN_STEPS)
        return parsed

    def assert_rejected(self, completed, contains=None):
        self.assertEqual(completed["returncode"], 2, completed["stderr"])
        self.assertEqual(completed["stdout"], b"")
        text = completed["stderr"].decode("utf-8", errors="replace")
        self.assertTrue(
            text.startswith((PROGRAM + ": ", "df_" + PROGRAM + ": ")), text)
        self.assertEqual(len(text.splitlines()), 1, text)
        for diagnostic in ("AddressSanitizer", "UndefinedBehaviorSanitizer",
                           "LeakSanitizer", "runtime error:"):
            self.assertNotIn(diagnostic, text)
        self.assertNotIn("skip", text.lower())
        if contains is not None:
            wanted = ((contains,) if isinstance(contains, str)
                      else tuple(contains))
            for item in wanted:
                self.assertIn(item.lower(), text.lower(), text)
        return text

    PAYLOAD_KEYS = ("raw_reads", "raw_decodes", "converted_reads",
                    "converted_decodes")
    TIMED_PHASES = ("binding", "raw_guard", "converted_guard",
                    "convert_execute", "convert_verify", "oracle_source",
                    "oracle_reuse", "executor", "compare")

    def expected_payload_counts(self, modes_total):
        return {"raw_reads": 37 * (8 + modes_total),
                "raw_decodes": 37,
                "converted_reads": 8 + 2 * modes_total,
                "converted_decodes": 2}

    def assert_payload_counts(self, report, modes_total):
        checks = report["payload_checks"]
        self.assertIsInstance(checks, dict)
        self.assertEqual(set(checks), set(self.PAYLOAD_KEYS))
        for name, value in checks.items():
            self.assertIs(type(value), int, name)
        self.assertEqual(checks, self.expected_payload_counts(modes_total))
        self.assertNotIn("raw", report)
        self.assertNotIn("converted", report)

    def phase_begins(self, report):
        counts = {}
        for event in report["timings"]:
            if event.get("event") == "begin":
                counts[event["phase"]] = counts.get(event["phase"], 0) + 1
        return counts

    def assert_timing_contract(self, report, modes_total):
        timings = report["timings"]
        steps = report["steps"]
        self.assertIsInstance(timings, list)
        self.assertTrue(timings)
        expected = {
            "binding": 1,
            "raw_guard": 8 + modes_total,
            "converted_guard": 8 + 2 * modes_total,
            "convert_execute": 2,
            "convert_verify": 2,
            "oracle_source": steps,
            "oracle_reuse": steps,
            "executor": modes_total,
            "compare": modes_total,
        }
        counts = self.phase_begins(report)
        for phase in self.TIMED_PHASES:
            self.assertIn(phase, counts, phase)
        for phase, want in expected.items():
            self.assertEqual(counts[phase], want, phase)
        roles = {event.get("role") for event in timings
                 if event["phase"] == "convert_execute"
                 and event.get("event") == "begin"}
        self.assertEqual(roles, {"source", "reuse"})
        for phase in ("oracle_source", "oracle_reuse"):
            positions = [event["position"] for event in timings
                         if event["phase"] == phase
                         and event.get("event") == "begin"]
            self.assertEqual(positions, list(range(steps)), phase)

        open_events = {}
        previous_offset = 0.0
        legacy = 0
        for event in timings:
            self.assertIn("phase", event)
            self.assertIsInstance(event["phase"], str)
            self.assertIs(type(event["offset_seconds"]), float)
            self.assertGreaterEqual(event["offset_seconds"], previous_offset)
            previous_offset = event["offset_seconds"]
            kind = event.get("event")
            if kind is None:
                legacy += 1
                continue
            self.assertIn(kind, ("begin", "end", "error"))
            key = (event["phase"], event.get("role"), event.get("position"),
                   event.get("boundary"), event.get("path"),
                   event.get("trace"))
            if kind == "begin":
                self.assertNotIn("elapsed_seconds", event)
                open_events.setdefault(key, []).append(event)
                continue
            elapsed = event["elapsed_seconds"]
            self.assertIs(type(elapsed), float)
            self.assertGreaterEqual(elapsed, 0.0)
            stack = open_events.get(key)
            self.assertTrue(stack, f"unmatched {kind} event: {key}")
            started = stack.pop()
            gap = event["offset_seconds"] - started["offset_seconds"]
            self.assertGreaterEqual(gap + 1e-6, elapsed, key)
            self.assertLessEqual(elapsed, gap + 0.25, key)
        remaining = {key: stack for key, stack in open_events.items() if stack}
        self.assertFalse(remaining, remaining)
        self.assertGreater(legacy, 0)


class BindingTests(_Base):
    def test_fixture_static_contract_37_rows_two_layers(self):
        self.assertEqual(len(fx.TENSOR_ORDER), 37)
        self.assertEqual(len(set(fx.TENSOR_ORDER)), 37)
        self.assertEqual(fx.TENSOR_ORDER, fx.DESCRIPTOR_ORDER)
        self.assertEqual(fx.SOURCE_ORDER[:13], fx.MAIN_SOURCE_ORDER)
        for name in fx.SOURCE_ORDER:
            self.assertIn("layers.20.", name)
            self.assertNotIn("layers.24.", name)
        for name in fx.REUSE_ORDER:
            self.assertIn("layers.21.", name)
        self.assertFalse(any(".24." in name for name in fx.TENSOR_ORDER))
        self.assertEqual(fx.STORAGE[fx.HC_FN], "F32")
        self.assertEqual(fx.STORAGE[fx.NORM], "BF16")
        self.assertEqual(fx.SHORT_ORDER[20:33],
                         tuple("reuse_" + base for base in fx.SHORT_ORDER[:13]))
        tree = ast.parse(FIXTURE.read_text())
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names.update(f"{module}.{alias.name}" for alias in node.names)
        self.assertNotIn("tools.ckpt_ratio1_reuse_attention_sublayer", names)
        self.assertNotIn("tools.ckpt_ratio1_attention_sublayer", names)
        self.assertIn("ratio1_reuse_attention_sublayer", FIXTURE.read_text())
        self.assertIn("ref.ratio1_reuse_attention_sublayer", names)

    def test_tool_binding_exact_37_rows_both_shapes(self):
        self.assertTrue(TOOL.is_file(), f"missing tool: {TOOL}")
        for shape in fx.SMALL_SHAPES:
            witness = self.witness(shape)
            result = tool_call(
                "load_bindings", checkpoint=str(witness["checkpoint"]),
                reference=str(witness["reference"]), shape=list(shape))
            tensors = result["tensors"]
            self.assertEqual(tuple(tensors), fx.TENSOR_ORDER)
            self.assertEqual(len(tensors), 37)
            for name in fx.TENSOR_ORDER:
                record = tensors[name]
                truth = witness["truth"][name]
                self.assertEqual(record["dtype"], truth["dtype"], name)
                self.assertEqual(tuple(record["shape"]), truth["shape"], name)
                self.assertEqual(record["length"], truth["length"], name)
                self.assertEqual(record["sha256"], _sha(truth["payload"]), name)

    def test_tool_binding_rejects_missing_wrong_layer_dtype_shape_short(self):
        self.assertTrue(TOOL.is_file(), f"missing tool: {TOOL}")
        name = fx.SOURCE_ORDER[0]
        mutations = {
            "missing": lambda entries: {
                key: value for key, value in entries.items() if key != name},
            "wrong-layer": lambda entries: {
                **{key: value for key, value in entries.items()
                   if key != name},
                name.replace("layers.20.", "layers.22."): entries[name]},
            "wrong-dtype": lambda entries: {
                **entries,
                fx.REUSE_ORDER[0]: {**entries[fx.REUSE_ORDER[0]],
                                    "dtype": "F32"}},
            "wrong-shape": lambda entries: {
                **entries,
                fx.REUSE_ORDER[2]: {**entries[fx.REUSE_ORDER[2]],
                                    "shape": tuple(
                                        entries[fx.REUSE_ORDER[2]]["shape"])[:-1]
                                    + (entries[fx.REUSE_ORDER[2]]["shape"][-1] + 1,)}},
        }
        for label, mutate in mutations.items():
            with self.subTest(kind=label):
                directory = type(self).root / "malformed" / label
                checkpoint, reference, _ = fx.build_checkpoint(
                    directory, shape=fx.SHAPE, mutate=mutate)
                with self.assertRaises(ToolFailure):
                    tool_call("load_bindings", checkpoint=str(checkpoint),
                              reference=str(reference),
                              shape=list(fx.SHAPE))
        directory = type(self).root / "malformed" / "short-read"
        fx.build_checkpoint(directory, shape=fx.SHAPE,
                            truncate_name=fx.SOURCE_ORDER[0])
        with self.assertRaises(ToolFailure):
            tool_call("load_bindings",
                      checkpoint=str(directory / "ckpt"),
                      reference=str(directory / "reference"),
                      shape=list(fx.SHAPE))


class CompositionTests(_Base):
    def test_two_shapes_ordinary_and_trace_share_expectation_all_executables(self):
        for shape in fx.SMALL_SHAPES:
            witness = self.witness(shape)
            for executable in EXES:
                for trace in (0, 1):
                    with self.subTest(shape=shape[3], exe=str(executable),
                                      trace=trace):
                        self.assert_ok(
                            self.invoke(witness, executable, trace),
                            witness, trace)

    def test_hc_bf16_storage_positive_control(self):
        witness = self.witness(hc="bf16")
        self.assertEqual(witness["truth"][fx.HC_FN]["dtype"], "BF16")
        self.assertEqual(witness["truth"][fx.HC_SCALE]["dtype"], "BF16")
        self.assertEqual(witness["truth"][fx.HC_BASE]["dtype"], "BF16")
        lines = fx.build_descriptor(
            witness["truth"], witness["shape"], RUN_STEPS, 0).splitlines()
        for name in fx.EXTRA_ORDER:
            row = lines[1 + fx.DESCRIPTOR_ORDER.index(name)].split()
            self.assertEqual(row[1], fx.SHORT[name])
            self.assertEqual(row[2], "bf16", name)
            self.assertEqual(
                row[2], fx.DTYPE_TOKEN[witness["truth"][name]["dtype"]])
        for executable in EXES:
            for trace in (0, 1):
                with self.subTest(exe=str(executable), trace=trace):
                    self.assert_ok(
                        self.invoke(witness, executable, trace), witness,
                        trace)

    def test_empty_state_continuous_progress_and_no_formal_reuse_hidden(self):
        witness = self.witness()
        expected = self.expected(witness)
        self.assertEqual(len(expected), RUN_STEPS)
        for position, record in enumerate(expected):
            self.assertEqual(record["r_next"], position + 1)
            self.assertEqual(record["r_selection_position"], position)
            self.assertEqual(record["r_selection_visible"], position + 1)
            self.assertEqual(record["r_selected"], record["selected"])
            self.assertNotIn("r_hidden_bf16", record)
        self.assertNotEqual(expected[0]["r_residual_bf16"],
                            expected[1]["r_residual_bf16"])
        self.assertNotEqual(expected[0]["r_swa_bf16"],
                            expected[1]["r_swa_bf16"])

    def test_tool_five_step_shared_oracle_and_conversion_roundtrip(self):
        witness = self.witness()
        shape = witness["shape"]
        output_dir = type(self).root / "roundtrip"
        output_dir.mkdir(parents=True, exist_ok=True)
        converted = {}
        for role in ("source", "reuse"):
            target = output_dir / f"{role}.bf16"
            descriptor = output_dir / f"{role}.descriptor"
            text = fx.conversion_descriptor(
                witness["truth"], target, shape, role)
            fx.write_descriptor(descriptor, text)
            self.assertEqual(
                [line.split()[1] for line in text.splitlines()[1:-1]],
                ["woa_weight", "woa_scale"])
            completed = fx.process(
                [EXES[0], f"convert-{role}-woa", "--descriptor",
                 str(descriptor)],
                timeout=1800, env=ENVS.get(str(EXES[0]), {}))
            self.assertEqual(completed["returncode"], 0, completed["stderr"])
            self.assertEqual(completed["stderr"], b"")
            data = target.read_bytes()
            self.assertEqual(data, fx.convert_wo_a_bytes(
                witness["truth"], shape, role))
            self.assertEqual(
                completed["stdout"],
                f"ok ; converted_bytes={len(data)}\n".encode())
            converted[role] = data

        report = self.run_tool(witness, executables=EXES)
        self.assertTrue(report["pass"])
        self.assertEqual(report["steps"], RUN_STEPS)
        self.assertEqual(report["counts"]["bound_tensors"], 37)
        self.assertEqual(report["counts"]["run_rows"], 37)
        self.assertEqual(report["counts"]["converted_payloads"], 2)
        self.assertFalse(report["sample"])
        self.assertFalse(report["formal_clean"])
        self.assertEqual(len(report["executors"]), len(EXES))
        self.assertEqual(
            sum(len(executor["modes"]) for executor in report["executors"]),
            2 * len(EXES))
        self.assertEqual(set(report["conversions"]), {"source", "reuse"})
        for role, data in converted.items():
            self.assertEqual(
                report["conversions"][role]["verification"]["sha256"],
                _sha(data))
            self.assertTrue(
                report["conversions"][role]["verification"]["pass"])
        records = report["oracle"]["records"]
        expected = self.expected(witness)
        self.assertEqual(len(records), len(expected))
        names = (fx.STATE_FIELDS + fx.FORMAL_FIELDS + fx.REUSE_STATE_FIELDS
                 + fx.REUSE_FORMAL_FIELDS + fx.TRACE_FIELDS)
        for got, want in zip(records, expected):
            self.assertEqual(got["position"], want["position"])
            for name in fx.STEP_META:
                self.assertEqual(int(got[name]), want[name])
            for name in names:
                value = got[name]
                actual = (tuple(int(item, 16) for item in value)
                          if isinstance(value, list) else int(value))
                self.assertEqual(actual, want[name],
                                 f"step {want['position']}.{name}")

    def test_timing_events_match_callback_and_cover_phases(self):
        witness = self.witness()
        payload = dict(
            checkpoint=str(witness["checkpoint"]),
            reference=str(witness["reference"]),
            executables=[str(EXES[0])],
            progress=True,
            kwargs={**run_kwargs(witness["shape"], steps=RUN_STEPS),
                    "sample": True})
        try:
            result = tool_call("run", timeout=900, **payload)
        except ToolFailure as error:
            self.fail(str(error))
        self.assertTrue(result.get("pass"), result)
        report = result["report"]
        events = result["events"]
        self.assertEqual(report["steps"], 1)
        self.assertEqual(events, report["timings"])
        modes_total = sum(len(executor["modes"])
                          for executor in report["executors"])
        self.assertEqual(modes_total, 1)
        self.assert_payload_counts(report, modes_total)
        self.assert_timing_contract(report, modes_total)
        probe = tool_call("phase_probe")
        self.assertTrue(probe["original"], probe)
        self.assertEqual(probe["code"], "identity", probe)
        self.assertEqual(probe["observer_error"], "OSError", probe)


class SourceEvidenceTests(_Base):
    """Reviewed Full source evidence inheritance, drift and allowlist gates."""

    REJECT_CODES = {
        "source_evidence", "source_evidence_sha256", "evidence",
        "evidence_sha256", "source", "input", "identity", "oracle",
        "argument", "conversion", "compare", "parity",
    }

    def assert_source_rejected(self, witness, evidence, sha256=None,
                               kwargs=None, codes=None, timeout=1800):
        with self.assertRaises(ToolFailure) as caught:
            self.source_call(witness, evidence, sha256=sha256, kwargs=kwargs,
                             timeout=timeout)
        failure = caught.exception
        self.assertIn(failure.kind,
                      ("ConsumptionError", "EvidenceError"), failure)
        self.assertIsNotNone(failure.code, failure)
        self.assertIn(failure.code, codes or self.REJECT_CODES, failure)
        self.assertTrue(failure.detail, failure)
        return failure

    def test_source_evidence_inherits_reviewed_full_records_with_zero_reevaluation(
            self):
        witness = self.source_witness(self.witness())
        evidence = self.source_evidence(witness)
        self.assertEqual(evidence["plan"], "P0061")
        self.assertIs(evidence["synthetic"], True)
        self.assertIs(evidence["test_shape"], True)
        self.assertEqual(evidence["steps"], RUN_STEPS)
        self.assertEqual(len(evidence["binding"]), 20)
        self.assertEqual(set(evidence["binding"]),
                         {fx.SHORT[name] for name in fx.SOURCE_ORDER})
        self.assertEqual(len(evidence["oracle"]["records"]), RUN_STEPS)
        self.assert_evidence_records(evidence, witness)

        result = self.source_call(witness, evidence)
        report = self.assert_inherited(result, evidence, witness)
        self.assertEqual(report["source_inheritance"]["sha256"],
                         result["_source_evidence_sha256"])
        phases = self.phase_begins(report)
        self.assertEqual(phases.get("source_inherit"), RUN_STEPS)
        self.assertNotIn("oracle_source", phases)

        fresh = self.source_call(witness, None)
        self.assertTrue(fresh.get("pass"), fresh.get("report"))
        self.assertNotIn("source_inheritance", fresh["report"])
        oracle = fresh["report"]["oracle"]
        self.assertEqual(oracle["source_evaluation"], "synthetic_recomputed")
        self.assertEqual(oracle["source_runtime_calls"], RUN_STEPS)
        self.assertEqual(oracle["reuse_runtime_calls"], RUN_STEPS)
        self.assertEqual(fresh["calls"]["_source_step"], RUN_STEPS)
        self.assertEqual(fresh["calls"]["_reuse_step"], RUN_STEPS)
        self.assertEqual(fresh["calls"]["oracle_steps"], 1)
        self.assert_source_records(oracle["records"], witness)
        fresh_phases = self.phase_begins(fresh["report"])
        self.assertEqual(fresh_phases.get("oracle_source"), RUN_STEPS)
        self.assertNotIn("source_inherit", fresh_phases)

        mutations = {
            "record-value": lambda item: item["oracle"]["records"][2]
            ["main_packed"].__setitem__(0, format(
                int(item["oracle"]["records"][2]["main_packed"][0], 16) ^ 1,
                "02x")),
            "missing-state": lambda item: item["oracle"]["records"][0]
            .pop("main_scales"),
        }
        for label, mutate in mutations.items():
            with self.subTest(mutation=label):
                bad = self.source_evidence(witness)
                mutate(bad)
                bad = rehash_source_evidence(bad)
                failure = self.assert_source_rejected(
                    witness, bad,
                    codes={"source_evidence", "evidence", "oracle", "source",
                           "protocol", "compare", "identity"})
                self.assertNotEqual(failure.kind, "AssertionError")

    def test_source_evidence_hash_binding_input_and_numeric_drift_rejected(
            self):
        witness = self.source_witness(self.witness())
        base = self.source_evidence(witness)

        self.assert_source_rejected(
            witness, base, sha256="0" * 64,
            codes={"source_evidence", "source_evidence_sha256", "evidence",
                   "evidence_sha256", "identity"})

        bad = copy.deepcopy(base)
        name = fx.SOURCE_ORDER[6]
        bad["binding"][fx.SHORT[name]]["payload"]["sha256"] = "0" * 64
        self.assert_source_rejected(
            witness, rehash_source_evidence(bad),
            codes={"source_evidence", "evidence", "binding", "identity"})

        bad = copy.deepcopy(base)
        bad["inputs"][0]["codes"][0] = format(
            int(bad["inputs"][0]["codes"][0], 16) ^ 1, "04x")
        codes = [int(value, 16) for value in bad["inputs"][0]["codes"]]
        bad["inputs"][0]["sha256"] = hashlib.sha256(b"".join(
            int(value).to_bytes(2, "little") for value in codes)).hexdigest()
        self.assert_source_rejected(
            witness, rehash_source_evidence(bad),
            codes={"source_evidence", "evidence", "input", "source",
                   "identity"})

        bad = copy.deepcopy(base)
        bad["oracle"]["records"][3]["main_packed"][0] = format(
            int(bad["oracle"]["records"][3]["main_packed"][0], 16) ^ 1, "02x")
        self.assert_source_rejected(
            witness, rehash_source_evidence(bad),
            codes={"source_evidence", "evidence", "oracle", "source",
                   "protocol", "compare", "identity"})

        bad = copy.deepcopy(base)
        bad["oracle"]["records"][0].pop("main_scales")
        self.assert_source_rejected(
            witness, rehash_source_evidence(bad),
            codes={"source_evidence", "evidence", "source", "identity"})

        drift = copy.deepcopy(base)
        drift["oracle"]["records"][1]["hidden_bf16"][0] = format(
            int(drift["oracle"]["records"][1]["hidden_bf16"][0], 16) ^ 1,
            "04x")
        drift = rehash_source_evidence(drift)

        completed = self.invoke(witness)
        self.assertEqual(completed["returncode"], 0, completed["stderr"])
        parsed = fx.parse_response(
            completed["stdout"].decode("utf-8"), RUN_STEPS, 0,
            witness["shape"])
        expected = self.expected(witness)
        fx.compare_records(parsed, expected, 0, witness["shape"])
        tampered = copy.deepcopy(expected)
        tampered[1]["hidden_bf16"] = (
            tampered[1]["hidden_bf16"][0] ^ 1,) + tampered[1]["hidden_bf16"][1:]
        with self.assertRaises(AssertionError):
            fx.compare_records(parsed, tampered, 0, witness["shape"])

        with self.assertRaises(ToolFailure) as caught:
            self.source_call(witness, drift)
        failure = caught.exception
        self.assertIn(failure.kind,
                      ("ConsumptionError", "EvidenceError"), failure)
        self.assertIsNotNone(failure.code, failure)
        self.assertNotIn(failure.code, {"argument", "source_evidence_sha256",
                                        "evidence_sha256"}, failure)
        report = failure.report or {}
        self.assertFalse(report.get("pass", True))
        oracle = report.get("oracle") or {}
        self.assertEqual(oracle.get("source_evaluation"), "inherited", failure)
        self.assertEqual(oracle.get("source_runtime_calls"), 0, failure)
        self.assertIn(failure.code,
                      {"compare", "parity", "oracle", "protocol", "mismatch"},
                      failure)
        self.assertIn("hidden_bf16", failure.detail, failure)

    def test_source_conversion_independent_verify_allowlist_and_formal_limits(
            self):
        witness = self.source_witness(self.witness())
        evidence = self.source_evidence(witness)
        converted, independent = _fixture_source_conversion(
            witness["truth"], witness["shape"])
        self.assertEqual(evidence["conversion"], independent)
        self.assertEqual(evidence["conversion"]["converted"]["bytes"],
                         len(converted))
        self.assertEqual(evidence["conversion"]["converted"]["sha256"],
                         _sha(converted))
        self.assertIs(evidence["conversion"]["verification"]["pass"], True)
        self.assertEqual(evidence["conversion"]["verification"]["sha256"],
                         _sha(converted))

        result = self.source_call(witness, evidence)
        report = self.assert_inherited(result, evidence, witness)
        reported = report["conversions"]["source"]["verification"]
        for name in ("pass", "sha256", "bytes", "elements", "bands", "block",
                     "reference"):
            self.assertEqual(reported[name],
                             evidence["conversion"]["verification"][name], name)
        self.assertIs(reported["all_finite"], True)
        self.assertEqual(reported["widened_sha256"],
                         evidence["conversion"]["converted"]["widened_sha256"])
        self.assertEqual(reported["inherited"]["verification"],
                         evidence["conversion"]["verification"])

        conversions = {
            "sha256": lambda item: item["conversion"]["converted"]
            .__setitem__("sha256", "0" * 64),
            "bytes": lambda item: item["conversion"]["converted"]
            .__setitem__("bytes",
                         item["conversion"]["converted"]["bytes"] + 2),
            "verification": lambda item: item["conversion"]["verification"]
            .__setitem__("pass", False),
        }
        for label, mutate in conversions.items():
            with self.subTest(conversion=label):
                bad = self.source_evidence(witness)
                mutate(bad)
                self.assert_source_rejected(
                    witness, rehash_source_evidence(bad),
                    codes={"identity"})

        formal = {"stage": "formal", "test_shape": False,
                  "shape": list(fx.MODEL_SHAPE)}
        self.assert_source_rejected(
            witness, evidence, kwargs=formal,
            codes={"source_evidence", "evidence", "argument", "identity"},
            timeout=120)

        sample = self.source_call(witness, evidence, steps=1,
                                  kwargs={"sample": True}, timeout=300)
        sample_report = self.assert_inherited(
            sample, evidence, witness, steps=1)
        self.assertIs(sample_report["sample"], True)
        self.assertEqual(sample_report["steps"], 1)
        self.assertFalse(sample_report["formal_clean"])
        self.assertEqual(sample_report["evidence_class"],
                         "synthetic_nonformal")
        modes = [mode for executor in sample_report["executors"]
                 for mode in executor["modes"]]
        self.assertEqual(len(modes), 1)
        self.assertEqual(modes[0]["trace"], 1)
        self.assertEqual(len(sample_report["oracle"]["records"]), 1)

        allowlist = {
            "plan": lambda item: item.__setitem__("plan", "P0062"),
            "layer": lambda item: (item.__setitem__("layer", 22),
                                   item.__setitem__("source_layer", 22)),
            "test-shape": lambda item: item.__setitem__("test_shape", False),
        }
        for label, mutate in allowlist.items():
            with self.subTest(allowlist=label):
                bad = self.source_evidence(witness)
                mutate(bad)
                self.assert_source_rejected(
                    witness, rehash_source_evidence(bad),
                    codes={"source_evidence", "evidence", "argument",
                           "identity", "source"})

        drift = self.source_evidence(witness)
        target = next(
            item for item in drift["evidence_window"]["start"]["sources"]
            if item["relative"] == "ref/ratio1_attention_runtime.py")
        target["sha256"] = "0" * 64
        target["loaded_sha256"] = "0" * 64
        self.assert_source_rejected(
            witness, rehash_source_evidence(drift),
            codes={"source_evidence", "evidence", "identity", "source"})


class ContractTests(_Base):
    def descriptor_lines(self, witness, trace=0):
        return fx.build_descriptor(
            witness["truth"], witness["shape"], RUN_STEPS, trace).splitlines()

    def write_descriptor(self, name, lines):
        path = type(self).root / "protocol" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path, fx.write_descriptor(path, "\n".join(lines) + "\n")

    def test_protocol_row_order_trace_mode_and_unknown_dtype(self):
        witness = self.witness()
        lines = self.descriptor_lines(witness)
        cases = {}
        swapped = list(lines)
        swapped[1], swapped[2] = swapped[2], swapped[1]
        cases["row-order"] = swapped
        cases["missing-row"] = lines[:1] + lines[2:]
        cases["extra-row"] = lines + [lines[-1]]
        unknown = list(lines)
        fields = unknown[1].split(" ")
        fields[2] = "f16"
        unknown[1] = " ".join(fields)
        cases["unknown-dtype"] = unknown
        for label, mutated in cases.items():
            with self.subTest(kind=label):
                path, _ = self.write_descriptor(f"{label}.descriptor", mutated)
                self.assert_rejected(self.invoke(witness, descriptor=path))
        self.assert_rejected(
            self.invoke(witness, trace=0,
                        descriptor=witness["descriptors"][1]["path"]),
            "trace")

    def test_material_payload_offset_length_and_input_stream_drift(self):
        witness = self.witness()
        lines = self.descriptor_lines(witness)
        original = lines[1].split(" ")
        cases = {}
        shifted = list(lines)
        fields = list(original)
        fields[5] = str(Path(witness["truth"][fx.SOURCE_ORDER[0]]["shard"]).stat().st_size)
        shifted[1] = " ".join(fields)
        cases["offset"] = shifted
        short = list(lines)
        fields = list(original)
        fields[6] = str(int(fields[6]) - 1)
        short[1] = " ".join(fields)
        cases["length"] = short
        other = list(lines)
        fields = list(other[1].split(" "))
        one_byte = type(self).root / "protocol" / "one-byte"
        one_byte.parent.mkdir(parents=True, exist_ok=True)
        fields[4] = fx._path_hex(one_byte)
        other[1] = " ".join(fields)
        cases["other-source"] = other
        one_byte.write_bytes(b"\0")
        for label, mutated in cases.items():
            with self.subTest(kind=label):
                path, _ = self.write_descriptor(f"{label}.descriptor", mutated)
                self.assert_rejected(self.invoke(witness, descriptor=path))
        payload = bytearray(witness["inputs"]["bytes"] and
                            Path(witness["inputs"]["path"]).read_bytes())
        payload[0] ^= 1
        bad_magic = type(self).root / "protocol" / "bad-magic.bin"
        bad_magic.write_bytes(bytes(payload))
        self.assert_rejected(self.invoke(witness, inputs=bad_magic),
                             "magic")
        truncated = type(self).root / "protocol" / "short-inputs.bin"
        truncated.write_bytes(
            Path(witness["inputs"]["path"]).read_bytes()[:-2])
        self.assert_rejected(self.invoke(witness, inputs=truncated))

    def test_executor_fault_and_mismatch_are_nonzero(self):
        witness = self.witness()
        fake = type(self).root / "fake-exec"
        fake.write_text("#!/bin/sh\nexit 3\n")
        fake.chmod(0o755)
        completed = self.invoke(witness, executable=fake)
        self.assertEqual(
            completed["returncode"], 3,
            f"fake executor returned {completed['returncode']}, "
            f"stdout={completed['stdout']!r}, stderr={completed['stderr']!r}")
        garbage = type(self).root / "garbage-exec"
        garbage.write_text("#!/bin/sh\nprintf 'garbage\\n'\n")
        garbage.chmod(0o755)
        completed = self.invoke(witness, executable=garbage)
        self.assertEqual(completed["returncode"], 0)
        with self.assertRaises(AssertionError):
            fx.parse_response(completed["stdout"].decode("utf-8"),
                              RUN_STEPS, 0, witness["shape"])
        if TOOL.is_file():
            with self.assertRaises(ToolFailure) as caught:
                tool_call(
                    "run", checkpoint=str(witness["checkpoint"]),
                    reference=str(witness["reference"]),
                    executables=[str(fake)],
                    kwargs=run_kwargs(witness["shape"]))
            failure = caught.exception
            self.assertEqual(failure.code, "executor", failure)
            self.assertIn("exited 3", failure.detail)
            self.assertNotIn("skip", failure.detail.lower())
            report = failure.report or {}
            if "failure" in report:
                self.assertEqual(report["failure"].get("code"), "executor")
                self.assertIn("exited 3", str(report["failure"]))
                self.assertFalse(report.get("pass", False))
                self.assertFalse(report.get("formal_clean", True))
            process = report.get("process")
            if process is None:
                process = next(
                    (item for item in report.get("processes", [])
                     if item.get("returncode") == 3), None)
            if process is not None:
                self.assertEqual(process.get("returncode"), 3, report)
                self.assertEqual(process.get("status"), "exited", report)
                self.assertEqual(process.get("failure"), "exit", report)
                self.assertEqual(Path(process["argv"][0]).resolve(),
                                 fake.resolve())

    def _payload_material(self, label):
        witness = self.witness()
        directory = type(self).root / "payload-checks" / label
        checkpoint, reference, truth = fx.build_checkpoint(
            directory, shape=witness["shape"])
        converted = {}
        for role in ("source", "reuse"):
            converted[role] = fx.write_converted_wo_a(
                directory / f"{role}.bf16", truth, witness["shape"], role)
        return {"checkpoint": str(checkpoint), "reference": str(reference),
                "shape": list(witness["shape"]),
                "converted_source": converted["source"]["path"],
                "converted_reuse": converted["reuse"]["path"],
                "executable": str(EXES[0])}

    def test_payload_checks_read_every_time_decode_once_and_detect_drift(self):
        material = self._payload_material("dedup")
        old = tool_call("verify_probe", mode="old", **material)
        self.assertEqual([step["ok"] for step in old["steps"]], [True] * 4)
        self.assertEqual(old["steps"][0]["spy"],
                         {"raw_reads": 37, "raw_decodes": 37,
                          "converted_reads": 0, "converted_widens": 10})
        self.assertEqual(old["steps"][1]["spy"],
                         {"raw_reads": 0, "raw_decodes": 0,
                          "converted_reads": 2, "converted_widens": 2})
        self.assertEqual(old["steps"][2]["spy"],
                         {"raw_reads": 37, "raw_decodes": 37,
                          "converted_reads": 0, "converted_widens": 10})
        self.assertEqual(old["steps"][3]["spy"],
                         {"raw_reads": 0, "raw_decodes": 0,
                          "converted_reads": 2, "converted_widens": 2})

        new = tool_call("verify_probe", mode="checks", **material)
        self.assertEqual([step["ok"] for step in new["steps"]], [True] * 4)
        self.assertEqual(new["steps"][0]["spy"],
                         {"raw_reads": 37, "raw_decodes": 37,
                          "converted_reads": 0, "converted_widens": 10})
        self.assertEqual(new["steps"][1]["spy"],
                         {"raw_reads": 0, "raw_decodes": 0,
                          "converted_reads": 2, "converted_widens": 2})
        self.assertEqual(new["steps"][2]["spy"],
                         {"raw_reads": 37, "raw_decodes": 0,
                          "converted_reads": 0, "converted_widens": 0})
        self.assertEqual(new["steps"][3]["spy"],
                         {"raw_reads": 0, "raw_decodes": 0,
                          "converted_reads": 2, "converted_widens": 0})
        self.assertEqual(new["counts"],
                         {"raw_reads": 74, "raw_decodes": 37,
                          "converted_reads": 4, "converted_decodes": 2})
        self.assertEqual(new["raw_cache"], 37)
        self.assertEqual(new["converted_cache"], 2)

        cases = (
            ("raw-bytes", "raw", "payload changed during the run", 1),
            ("raw-object", "raw", "binding in-memory identity changed", 0),
            ("raw-codes", "raw", "binding in-memory identity changed", 0),
            ("converted-bytes", "converted",
             "converted payload differs", 1),
            ("converted-object", "converted",
             "converted in-memory identity changed", 0),
            ("converted-codes", "converted",
             "converted in-memory identity changed", 0),
            ("converted-verification", "converted",
             "converted in-memory identity changed", 0),
            ("converted-size", "converted",
             "converted in-memory identity changed", 0),
        )
        for mutation, family, detail, reads in cases:
            with self.subTest(mutation=mutation):
                result = tool_call(
                    "verify_probe", mode="checks", mutation=mutation,
                    **self._payload_material(mutation))
                self.assertEqual(
                    [step["ok"] for step in result["steps"]], [True] * 4)
                changed = result["mutation"]
                self.assertFalse(changed["ok"], changed)
                error = changed["error"]
                self.assertEqual(error["type"], "ConsumptionError", error)
                self.assertEqual(error["code"], "identity", error)
                self.assertIn(detail, error["detail"])
                key = ("raw_reads" if family == "raw" else "converted_reads")
                self.assertGreaterEqual(changed["spy"][key], reads)


def _load_supervisor():
    name = "_p0066_supervisor_under_test"
    if name in sys.modules:
        return sys.modules[name]
    source = SUPERVISOR.read_bytes()
    digest = _sha(source)

    class Loader(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            if _sha(SUPERVISOR.read_bytes()) != digest:
                raise RuntimeError("supervisor source changed before test")
            module.__file__ = str(SUPERVISOR)
            exec(compile(source, str(SUPERVISOR), "exec",
                         dont_inherit=True), module.__dict__)

    loader = Loader()
    spec = importlib.machinery.ModuleSpec(name, loader, origin=str(SUPERVISOR))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


class HarnessTests(_Base):
    def _compile_preload(self):
        source = type(self).root / "preload.c"
        library = type(self).root / "preload.so"
        source.write_text("int df_p0066_probe(void) { return 0; }\n")
        completed = subprocess.run(
            ["cc", "-shared", "-fPIC", "-o", str(library), str(source)],
            capture_output=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return library

    def _wrapper(self, name, record):
        real = Path(EXES[0]).absolute()
        path = type(self).root / name
        source = (
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "json.dump({key: os.environ.get(key) for key in "
            "('LD_PRELOAD', 'ASAN_OPTIONS', 'UBSAN_OPTIONS')}, "
            f"open({str(record)!r}, 'w'))\n"
            "os.execv(" + repr(str(real)) + ", [" + repr(str(real)) +
            ", *sys.argv[1:]])\n")
        path.write_text(source)
        path.chmod(0o755)
        return path

    def test_sample_mode_is_nonformal_one_trace_and_one_executor(self):
        self.assertTrue(TOOL.is_file(), f"missing tool: {TOOL}")
        witness = self.witness()
        base_payload = dict(
            checkpoint=str(witness["checkpoint"]),
            reference=str(witness["reference"]))
        cases = (
            ("formal", [str(EXES[0])],
             {**run_kwargs(witness["shape"]), "sample": True,
              "stage": "formal"}),
            ("trace0", [str(EXES[0])],
             {**run_kwargs(witness["shape"]), "sample": True, "trace": 0}),
            ("two-executors", [str(EXES[0]), sys.executable],
             {**run_kwargs(witness["shape"]), "sample": True}),
        )
        for label, executables, kwargs in cases:
            with self.subTest(kind=label):
                with self.assertRaises(ToolFailure):
                    tool_call("run", executables=executables, kwargs=kwargs,
                              **base_payload)

    def test_asan_preload_is_scoped_to_the_marked_child(self):
        global ASAN_PRELOAD
        witness = self.witness()
        preload = self._compile_preload()
        normal_record = type(self).root / "normal-env.json"
        asan_record = type(self).root / "asan-env.json"
        normal = self._wrapper("normal-wrapper", normal_record)
        marked = self._wrapper("asan-wrapper", asan_record)
        previous_exes = set(ASAN_EXES)
        previous_preload = ASAN_PRELOAD
        try:
            ASAN_EXES.clear()
            ASAN_EXES.add(str(marked.resolve()))
            ASAN_PRELOAD = preload
            self.run_tool(witness, executables=[normal, marked])
        finally:
            ASAN_EXES.clear()
            ASAN_EXES.update(previous_exes)
            ASAN_PRELOAD = previous_preload
        normal_env = json.loads(normal_record.read_text())
        asan_env = json.loads(asan_record.read_text())
        self.assertIsNone(normal_env["LD_PRELOAD"])
        self.assertIsNone(normal_env["ASAN_OPTIONS"])
        self.assertIsNone(normal_env["UBSAN_OPTIONS"])
        self.assertEqual(asan_env["LD_PRELOAD"], str(preload))
        self.assertIn("detect_leaks=1", asan_env["ASAN_OPTIONS"])
        self.assertIn("halt_on_error=1", asan_env["ASAN_OPTIONS"])
        self.assertIn("halt_on_error=1", asan_env["UBSAN_OPTIONS"])

    def _slow_worker(self, name, mode):
        worker = type(self).root / name
        record = type(self).root / (name + ".pids")
        worker.write_text(
            "#!/usr/bin/env python3\n"
            "import os, signal, sys, time\n"
            "from pathlib import Path\n"
            f"record = Path({str(record)!r})\n"
            f"mode = {mode!r}\n"
            "child = os.fork()\n"
            "if child == 0:\n"
            "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "    with record.open('a') as stream:\n"
            "        stream.write(f'grandchild {os.getpid()} {os.getpgrp()}\\n')\n"
            "        stream.flush()\n"
            "    while True:\n"
            "        time.sleep(1)\n"
            "with record.open('a') as stream:\n"
            "    stream.write(f'parent {os.getpid()} {os.getpgrp()}\\n')\n"
            "    stream.flush()\n"
            "print('P0066 phase=child', flush=True)\n"
            "if mode == 'deadline':\n"
            "    time.sleep(30)\n"
            "else:\n"
            "    sys.exit(0)\n")
        worker.chmod(0o755)
        return worker, record

    def _wait_pids(self, record, count=2):
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if record.is_file():
                lines = [
                    line.split() for line in record.read_text().splitlines()
                    if line.strip()]
                if len(lines) >= count:
                    return lines
            time.sleep(0.02)
        self.fail(f"slow worker did not publish {count} pids")

    def _group_alive(self, pgrp):
        try:
            os.killpg(int(pgrp), 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def _reap(self, pgrp):
        try:
            os.killpg(int(pgrp), 9)
        except OSError:
            pass

    def _phase_worker(self, name, lines, hold=30.0):
        path = type(self).root / name
        script = ["#!" + sys.executable, "import sys", "import time"]
        script.extend(f"print({line!r}, file=sys.stderr, flush=True)"
                      for line in lines)
        script.append(f"time.sleep({hold})")
        path.write_text("\n".join(script) + "\n")
        path.chmod(0o755)
        return path

    def test_supervisor_active_phase_on_fake_slow_worker(self):
        supervisor = _load_supervisor()
        cases = (
            ("source-begin",
             ["P0066 phase=oracle_source event=begin position=0"],
             "oracle_source", None),
            ("reuse-begin",
             ["P0066 phase=oracle_source event=begin position=0",
              "P0066 phase=oracle_source event=end position=0 "
              "elapsed_seconds=0.001",
              "P0066 phase=oracle_reuse event=begin position=0"],
             "oracle_reuse", "oracle_source"),
        )
        for label, lines, active, completed in cases:
            with self.subTest(kind=label):
                worker = self._phase_worker(f"phase-worker-{label}", lines)
                started = time.monotonic()
                result = supervisor.run_supervised(
                    [sys.executable, str(worker)], 0.2, term_grace=0.2)
                elapsed = time.monotonic() - started
                self.assertLess(elapsed, 5.0)
                self.assertTrue(result["timed_out"], result)
                self.assertTrue(result["group_gone"], result)
                self.assertEqual(result["stdout"], "", result)
                self.assertEqual(result["active_phase"], active, result)
                self.assertEqual(result["last_completed_phase"], completed,
                                 result)
                self.assertEqual(
                    result["last_phase"],
                    lines[-1].split("phase=", 1)[1].split()[0], result)
                if active is None:
                    self.assertIsNone(result["active_detail"], result)
                else:
                    detail = result["active_detail"]
                    self.assertEqual(detail["phase"], active, detail)
                    self.assertEqual(detail["event"], "begin", detail)
                    self.assertEqual(detail.get("position"), "0", detail)

    def test_deadline_reaps_whole_group_with_term_ignoring_grandchild(self):
        supervisor = _load_supervisor()
        worker, record = self._slow_worker("slow-deadline", "deadline")
        started = time.monotonic()
        result = supervisor.run_supervised(
            [sys.executable, str(worker)], 0.1, term_grace=0.3)
        elapsed = time.monotonic() - started
        lines = self._wait_pids(record)
        pgrp = lines[0][2]
        alive = self._group_alive(pgrp)
        self._reap(pgrp)
        self.assertTrue(result["timed_out"])
        self.assertTrue(result["leaked_children"])
        self.assertTrue(result["group_gone"])
        self.assertLess(elapsed, 5.0)
        self.assertIsNotNone(result["last_phase"])
        self.assertFalse(
            alive, "deadline left a live worker process group behind")

    def test_normal_parent_exit_does_not_leave_background_group(self):
        supervisor = _load_supervisor()
        worker, record = self._slow_worker("slow-normal", "normal")
        result = supervisor.run_supervised(
            [sys.executable, str(worker)], 5.0, term_grace=0.3)
        lines = self._wait_pids(record)
        pgrp = lines[0][2]
        alive = self._group_alive(pgrp)
        self._reap(pgrp)
        self.assertFalse(result["timed_out"])
        self.assertTrue(result["leaked_children"])
        self.assertTrue(result["group_gone"])
        self.assertFalse(
            alive, "normal exit left a live worker process group behind")

    def test_supervisor_rejects_nan_inf_and_nonpositive_timeout(self):
        supervisor = _load_supervisor()
        for value in (float("nan"), float("inf"), float("-inf"), 0, -1.0,
                      True):
            with self.subTest(value=value):
                with self.assertRaises((ValueError, TypeError)):
                    supervisor.run_supervised([sys.executable, "-c", ""],
                                              value)

    def test_supervisor_record_is_nonformal_only(self):
        supervisor = _load_supervisor()
        result = supervisor.run_supervised(
            [sys.executable, "-c",
             "print('P0066 phase=probe'); raise SystemExit(0)"], 5.0,
            term_grace=0.3)
        self.assertFalse(result["timed_out"])
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(result["last_phase"], "probe")
        self.assertNotIn("formal_clean", result)
        self.assertNotIn("pass", result)

    def test_outer_report_paths_preserve_checkpoint_and_existing_target(self):
        directory = type(self).root / "report-guards"
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "checkpoint"
        checkpoint.mkdir()
        inside = checkpoint / "forbidden.json"
        existing = directory / "existing.json"
        existing.write_bytes(b"user-owned\n")
        for target in (inside, existing):
            with self.subTest(target=str(target)):
                completed = subprocess.run(
                    [sys.executable, "-B", str(TOOL), "--checkpoint",
                     str(checkpoint), "--exe", "/bin/true", "--report",
                     str(target)], capture_output=True, timeout=30)
                self.assertEqual(completed.returncode, 2, completed.stderr)
                self.assertNotIn(b"Traceback", completed.stderr)
        self.assertEqual(list(checkpoint.iterdir()), [])
        self.assertEqual(existing.read_bytes(), b"user-owned\n")
        self.assertEqual(list(directory.glob("*.p0066-pending-*")), [])

    def test_publication_requires_zero_exit_and_consistent_formal_class(self):
        directory = type(self).root / "publication-guards"
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "checkpoint"
        checkpoint.mkdir()
        valid = {"plan": "P0066", "program": PROGRAM, "pass": True,
                 "formal_clean": False, "evidence_class": "worktree",
                 "steps": RUN_STEPS, "sample": False,
                 "comparisons": {"total": 1}, "requested_stage": "worktree"}
        incomplete = {key: value for key, value in valid.items()
                      if key != "comparisons"}
        cases = (("nonzero", 3, valid, False),
                 ("incomplete", 0, incomplete, False),
                 ("class-only", 0, {**valid, "evidence_class": "formal_clean"}, False),
                 ("wrong-stage", 0, {**valid, "formal_clean": True,
                                     "evidence_class": "formal_clean"}, False),
                 ("valid", 0, valid, True))
        for name, worker_code, candidate, passes in cases:
            with self.subTest(kind=name):
                result = tool_call(
                    "publication_guard", checkpoint=str(checkpoint),
                    report=str(directory / (name + ".json")),
                    candidate=candidate, worker_returncode=worker_code)
                self.assertEqual(result["returncode"],
                                 0 if passes else worker_code or 1)
                report = result["report"]
                self.assertIs(report["pass"], passes)
                if not passes:
                    self.assertFalse(report["formal_clean"])
                    self.assertEqual(report["evidence_class"], "none")
        self.assertEqual(list(checkpoint.iterdir()), [])
        self.assertEqual(list(directory.glob("*.p0066-pending-*")), [])

    def test_case_filter_and_json_summary_are_strict(self):
        incomplete = subprocess.run(
            [sys.executable, str(SCRIPT), "--exe", str(EXES[0]),
             "--suite", "binding", "--case", "definitely-not-a-method"],
            capture_output=True, text=True)
        self.assertEqual(incomplete.returncode, 2)
        duplicate = subprocess.run(
            [sys.executable, str(SCRIPT), "--exe", str(EXES[0]),
             "--suite", "binding", "--case", "binding",
             "--case", "binding"], capture_output=True, text=True)
        self.assertEqual(duplicate.returncode, 2)
        selected = subprocess.run(
            [sys.executable, str(SCRIPT), "--exe", str(EXES[0]),
             "--suite", "binding", "--case", "fixture_static",
             "--json"], capture_output=True, text=True)
        self.assertEqual(selected.returncode, 0, selected.stdout +
                         selected.stderr)
        summary = None
        for line in selected.stdout.splitlines():
            if line.startswith(SUMMARY_MARKER + " "):
                summary = json.loads(line[len(SUMMARY_MARKER) + 1:])
        self.assertIsNotNone(summary)
        self.assertTrue(summary["success"], summary)
        self.assertEqual(summary["skipped"], 0)


def gather(arguments):
    classes = {"binding": BindingTests, "composition": CompositionTests,
               "source": SourceEvidenceTests, "contract": ContractTests,
               "harness": HarnessTests}
    loader = unittest.TestLoader()
    selected_classes = (list(classes.values()) if arguments.suite == "all"
                        else [classes[arguments.suite]])
    tests = []
    for cls in selected_classes:
        tests.extend(loader.loadTestsFromTestCase(cls))
    wanted = list(arguments.case)
    if any(not str(text).strip() for text in wanted):
        print("Empty test filter")
        return None
    if len(wanted) != len(set(wanted)):
        print("Duplicate test filter")
        return None
    if not wanted:
        return unittest.TestSuite(tests)
    matched = [False] * len(wanted)
    selected = []
    for test in tests:
        identity = test.id().replace("-", "_")
        hits = [index for index, text in enumerate(wanted)
                if text.replace("-", "_") in identity]
        if hits:
            selected.append(test)
            for index in hits:
                matched[index] = True
    if not all(matched):
        for index, hit in enumerate(matched):
            if not hit:
                print("No tests match " + wanted[index])
        return None
    return unittest.TestSuite(selected)


def _exit_code(result):
    return 0 if result.wasSuccessful() and not result.skipped else 1


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD, ENVS, TOOL_ENVS, ARTIFACTS
    parser = argparse.ArgumentParser(
        description="P0066 layer.20 source -> layer.21 Reuse sublayer parity")
    parser.add_argument("--exe", action="append", required=True, type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--suite", choices=("all", "binding", "composition",
                                            "source", "contract", "harness"),
                        default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--artifacts", type=Path)
    arguments = parser.parse_args(argv)
    EXES = [path.resolve() for path in arguments.exe]
    if any(not path.is_file() for path in EXES):
        parser.error("all executors must exist")
    sanitized = [path.resolve() for path in arguments.asan_exe]
    if sanitized and (not arguments.asan_preload
                      or not arguments.asan_preload.is_file()):
        parser.error("--asan-exe requires existing --asan-preload")
    if any(path not in EXES for path in sanitized):
        parser.error("--asan-exe must identify a supplied --exe")
    ASAN_EXES = set(sanitized)
    ASAN_PRELOAD = (arguments.asan_preload.resolve()
                    if arguments.asan_preload is not None else None)
    ENVS = {str(path): {
        "LD_PRELOAD": str(ASAN_PRELOAD),
        "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1:exitcode=86",
        "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
        for path in sanitized}
    TOOL_ENVS = {str(path): {
        "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1:exitcode=86",
        "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
        for path in sanitized}
    if arguments.artifacts is not None:
        ARTIFACTS = arguments.artifacts.resolve()
        try:
            ARTIFACTS.mkdir(parents=True, exist_ok=False)
            os.chmod(ARTIFACTS, 0o700)
        except FileExistsError:
            print(f"artifact directory already exists: {ARTIFACTS}",
                  file=sys.stderr)
            return 2
        except OSError as error:
            print(f"cannot create artifact directory: {error}",
                  file=sys.stderr)
            return 2
        fx.configure(ARTIFACTS)
    suite = gather(arguments)
    count = 0 if suite is None else suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if suite is None or count == 0:
        return 2
    identities_start = (fx.identity_snapshot(SCRIPT, TOOL, EXEC_SOURCE, EXES)
                        if arguments.json else None)
    result = unittest.TextTestRunner(
        verbosity=2, resultclass=RecordingResult).run(suite)
    code = _exit_code(result)
    if arguments.json:
        summary = fx.summarize(SUMMARY_MARKER, result, SCRIPT, TOOL,
                               EXEC_SOURCE, EXES, ARTIFACTS,
                               identities_start=identities_start)
        summary["subtest_failures"] = result.subtest_failures
        if result.subtest_failures:
            summary["success"] = False
        print(f"{SUMMARY_MARKER} " + json.dumps(summary), flush=True)
        print(json.dumps(summary), flush=True)
        if not summary["success"]:
            code = 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
