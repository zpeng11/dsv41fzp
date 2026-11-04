#!/usr/bin/env python3
"""P0062 layer.20 Full runtime -> layer.24 Reindex runtime checkpoint closure.

The synthetic checkpoint is the accepted P0059 thirty-six-tensor binding: twenty
layer.20 source tensors and sixteen layer.24 consumer tensors.  Raw ``wo_a``
weights stay raw in each layer and both convert exactly once.

Truth is one fixture composition shared by ordinary, trace and every executor.
Each step advances the accepted upper-level Full runtime from its canonical
empty state, publishes the dual shared rows and formal pool, and lets the
accepted single-step Reindex core consume that unchanged pool with a
fixture-owned window (append the current local row, keep the last ``W-1`` rows).
The new ``ref/reindex_attention_runtime.py`` is never used as an expectation and
the tool's binder, oracle, parser and report are never truth.

Run after ``df_reindex_attention_runtime_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_reindex_attention_runtime.py --exe <exe>
    python3 tests/tools/test_ckpt_reindex_attention_runtime.py \\
        --exe <debug> --exe <release> --exe <asan> --asan-exe <asan> \\
        --asan-preload <libasan.so> --artifacts <newdir> --json

No case skips.  Missing material, protocol, identity, executor and harness
faults are non-zero.  ``--case`` requires every substring to match a method.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT.parent))

import reindex_attention_runtime_ckpt_fixture as fx  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_reindex_attention_runtime.py"
FIXTURE = SCRIPT.parent / "reindex_attention_runtime_ckpt_fixture.py"
EXEC_SOURCE = ROOT / "tests" / "attn" / "reindex_attention_runtime_ckpt_exec.cpp"
PROGRAM = "reindex_attention_runtime_ckpt_exec"
MARKER = "P0062_CKPT_REINDEX_ATTENTION_RUNTIME_CASES"
SUMMARY_MARKER = MARKER + "_SUMMARY"

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
ENVS = {}
TOOL_ENVS = {}
ARTIFACTS = None

DRIVER = r'''
import dataclasses
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import json
import os
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, @ROOT@)
request = json.load(sys.stdin)
action = request["action"]

TOOL_NAME = "tools.ckpt_reindex_attention_runtime"
TOOL_PATH = Path(@ROOT@) / "tools/ckpt_reindex_attention_runtime.py"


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


def _code_drift(*_args, **_kwargs):
    raise RuntimeError("reference callable code drift")


class _ProfiledStop(BaseException):
    """Unwind the profiled call before the intercepted frame body runs."""


class _TestToolLoader(importlib.abc.Loader):
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256(source).hexdigest()

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if hashlib.sha256(TOOL_PATH.read_bytes()).hexdigest() != self.digest:
            raise RuntimeError("tool source changed before test execution")
        module.__file__ = str(TOOL_PATH)
        exec(compile(self.source, str(TOOL_PATH), "exec", dont_inherit=True),
             module.__dict__)


def load_tool():
    """Explicit source-only load: never read a stale __pycache__."""
    if TOOL_NAME in sys.modules:
        raise RuntimeError(f"tool was loaded before this test child: {TOOL_NAME}")
    import tools  # noqa: F401
    source = TOOL_PATH.read_bytes()
    loader = _TestToolLoader(source)
    spec = importlib.machinery.ModuleSpec(
        TOOL_NAME, loader, origin=str(TOOL_PATH))
    module = importlib.util.module_from_spec(spec)
    sys.modules[TOOL_NAME] = module
    try:
        loader.exec_module(module)
        if hashlib.sha256(TOOL_PATH.read_bytes()).hexdigest() != loader.digest:
            raise RuntimeError("tool source changed during test execution")
    except BaseException:
        sys.modules.pop(TOOL_NAME, None)
        raise
    return module


def _first(module, names):
    for name in names:
        if hasattr(module, name):
            return getattr(module, name)
    return None


def _target(path):
    value = tool
    for name in path.split("."):
        value = getattr(value, name, None)
        if value is None:
            return None
    return value


CALLABLE_TARGETS = (
    ("full", ("_source_runtime_step", "_full_step", "_runtime_step")),
    ("reindex", ("_consumer_runtime_step", "_reindex_step")),
    ("oracle", ("oracle_steps",)),
    ("load_bindings", ("load_bindings",)),
    ("verify_conversion", ("verify_conversion",)),
    ("read_response", ("read_response",)),
    ("compare_run", ("compare_run",)),
    ("descriptor_text", ("descriptor_text",)),
)


def _targets():
    found = {}
    for label, names in CALLABLE_TARGETS:
        value = None
        for name in names:
            value = _target(name)
            if value is not None:
                found[label] = value
                break
    return found


def profiled(function, return_drift=None):
    targets = {}
    for label, value in _targets().items():
        code = getattr(value, "__code__", None)
        if code is not None:
            targets[code] = label
    for label, value, code in (
            ("run", tool.run, getattr(tool.run, "__code__", None)),
            ("convert", tool.verify_conversion,
             getattr(tool.verify_conversion, "__code__", None))):
        if code is not None:
            targets[code] = label
    counts = {label: 0 for label in
              ("full", "reindex", "oracle", "convert", "dequant",
               "load_bindings", "load_converted", "run")}

    def profiler(frame, event, argument):
        if event == "call":
            label = targets.get(frame.f_code)
            if label is not None:
                counts[label] = counts.get(label, 0) + 1
        elif (event == "return" and return_drift is not None
              and not return_drift["done"]
              and frame.f_code is return_drift["code"]):
            binding = argument
            tensors = getattr(binding, "tensors", None)
            if tensors:
                name = next(iter(tensors))
                if return_drift["mode"] == "delete":
                    del tensors[name]
                else:
                    tensor = tensors[name]
                    object.__setattr__(tensor, "offset", tensor.offset + 2)
                return_drift["done"] = True
                return_drift["code"] = None

    previous = sys.getprofile()
    sys.setprofile(profiler)
    try:
        value = function()
    except BaseException as error:
        return None, counts, error
    finally:
        sys.setprofile(previous)
    return value, counts, None


def bindings():
    return tool.load_bindings(request["checkpoint"], request.get("reference"),
                              tuple(request["shape"]))


def run_kwargs(values):
    kwargs = dict(steps=values["steps"],
                  reference=values.get("reference"),
                  stage=values.get("stage", "worktree"),
                  shape=tuple(values["shape"]),
                  test_shape=values.get("test_shape", False))
    tokens = values.get("input_tokens")
    if tokens is not None:
        kwargs["input_tokens"] = {
            role: [tuple(row) for row in tokens[role]]
            for role in ("source", "consumer")}
    for name in ("executor_env", "artifacts", "progress"):
        if values.get(name) is not None:
            kwargs[name] = values[name]
    kwargs["asan_exes"] = [Path(path) for path in values.get("asan_exes", [])]
    if values.get("asan_preload"):
        kwargs["asan_preload"] = Path(values["asan_preload"])
    if values.get("executor_sources"):
        kwargs["executor_sources"] = [Path(path)
                                      for path in values["executor_sources"]]
    return kwargs


REQUIRED_RUN = ("checkpoint", "exes", "steps", "reference", "report",
                "artifacts", "stage", "test_shape", "executor_sources",
                "asan_exes", "asan_preload", "shape", "executor_env",
                "progress", "input_tokens")


def run_tool(values, executables, extra=None):
    """Call the locked ``run(checkpoint, exes, ...)`` signature explicitly."""
    kwargs = run_kwargs(values)
    if extra:
        kwargs.update(extra)
    return tool.run(values["checkpoint"], executables, **kwargs)


try:
    if action == "preloaded_reindex_runtime":
        import ref.reindex_attention_runtime  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_full_runtime":
        import ref.ratio1_attention_runtime  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_attention":
        import ref.reindex_attention  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_kv":
        import ref.ratio1_kv  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_self":
        sys.modules[TOOL_NAME] = types.ModuleType(TOOL_NAME)
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    else:
        tool = load_tool()
        shape = tuple(request.get("shape", ()))
        if action == "run_signature":
            signature = inspect.signature(tool.run)
            result = {"parameters": list(signature.parameters),
                      "var_keyword": any(
                          item.kind == inspect.Parameter.VAR_KEYWORD
                          for item in signature.parameters.values()),
                      "keyword_only": [
                          name for name, item in signature.parameters.items()
                          if item.kind == inspect.Parameter.KEYWORD_ONLY],
                      "required": [
                          name for name, item in signature.parameters.items()
                          if item.default is inspect.Parameter.empty
                          and item.kind in (item.POSITIONAL_OR_KEYWORD,
                                            item.POSITIONAL_ONLY,
                                            item.KEYWORD_ONLY)]}
        elif action == "callable_targets":
            result = {"targets": {label: getattr(value, "__name__", "callable")
                                  for label, value in _targets().items()},
                      "guarded": ["full", "reindex", "oracle",
                                  "read_response", "compare_run",
                                  "descriptor_text"]}
        elif action == "module_identities":
            result = {"modules": tool._modules()}
        elif action == "module_drift":
            identities = tool._modules()
            name = next(iter(tool._MODULE_OBJECTS))
            sys.modules[name].__spec__ = None
            tool._modules()
            result = {"identities": identities}
        elif action == "self_loader_drift":
            tool.__spec__.loader = None
            tool._modules()
            result = {"incorrectly_accepted": True}
        elif action == "source_drift":
            original = tool._SELF_SHA256
            try:
                tool._SELF_SHA256 = "0" * 64
                tool._source_records()
            finally:
                tool._SELF_SHA256 = original
            result = {"incorrectly_accepted": True}
        elif action == "required_source_records":
            requested = request.get("executor_sources")
            records = tool._source_records(requested)
            required = [str(path) for path in
                        (*tool._REQUIRED_SOURCE_PATHS, *tool._EXTRA_SOURCES)]
            result = {"paths": [record["path"] for record in records],
                      "required": required}
        elif action == "required_source_drift":
            kind = request["kind"]
            identities = (tool._REQUIRED_SOURCES_INITIAL if kind == "required"
                          else tool._EXTRA_SOURCES_INITIAL)
            path = next(iter(identities))
            identities[path] = (None if request.get("missing") else "0" * 64)
            tool._source_records(request.get("executor_sources"))
            result = {"incorrectly_accepted": True}
        elif action == "self_source_check":
            original = tool._SELF_SHA256
            try:
                tool._SELF_SHA256 = "0" * 64
                tool._self_source_check()
            finally:
                tool._SELF_SHA256 = original
            result = {"incorrectly_accepted": True}
        elif action == "layout":
            result = {"layout": tool.expected_layout(shape)}
        elif action == "load_bindings":
            binding = bindings()
            result = {"root": str(binding.root),
                      "revision": binding.revision,
                      "shape": list(binding.shape),
                      "tensors": {
                          name: {"name": tensor.name,
                                 "path": tensor.path,
                                 "offset": tensor.offset,
                                 "length": tensor.length,
                                 "dtype": tensor.dtype,
                                 "shape": list(tensor.shape),
                                 "codes": list(tensor.codes),
                                 "payload_sha256": tensor.payload_sha256,
                                 "widened_sha256": tensor.widened_sha256,
                                 "read": tensor.read}
                          for name, tensor in binding.tensors.items()}}
        elif action == "verify_conversion":
            binding = bindings()
            result = {"verification": tool.verify_conversion(
                binding, request["converted"], role=request["role"],
                shape=shape)}
        elif action == "run_counted":
            if "fault" in request or "target" in request:
                raise AssertionError("fault parameters require run_counted_fault")
            return_drift = None
            if request.get("binding_drift"):
                mode = request["binding_drift"]
                return_drift = {
                    "code": tool.load_bindings.__code__, "done": False,
                    "mode": mode if isinstance(mode, str) else "offset"}
            report, counts, error = profiled(
                lambda: run_tool(request, request["executables"]),
                return_drift)
            if error is not None:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error),
                          "report": encode(getattr(error, "report", None)),
                          "profile": counts,
                          "injected": bool(return_drift and
                                           return_drift["done"])}
            else:
                result = {"accepted": True, "report": encode(report),
                          "profile": counts,
                          "injected": bool(return_drift and
                                           return_drift["done"])}
        elif action == "run_counted_fault":
            targets = _targets()
            if request["target"] not in targets:
                raise AssertionError("missing target " + request["target"])
            original_callable = targets[request["target"]]
            owner = None
            for label, names in CALLABLE_TARGETS:
                if label != request["target"]:
                    continue
                for path in names:
                    parent, _, name = path.rpartition(".")
                    holder = tool if not parent else _target(parent)
                    if holder is not None and getattr(holder, name, None) is original_callable:
                        owner = (holder, name)
                        break
            if owner is None:
                raise AssertionError("cannot locate target " + request["target"])
            holder, name = owner
            if request["fault"] == "rebind":
                def replacement(*args, **kwargs):
                    return original_callable(*args, **kwargs)
                setattr(holder, name, replacement)
            elif request["fault"] == "code":
                original_callable.__code__ = _code_drift.__code__
            else:
                raise AssertionError("unknown fault " + request["fault"])
            report, counts, error = profiled(
                lambda: run_tool(request, request["executables"]))
            if error is not None:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error),
                          "report": encode(getattr(error, "report", None)),
                          "profile": counts, "injected": True}
            else:
                result = {"accepted": True, "report": encode(report),
                          "profile": counts, "injected": True}
        elif action == "run_fault":
            injected = {"done": False}

            def progress(phase, detail=None, **kwargs):
                if injected["done"] or phase != request["phase"]:
                    return
                path = Path(request["path"])
                with path.open("r+b") as stream:
                    stream.seek(request["offset"])
                    value = stream.read(1)
                    stream.seek(request["offset"])
                    stream.write(bytes([value[0] ^ 1]))
                injected["done"] = True

            kwargs = {"progress": progress}
            report, counts, error = profiled(
                lambda: run_tool(request, request["executables"],
                                 kwargs))
            if error is not None:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error),
                          "report": encode(getattr(error, "report", None)),
                          "profile": counts, "injected": injected["done"]}
            else:
                result = {"accepted": True, "report": encode(report),
                          "profile": counts, "injected": injected["done"]}
        elif action == "cli_dispatch":
            observed = {}
            before = tool._RUN_COUNT

            def profiler(frame, event, argument):
                if event != "call" or frame.f_code is not tool.run.__code__:
                    return
                for name in ("checkpoint", "exes", "steps", "reference",
                             "report", "artifacts", "stage", "test_shape",
                             "executor_sources", "asan_exes", "asan_preload",
                             "shape", "executor_env", "input_tokens"):
                    observed[name] = frame.f_locals.get(name)
                observed["progress_callable"] = callable(
                    frame.f_locals.get("progress"))
                raise _ProfiledStop()

            previous = sys.getprofile()
            sys.setprofile(profiler)
            try:
                try:
                    code = tool.main(request["argv"])
                except _ProfiledStop:
                    code = None
            finally:
                sys.setprofile(previous)
            result = {"observed": encode(observed), "returncode": code,
                      "run_entry_executed": tool._RUN_COUNT != before,
                      "report_written": os.path.lexists(request["report"])}
        elif action == "sanitizer_defaults":
            targets = {}
            for label, value in _targets().items():
                code = getattr(value, "__code__", None)
                if code is not None:
                    targets[code] = label
            watched = ("oracle", "full", "reindex")

            def attempt(scenario):
                counts = {label: 0 for label in watched}
                counts["execute_timed"] = 0
                captured = {}

                def profiler(frame, event, argument):
                    if event != "call":
                        return
                    code = frame.f_code
                    label = targets.get(code)
                    if label is not None:
                        counts[label] = counts.get(label, 0) + 1
                    if code is tool._execute_timed.__code__:
                        counts["execute_timed"] += 1
                        captured.update({
                            "executable": str(frame.f_locals["executable"]),
                            "context": frame.f_locals["context"],
                            "arguments": [str(item) for item in
                                          frame.f_locals["arguments"]],
                            "environment": frame.f_locals.get("environment")})
                        raise tool.ConsumptionError(
                            "argument", "profile stop before first execution")

                kwargs = {
                    "steps": request["steps"],
                    "reference": Path(request["reference"]),
                    "stage": "worktree",
                    "shape": tuple(request["shape"]),
                    "test_shape": True,
                    "executor_sources": [
                        Path(path) for path in request["executor_sources"]]}
                if scenario.get("asan_exes"):
                    kwargs["asan_exes"] = [
                        Path(path) for path in scenario["asan_exes"]]
                if scenario.get("asan_preload"):
                    kwargs["asan_preload"] = Path(scenario["asan_preload"])
                if scenario.get("executor_env") is not None:
                    kwargs["executor_env"] = {
                        str(Path(key).absolute()): {
                            str(name): str(value)
                            for name, value in environment.items()}
                        for key, environment in
                        scenario["executor_env"].items()}
                parent_before = dict(os.environ)
                previous = sys.getprofile()
                sys.setprofile(profiler)
                error = None
                try:
                    tool.run(Path(request["checkpoint"]),
                             [Path(request["executable"])], **kwargs)
                except BaseException as caught:
                    error = caught
                finally:
                    sys.setprofile(previous)
                report = getattr(error, "report", None) or {}
                return {
                    "environment": encode(captured.get("environment")),
                    "executable": captured.get("executable"),
                    "context": captured.get("context"),
                    "arguments": captured.get("arguments"),
                    "profile": counts,
                    "error_type": (None if error is None
                                   else type(error).__name__),
                    "code": getattr(error, "code", None),
                    "stage": (report.get("failure") or {}).get("stage"),
                    "processes": len(report.get("processes") or []),
                    "parent_unchanged": dict(os.environ) == parent_before,
                    "parent_sanitizer": {
                        name: os.environ.get(name) for name in
                        ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS")}}

            result = {"scenarios": [attempt(item)
                                    for item in request["scenarios"]]}
        else:
            raise AssertionError("unknown action " + action)

    if result.get("incorrectly_accepted", False):
        raise AssertionError("negative control was accepted")
    print(json.dumps({"ok": True, "result": encode(result)}))
except BaseException as error:
    print(json.dumps({"ok": False, "error_type": type(error).__name__,
                      "code": getattr(error, "code", None),
                      "detail": str(error),
                      "report": encode(getattr(error, "report", None)),
                      "result": encode(locals().get("result"))}))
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


def _filtered_tool_env(paths):
    selected = {str(Path(item).absolute()) for item in paths}
    return {key: value for key, value in TOOL_ENVS.items()
            if key in selected}


def probe(action, timeout=3600, **request):
    return fx.process([sys.executable, "-c", DRIVER],
                      payload=json.dumps({"action": action, **request}),
                      timeout=timeout)


def tool_call(action, timeout=3600, **payload):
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


def _process_records(report):
    if not isinstance(report, dict):
        return []
    records = list(report.get("processes") or [])
    for executor in report.get("executors") or []:
        for mode in executor.get("modes") or []:
            if mode.get("process"):
                records.append(mode["process"])
    return records


def _binding_records(report):
    value = report.get("binding")
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        result = {}
        for record in value:
            result[record.get("key") or record.get("name")] = record
        return result
    raise AssertionError("report has no binding records")


def _conversion_records(report):
    value = report.get("conversions", report.get("conversion"))
    if isinstance(value, dict) and all(
            isinstance(value.get(role), dict) for role in fx.ROLES):
        return value
    if isinstance(value, list):
        result = {}
        for record in value:
            result[record["role"]] = record
        return result
    raise AssertionError("report has no per-role conversion records")


def _converted_field(record, name):
    if name in record:
        return record[name]
    return (record.get("converted") or {})[name]


def _input_rows(report, role):
    inputs = report["inputs"]
    if isinstance(inputs, list):
        inputs = dict(zip(fx.ROLES, inputs))
    value = inputs[role]
    if isinstance(value, dict):
        value = value.get("codes")
    if value is None:
        raise AssertionError(f"no input codes for {role}")
    if value and isinstance(value[0], dict):
        return [tuple(int(code, 16) for code in entry["codes"])
                for entry in value]
    if value and isinstance(value[0], (list, tuple)):
        return [tuple(int(code, 16) for code in row) for row in value]
    flat = [int(code, 16) for code in value]
    steps = report["steps"]
    width = len(flat) // steps
    return [tuple(flat[offset:offset + width])
            for offset in range(0, len(flat), width)]


class ReindexRuntimeCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="p0062-ckpt-rt-")
        cls.root = Path(cls.temp.name)
        cls.cases = {}
        for shape in fx.SMALL_SHAPES:
            steps = fx.steps_for(shape)
            directory = cls.root / f"shape-{shape[3]}"
            checkpoint, reference, truth = fx.build_checkpoint(
                directory / "valid", shape=shape)
            source = fx.tokens_for(steps, shape)
            consumer = fx.consumer_tokens(steps, shape)
            converted = {
                role: fx.write_converted_wo_a(
                    directory / f"{role}.bf16", truth, shape, role)
                for role in fx.ROLES}
            witness = {
                "shape": shape, "steps": steps, "checkpoint": checkpoint,
                "reference": reference, "truth": truth, "source": source,
                "consumer": consumer, "converted": converted,
                "inputs": fx.write_inputs(
                    directory / "inputs.bin", source, consumer),
                "descriptors": {}, "expected": None,
            }
            for trace in (0, 1):
                path = directory / f"run-trace{trace}.descriptor"
                witness["descriptors"][trace] = fx.write_descriptor(
                    path, fx.build_descriptor(truth, shape, steps, trace))
            cls.cases[shape] = witness
        cls.default = cls.cases[fx.SHAPE]
        cls.wide = cls.cases[fx.WIDE_SHAPE]
        cls.report = None
        cls.profile = None
        cls.report_error = None
        cls.wide_profile = None

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def witness(self, shape=None):
        return type(self).default if shape is None else type(self).cases[shape]

    def expected(self, shape=None):
        witness = self.witness(shape)
        if witness["expected"] is None:
            witness["expected"] = fx.reference_steps(
                witness["source"], witness["consumer"], witness["truth"],
                witness["shape"])
        return witness["expected"]

    def tool_call(self, action, **payload):
        return tool_call(action, **payload)

    def tokens_pair(self, witness):
        return witness["source"], witness["consumer"]

    def run_tool(self, witness=None, executables=None, steps=None,
                 stage="worktree", artifacts=None, **extra):
        witness = self.witness() if witness is None else witness
        steps = witness["steps"] if steps is None else steps
        selected = ([EXES[0]] if executables is None
                    else [Path(item) for item in executables])
        selected_paths = {str(Path(item).absolute()) for item in selected}
        asan_exes = [path for path in ASAN_EXES
                     if str(path) in selected_paths]
        preload = ASAN_PRELOAD if asan_exes else None
        environment = _filtered_tool_env(selected)
        payload = dict(
            checkpoint=str(witness["checkpoint"]),
            reference=str(witness["reference"]),
            executables=[str(item) for item in selected],
            steps=steps, stage=stage, shape=list(witness["shape"]),
            test_shape=True,
            input_tokens={
                "source": [list(row) for row in witness["source"][:steps]],
                "consumer": [list(row) for row in witness["consumer"][:steps]]},
            executor_env=environment,
            asan_exes=[str(path) for path in asan_exes],
            asan_preload=(None if preload is None else str(preload)),
            artifacts=(None if artifacts is None else str(artifacts)),
            executor_sources=[str(EXEC_SOURCE)])
        payload.update(extra)
        action = ("run_counted_fault" if "fault" in extra or "target" in extra
                  else "run_counted")
        result = self.tool_call(action, **payload)
        if action == "run_counted_fault":
            self.assertIs(result.get("injected"), True)
            for label in ("oracle", "full", "reindex"):
                self.assertEqual(result["profile"].get(label, 0), 0, label)
        if not result.get("accepted"):
            raise ToolFailure(result)
        return result["report"]

    def shared_report(self):
        cls = type(self)
        if cls.report_error is not None:
            raise AssertionError(cls.report_error)
        if cls.report is None:
            try:
                result = self.tool_call(
                    "run_counted",
                    checkpoint=str(cls.default["checkpoint"]),
                    reference=str(cls.default["reference"]),
                    executables=[str(item) for item in EXES],
                    steps=cls.default["steps"], stage="worktree",
                    shape=list(cls.default["shape"]), test_shape=True,
                    input_tokens={
                        "source": [list(row) for row in cls.default["source"]],
                        "consumer": [list(row)
                                     for row in cls.default["consumer"]]},
                    executor_env=TOOL_ENVS,
                    asan_exes=[str(path) for path in ASAN_EXES],
                    asan_preload=(None if ASAN_PRELOAD is None
                                  else str(ASAN_PRELOAD)),
                    executor_sources=[str(EXEC_SOURCE)],
                    artifacts=str(cls.root / "tool-artifacts"))
                if not result.get("accepted"):
                    raise ToolFailure(result)
                cls.profile = result["profile"]
                cls.report = result["report"]
            except BaseException as error:
                cls.report_error = repr(error)
                raise
        return cls.report

    def failure(self, codes, function, *args, **kwargs):
        with self.assertRaises(ToolFailure) as caught:
            function(*args, **kwargs)
        failure = caught.exception
        if codes is not None:
            self.assertIn(failure.code, codes, str(failure))
        self.assertNotIn("skip", failure.detail.lower())
        return failure

    def invoke(self, witness=None, executable=None, trace=0, descriptor=None,
               inputs=None, converted=None, steps=None, argv=None):
        witness = self.witness() if witness is None else witness
        steps = witness["steps"] if steps is None else steps
        executable = Path(EXES[0] if executable is None else executable)
        converted = witness["converted"] if converted is None else converted
        environment = dict(ENVS.get(str(executable.absolute()), {}))
        arguments = [
            "run",
            "--descriptor", str(descriptor or
                               witness["descriptors"][trace]["path"]),
            "--inputs", str(inputs or witness["inputs"]["path"]),
            "--converted-wo-a", str(converted["source"]["path"]),
            "--converted-consumer-wo-a", str(converted["consumer"]["path"]),
            "--trace", str(trace)]
        return fx.process(
            [executable, *(argv if argv is not None else arguments)],
            payload=None, timeout=1200, env=environment)

    def assert_chain(self, parsed, expected, trace, shape=None, steps=None):
        total, fields = fx.compare_records(
            parsed, expected, trace,
            self.witness(shape)["shape"] if shape is not None else fx.SHAPE)
        self.assertGreater(total, 0)
        self.assertEqual(len(fields), len(expected))
        for index, record in enumerate(parsed["steps"]):
            self.assertEqual(record["position"], index)
        _ = steps
        return total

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

    def fake_run(self, name, fault=None, transform="", after="",
                 convert_transform="", drift=None):
        path = self.root / name
        base = Path(EXES[0]).absolute()
        source = (
            f"#!{sys.executable}\n"
            "import os, subprocess, sys\n"
            "args = sys.argv[1:]\n"
            f"base = {str(base)!r}\n"
            f"env = {{**os.environ, **{ENVS.get(str(base), {})!r}}}\n"
            "def option(flag):\n"
            "    return args[args.index(flag) + 1]\n"
            "if args[:1] in (['convert-source-woa'], "
            "['convert-consumer-woa']):\n"
            "    process = subprocess.run([base, *args], capture_output=True, "
            "env=env)\n"
            "    out = process.stdout\n"
            + ("    " + convert_transform.replace("\n", "\n    ") + "\n"
               if convert_transform else "")
            + "    sys.stdout.buffer.write(out)\n"
            "    sys.stderr.buffer.write(process.stderr)\n"
            "    sys.exit(process.returncode)\n"
            + (f"if {fault!r} == 'exit':\n    print('partial', end='')\n"
               "    sys.exit(3)\n" if fault == "exit" else "")
            + (f"if {fault!r} == 'empty':\n    sys.exit(0)\n"
               if fault == "empty" else "")
            + (f"if {fault!r} == 'garbage':\n    print('garbage')\n"
               "    sys.exit(0)\n" if fault == "garbage" else "")
            + (f"if {fault!r} == 'partial':\n"
               "    print('p0062-reindex-attention-runtime-ckpt-v1 response "
               "op=run', end='')\n    sys.exit(0)\n"
               if fault == "partial" else "")
            + "process = subprocess.run([base, *args], capture_output=True, "
              "env=env)\n"
              "if process.returncode or process.stderr:\n"
              "    sys.stderr.buffer.write(process.stderr)\n"
              "    sys.exit(process.returncode or 1)\n"
              "lines = process.stdout.splitlines()\n"
            + (transform + "\n" if transform else "")
            + (f"if {drift!r} == 'input':\n"
               "    with open(option('--inputs'), 'r+b') as stream:\n"
               "        value = stream.read(1)\n"
               "        stream.seek(0)\n"
               "        stream.write(bytes([value[0] ^ 1]))\n"
               if drift == "input" else "")
            + (f"if {drift!r} == 'converted':\n"
               "    for flag in ('--converted-wo-a', "
               "'--converted-consumer-wo-a'):\n"
               "        with open(option(flag), 'r+b') as stream:\n"
               "            value = stream.read(1)\n"
               "            stream.seek(0)\n"
               "            stream.write(bytes([value[0] ^ 1]))\n"
               if drift == "converted" else "")
            + "sys.stdout.buffer.write(b'\\n'.join(lines) + b'\\n')\n"
            + (after + "\n" if after else "")
        )
        compile(source, str(path), "exec")
        path.write_text(source)
        path.chmod(0o755)
        return path

    # ------------------------------------------------------------- binding
    def test_binding_exact_thirty_six_tensors_two_layers(self):
        result = self.tool_call(
            "load_bindings", checkpoint=str(self.default["checkpoint"]),
            reference=str(self.default["reference"]),
            shape=list(self.default["shape"]))
        tensors = result["tensors"]
        self.assertEqual(tuple(tensors), fx.TENSOR_ORDER)
        self.assertEqual(len(tensors), 36)
        self.assertEqual(len(set(tensors) & set(fx.SOURCE_ORDER)), 20)
        self.assertEqual(len(set(tensors) & set(fx.CONSUMER_ORDER)), 16)
        joined = " ".join(tensors).lower()
        for forbidden in ("wgate", "layers.19.", "layers.25.",
                          f"layers.{fx.CONSUMER_LAYER}.attn.compressor",
                          f"layers.{fx.CONSUMER_LAYER}.attn.indexer.wk",
                          f"layers.{fx.CONSUMER_LAYER}.attn.indexer.k_norm"):
            self.assertNotIn(forbidden, joined)
        self.assertEqual(tuple(result["shape"]), self.default["shape"])
        for name in fx.TENSOR_ORDER:
            record = tensors[name]
            path, offset, length, dtype, dims = fx.raw_offsets(
                self.default["checkpoint"], name)
            self.assertEqual(record["name"], name)
            self.assertEqual(record["path"], path)
            self.assertEqual(record["offset"], offset, name)
            self.assertEqual(record["length"], length, name)
            self.assertEqual(record["dtype"], dtype, name)
            self.assertEqual(tuple(record["shape"]), dims, name)
            self.assertEqual(len(record["codes"]), fx._product(dims), name)
            self.assertEqual(record["payload_sha256"],
                             _sha(self.default["truth"][name]["payload"]))
            self.assertEqual(record["read"]["sha256"],
                             _sha(self.default["truth"][name]["payload"]))
            if dtype == "BF16":
                self.assertEqual(
                    record["widened_sha256"],
                    _sha(fx.widened(self.default["truth"][name]["payload"])))
            else:
                self.assertIsNone(record["widened_sha256"])

    def test_layout_independent_bytes_model_and_small_shapes(self):
        for shape in (fx.MODEL_SHAPE, *fx.SMALL_SHAPES):
            independent = fx.layout(shape)
            declared = self.tool_call(
                "layout", shape=list(shape))["layout"]
            self.assertEqual(set(declared), set(fx.TENSOR_ORDER))
            for name in fx.TENSOR_ORDER:
                runtime, dims, storage, nbytes = independent[name]
                got = declared[name]
                self.assertEqual(len(got), 4, name)
                self.assertEqual(tuple(got[1]), dims, name)
                self.assertEqual(got[2], storage, name)
                self.assertEqual(got[3], nbytes, name)
        model = self.tool_call("layout", shape=list(fx.MODEL_SHAPE))["layout"]
        self.assertEqual(tuple(model[fx.WOA][1]), (8192, 4096))
        self.assertEqual(tuple(model[fx.CONSUMER_ORDER[6]][1]), (8192, 4096))
        self.assertEqual(model[fx.WOA][3], 8192 * 4096)
        converted = fx.conversion_layout(fx.MODEL_SHAPE)
        self.assertEqual(converted["bytes"], 8192 * 4096 * 2)
        self.assertEqual(converted["elements"], 8192 * 4096)

    def test_binding_wrong_name_layer_dtype_shape_index_short_read(self):
        def rename_source(entries):
            entries["layers.19.attn.wq_a.weight"] = entries.pop(fx.SOURCE_ORDER[0])
            return entries

        def rename_consumer(entries):
            entries["layers.25.attn.wq_a.weight"] = entries.pop(
                fx.CONSUMER_ORDER[0])
            return entries

        def drop_consumer(entries):
            entries.pop(fx.CONSUMER_ORDER[15])
            return entries

        def retype(entries):
            entries[fx.CONSUMER_ORDER[2]]["dtype"] = "BF16"
            entries[fx.CONSUMER_ORDER[2]]["payload"] = bytes(
                len(entries[fx.CONSUMER_ORDER[2]]["payload"]) * 2)
            return entries

        def reshape(entries):
            entries[fx.CONSUMER_ORDER[13]]["shape"] = (
                fx.SHAPE[6], fx.SHAPE[1])
            return entries

        def short_header(entries):
            entries[fx.WOA]["header_offsets"] = (
                0, len(entries[fx.WOA]["payload"]) - 1)
            return entries

        def beyond(entries):
            length = len(entries[fx.WOA]["payload"])
            entries[fx.WOA]["header_offsets"] = (1 << 20, (1 << 20) + length)
            return entries

        cases = (("source-layer", dict(mutate=rename_source)),
                 ("consumer-layer", dict(mutate=rename_consumer)),
                 ("consumer-drop", dict(mutate=drop_consumer)),
                 ("dtype", dict(mutate=retype)),
                 ("shape", dict(mutate=reshape)),
                 ("length", dict(mutate=short_header)),
                 ("beyond", dict(mutate=beyond)),
                 ("alias", dict(alias_offsets=True)),
                 ("truncated", dict(truncate_name=fx.WOA)))
        codes = {"dtype", "matrix", "shape", "descriptor", "binding",
                 "length", "row_layout", "structure", "size_mismatch", "io",
                 "incomplete_buffer", "offset", "offset_gap", "overlap",
                 "alias", "missing", "unexpected", "index_json",
                 "index_unknown_shard", "index_extra_tensor", "short_read"}
        for label, options in cases:
            with self.subTest(label=label):
                checkpoint, reference, _ = fx.build_checkpoint(
                    self.root / ("bad-" + label), **options)
                self.failure(codes, self.tool_call, "load_bindings",
                             checkpoint=str(checkpoint),
                             reference=str(reference),
                             shape=list(fx.SHAPE))

    def test_consumer_production_tensors_absent_and_decoys_ignored(self):
        result = self.tool_call(
            "load_bindings", checkpoint=str(self.default["checkpoint"]),
            reference=str(self.default["reference"]),
            shape=list(self.default["shape"]))
        self.assertEqual(tuple(result["tensors"]), fx.TENSOR_ORDER)
        for name in fx.TENSOR_ORDER:
            self.assertEqual(result["tensors"][name]["payload_sha256"],
                             _sha(self.default["truth"][name]["payload"]))
        text = fx.build_descriptor(
            self.default["truth"], self.default["shape"],
            self.default["steps"], 0)
        self.assertEqual(text.count("\nrow "), 36)
        for forbidden in ("wgate", "layers.19.", "layers.25.",
                          f"layers.{fx.CONSUMER_LAYER}.attn.compressor",
                          f"layers.{fx.CONSUMER_LAYER}.attn.indexer.wk",
                          f"layers.{fx.CONSUMER_LAYER}.attn.indexer.k_norm"):
            self.assertNotIn(forbidden, text)

    # ---------------------------------------------------------- conversion
    def test_two_wo_a_conversions_independent_bytes_and_once(self):
        expectations = {
            role: fx.conversion_expectation(
                self.default["truth"], self.default["shape"], role)
            for role in fx.ROLES}
        geometry = fx.conversion_layout(self.default["shape"])
        self.assertEqual(len(expectations["source"]["data"]), geometry["bytes"])
        self.assertEqual(len(expectations["consumer"]["data"]), geometry["bytes"])
        self.assertNotEqual(expectations["source"]["converted_sha256"],
                            expectations["consumer"]["converted_sha256"])
        for role, expected in expectations.items():
            self.assertEqual(expected["converted_sha256"],
                             self.default["converted"][role]["sha256"])
            self.assertNotEqual(expected["converted_sha256"],
                                expected["raw_weight_sha256"])
            verification = self.tool_call(
                "verify_conversion",
                checkpoint=str(self.default["checkpoint"]),
                reference=str(self.default["reference"]),
                shape=list(self.default["shape"]),
                converted=str(self.default["converted"][role]["path"]),
                role=role)["verification"]
            self.assertTrue(verification["pass"])
            self.assertEqual(verification["elements"], expected["elements"])
            self.assertEqual(verification["bytes"], len(expected["data"]))
            self.assertEqual(verification["sha256"],
                             expected["converted_sha256"])
            altered = self.root / f"altered-{role}.bf16"
            altered.write_bytes(expected["data"][:-1] + bytes(
                [expected["data"][-1] ^ 1]))
            self.failure({"conversion", "conversion_mismatch", "payload",
                          "identity", "io"},
                         self.tool_call, "verify_conversion",
                         checkpoint=str(self.default["checkpoint"]),
                         reference=str(self.default["reference"]),
                         shape=list(self.default["shape"]),
                         converted=str(altered), role=role)
        report = self.shared_report()
        self.assertEqual(report["counts"]["converted_payloads"], 2)
        contexts = [process["context"] for process in report["processes"]]
        for role in fx.ROLES:
            self.assertEqual(contexts.count(f"convert-{role}-woa"), 1)
        conversions = _conversion_records(report)
        for role, expected in expectations.items():
            record = conversions[role]
            self.assertEqual(_converted_field(record, "sha256"),
                             expected["converted_sha256"])
            self.assertEqual(_converted_field(record, "bytes"),
                             len(expected["data"]))
            self.assertTrue(record["verification"]["pass"])
            self.assertEqual(record["process"]["returncode"], 0)

    def test_conversion_nonfinite_roles_rejected_without_output(self):
        for role in fx.ROLES:
            weight = fx.WOA if role == "source" else fx.CONSUMER_ORDER[6]
            scale = fx.WOA_SCALE if role == "source" else fx.CONSUMER_ORDER[7]

            def extreme(entries, weight=weight, scale=scale):
                entries[weight]["payload"] = bytes(
                    [0x7E] * len(entries[weight]["payload"]))
                entries[scale]["payload"] = bytes(
                    [0xFE] * len(entries[scale]["payload"]))
                return entries

            checkpoint, _, truth = fx.build_checkpoint(
                self.root / ("inf-conversion-" + role), mutate=extreme)
            output = self.root / f"inf-converted-{role}.bf16"
            descriptor = self.root / f"inf-convert-{role}.descriptor"
            fx.write_descriptor(descriptor, fx.conversion_descriptor(
                truth, output, fx.SHAPE, role))
            completed = fx.process(
                [EXES[0], fx.CONVERT_OPS[role], "--descriptor",
                 str(descriptor)],
                payload=None, timeout=600, env=ENVS.get(str(EXES[0]), {}))
            self.assert_rejected(completed,
                                 contains=("conversion", "non-finite"))
            self.assertFalse(output.exists())

    # ------------------------------------------------------ shared real chain
    def test_shared_report_structure_all_executors_ordinary_trace(self):
        report = self.shared_report()
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], fx.PLAN)
        self.assertEqual(report["requested_stage"], "worktree")
        self.assertEqual(report["stage"], "worktree")
        self.assertTrue(report["test_shape"])
        self.assertFalse(report["formal_clean"])
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")
        self.assertEqual(report["steps"], self.default["steps"])
        self.assertEqual(report["layers"],
                         {"source": fx.SOURCE_LAYER,
                          "consumer": fx.CONSUMER_LAYER})
        self.assertEqual(report["counts"]["bound_tensors"], 36)
        self.assertEqual(report["counts"]["converted_payloads"], 2)
        binding = _binding_records(report)
        self.assertEqual(len(binding), 36)
        names = {record.get("name") for record in binding.values()}
        if None not in names:
            self.assertEqual(names, set(fx.TENSOR_ORDER))
        else:
            self.assertEqual(set(binding), set(fx.SHORT_ORDER))
        inputs = report["inputs"]
        if isinstance(inputs, list):
            inputs = dict(zip(fx.ROLES, inputs))
        self.assertEqual(set(inputs), set(fx.ROLES))
        for name in ("shape", "sequence", "state_capacity", "initial_state",
                     "payload_digests", "artifacts"):
            self.assertIn(name, report, name)
        self.assertEqual(report["sequence"]["sha256"],
                         self.default["inputs"]["sha256"])
        self.assertEqual(report["sequence"]["bytes"],
                         self.default["inputs"]["bytes"])
        self.assertEqual(set(_conversion_records(report)), set(fx.ROLES))
        self.assertTrue(report["artifacts"].get("files"))
        if "initial_git" in report:
            self.assertEqual(report["dirty"],
                             report["initial_git"]["dirty"])
            self.assertEqual(report["git_sha"],
                             report["initial_git"]["git_sha"])
        window = report["evidence_window"]
        self.assertTrue(window["stable"])
        if "initial" in window:
            self.assertEqual(window["initial"], window["start"])
            self.assertEqual(window["start"], window["end"])
        sources = {record["relative"]: record
                   for record in window["start"].get("sources") or []}
        relative = str(EXEC_SOURCE.relative_to(ROOT))
        self.assertIn(relative, sources, sorted(sources))
        self.assertEqual(sources[relative]["sha256"],
                         _sha(EXEC_SOURCE.read_bytes()))
        self.assertEqual(len(report["executors"]), len(EXES))
        self.assertEqual(len(report["processes"]), len(EXES) * 2 + 2)
        expected = self.expected()
        aggregate = 0
        for record in report["executors"]:
            self.assertTrue(record["pass"])
            self.assertEqual(record["asan"],
                             record["path"] in {str(path) for path in ASAN_EXES})
            self.assertEqual(len(record["modes"]), 2)
            self.assertEqual({mode["trace"] for mode in record["modes"]},
                             {0, 1})
            for mode in record["modes"]:
                self.assertTrue(mode["pass"])
                self.assertEqual(mode["asan"], record["asan"])
                process = mode["process"]
                parsed = fx.parse_response(
                    process["stdout"], steps=self.default["steps"],
                    trace=mode["trace"], shape=self.default["shape"])
                total = self.assert_chain(parsed, expected, mode["trace"])
                self.assertEqual(mode["comparisons"], total)
                aggregate += total
                self.assertEqual(process["returncode"], 0)
                self.assertEqual(process["stderr"], "")
                self.assertTrue(process["completed"])
                self.assertEqual(process["status"], "exited")
                self.assertEqual(process["stderr_hex"], "")
        self.assertEqual(report["comparisons"]["total"], aggregate)

    def test_one_shared_oracle_full_and_reindex_runtime_steps(self):
        report = self.shared_report()
        self.assertEqual(self.profile["oracle"], 1)
        self.assertEqual(self.profile["run"], 1)
        self.assertEqual(self.profile["convert"], 2)
        for label in ("full", "reindex"):
            self.assertEqual(self.profile.get(label, 0), self.default["steps"],
                             label)
        oracle = report.get("oracle") or {}
        self.assertEqual(oracle.get("steps"), self.default["steps"])
        records = oracle.get("records") or []
        self.assertEqual(len(records), self.default["steps"])
        for position, record in enumerate(records):
            self.assertEqual(record["position"], position)
        state_text = str(oracle.get("state_threading", "")).lower()
        if state_text:
            self.assertIn("state", state_text)
        for key in ("source_runtime_calls", "consumer_runtime_calls",
                    "runtime_calls", "full_runtime_calls",
                    "reindex_calls", "reindex_runtime_calls"):
            if key in oracle:
                self.assertEqual(oracle[key], self.default["steps"], key)

    def test_expected_state_windows_append_and_stay_local(self):
        expected = self.expected()
        head_dim = self.default["shape"][3]
        previous = None
        for position, record in enumerate(expected):
            self.assertEqual(record["next"], position + 1)
            self.assertEqual(record["c_next"], position + 1)
            self.assertEqual(record["pool_position"], position)
            self.assertEqual(record["pool_visible"], position + 1)
            self.assertEqual(record["c_selection_position"], position)
            self.assertEqual(record["c_selection_visible"], position + 1)
            self.assertEqual(record["c_swa_bf16"][-head_dim:],
                             record["c_current_kv_bf16"])
            if previous is not None:
                self.assertEqual(
                    record["main_packed"][:len(previous["main_packed"])],
                    previous["main_packed"])
                self.assertEqual(
                    record["index_scales"][:len(previous["index_scales"])],
                    previous["index_scales"])
                keep = (fx.WINDOW - 1) * head_dim
                self.assertEqual(
                    record["c_swa_bf16"],
                    (previous["c_swa_bf16"]
                     + record["c_current_kv_bf16"])[-keep:])
                self.assertNotEqual(record["swa_bf16"],
                                    record["c_swa_bf16"])
            counts = fx.field_count(self.default["shape"], position)
            self.assertEqual(len(record["c_swa_bf16"]),
                             counts["c_swa_bf16"])
            self.assertEqual(len(record["swa_bf16"]),
                             counts["swa_bf16"])
            previous = record

    def test_direct_executor_ordinary_and_trace_match_independent_fixture(self):
        for trace in (0, 1):
            with self.subTest(trace=trace):
                completed = self.invoke(trace=trace)
                self.assertEqual(completed["returncode"], 0,
                                 completed["stderr"])
                self.assertEqual(completed["stderr"], b"")
                parsed = fx.parse_response(
                    completed["stdout"].decode("utf-8"),
                    steps=self.default["steps"], trace=trace,
                    shape=self.default["shape"])
                self.assert_chain(parsed, self.expected(), trace)
                self.assertEqual(parsed["header"]["source"],
                                 fx.SOURCE_LAYER)
                self.assertEqual(parsed["header"]["consumer"],
                                 fx.CONSUMER_LAYER)
                self.assertEqual(parsed["header"]["trace"], trace)
                self.assertNotIn("layer", parsed["header"])
                for position, record in enumerate(parsed["steps"]):
                    self.assertTrue(all(
                        0 <= value <= 0xFFFFFFFF
                        for value in record["c_selected"]))
                    self.assertEqual(record["c_next"], position + 1)
                    if trace:
                        self.assertEqual(len(record["qr_bf16"]),
                                         self.default["shape"][1])
                        self.assertEqual(len(record["c_qr_bf16"]),
                                         self.default["shape"][1])
                    else:
                        self.assertNotIn("qr_bf16", record)
                        self.assertNotIn("c_qr_bf16", record)

    def test_nine_steps_cross_block_and_reindex_borrows_formal_pool(self):
        expected = self.expected()
        self.assertEqual(len(expected), 9)
        last = expected[-1]
        self.assertEqual(last["next"], 9)
        self.assertEqual(len(last["candidate_blocks"]), 2)
        self.assertEqual(last["candidate_blocks"], (0, 1))
        self.assertEqual(last["pool_visible"], 9)
        self.assertEqual(last["c_selection_visible"], 9)
        self.assertEqual(len(last["c_selected"]), 9)
        completed = self.invoke(trace=1)
        self.assertEqual(completed["returncode"], 0, completed["stderr"])
        parsed = fx.parse_response(
            completed["stdout"].decode("utf-8"), steps=9, trace=1,
            shape=self.default["shape"])
        self.assert_chain(parsed, expected, 1)
        last_wire = parsed["steps"][-1]
        self.assertEqual(last_wire["candidate_blocks"],
                         last["candidate_blocks"])
        self.assertEqual(last_wire["c_selection_position"],
                         last_wire["pool_position"])
        self.assertEqual(last_wire["c_selection_visible"],
                         last_wire["pool_visible"])
        self.assertNotIn("c_candidate_blocks", last_wire)
        self.assertNotIn("c_pool_visible", last_wire)

    def test_wide_shape_five_steps_share_one_oracle(self):
        witness = self.wide
        self.assertEqual(witness["steps"], fx.WIDE_STEPS)
        expected = self.expected(fx.WIDE_SHAPE)
        self.assertEqual(len(expected), fx.WIDE_STEPS)
        result = self.tool_call(
            "run_counted",
            checkpoint=str(witness["checkpoint"]),
            reference=str(witness["reference"]),
            executables=[str(item) for item in EXES],
            steps=witness["steps"], stage="worktree",
            shape=list(witness["shape"]), test_shape=True,
            input_tokens={
                "source": [list(row) for row in witness["source"]],
                "consumer": [list(row) for row in witness["consumer"]]},
            executor_env=TOOL_ENVS,
            asan_exes=[str(path) for path in ASAN_EXES],
            asan_preload=(None if ASAN_PRELOAD is None
                          else str(ASAN_PRELOAD)),
            executor_sources=[str(EXEC_SOURCE)])
        self.assertTrue(result.get("accepted"), result)
        self.assertEqual(result["profile"]["oracle"], 1)
        report = result["report"]
        self.assertEqual(report["steps"], fx.WIDE_STEPS)
        for record in report["executors"]:
            for mode in record["modes"]:
                parsed = fx.parse_response(
                    mode["process"]["stdout"], steps=fx.WIDE_STEPS,
                    trace=mode["trace"], shape=fx.WIDE_SHAPE)
                self.assert_chain(parsed, expected, mode["trace"],
                                  fx.WIDE_SHAPE)
        counts = fx.field_count(fx.WIDE_SHAPE, 0)
        first = parsed["steps"][0]
        self.assertEqual(len(first["c_swa_bf16"]),
                         counts["c_swa_bf16"])
        self.assertEqual(len(first["c_qr_bf16"]), fx.WIDE_SHAPE[1])
        self.assertEqual(len(first["c_hidden_bf16"]), fx.WIDE_SHAPE[0])

    def test_two_inputs_distinct_artificial_and_raw_stream(self):
        report = self.shared_report()
        inputs = report["inputs"]
        if isinstance(inputs, list):
            inputs = dict(zip(fx.ROLES, inputs))
        self.assertEqual(set(inputs), set(fx.ROLES))
        for role, tokens in (("source", self.default["source"]),
                             ("consumer", self.default["consumer"])):
            rows = _input_rows(report, role)
            self.assertEqual(len(rows), self.default["steps"])
            for position, (codes, token) in enumerate(zip(rows, tokens)):
                self.assertEqual(tuple(codes), tuple(token), (role, position))
            self.assertTrue(all(len(set(token)) > 1 for token in rows))
            self.assertTrue(all((code & 0x7F80) != 0x7F80
                                for row in rows for code in row))
        self.assertNotEqual(tuple(self.default["source"][0]),
                            tuple(self.default["consumer"][0]))
        payload = Path(self.default["inputs"]["path"]).read_bytes()
        self.assertEqual(payload[:8], fx.MAGIC)
        self.assertEqual(len(payload), 16 + self.default["steps"]
                         * self.default["shape"][0] * 4)
        self.assertEqual(payload, fx.inputs_bytes(
            self.default["source"], self.default["consumer"]))
        self.assertEqual(fx.primary_file_mode(
            self.default["inputs"]["path"]), 0o600)

    def test_hidden_nan_class_only_and_finite_state_seams(self):
        def record(**overrides):
            value = {name: 0 for name in fx.SCALAR_FIELDS}
            value.update(position=0, next=1, pool_position=0, pool_visible=1,
                         c_next=1, c_selection_position=0,
                         c_selection_visible=1)
            for name in fx.STEP_ORDER + fx.TRACE_FIELDS:
                if name not in value:
                    value[name] = ()
            value.update(overrides)
            return value

        def compare(got, want, trace=0):
            fx.compare_records([got], [want], trace, fx.SHAPE)

        compare(record(hidden_bf16=(0x7FC1,)),
                record(hidden_bf16=(0x7FC2,)))
        compare(record(c_hidden_bf16=(0x7FC1,)),
                record(c_hidden_bf16=(0x7FC2,)))
        for got, want in (
                (record(hidden_bf16=(0x3F81,)),
                 record(hidden_bf16=(0x3F80,))),
                (record(hidden_bf16=(0x7F80,)),
                 record(hidden_bf16=(0x7FC2,))),
                (record(c_current_kv_bf16=(0x7FC1,)),
                 record(c_current_kv_bf16=(0x7FC2,))),
                (record(c_swa_bf16=(0x3F80,)),
                 record(c_swa_bf16=(0x3F81,))),
                (record(selected=(1,)),
                 record(selected=(2,)))):
            with self.subTest(pair=want):
                with self.assertRaises(AssertionError):
                    compare(got, want)

    # ------------------------------------------------------ response protocol
    def test_response_protocol_field_shape_and_metadata(self):
        transforms = {
            "header-order": (
                "lines[0] = lines[0].replace(b'd=32 r=32', b'r=32 d=32')"),
            "header-source": (
                "lines[0] = lines[0].replace(b'source=20', b'source=19')"),
            "header-consumer": (
                "lines[0] = lines[0].replace(b'consumer=24', "
                "b'consumer=25')"),
            "header-steps": (
                "lines[0] = lines[0].replace(b'steps=9', b'steps=8')"),
            "header-trace": (
                "lines[0] = lines[0].replace(b'trace=0', b'trace=1')"),
            "step-number": (
                "lines[1] = lines[1].replace(b' step 0 ', b' step 9 ', 1)"),
            "meta-next": (
                "lines[1] = lines[1].replace(b'next=1', b'next=2', 1)"),
            "meta-c-next": (
                "lines[1] = lines[1].replace(b'c_next=1', b'c_next=2', 1)"),
            "meta-pool-position": (
                "lines[1] = lines[1].replace(b'pool_position=0', "
                "b'pool_position=1', 1)"),
            "meta-pool-visible": (
                "lines[1] = lines[1].replace(b'pool_visible=1', "
                "b'pool_visible=2', 1)"),
            "meta-selection-position": (
                "lines[1] = lines[1].replace(b'c_selection_position=0', "
                "b'c_selection_position=1', 1)"),
            "meta-selection-visible": (
                "lines[1] = lines[1].replace(b'c_selection_visible=1', "
                "b'c_selection_visible=2', 1)"),
            "field-order": (
                "parts = lines[1].split(b' ; ')\n"
                "parts[4], parts[5] = parts[5], parts[4]\n"
                "lines[1] = b' ; '.join(parts)"),
            "field-missing": (
                "parts = lines[1].split(b' ; ')\n"
                "lines[1] = b' ; '.join(parts[:-1])"),
            "field-duplicate": (
                "lines[1] = lines[1] + b' ; main_packed=00'"),
            "field-unknown": (
                "lines[1] = lines[1].replace(b'main_scales=', "
                "b'wrong_scales=', 1)"),
            "field-count-short": (
                "parts = lines[1].split(b' ; ')\n"
                "for i, part in enumerate(parts):\n"
                "    if part.startswith(b'c_selected='):\n"
                "        parts[i] = part[:-8]\n"
                "lines[1] = b' ; '.join(parts)"),
            "field-count-long": (
                "parts = lines[1].split(b' ; ')\n"
                "for i, part in enumerate(parts):\n"
                "    if part.startswith(b'c_swa_bf16='):\n"
                "        parts[i] = part + b'00'\n"
                "lines[1] = b' ; '.join(parts)"),
            "field-width": (
                "parts = lines[1].split(b' ; ')\n"
                "for i, part in enumerate(parts):\n"
                "    if part.startswith(b'c_hidden_bf16='):\n"
                "        parts[i] = part[:-2]\n"
                "lines[1] = b' ; '.join(parts)"),
            "step-count": "lines = lines[:-1]",
            "trailing-blank": "lines = lines + [b'']",
            "extra-line": "lines = lines + [b'garbage']",
        }
        for label, transform in transforms.items():
            path = self.fake_run(label, transform=transform)
            with self.subTest(label=label):
                failure = self.failure({"protocol", "mismatch", "executor"},
                                       self.run_tool, executables=[path])
                records = _process_records(failure.report)
                self.assertTrue(records, failure.report)
                self.assertEqual(records[-1]["returncode"], 0)
        path = self.fake_run(
            "no-prefix",
            transform="lines[0] = lines[0].replace("
                      "b'p0062-reindex-attention-runtime-ckpt-v1 response ', "
                      "b'', 1)")
        failure = self.failure({"protocol", "mismatch"}, self.run_tool,
                               executables=[path])
        self.assertIn("header", failure.detail.lower())

    def test_executor_positive_control_then_descriptor_tamper(self):
        valid = self.invoke(trace=1)
        self.assertEqual(valid["returncode"], 0, valid["stderr"])
        parsed = fx.parse_response(
            valid["stdout"].decode("utf-8"), steps=self.default["steps"],
            trace=1, shape=self.default["shape"])
        self.assert_chain(parsed, self.expected(), 1)
        self.assert_rejected(
            self.invoke(trace=1, argv=[
                "run",
                "--descriptor", self.default["descriptors"][1]["path"],
                "--inputs", self.default["inputs"]["path"],
                "--converted-wo-a", self.default["converted"]["source"]["path"],
                "--converted-consumer-wo-a",
                self.default["converted"]["consumer"]["path"],
                "--trace", "1", "--bogus"]),
            contains="unknown command-line argument")
        base = Path(self.default["descriptors"][1]["path"]).read_text(
        ).splitlines()

        def edit_header(name, value):
            body = list(base)
            pattern = re.compile(rf"(?<!\S){re.escape(name)}=\S+")
            changed, count = pattern.subn(f"{name}={value}", body[0], count=1)
            self.assertEqual(count, 1)
            return "\n".join([changed] + body[1:]) + "\n"

        def edit_row(row_index, field_index, value):
            body = list(base)
            parts = body[row_index].split(" ")
            parts[field_index] = str(value)
            body[row_index] = " ".join(parts)
            return "\n".join(body) + "\n"

        variants = {
            "header-order": "\n".join(
                [base[0].replace("d=32 r=32", "r=32 d=32")] + base[1:]) + "\n",
            "header-source": edit_header("source", 19),
            "header-consumer": edit_header("consumer", 25),
            "header-steps": edit_header("steps", 64),
            "header-trace": edit_header("trace", 2),
            "row-order": "\n".join(
                [base[0], base[2], base[1]] + base[3:]) + "\n",
            "row-key": edit_row(1, 1, "wrong_key"),
            "row-dtype": edit_row(1, 2, "bf16"),
            "row-shape": edit_row(1, 3, "1,1"),
            "row-path": edit_row(1, 4, "zz"),
            "row-offset": edit_row(1, 5, 1 << 20),
            "row-length": edit_row(1, 6, -1),
            "row-missing": "\n".join([base[0]] + base[2:]) + "\n",
            "row-extra": "\n".join(base + [base[-1]]) + "\n",
        }
        keywords = {
            "header-order": "order", "header-source": "source",
            "header-consumer": "consumer", "header-steps": "steps",
            "header-trace": "trace", "row-order": "key", "row-key": "key",
            "row-dtype": "dtype", "row-shape": "shape", "row-path": "hex",
            "row-offset": "interval", "row-length": "length",
            "row-missing": "rows", "row-extra": "rows",
        }
        for label, text in variants.items():
            with self.subTest(label=label):
                target = self.root / (label + ".descriptor")
                fx.write_descriptor(target, text)
                self.assert_rejected(
                    self.invoke(trace=1, descriptor=target),
                    contains=keywords[label])

        payload = Path(self.default["inputs"]["path"]).read_bytes()
        for label, body, keyword in (
                ("input-magic", b"P62SEQ00" + payload[8:], "magic"),
                ("input-length", payload[:-2], "length"),
                ("input-short", payload[:12], "too short"),
                ("converted-length", b"\0\0", "converted")):
            with self.subTest(label=label):
                target = self.root / (label + ".bin")
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                             0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(body)
                if label.startswith("input"):
                    self.assert_rejected(
                        self.invoke(trace=1, inputs=target),
                        contains=keyword)
                else:
                    self.assert_rejected(
                        self.invoke(trace=1, converted={
                            "source": {"path": str(target)},
                            "consumer": self.default["converted"]["consumer"]}),
                        contains=("converted", "length", "wo_a"))

    def test_executor_raw_faults_and_launch_failure_preserve_evidence(self):
        for label, fault, expected_stdout, status in (
                ("exit", "exit", b"partial", 3),
                ("empty", "empty", b"", 0),
                ("garbage", "garbage", b"garbage\n", 0),
                ("partial", "partial",
                 b"p0062-reindex-attention-runtime-ckpt-v1 response op=run",
                 0)):
            path = self.fake_run(label, fault=fault)
            with self.subTest(label=label):
                failure = self.failure(
                    {"executor", "protocol", "io", "mismatch"},
                    self.run_tool, executables=[path])
                records = _process_records(failure.report)
                self.assertTrue(records, failure.report)
                record = records[-1]
                self.assertEqual(record["returncode"], status)
                self.assertEqual(record["stdout_hex"], expected_stdout.hex())
                self.assertEqual(record["stderr_hex"], "")
                if status == 0:
                    self.assertEqual(record["status"], "exited")
        nonexec = self.root / "not-executable"
        nonexec.write_text("not an executable\n")
        nonexec.chmod(0o644)
        failure = self.failure({"executor", "io"}, self.run_tool,
                               executables=[nonexec])
        records = _process_records(failure.report)
        self.assertTrue(records)
        self.assertEqual(records[-1]["status"], "launch")
        self.assertIsNone(records[-1]["returncode"])

    def test_convert_response_is_exact_before_oracle(self):
        path = self.fake_run(
            "bad-convert-response",
            convert_transform="out = out.replace(b'ok ; ', b'OK ; ', 1)")
        failure = self.failure({"protocol", "conversion"},
                               self.run_tool, executables=[path])
        self.assertIsNotNone(failure.report)
        self.assertNotIn("oracle", failure.report)
        self.assertIn("conversion", str(failure.report).lower())

    # ----------------------------------------------------- identity gates
    def test_tool_public_api_contract(self):
        signature = self.tool_call("run_signature")
        self.assertNotIn("executables", signature["parameters"])
        for name in ("checkpoint", "exes", "steps", "reference", "report",
                     "artifacts", "stage", "test_shape", "executor_sources",
                     "asan_exes", "asan_preload", "shape", "executor_env",
                     "progress", "input_tokens"):
            self.assertIn(name, signature["parameters"], name)
        self.assertEqual(signature["required"][:2], ["checkpoint", "exes"])
        for name in ("shape", "executor_env", "progress", "input_tokens"):
            self.assertIn(name, signature["keyword_only"], name)
        targets = self.tool_call("callable_targets")["targets"]
        for name in ("oracle", "load_bindings", "verify_conversion"):
            self.assertIn(name, targets, name)
        self.assertTrue(TOOL.is_file(), TOOL)
        self.assertTrue(FIXTURE.is_file(), FIXTURE)
        self.assertEqual(EXEC_SOURCE.name,
                         "reindex_attention_runtime_ckpt_exec.cpp")

    def test_preloaded_modules_missing_material_and_identity_drift(self):
        for action in ("preloaded_reindex_runtime", "preloaded_full_runtime",
                       "preloaded_attention", "preloaded_kv"):
            with self.subTest(action=action):
                self.failure({None, "identity"}, self.tool_call, action)
        self.failure({None}, self.tool_call, "preloaded_self")
        modules = self.tool_call("module_identities")["modules"]
        for identity in modules.values():
            self.assertEqual(identity.get("loader"), "source-only")
            self.assertFalse(identity.get("preloaded_before_import", True))
        for action, codes in (("source_drift", {"identity"}),
                              ("self_source_check", {None, "identity"}),
                              ("module_drift", {"identity"}),
                              ("self_loader_drift", {"identity"})):
            with self.subTest(action=action):
                failure = self.failure(codes, self.tool_call, action)
                self.assertNotIn("skip", failure.detail.lower())
        self.failure({"io", "argument"}, self.run_tool,
                     executables=[self.root / "missing-executor"])

    def test_required_sources_stay_mandatory_and_import_locked(self):
        explicit = [str(ROOT / "tests/attn/reindex_attention_runtime_exec.cpp")]
        records = self.tool_call("required_source_records",
                                 executor_sources=explicit)
        self.assertEqual(len(records["required"]), 5)
        self.assertTrue(set(records["required"]).issubset(records["paths"]))
        self.assertIn(str(EXEC_SOURCE), records["paths"])
        for kind in ("required", "executor"):
            for missing in (False, True):
                with self.subTest(kind=kind, missing=missing):
                    self.failure({"identity"}, self.tool_call,
                                 "required_source_drift", kind=kind,
                                 missing=missing, executor_sources=explicit)

    def test_key_callable_rebind_and_code_drift_before_runtime(self):
        found = self.tool_call("callable_targets")
        targets = [label for label in found["guarded"]
                   if label in found["targets"]]
        self.assertTrue(targets)
        for target in targets:
            for fault in ("rebind", "code"):
                with self.subTest(target=target, fault=fault):
                    counted = self.failure(
                        {"identity"}, self.run_tool,
                        executables=[EXES[0]], fault=fault, target=target)
                    self.assertIsNotNone(counted.report)

    def test_binding_payload_drift_stops_before_runtime(self):
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.default["checkpoint"]),
            reference=str(self.default["reference"]),
            executables=[str(EXES[0])],
            steps=self.default["steps"], stage="worktree",
            shape=list(self.default["shape"]), test_shape=True,
            input_tokens={
                "source": [list(row) for row in self.default["source"]],
                "consumer": [list(row) for row in self.default["consumer"]]},
            executor_env=_filtered_tool_env([EXES[0]]), binding_drift=True,
            executor_sources=[str(EXEC_SOURCE)])
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "identity")
        self.assertEqual(counted["profile"]["oracle"], 0)
        self.assertIsNotNone(counted["report"])

    def test_synthetic_formal_and_non_test_shape_are_rejected(self):
        witness = self.default
        for label, extra in (
                ("synthetic-formal", dict(stage="formal", test_shape=True)),
                ("small-nontest", dict(stage="worktree", test_shape=False))):
            with self.subTest(label=label):
                counted = self.tool_call(
                    "run_counted",
                    checkpoint=str(witness["checkpoint"]),
                    reference=str(witness["reference"]),
                    executables=[str(EXES[0])],
                    steps=witness["steps"], shape=list(witness["shape"]),
                    input_tokens={
                        "source": [list(row) for row in witness["source"]],
                        "consumer": [list(row)
                                     for row in witness["consumer"]]},
                    executor_env=TOOL_ENVS,
                    executor_sources=[str(EXEC_SOURCE)], **extra)
                self.assertFalse(counted["accepted"])
                self.assertEqual(counted["code"], "argument")
                self.assertEqual(counted["profile"]["oracle"], 0)

    # ------------------------------------------------------------- ASan
    def test_asan_preload_is_scoped_to_marked_child_only(self):
        self.assertNotIn("LD_PRELOAD", os.environ)
        report = self.shared_report()
        self.assertTrue(report["pass"])
        asan = {str(path) for path in ASAN_EXES}
        conversions = _conversion_records(report)
        strict = {
            "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1:exitcode=86",
            "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
        }
        for role in fx.ROLES:
            environment = conversions[role]["process"].get(
                "environment", {})
            if str(Path(EXES[0]).resolve()) in asan:
                self.assertEqual(environment.get("LD_PRELOAD"),
                                 str(ASAN_PRELOAD))
                for key, value in strict.items():
                    self.assertEqual(environment.get(key), value)
            else:
                self.assertNotIn("LD_PRELOAD", environment)
        for record in report["executors"]:
            for mode in record["modes"]:
                environment = mode["process"].get("environment", {})
                if record["path"] in asan:
                    self.assertTrue(record["asan"])
                    self.assertEqual(environment.get("LD_PRELOAD"),
                                     str(ASAN_PRELOAD))
                    for key, value in strict.items():
                        self.assertEqual(environment.get(key), value)
                else:
                    self.assertFalse(record["asan"])
                    self.assertNotIn("LD_PRELOAD", environment)
                    for key in strict:
                        self.assertNotIn(key, environment)
        if not ASAN_EXES:
            preload = self.root / "dummy-preload.so"
            preload.write_bytes(b"not loaded")
            counted = self.tool_call(
                "run_counted", checkpoint=str(self.default["checkpoint"]),
                reference=str(self.default["reference"]),
                executables=[str(EXES[0])],
                steps=self.default["steps"], stage="worktree",
                shape=list(self.default["shape"]), test_shape=True,
                input_tokens={
                    "source": [list(row) for row in self.default["source"]],
                    "consumer": [list(row)
                                 for row in self.default["consumer"]]},
                executor_env=TOOL_ENVS, asan_exes=[],
                asan_preload=str(preload),
                executor_sources=[str(EXEC_SOURCE)])
            self.assertFalse(counted["accepted"])
            self.assertEqual(counted["code"], "argument")
        self.assertNotIn("LD_PRELOAD", os.environ)

    def test_cli_sanitizer_defaults_cli_dispatch_has_no_executor_env(self):
        preload = self.root / "sanitizer-preload-cli.so"
        preload.write_bytes(b"not a real sanitizer runtime\n")
        report = self.root / "cli-dispatch-report.json"
        argv = [
            "--checkpoint", str(self.default["checkpoint"]),
            "--reference", str(self.default["reference"]),
            "--exe", str(EXES[0]),
            "--asan-exe", str(EXES[0]),
            "--asan-preload", str(preload),
            "--steps", str(self.default["steps"]),
            "--stage", "worktree",
            "--executor-source", str(EXEC_SOURCE),
            "--report", str(report)]
        result = self.tool_call("cli_dispatch", argv=argv, report=str(report))
        observed = result["observed"]
        self.assertEqual(observed["checkpoint"],
                         str(self.default["checkpoint"]))
        self.assertEqual(observed["exes"], [str(EXES[0])])
        self.assertEqual(observed["reference"],
                         str(self.default["reference"]))
        self.assertEqual(observed["steps"], self.default["steps"])
        self.assertEqual(observed["stage"], "worktree")
        self.assertFalse(observed["test_shape"])
        self.assertEqual(observed["asan_exes"], [str(EXES[0])])
        self.assertEqual(observed["asan_preload"], str(preload))
        self.assertEqual(observed["executor_sources"], [str(EXEC_SOURCE)])
        self.assertEqual(observed["shape"], list(fx.MODEL_SHAPE))
        self.assertTrue(observed["progress_callable"])
        for name in ("executor_env", "input_tokens", "artifacts", "report"):
            self.assertIsNone(observed[name], name)
        self.assertFalse(result["run_entry_executed"])
        self.assertIsNone(result["returncode"])
        self.assertFalse(result["report_written"])

    def test_cli_sanitizer_defaults_marked_child_strict_and_parent_untouched(
            self):
        strict = {
            "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1:exitcode=86",
            "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
        }
        preload = self.root / "sanitizer-preload-run.so"
        preload.write_bytes(b"not a real sanitizer runtime\n")
        weak = {
            "ASAN_OPTIONS": "detect_leaks=0",
            "UBSAN_OPTIONS": "halt_on_error=0",
            "LD_PRELOAD": str(self.root / "weak-preload.so"),
        }
        executable = str(EXES[0])
        result = self.tool_call(
            "sanitizer_defaults",
            checkpoint=str(self.default["checkpoint"]),
            reference=str(self.default["reference"]),
            executable=executable,
            steps=self.default["steps"],
            shape=list(self.default["shape"]),
            executor_sources=[str(EXEC_SOURCE)],
            scenarios=[
                {"asan_exes": [], "executor_env": None},
                {"asan_exes": [executable],
                 "asan_preload": str(preload)},
                {"asan_exes": [executable],
                 "asan_preload": str(preload),
                 "executor_env": {executable: weak}}])
        scenarios = result["scenarios"]
        self.assertEqual(len(scenarios), 3)
        self.assertEqual([item["stage"] for item in scenarios],
                         ["conversion:source"] * 3)
        for item in scenarios:
            self.assertEqual(item["error_type"], "EvidenceError")
            self.assertEqual(item["context"], "convert-source-woa")
            self.assertEqual(item["processes"], 0)
            self.assertTrue(item["parent_unchanged"])
            self.assertEqual(item["parent_sanitizer"],
                             {"LD_PRELOAD": None, "ASAN_OPTIONS": None,
                              "UBSAN_OPTIONS": None})
            self.assertEqual(item["profile"]["execute_timed"], 1)
            for label in ("oracle", "full", "reindex"):
                self.assertEqual(item["profile"][label], 0, label)
        plain, marked, overridden = scenarios
        self.assertIsNone(plain["environment"])
        self.assertEqual(marked["environment"]["LD_PRELOAD"], str(preload))
        self.assertEqual(overridden["environment"]["LD_PRELOAD"],
                         str(preload))
        for key, value in strict.items():
            self.assertEqual(marked["environment"][key], value)
            self.assertEqual(overridden["environment"][key], value)

    # ------------------------------------------------------------- harness
    def test_new_artifacts_directory_and_private_raw_evidence(self):
        report = self.shared_report()
        artifacts = Path(report["artifacts"]["directory"])
        self.assertTrue(artifacts.is_dir())
        self.assertTrue(report["artifacts"]["files"])
        for path in artifacts.rglob("*"):
            if path.is_file():
                self.assertEqual(path.stat().st_mode & 0o077, 0, path)
                self.assertEqual(path.stat().st_mode & 0o777, 0o600, path)
        existing = self.root / "existing-artifacts"
        existing.mkdir()
        failure = self.failure({"argument", "io"}, self.run_tool,
                               executables=[EXES[0]], artifacts=existing)
        self.assertEqual(failure.report.get("processes", []), [])

    def test_case_filter_requires_every_substring_and_json_summary(self):
        all_tests = unittest.TestLoader().loadTestsFromTestCase(
            type(self))
        self.assertGreater(all_tests.countTestCases(), 0)
        suite = gather(argparse.Namespace(case=["test_shared_report"]))
        self.assertIsNotNone(suite)
        self.assertGreater(suite.countTestCases(), 0)
        for case in (["test_shared_report", "__definitely_absent__"],
                     ["__definitely_absent__"]):
            self.assertIsNone(gather(argparse.Namespace(case=case)))
        missing = fx.process(
            [sys.executable, str(SCRIPT), "--exe",
             str(self.root / "missing")], timeout=120)
        self.assertEqual(missing["returncode"], 2, missing["stderr"])
        unmatched = fx.process(
            [sys.executable, str(SCRIPT), "--exe", str(EXES[0]),
             "--case", "__definitely_absent__"], timeout=120)
        self.assertEqual(unmatched["returncode"], 2, unmatched["stderr"])
        self.assertIn((MARKER + " 0").encode(), unmatched["stdout"])
        selected = gather(argparse.Namespace(
            case=["test_no_skip_no_tool_import"]))
        expected_count = selected.countTestCases()
        summary = fx.process(
            [sys.executable, str(SCRIPT), "--exe", str(EXES[0]),
             "--case", "test_no_skip_no_tool_import", "--json"],
            timeout=1200)
        self.assertEqual(summary["returncode"], 0, summary["stderr"])
        self.assertIn((MARKER + f" {expected_count}").encode(),
                      summary["stdout"])
        self.assertIn(SUMMARY_MARKER.encode(), summary["stdout"])
        payload = json.loads(summary["stdout"].decode().splitlines()[-1])
        self.assertTrue(payload["success"], payload)
        self.assertEqual(payload["cases"], expected_count)
        self.assertEqual(payload["skipped"], 0)
        self.assertEqual(payload["plan"], fx.PLAN)
        self.assertEqual(payload["protocol"], fx.PROTOCOL)
        self.assertEqual(payload["sources"]["fixture"]["sha256"],
                         _sha(FIXTURE.read_bytes()))
        # Harness failure accounting is non-zero for errors and skips.
        clean = unittest.TestResult()
        self.assertEqual(_exit_code(clean), 0)
        broken = unittest.TestResult()
        broken.addError(self, (ValueError, ValueError("boom"), None))
        self.assertEqual(_exit_code(broken), 1)
        skipped = unittest.TestResult()
        skipped.skipped = [(self, "declared")]
        self.assertEqual(_exit_code(skipped), 1)

    def test_no_skip_no_tool_import_and_fixture_direction(self):
        tree = ast.parse(SCRIPT.read_text())
        forbidden = {"skip", "skipTest", "SkipTest", "skipIf", "skipUnless"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                raise AssertionError(f"test file must not skip: {node.attr}")
            if isinstance(node, ast.Name) and node.id in forbidden:
                raise AssertionError(f"test file must not skip: {node.id}")
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(
                        alias.name, "tools.ckpt_reindex_attention_runtime")
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(
                    node.module, "tools.ckpt_reindex_attention_runtime")
        fixture_tree = ast.parse(FIXTURE.read_text())
        modules = set()
        paths = {str(FIXTURE.resolve())}
        for node in ast.walk(fixture_tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                modules.add(module)
                modules.update(f"{module}.{alias.name}"
                               for alias in node.names)
        self.assertNotIn("tools.ckpt_reindex_attention_runtime", modules)
        self.assertNotIn("ref.reindex_attention_runtime", modules)
        self.assertNotIn("ref.reindex_attention_runtime.py", modules)
        self.assertIn("ref.ratio1_attention_runtime", modules)
        self.assertIn("ref.reindex_attention", modules)
        self.assertIn("ckpt_reindex_attention_fixture", modules)
        self.assertIn(str(FIXTURE), paths)
        self.assertEqual(fx.PLAN, "P0062")
        self.assertEqual(fx.PROTOCOL,
                         "p0062-reindex-attention-runtime-ckpt-v1")
        self.assertEqual(fx.MAGIC, b"P62SEQ01")
        self.assertEqual(fx.SOURCE_LAYER, 20)
        self.assertEqual(fx.CONSUMER_LAYER, 24)


def gather(arguments):
    loader = unittest.TestLoader()
    tests = list(loader.loadTestsFromTestCase(ReindexRuntimeCheckpointTests))
    wanted = list(getattr(arguments, "case", []))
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
        description="P0062 layer.20 -> layer.24 runtime checkpoint parity")
    parser.add_argument("--exe", action="append", required=True, type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--json", action="store_true")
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
    result = unittest.TextTestRunner(
        verbosity=2, resultclass=fx.RecordingResult).run(suite)
    code = _exit_code(result)
    if arguments.json:
        summary = fx.summarize(SUMMARY_MARKER, result, SCRIPT, TOOL,
                               EXEC_SOURCE, EXES, ARTIFACTS)
        print(f"{SUMMARY_MARKER} " + json.dumps(summary), flush=True)
        print(json.dumps(summary), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
