#!/usr/bin/env python3
"""P0065 layer.20 ratio-1 Full Block checkpoint and harness gates.

The synthetic checkpoint is the accepted twenty-four-tensor P0064 Attention
binding plus the complete ``layers.20`` FFN group and one same-shape
``layers.0`` FFN decoy.  Truth is built only by
``ratio1_block_ckpt_fixture`` from the reviewed ``ref/ratio1_block.py``
composition; the tool binding selector, oracle, parser and report are never an
expectation.  The fixture is never imported by the tool-loading child, so the
tool's fresh-process gate stays effective.

Run after ``df_ratio1_block_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_ratio1_block.py --exe <exe>
    python3 tests/tools/test_ckpt_ratio1_block.py \\
        --exe <debug> --exe <release> --exe <asan> --asan-exe <asan> \\
        --preload <libasan.so> --artifacts <newdir> --json --case <text>

Every ``--case`` substring must match a method; empty, duplicate and unmatched
filters are argument failures.  No case skips.  Missing material, payload,
protocol, executor, identity and harness faults are non-zero.
"""

import argparse
import ast
import dataclasses
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT.parent))

import ratio1_block_ckpt_fixture as fx  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_ratio1_block.py"
FIXTURE = SCRIPT.parent / "ratio1_block_ckpt_fixture.py"
EXEC_SOURCE = ROOT / "tests" / "block" / "ratio1_block_ckpt_exec.cpp"
PROGRAM = fx.PROGRAM
MARKER = "P0065_CKPT_RATIO1_BLOCK_CASES"
SUMMARY_MARKER = MARKER + "_SUMMARY"
RUN_STEPS = fx.STEPS

EXES = []
ASAN_EXES = set()
PRELOAD = None
ENVS = {}
TOOL_ENVS = {}
ARTIFACTS = None

DRIVER = r'''
import copy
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

TOOL_NAME = "tools.ckpt_ratio1_block"
TOOL_PATH = Path(@ROOT@) / "tools/ckpt_ratio1_block.py"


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


def _target(path):
    value = tool
    for name in path.split("."):
        nxt = getattr(value, name, None)
        if nxt is None and name in ("previous", "base", "helpers"):
            for alternative in ("previous", "base", "helpers"):
                candidate = getattr(value, alternative, None)
                if candidate is not None:
                    nxt = candidate
                    break
        if nxt is None:
            return None
        value = nxt
    return value


def _first(*paths):
    for path in paths:
        value = _target(path)
        if value is not None:
            return value
    return None


def call_mapped(function, mapping):
    signature = inspect.signature(function)
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD
           for parameter in signature.parameters.values()):
        return function(**mapping)
    return function(**{name: value for name, value in mapping.items()
                       if name in signature.parameters})


def profiled(function, returns=None):
    returns = {} if returns is None else returns
    options = {
        "runtime": ("_block_step", "_runtime_step", "_evaluate"),
        "oracle": ("oracle_steps", "oracle_block_steps"),
        "convert": ("verify_conversion",),
        "load_bindings": ("load_bindings",),
        "load_converted": ("_load_converted", "previous._load_converted",
                            "base._load_converted"),
        "save_process": ("_save_process",),
    }
    targets = {}
    for label, paths in options.items():
        for path in paths:
            value = _target(path)
            if value is not None:
                code = getattr(value, "__code__", None)
                if code is not None:
                    targets[code] = label
                break
    counts = {label: 0 for label in options}

    def profiler(frame, event, argument):
        if event == "call":
            label = targets.get(frame.f_code)
            if label is not None:
                counts[label] += 1
        elif event == "return":
            mutate = returns.get(frame.f_code)
            if mutate is not None:
                mutate(argument)

    previous = sys.getprofile()
    sys.setprofile(profiler)
    try:
        value = function()
    except BaseException as error:
        return None, counts, error
    finally:
        sys.setprofile(previous)
    return value, counts, None


def _shape():
    return tuple(request.get("shape", ()))


def _ffn_shape():
    return tuple(request.get("ffn_shape", ()))


def bindings():
    function = _first("load_bindings")
    if function is None:
        raise AssertionError("tool does not expose load_bindings")
    mapping = {
        "checkpoint": request["checkpoint"],
        "reference": request.get("reference"),
        "shape": _shape(), "ffn_shape": _ffn_shape(),
        "test_shape": True,
    }
    return call_mapped(function, mapping)


def conversion_verifier():
    function = _first("verify_conversion")
    if function is None:
        raise AssertionError("tool does not expose verify_conversion")
    return function


def converted(binding):
    path = request["converted"]
    verifier = conversion_verifier()
    loader = _first("_load_converted", "previous._load_converted",
                    "base._load_converted")
    if loader is None:
        raise AssertionError("tool does not expose the converted loader")
    verification = call_mapped(verifier, {
        "binding": binding, "path": path, "converted": path,
        "shape": _shape(), "ffn_shape": _ffn_shape()})
    return call_mapped(loader, {
        "path": path, "binding": binding,
        "process": {"stdout": "", "stderr": "", "returncode": 0,
                    "completed": True},
        "verification": verification, "shape": _shape(),
        "ffn_shape": _ffn_shape()})


def oracle_rows():
    function = _first("input_rows", "input_cases", "input_steps")
    if function is None:
        raise AssertionError("tool does not expose input_rows")
    value = call_mapped(function, {
        "steps": request["steps"], "shape": _shape(),
        "ffn_shape": _ffn_shape()})
    rows = []
    for position, row in enumerate(value):
        def field(name, default=None):
            if isinstance(row, dict):
                return row.get(name, default)
            return getattr(row, name, default)
        rows.append({
            "position": field("position", position),
            "residual_bf16": [int(item) for item in
                              field("residual_bf16", field("residual"))],
            "incoming_pre_bits": [int(item) for item in
                                  field("incoming_pre_bits",
                                        field("incoming_pre"))],
        })
    return rows


def run_kwargs(values):
    kwargs = {
        "steps": values["steps"], "stage": values.get("stage", "worktree"),
        "shape": tuple(values["shape"]),
        "ffn_shape": tuple(values["ffn_shape"]),
        "with_bias_vl": values.get("with_bias_vl", True),
        "test_shape": values.get("test_shape", True),
    }
    for name in ("executor_env", "artifacts", "progress"):
        if values.get(name) is not None:
            kwargs[name] = values[name]
    kwargs["asan_exes"] = [Path(path) for path in values.get("asan_exes", [])]
    if values.get("asan_preload"):
        kwargs["asan_preload"] = Path(values["asan_preload"])
    signature = inspect.signature(tool.run)
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD
           for parameter in signature.parameters.values()):
        return kwargs
    return {name: value for name, value in kwargs.items()
            if name in signature.parameters}


def invoke_run():
    return tool.run(
        request["checkpoint"], request.get("reference"),
        request["executables"], **run_kwargs(request))


try:
    if action == "preloaded_block":
        import ref.ratio1_block  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_ffn":
        import ref.ffn  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_attention":
        import ref.ratio1_attention_sublayer  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_self":
        sys.modules[TOOL_NAME] = types.ModuleType(TOOL_NAME)
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    else:
        tool = load_tool()
        if action == "import_only":
            result = {"modules": sorted(
                name for name in sys.modules
                if name == TOOL_NAME or name.startswith("ref."))}
        elif action == "module_identities":
            function = _first("_modules")
            if function is None:
                raise AssertionError("tool does not expose _modules")
            result = {"modules": function()}
        elif action == "module_drift":
            function = _first("_modules")
            objects = _first("_MODULE_OBJECTS", "_NEW_MODULE_OBJECTS")
            if function is None or not objects:
                raise AssertionError("tool does not expose module identities")
            identities = function()
            name = next(iter(objects))
            sys.modules[name].__spec__ = None
            function()
            result = {"identities": identities}
        elif action == "source_drift":
            function = _first("_source_records")
            if function is None:
                raise AssertionError("tool does not expose _source_records")
            original = tool._SELF_SHA256
            try:
                tool._SELF_SHA256 = "0" * 64
                function()
            finally:
                tool._SELF_SHA256 = original
            result = {"incorrectly_accepted": True}
        elif action == "self_source_check":
            function = _first("_self_source_check")
            if function is None:
                raise AssertionError("tool does not expose _self_source_check")
            original = tool._SELF_SHA256
            try:
                tool._SELF_SHA256 = "0" * 64
                function()
            finally:
                tool._SELF_SHA256 = original
            result = {"incorrectly_accepted": True}
        elif action == "layout":
            function = _first("expected_layout", "layout")
            if function is None:
                raise AssertionError("tool does not expose layout")
            result = {"layout": call_mapped(function, {
                "shape": _shape(), "ffn_shape": _ffn_shape()})}
        elif action == "initial_state":
            function = _first("initial_state")
            if function is None:
                raise AssertionError("tool does not expose initial_state")
            result = {"state": encode(call_mapped(function, {
                "shape": _shape()}))}
        elif action == "input_rows":
            result = {"rows": oracle_rows()}
        elif action == "load_bindings":
            binding = bindings()
            result = {"root": str(binding.root),
                      "revision": binding.revision,
                      "shape": list(binding.shape),
                      "tensors": {
                          name: {field: encode(getattr(tensor, field))
                                 for field in ("name", "path", "offset",
                                               "length", "dtype", "shape",
                                               "codes", "payload_sha256",
                                               "widened_sha256", "read")}
                          for name, tensor in binding.tensors.items()}}
        elif action == "verify_conversion":
            binding = bindings()
            result = {"verification": call_mapped(conversion_verifier(), {
                "binding": binding, "path": request["converted"],
                "converted": request["converted"], "shape": _shape(),
                "ffn_shape": _ffn_shape()})}
        elif action == "oracle_steps":
            binding = bindings()
            value = converted(binding)
            function = _first("oracle_steps", "oracle_block_steps")
            if function is None:
                raise AssertionError("tool does not expose oracle_steps")
            observed, counts, error = profiled(
                lambda: call_mapped(function, {
                    "rows": request["rows"], "inputs": request["rows"],
                    "cases": request["rows"], "binding": binding,
                    "steps": request["steps"], "converted": value,
                    "value": value, "shape": _shape(),
                    "ffn_shape": _ffn_shape(),
                    "with_bias_vl": request.get("with_bias_vl", True),
                    "test_shape": True}))
            if error is not None:
                raise error
            result = {"steps": encode(observed), "profile": counts}
        elif action in ("run_counted", "run_fault", "parent_preload"):
            returns = {}
            drift_hits = {"binding": 0, "converted": 0}
            if request.get("binding_drift"):
                target = _first("load_bindings")
                if target is None:
                    raise AssertionError("tool does not expose load_bindings")
                mode = request["binding_drift"]

                def mutate_binding(value):
                    tensors = value.tensors
                    name = request.get("drift_target") or next(iter(tensors))
                    tensor = tensors[name]
                    if mode == "offset":
                        tensors[name] = dataclasses.replace(
                            tensor, offset=tensor.offset + 2)
                    elif mode == "payload":
                        codes = list(tensor.codes)
                        if not codes:
                            raise AssertionError("drifted tensor has no codes")
                        codes[0] ^= 1
                        tensors[name] = dataclasses.replace(
                            tensor, codes=tuple(codes))
                    else:
                        raise AssertionError("unknown binding drift mode")
                    drift_hits["binding"] += 1

                returns[target.__code__] = mutate_binding
            if request.get("converted_drift"):
                target = _first("_load_converted", "previous._load_converted",
                                "base._load_converted")
                if target is None:
                    raise AssertionError(
                        "tool does not expose the converted loader")

                def mutate_converted(value):
                    value.sha256 = "0" * 64
                    drift_hits["converted"] += 1

                returns[target.__code__] = mutate_converted
            injected = {"done": False}
            if request.get("disable_recorder"):
                target = _first("_save_process")
                if target is None:
                    raise AssertionError("tool does not expose _save_process")
                original = target

                def disabled(*_args, **_kwargs):
                    return []

                tool._save_process = disabled
                injected.update(done=True, target=repr(disabled))
            if request.get("fault"):
                paths = {
                    "runtime": ("_block_step", "_runtime_step", "_evaluate"),
                    "oracle": ("oracle_steps", "oracle_block_steps"),
                    "initial_state": ("initial_state",),
                    "convert": ("_convert", "verify_conversion"),
                    "load_bindings": ("load_bindings",),
                    "load_converted": ("_load_converted",
                                       "previous._load_converted",
                                       "base._load_converted"),
                    "save_process": ("_save_process",),
                }
                option = None
                function = None
                for candidate in paths[request["target"]]:
                    function = _target(candidate)
                    if function is not None:
                        option = candidate
                        break
                if function is None:
                    raise AssertionError(
                        "required seam is missing: " + request["target"])
                owner_path, _, name = option.rpartition(".")
                owner = tool if not owner_path else _target(owner_path)
                original = getattr(owner, name)
                if request["fault"] == "rebind":
                    def replacement(*args, **kwargs):
                        return original(*args, **kwargs)
                    setattr(owner, name, replacement)
                    injected["target"] = repr(replacement)
                else:
                    original.__code__ = _code_drift.__code__
                    injected["target"] = "code"
                injected["done"] = True
            previous_env = os.environ.get("LD_PRELOAD")
            if action == "parent_preload":
                os.environ["LD_PRELOAD"] = "/nonexistent/p0065-parent.so"
            try:
                report, counts, error = profiled(invoke_run, returns)
            finally:
                if action == "parent_preload":
                    if previous_env is None:
                        os.environ.pop("LD_PRELOAD", None)
                    else:
                        os.environ["LD_PRELOAD"] = previous_env
            if error is not None:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error),
                          "report": encode(getattr(error, "report", None)),
                          "profile": counts, "injected": injected["done"],
                          "drift_hits": drift_hits}
            else:
                result = {"accepted": True, "report": encode(report),
                          "profile": counts, "injected": injected["done"],
                          "drift_hits": drift_hits}
        elif action == "write_report":
            writer = _first("_write_report", "_store_report")
            if writer is None:
                raise AssertionError("tool does not expose a report writer")
            writer(request["path"], {"plan": "P0065", "pass": True,
                                     "steps": request.get("steps", 5)})
            result = {"written": True}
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


class Ratio1BlockCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="p0065-ckpt-block-")
        cls.root = Path(cls.temp.name)
        cls.cases = {}
        cls.configs = (
            ("l64-f32", fx.SHAPE, None),
            ("l96-f32", fx.WIDE_SHAPE, None),
            ("l64-bf16", fx.SHAPE, {
                "hc_fn": "BF16", "hc_scale": "BF16", "hc_base": "BF16",
                "attn_norm": "BF16", "hc_ffn_fn": "BF16",
                "hc_ffn_base": "BF16", "hc_ffn_scale": "BF16"}),
        )
        for label, shape, dtypes in cls.configs:
            directory = cls.root / label
            checkpoint, reference, truth = fx.build_checkpoint(
                directory / "valid", shape=shape, hc_dtypes=dtypes)
            rows = fx.input_rows(RUN_STEPS, shape)
            witness = {
                "label": label, "shape": shape, "dtypes": dtypes,
                "checkpoint": checkpoint, "reference": reference,
                "truth": truth, "rows": rows,
                "inputs": fx.write_inputs(directory / "inputs.bin", rows,
                                          shape),
                "converted": fx.write_converted_wo_a(
                    directory / "wo_a.bf16", truth, shape),
                "descriptors": {},
                "expected": None,
            }
            for trace in (0, 1):
                path = directory / f"run-trace{trace}.descriptor"
                witness["descriptors"][trace] = fx.write_descriptor(
                    path, fx.build_descriptor(
                        truth, shape, fx.FFN_SHAPE, RUN_STEPS, trace))
            cls.cases[label] = witness
        cls.default = cls.cases["l64-f32"]
        cls.bf16 = cls.cases["l64-bf16"]
        cls.optional = None
        cls.report = None
        cls.profile = None
        cls.report_error = None

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def witness(self, label=None):
        return type(self).default if label is None else type(self).cases[label]

    def expected(self, witness=None):
        witness = self.witness() if witness is None else witness
        if witness["expected"] is None:
            witness["expected"] = fx.reference_steps(
                witness["rows"], witness["truth"], witness["shape"],
                fx.FFN_SHAPE, True)
        return witness["expected"]

    def optional_witness(self):
        cls = type(self)
        if cls.optional is None:
            directory = cls.root / "no-bias-vl"
            checkpoint, reference, truth = fx.build_checkpoint(
                directory / "valid", shape=fx.SHAPE, bias_vl=False)
            rows = fx.input_rows(RUN_STEPS, fx.SHAPE)
            witness = {
                "label": "no-bias-vl", "shape": fx.SHAPE, "dtypes": None,
                "checkpoint": checkpoint, "reference": reference,
                "truth": truth, "rows": rows,
                "inputs": fx.write_inputs(directory / "inputs.bin", rows,
                                          fx.SHAPE),
                "converted": fx.write_converted_wo_a(
                    directory / "wo_a.bf16", truth, fx.SHAPE),
                "descriptors": {}, "expected": None, "bias_vl": False,
            }
            for trace in (0, 1):
                path = directory / f"run-trace{trace}.descriptor"
                witness["descriptors"][trace] = fx.write_descriptor(
                    path, fx.build_descriptor(
                        truth, fx.SHAPE, fx.FFN_SHAPE, RUN_STEPS, trace,
                        bias_vl=False))
            cls.optional = witness
        return cls.optional

    def expected_for(self, witness):
        if witness.get("bias_vl", True):
            return self.expected(witness)
        if witness["expected"] is None:
            witness["expected"] = fx.reference_steps(
                witness["rows"], witness["truth"], witness["shape"],
                fx.FFN_SHAPE, False)
        return witness["expected"]

    def tool_call(self, action, **payload):
        return tool_call(action, **payload)

    def run_tool(self, witness=None, executables=None, steps=RUN_STEPS,
                 stage="worktree", artifacts=None, executor_env=None,
                 **extra):
        witness = self.witness() if witness is None else witness
        payload = dict(
            checkpoint=str(witness["checkpoint"]),
            reference=str(witness["reference"]),
            executables=([str(EXES[0])] if executables is None
                         else [str(item) for item in executables]),
            steps=steps, stage=stage, shape=list(witness["shape"]),
            ffn_shape=list(fx.FFN_SHAPE),
            with_bias_vl=witness.get("bias_vl", True),
            test_shape=True,
            executor_env=(TOOL_ENVS if executor_env is None else executor_env),
            asan_exes=[str(path) for path in ASAN_EXES],
            asan_preload=(None if PRELOAD is None else str(PRELOAD)),
            artifacts=(None if artifacts is None else str(artifacts)))
        payload.update(extra)
        result = self.tool_call("run_counted", **payload)
        if not result.get("accepted"):
            raise ToolFailure(result)
        return result["report"]

    def shared(self):
        cls = type(self)
        if cls.report_error is not None:
            raise AssertionError(cls.report_error)
        if cls.report is None:
            try:
                artifacts = cls.root / "tool-artifacts"
                result = self.tool_call(
                    "run_counted",
                    checkpoint=str(cls.default["checkpoint"]),
                    reference=str(cls.default["reference"]),
                    executables=[str(item) for item in EXES],
                    steps=RUN_STEPS, stage="worktree",
                    shape=list(cls.default["shape"]),
                    ffn_shape=list(fx.FFN_SHAPE), with_bias_vl=True,
                    test_shape=True,
                    executor_env=TOOL_ENVS,
                    asan_exes=[str(path) for path in ASAN_EXES],
                    asan_preload=(None if PRELOAD is None else str(PRELOAD)),
                    artifacts=str(artifacts))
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
        self.assertNotEqual(failure.kind, "AssertionError", str(failure))
        self.assertNotIn("negative control was accepted",
                         failure.detail.lower(), str(failure))
        if codes is not None:
            self.assertIn(failure.code, codes, str(failure))
        self.assertNotIn("skip", failure.detail.lower())
        self.assertTrue(failure.detail, str(failure))
        return failure

    def invoke(self, witness=None, executable=None, trace=0, descriptor=None,
               inputs=None, converted=None, argv=None):
        witness = self.witness() if witness is None else witness
        executable = Path(EXES[0] if executable is None else executable)
        environment = dict(ENVS.get(str(executable.absolute()), {}))
        arguments = ["run",
                     "--descriptor", str(descriptor or
                                        witness["descriptors"][trace]["path"]),
                     "--inputs", str(inputs or witness["inputs"]["path"]),
                     "--converted-wo-a", str(converted or
                                             witness["converted"]["path"]),
                     "--trace", str(trace)]
        return fx.process([executable, *(argv if argv is not None else arguments)],
                          payload=None, timeout=1200, env=environment)

    def assert_chain(self, parsed, expected, trace, shape=None):
        total, fields = fx.compare_records(
            parsed, expected, trace,
            shape if shape is not None else fx.SHAPE)
        self.assertGreater(total, 0)
        self.assertEqual(len(fields), len(expected))
        for index, record in enumerate(parsed["steps"]):
            self.assertEqual(record["position"], index)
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

    def assert_raw_artifacts(self, directory, process, stem):
        directory = Path(directory)
        request = directory / f"{stem}.descriptor"
        stdout = directory / f"{stem}.stdout.bin"
        stderr = directory / f"{stem}.stderr.bin"
        record = directory / f"{stem}.process.json"
        for path in (request, stdout, stderr, record):
            self.assertTrue(path.is_file(), path)
        saved = json.loads(record.read_text())
        self.assertEqual(saved["returncode"], process["returncode"])
        self.assertEqual(saved["status"], process["status"])
        self.assertEqual(saved["context"], process["context"])
        self.assertEqual(stdout.read_bytes(),
                         bytes.fromhex(process.get("stdout_hex", "")))
        self.assertEqual(stderr.read_bytes(),
                         bytes.fromhex(process.get("stderr_hex", "")))

    def fake_run(self, name, fault=None, transform="", after=""):
        path = self.root / name
        asan = {Path(item).resolve() for item in ASAN_EXES}
        ordinary = [item for item in EXES if Path(item).resolve() not in asan]
        base = Path((ordinary or EXES)[0]).absolute()
        source = (
            f"#!{sys.executable}\n"
            "import os, subprocess, sys\n"
            "args = sys.argv[1:]\n"
            f"base = {str(base)!r}\n"
            f"env = {{**os.environ, **{ENVS.get(str(base), {})!r}}}\n"
            + (f"if args[:1] == ['run'] and {fault!r} == 'exit':\n"
               "    print('partial', end='')\n"
               "    sys.exit(3)\n" if fault == "exit" else "")
            + (f"if args[:1] == ['run'] and {fault!r} == 'empty':\n"
               "    sys.exit(0)\n" if fault == "empty" else "")
            + (f"if args[:1] == ['run'] and {fault!r} == 'garbage':\n"
               "    print('garbage')\n    sys.exit(0)\n"
               if fault == "garbage" else "")
            + (f"if args[:1] == ['run'] and {fault!r} == 'partial':\n"
               "    print('p0065-ratio1-block-ckpt-v1 response "
               "op=run', end='')\n    sys.exit(0)\n"
               if fault == "partial" else "")
            + "process = subprocess.run([base, *args], capture_output=True, "
              "env=env)\n"
              "if process.returncode or process.stderr:\n"
              "    sys.stderr.buffer.write(process.stderr)\n"
              "    sys.exit(process.returncode or 1)\n"
              "lines = process.stdout.splitlines()\n"
            + (("if args[:1] == ['run']:\n"
                + "    " + transform.replace("\n", "\n    ") + "\n")
               if transform else "")
            + "sys.stdout.buffer.write(b'\\n'.join(lines) + b'\\n')\n"
            + (("if args[:1] == ['run']:\n"
                + "    " + after.replace("\n", "\n    ") + "\n")
               if after else "")
        )
        path.write_text(source)
        path.chmod(0o755)
        return path

    # ------------------------------------------------------------- binding
    def test_public_contract_layer_binding_and_decoy(self):
        self.assertEqual(fx.PROTOCOL, "p0065-ratio1-block-ckpt-v1")
        self.assertEqual(fx.MAGIC, b"P65SEQ01")
        self.assertEqual(fx.DECOY_LAYER, 0)
        self.assertEqual(fx.MODEL_FFN_SHAPE, (2304, 384))
        self.assertEqual(fx.FFN_SHAPE, (32, 9))
        self.assertEqual(len(fx.attention.DESCRIPTOR_ORDER), 24)
        self.assertEqual(len(fx.ffn_fixed_order()), 7)
        self.assertEqual(len(fx.shared_order()), 6)
        self.assertEqual(len(fx.expert_order(9)), 54)
        self.assertEqual(len(fx.DESCRIPTOR_ORDER), 24 + 67)
        self.assertEqual(len(fx.decoy_names()), 67)
        self.assertIn(fx.GATE_BIAS_VL, fx.DESCRIPTOR_ORDER)
        self.assertNotIn(fx.GATE_BIAS_VL, fx.decoy_names())
        for name in fx.decoy_names():
            self.assertTrue(name.startswith(f"layers.{fx.DECOY_LAYER}."))
            self.assertNotIn(name, fx.DESCRIPTOR_ORDER)

        witness = self.default
        result = self.tool_call(
            "load_bindings", checkpoint=str(witness["checkpoint"]),
            reference=str(witness["reference"]), shape=list(witness["shape"]),
            ffn_shape=list(fx.FFN_SHAPE))
        tensors = result["tensors"]
        self.assertEqual(tuple(tensors), fx.DESCRIPTOR_ORDER)
        self.assertEqual(len(tensors), len(fx.DESCRIPTOR_ORDER))
        self.assertEqual(tuple(result["shape"]), witness["shape"])
        for name in fx.DESCRIPTOR_ORDER:
            record = tensors[name]
            path, offset, length, dtype, dims = fx.raw_offsets(
                witness["checkpoint"], name)
            self.assertEqual(record["offset"], offset, name)
            self.assertEqual(record["length"], length, name)
            self.assertEqual(record["dtype"], dtype, name)
            self.assertEqual(tuple(record["shape"]), dims, name)
            self.assertEqual(record["payload_sha256"],
                             _sha(witness["truth"][name]["payload"]))
            self.assertEqual(record["read"]["sha256"],
                             _sha(witness["truth"][name]["payload"]))
        for name in fx.decoy_names():
            self.assertNotIn(name, tensors)
            self.assertIn(name, witness["truth"])
        suffixes = {
            fx.GATE_WEIGHT, fx.GATE_BIAS, fx.GATE_BIAS_VL, fx.HC_FN,
            fx.HC_BASE, fx.HC_SCALE, fx.NORM,
            f"{fx.SHARED}.w1.weight", f"{fx.SHARED}.w1.scale",
            f"{fx.EXPERTS}.0.w1.weight", f"{fx.EXPERTS}.0.w3.scale"}
        for name in suffixes:
            decoy = name.replace(f"layers.{fx.LAYER}.",
                                 f"layers.{fx.DECOY_LAYER}.", 1)
            self.assertNotEqual(witness["truth"][name]["payload"],
                                witness["truth"][decoy]["payload"], name)

    def test_ffn_hc_actual_storage_norm_bf16_and_widening(self):
        f32 = self.default
        result = self.tool_call(
            "load_bindings", checkpoint=str(f32["checkpoint"]),
            reference=str(f32["reference"]), shape=list(f32["shape"]),
            ffn_shape=list(fx.FFN_SHAPE))
        for name in (fx.HC_FN, fx.HC_BASE, fx.HC_SCALE):
            record = result["tensors"][name]
            self.assertEqual(record["dtype"], "F32", name)
            self.assertEqual(tuple(record["codes"]),
                             fx._values(f32["truth"][name]["payload"], 4))
            self.assertTrue(any(code & 0xFFFF for code in record["codes"]),
                            name)
        self.assertEqual(result["tensors"][fx.NORM]["dtype"], "BF16")

        witness = self.bf16
        result = self.tool_call(
            "load_bindings", checkpoint=str(witness["checkpoint"]),
            reference=str(witness["reference"]), shape=list(witness["shape"]),
            ffn_shape=list(fx.FFN_SHAPE))
        for name in (fx.HC_FN, fx.HC_BASE, fx.HC_SCALE):
            record = result["tensors"][name]
            self.assertEqual(record["dtype"], "BF16", name)
            raw = witness["truth"][name]["payload"]
            widened = b"".join(
                (int.from_bytes(raw[index:index + 2], "little") << 16)
                .to_bytes(4, "little")
                for index in range(0, len(raw), 2))
            self.assertEqual(record["widened_sha256"], _sha(widened), name)
            self.assertEqual(tuple(record["codes"]),
                             tuple(int.from_bytes(raw[index:index + 2],
                                                  "little") << 16
                                   for index in range(0, len(raw), 2)))

        def norm_f32(entries):
            payload = entries[fx.NORM]["payload"]
            codes = [int.from_bytes(payload[index:index + 2], "little")
                     for index in range(0, len(payload), 2)]
            entries[fx.NORM]["dtype"] = "F32"
            entries[fx.NORM]["payload"] = b"".join(
                (code << 16).to_bytes(4, "little") for code in codes)
            return entries

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "norm-f32", shape=fx.SHAPE, mutate=norm_f32)
        self.assertTrue(self.tool_call(
            "load_bindings", checkpoint=str(self.default["checkpoint"]),
            reference=str(self.default["reference"]),
            shape=list(fx.SHAPE), ffn_shape=list(fx.FFN_SHAPE))["tensors"])
        failure = self.failure(
            {"dtype", "row_layout", "matrix", "binding", "descriptor",
             "shape", "payload"},
            self.tool_call, "load_bindings", checkpoint=str(checkpoint),
            reference=str(reference), shape=list(fx.SHAPE),
            ffn_shape=list(fx.FFN_SHAPE))
        self.assertIn(fx.NORM, failure.detail)
        self.assertIn("dtype", failure.detail.lower())

    def test_ffn_binding_faults_are_specific_and_fail_closed(self):
        shape = fx.SHAPE

        def rename(entries):
            entries[f"layers.19.ffn.gate.weight"] = entries.pop(
                fx.GATE_WEIGHT)
            return entries

        def retype(entries):
            old = entries[fx.GATE_WEIGHT]
            entries[fx.GATE_WEIGHT] = {
                "dtype": "F32", "shape": old["shape"],
                "payload": b"\0\0\0\0" * (len(old["payload"]) // 2)}
            return entries

        def reshape(entries):
            name = f"{fx.EXPERTS}.0.w1.scale"
            rows, cols = entries[name]["shape"]
            entries[name]["shape"] = (rows, cols + 1)
            return entries

        def drop_shared(entries):
            entries.pop(f"{fx.SHARED}.w2.scale")
            return entries

        cases = (
            ("layer", dict(mutate=rename), {"descriptor"},
             (fx.GATE_WEIGHT, "missing")),
            ("dtype", dict(mutate=retype), {"descriptor"},
             (fx.GATE_WEIGHT, "dtype")),
            ("shape", dict(mutate=reshape), {"size_mismatch"},
             (f"{fx.EXPERTS}.0.w1.scale", "32 != 64")),
            ("drop", dict(mutate=drop_shared), {"descriptor"},
             (f"{fx.SHARED}.w2.scale", "missing")),
            ("truncated", dict(truncate_name=fx.GATE_WEIGHT),
             {"incomplete_buffer"},
             ("buffer ends at", "file is")),
            ("alias", dict(alias_offsets=True),
             {"offset_gap"}, ("after cursor", "[")),
        )
        for label, options, expected_codes, context in cases:
            with self.subTest(label=label):
                self.assertTrue(self.tool_call(
                    "load_bindings",
                    checkpoint=str(self.default["checkpoint"]),
                    reference=str(self.default["reference"]),
                    shape=list(shape), ffn_shape=list(fx.FFN_SHAPE))["tensors"])
                checkpoint, reference, _ = fx.build_checkpoint(
                    self.root / ("ffn-bad-" + label), shape=shape, **options)
                failure = self.failure(
                    expected_codes, self.tool_call, "load_bindings",
                    checkpoint=str(checkpoint), reference=str(reference),
                    shape=list(shape), ffn_shape=list(fx.FFN_SHAPE))
                detail = failure.detail.lower()
                self.assertTrue(any(item.lower() in detail for item in context),
                                failure.detail)

    def test_provided_unselected_bias_vl_and_optional_absence(self):
        witness = self.default
        params = fx.params(witness["truth"], witness["shape"], fx.FFN_SHAPE)
        self.assertFalse(params.ffn.image_token)
        self.assertIsNotNone(params.ffn.bias_vl_bits)
        self.assertEqual(len(params.ffn.bias_vl_bits), fx.FFN_SHAPE[1])
        self.assertNotEqual(tuple(params.ffn.bias_bits),
                            tuple(params.ffn.bias_vl_bits))
        expected = self.expected()
        completed = self.invoke(witness=witness, trace=1)
        self.assertEqual(completed["returncode"], 0, completed["stderr"])
        parsed = fx.parse_response(completed["stdout"].decode("utf-8"),
                                   steps=RUN_STEPS, trace=1,
                                   shape=witness["shape"])
        self.assert_chain(parsed, expected, 1)

        def bad_vl(entries):
            payload = entries[fx.GATE_BIAS_VL]["payload"]
            entries[fx.GATE_BIAS_VL]["payload"] = (
                0x7F800000).to_bytes(4, "little") + payload[4:]
            return entries

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "bias-vl-inf", shape=fx.SHAPE, mutate=bad_vl)
        bad_witness = dict(witness, checkpoint=checkpoint, reference=reference)
        failure = self.failure({"oracle", "payload", "input", "nonfinite"},
                               self.run_tool, witness=bad_witness,
                               executables=[EXES[0]])
        self.assertIn("bias", failure.detail.lower())
        self.assertTrue("vl" in failure.detail.lower()
                        or "vision" in failure.detail.lower(),
                        failure.detail)

        optional = self.optional_witness()
        self.assertNotIn(fx.GATE_BIAS_VL, optional["truth"])
        descriptors = fx.build_descriptor(
            optional["truth"], fx.SHAPE, fx.FFN_SHAPE, RUN_STEPS, 0,
            bias_vl=False)
        self.assertNotIn("gate_bias_vl", descriptors)
        result = self.tool_call(
            "load_bindings", checkpoint=str(optional["checkpoint"]),
            reference=str(optional["reference"]), shape=list(fx.SHAPE),
            ffn_shape=list(fx.FFN_SHAPE))
        self.assertNotIn(fx.GATE_BIAS_VL, result["tensors"])
        expected = self.expected_for(optional)
        completed = self.invoke(witness=optional, trace=0)
        self.assertEqual(completed["returncode"], 0, completed["stderr"])
        parsed = fx.parse_response(completed["stdout"].decode("utf-8"),
                                   steps=RUN_STEPS, trace=0,
                                   shape=optional["shape"])
        self.assert_chain(parsed, expected, 0)
        report = self.run_tool(witness=optional)
        self.assertTrue(report["pass"], report)

    # ------------------------------------------------------ shared real chain
    def test_three_configs_ordinary_trace_and_executor_state_chain(self):
        for label, shape, _dtypes in self.configs:
            witness = self.cases[label]
            expected = self.expected(witness)
            self.assertEqual(fx.oracle_kind(shape, fx.FFN_SHAPE), "reference")
            for executable in EXES:
                for trace in (0, 1):
                    with self.subTest(label=label, exe=Path(executable).name,
                                      trace=trace):
                        completed = self.invoke(
                            witness=witness, executable=executable,
                            trace=trace)
                        self.assertEqual(completed["returncode"], 0,
                                         completed["stderr"])
                        self.assertEqual(completed["stderr"], b"")
                        decoded = completed["stdout"].decode("utf-8")
                        parsed = fx.parse_response(
                            decoded, steps=RUN_STEPS, trace=trace,
                            shape=shape)
                        self.assertEqual(parsed["header"]["trace"], trace)
                        self.assertEqual(parsed["header"]["layer"], fx.LAYER)
                        self.assertEqual(parsed["header"]["ffn_i"],
                                         fx.FFN_SHAPE[0])
                        self.assertEqual(parsed["header"]["ffn_e"],
                                         fx.FFN_SHAPE[1])
                        self.assert_chain(parsed, expected, trace, shape)
                        for position, record in enumerate(parsed["steps"]):
                            self.assertEqual(record["next"], position + 1)
                            self.assertEqual(record["pool_position"], position)
                            self.assertEqual(record["pool_visible"],
                                             position + 1)
                            if position:
                                prior = parsed["steps"][position - 1]
                                self.assertEqual(
                                    record["main_packed"][
                                        :len(prior["main_packed"])],
                                    prior["main_packed"])
                                self.assertEqual(
                                    record["index_scales"][
                                        :len(prior["index_scales"])],
                                    prior["index_scales"])
                            if trace == 0:
                                for name in fx.TRACE_FIELDS:
                                    self.assertNotIn(name, record)
                            else:
                                self.assertEqual(
                                    len(record["attention_residual_bf16"]),
                                    fx.H * shape[0])
                                self.assertEqual(
                                    len(record["attention_pre_bits"]), fx.H)

    def test_shared_report_one_trace_profile_and_contract_schema(self):
        report = self.shared()
        self.assertTrue(report["pass"], report)
        self.assertEqual(report.get("plan"), "P0065")
        self.assertEqual(report.get("steps"), RUN_STEPS)
        self.assertNotEqual(report.get("evidence_class"), "formal_clean")
        counts = report.get("counts") or {}
        self.assertEqual(counts.get("bound_tensors"),
                         len(fx.DESCRIPTOR_ORDER))
        self.assertEqual(counts.get("attention_rows"), 24)
        self.assertEqual(counts.get("ffn_rows"),
                         len(fx.DESCRIPTOR_ORDER) - 24)
        self.assertEqual(counts.get("routed_experts"), fx.FFN_SHAPE[1])
        self.assertEqual(len(report.get("binding") or {}),
                         len(fx.DESCRIPTOR_ORDER))
        oracle = report.get("oracle") or {}
        source = str(oracle.get("source", ""))
        self.assertIn("ratio1_block", source)
        self.assertTrue("observe" in source.lower()
                        or "trace" in source.lower(), source)
        self.assertEqual(oracle.get("steps"), RUN_STEPS)
        self.assertEqual(oracle.get("runtime_calls"), RUN_STEPS)
        self.assertEqual(self.profile["oracle"], 1)
        self.assertGreaterEqual(self.profile["convert"], 1)
        self.assertGreaterEqual(self.profile["load_bindings"], 1)
        self.assertGreater((report.get("comparisons") or {}).get("total", 0), 0)
        formal_lengths = {
            "residual_bf16": fx.H * fx.SHAPE[0],
            "next_pre_bits": fx.H,
            "current_kv_bf16": fx.SHAPE[3],
        }
        seam_lengths = {
            "attention_residual_bf16": fx.H * fx.SHAPE[0],
            "attention_pre_bits": fx.H,
        }
        executors = report.get("executors") or []
        self.assertEqual(len(executors), len(EXES))
        for executor in executors:
            self.assertTrue(executor.get("pass"), executor)
            modes = executor.get("modes") or []
            self.assertEqual([mode.get("trace") for mode in modes], [0, 1])
            for mode in modes:
                self.assertEqual((mode.get("process") or {}).get(
                    "returncode"), 0)
                self.assertEqual((mode.get("process") or {}).get("stderr"), "")
                fields = mode.get("fields")
                self.assertIsInstance(fields, dict, mode)
                self.assertEqual(set(fields), {str(position)
                                               for position in range(RUN_STEPS)})
                for position in range(RUN_STEPS):
                    stage = fields[str(position)]
                    counts = fx.field_count(fx.SHAPE, position)
                    for name in ("residual_bf16", "next_pre_bits",
                                 "current_kv_bf16", "selected",
                                 "candidate_blocks", "main_packed",
                                 "main_scales", "index_packed",
                                 "index_scales", "swa_bf16"):
                        self.assertIn(name, stage, (mode.get("trace"),
                                                    position))
                        self.assertEqual(stage[name]["elements"],
                                         counts[name], name)
                    for name, length in formal_lengths.items():
                        self.assertIn(name, stage, (mode.get("trace"),
                                                    position))
                        self.assertEqual(stage[name]["elements"], length, name)
                        self.assertEqual(stage[name]["expected_sha256"],
                                         stage[name]["actual_sha256"], name)
                    if mode.get("trace") == 1:
                        for name, length in seam_lengths.items():
                            self.assertIn(name, stage, position)
                            self.assertEqual(stage[name]["elements"], length,
                                             name)
                            self.assertEqual(stage[name]["expected_sha256"],
                                             stage[name]["actual_sha256"],
                                             name)
                    else:
                        for name in seam_lengths:
                            self.assertNotIn(name, stage, position)
        window = report.get("evidence_window") or {}
        self.assertTrue(window.get("stable"), window)
        sources = {record.get("relative") for record in
                   (window.get("start") or {}).get("sources") or []}
        for relative in ("tools/ckpt_ratio1_block.py",
                         "tests/block/ratio1_block_ckpt_exec.cpp"):
            self.assertIn(relative, sources, sorted(sources))
        modules = (window.get("start") or {}).get("modules") or {}
        for name in ("ref.ratio1_block", "ref.ffn",
                     "ref.ratio1_attention_sublayer",
                     "ref.swa_block"):
            self.assertIn(name, modules, sorted(modules))
            self.assertEqual(modules[name].get("loader"), "source-only", name)
        self.assertNotIn("skip", json.dumps(report).lower())

    # --------------------------------------------------- input/protocol faults
    def test_input_and_conversion_identity_faults(self):
        witness = self.default
        valid = self.invoke(trace=1)
        self.assertEqual(valid["returncode"], 0, valid["stderr"])
        self.assert_chain(
            fx.parse_response(valid["stdout"].decode("utf-8"),
                              steps=RUN_STEPS, trace=1), self.expected(), 1)
        payload = Path(witness["inputs"]["path"]).read_bytes()
        reserved = payload[:12] + (1).to_bytes(4, "little") + payload[16:]
        for label, body, keyword in (
                ("input-magic", fx.MAGIC[:7] + b"0" + payload[8:], "magic"),
                ("input-reserved", reserved, "reserved"),
                ("input-length", payload[:-2], "length"),
                ("input-short", payload[:12], "length")):
            with self.subTest(label=label):
                target = self.root / (label + ".bin")
                target.write_bytes(body)
                self.assert_rejected(self.invoke(trace=1, inputs=target),
                                     contains=keyword)
        self.assert_rejected(
            self.invoke(trace=1, inputs=self.root / "missing-input.bin"),
            contains=("input", "io", "open"))
        converted = Path(witness["converted"]["path"]).read_bytes()
        target = self.root / "converted-short.bf16"
        target.write_bytes(converted[:-2])
        self.assert_rejected(self.invoke(trace=1, converted=target),
                             contains=("converted", "length", "wo_a"))
        target = self.root / "converted-flip.bf16"
        changed = bytearray(converted)
        changed[len(changed) // 2] ^= 1
        target.write_bytes(bytes(changed))
        verification = self.tool_call(
            "verify_conversion", checkpoint=str(witness["checkpoint"]),
            reference=str(witness["reference"]), shape=list(fx.SHAPE),
            ffn_shape=list(fx.FFN_SHAPE),
            converted=str(witness["converted"]["path"]))
        self.assertTrue(verification["verification"]["pass"])
        self.failure({"conversion_mismatch", "conversion"},
                     self.tool_call, "verify_conversion",
                     checkpoint=str(witness["checkpoint"]),
                     reference=str(witness["reference"]),
                     shape=list(fx.SHAPE), ffn_shape=list(fx.FFN_SHAPE),
                     converted=str(target))

    def test_response_protocol_field_shape_and_metadata(self):
        transforms = {
            "header-order": (
                "lines[0] = lines[0].replace(b'ffn_i=32 ffn_e=9', "
                "b'ffn_e=9 ffn_i=32')"),
            "header-layer": (
                "lines[0] = lines[0].replace(b'layer=20', b'layer=0')"),
            "header-ffn-i": (
                "lines[0] = lines[0].replace(b'ffn_i=32', b'ffn_i=64')"),
            "header-ffn-e": (
                "lines[0] = lines[0].replace(b'ffn_e=9', b'ffn_e=8')"),
            "header-trace": (
                "lines[0] = lines[0].replace(b'trace=0', b'trace=1')"),
            "step-number": (
                "lines[1] = lines[1].replace(b' step 0 ', b' step 9 ', 1)"),
            "meta-next": (
                "lines[1] = lines[1].replace(b'next=1', b'next=2', 1)"),
            "field-order": (
                "parts = lines[1].split(b' ; ')\n"
                "parts[4], parts[5] = parts[5], parts[4]\n"
                "lines[1] = b' ; '.join(parts)"),
            "field-missing": (
                "parts = lines[1].split(b' ; ')\n"
                "lines[1] = b' ; '.join(parts[:-1])"),
            "field-duplicate": (
                "lines[1] = lines[1] + b' ; next_pre_bits=00000000'"),
            "field-unknown": (
                "lines[1] = lines[1].replace(b'selected=', "
                "b'wrong_field=', 1)"),
            "field-count": (
                "parts = lines[1].split(b' ; ')\n"
                "for i, part in enumerate(parts):\n"
                "    if part.startswith(b'residual_bf16='):\n"
                "        parts[i] = part + b'00'\n"
                "lines[1] = b' ; '.join(parts)"),
            "field-width": (
                "parts = lines[1].split(b' ; ')\n"
                "for i, part in enumerate(parts):\n"
                "    if part.startswith(b'attention_pre_bits='):\n"
                "        parts[i] = part[:-2]\n"
                "lines[1] = b' ; '.join(parts)"),
            "step-count": "lines = lines[:-1]",
            "trailing-blank": "lines = lines + [b'']",
        }
        for label, transform in transforms.items():
            path = self.fake_run(label, transform=transform)
            with self.subTest(label=label):
                failure = self.failure({"protocol", "mismatch", "executor"},
                                       self.run_tool, executables=[path])
                records = _process_records(failure.report)
                self.assertTrue(records, failure.report)
                self.assertEqual(records[-1]["returncode"], 0)
                self.assertNotIn("skip", failure.detail.lower())

    def test_executor_failures_raw_evidence_and_report_json(self):
        for label, fault, expected_stdout, status in (
                ("exit", "exit", b"partial", 3),
                ("empty", "empty", b"", 0),
                ("garbage", "garbage", b"garbage\n", 0),
                ("partial", "partial",
                 b"p0065-ratio1-block-ckpt-v1 response op=run", 0)):
            path = self.fake_run(label, fault=fault)
            with self.subTest(label=label):
                artifacts = self.root / f"raw-failure-{label}"
                failure = self.failure(
                    {"executor", "protocol", "io", "mismatch"},
                    self.run_tool, executables=[path], artifacts=artifacts)
                records = _process_records(failure.report)
                self.assertTrue(records, failure.report)
                record = records[-1]
                self.assert_raw_artifacts(artifacts, record, "exec0-trace0")
                self.assertEqual(record["returncode"], status)
                self.assertEqual(record["stdout_hex"], expected_stdout.hex())
                self.assertEqual(record["stderr_hex"], "")
        nonexec = self.root / "not-executable"
        nonexec.write_text("not an executable\n")
        nonexec.chmod(0o644)
        failure = self.failure({"executor", "io"}, self.run_tool,
                               executables=[nonexec])
        records = _process_records(failure.report)
        self.assertTrue(records)
        self.assertEqual(records[-1]["status"], "launch")
        self.assertIsNone(records[-1]["returncode"])

        report = self.shared()
        for name in ("plan", "pass", "steps", "counts", "binding",
                     "oracle", "comparisons", "executors",
                     "evidence_window", "processes"):
            self.assertIn(name, report, name)
        self.assertIsInstance(report["pass"], bool)
        self.assertNotIn("skip", str(report.get("failure", "")).lower())

    # ----------------------------------------------------- identity gates
    def test_preloaded_modules_source_alias_and_key_callable_drift(self):
        for action in ("preloaded_block", "preloaded_ffn",
                       "preloaded_attention", "preloaded_self"):
            with self.subTest(action=action):
                self.failure({None, "identity"}, self.tool_call, action)
        modules = self.tool_call("module_identities")["modules"]
        new_modules = ("ref.ratio1_block", "ref.ffn", "ref.swa_block",
                       "tools.ckpt_ratio1_block")
        for name, identity in modules.items():
            self.assertEqual(identity.get("loader"), "source-only", name)
            if name in new_modules:
                self.assertFalse(identity.get("preloaded_before_import", True),
                                 name)
        for action, codes in (("source_drift", {"identity"}),
                              ("self_source_check", {None, "identity"}),
                              ("module_drift", {"identity"})):
            with self.subTest(action=action):
                self.failure(codes, self.tool_call, action)

        for target in ("runtime", "oracle", "convert", "load_bindings",
                       "save_process"):
            for fault in ("rebind", "code"):
                with self.subTest(target=target, fault=fault):
                    counted = self.failure(
                        {"identity"}, self.run_tool, executables=[EXES[0]],
                        fault=fault, target=target)
                    self.assertIsNotNone(counted.report)

        counted = self.tool_call(
            "run_counted",
            checkpoint=str(self.default["checkpoint"]),
            reference=str(self.default["reference"]),
            executables=[str(EXES[0])], steps=RUN_STEPS,
            stage="worktree", shape=list(fx.SHAPE),
            ffn_shape=list(fx.FFN_SHAPE), test_shape=True,
            binding_drift="payload", drift_target=fx.GATE_WEIGHT,
            executor_env=TOOL_ENVS)
        self.assertFalse(counted["accepted"], counted)
        self.assertEqual(counted["code"], "identity")
        self.assertEqual(counted["profile"]["runtime"], 0)
        self.assertGreaterEqual(counted["profile"]["load_bindings"], 1)
        self.assertEqual(counted["drift_hits"]["binding"], 1)
        self.assertIn(fx.GATE_WEIGHT,
                      (counted["report"] or {})["failure"]["detail"])

        counted = self.tool_call(
            "run_counted",
            checkpoint=str(self.default["checkpoint"]),
            reference=str(self.default["reference"]),
            executables=[str(EXES[0])], steps=RUN_STEPS,
            stage="worktree", shape=list(fx.SHAPE),
            ffn_shape=list(fx.FFN_SHAPE), test_shape=True,
            converted_drift=True, executor_env=TOOL_ENVS)
        self.assertFalse(counted["accepted"], counted)
        self.assertEqual(counted["code"], "identity")
        self.assertEqual(counted["profile"]["runtime"], 0)
        self.assertEqual(counted["drift_hits"]["converted"], 1)

        counted = self.tool_call(
            "run_counted",
            checkpoint=str(self.default["checkpoint"]),
            reference=str(self.default["reference"]),
            executables=[str(EXES[0])], steps=RUN_STEPS,
            stage="worktree", shape=list(fx.SHAPE),
            ffn_shape=list(fx.FFN_SHAPE), test_shape=True,
            disable_recorder=True, executor_env=TOOL_ENVS)
        self.assertFalse(counted["accepted"], counted)
        self.assertEqual(counted["code"], "identity")
        self.assertEqual(counted["profile"]["runtime"], 0)
        self.assertEqual((counted["report"] or {})["failure"]["stage"],
                         "identity_initial")

        self.failure({"io", "argument"}, self.run_tool,
                     executables=[self.root / "missing-executor"])

    # -------------------------------------------------------------- ASan
    def test_asan_is_scoped_to_marked_child_and_weak_env_overridden(self):
        self.assertNotIn("LD_PRELOAD", os.environ)
        for name in ("ASAN_OPTIONS", "UBSAN_OPTIONS"):
            self.assertNotIn(name, os.environ)
        if ASAN_EXES:
            weak = {str(path): {
                "ASAN_OPTIONS": "detect_leaks=0",
                "UBSAN_OPTIONS": "halt_on_error=0",
                "LD_PRELOAD": "/weak/inherited.so",
            } for path in ASAN_EXES}
            report = self.run_tool(executables=EXES, executor_env=weak)
        else:
            report = self.shared()
        self.assertTrue(report["pass"])
        asan = {str(Path(path).resolve()) for path in ASAN_EXES}
        strict = {
            "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1:exitcode=86",
            "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
        }
        conversion_environment = (report.get("conversion") or {}).get(
            "process", {}).get("environment", {})
        first = str(Path(EXES[0]).resolve())
        if first in asan:
            self.assertEqual(conversion_environment.get("LD_PRELOAD"),
                             str(PRELOAD))
            for key, value in strict.items():
                self.assertEqual(conversion_environment.get(key), value)
        else:
            self.assertNotIn("LD_PRELOAD", conversion_environment)
        for record in report.get("executors") or []:
            for mode in record.get("modes") or []:
                environment = (mode.get("process") or {}).get(
                    "environment", {})
                if str(Path(record.get("path", "")).resolve()) in asan:
                    self.assertTrue(record.get("asan"))
                    self.assertEqual(environment.get("LD_PRELOAD"),
                                     str(PRELOAD))
                    for key, value in strict.items():
                        self.assertEqual(environment.get(key), value)
                else:
                    self.assertFalse(record.get("asan"))
                    self.assertNotIn("LD_PRELOAD", environment)
                    for key in strict:
                        self.assertNotIn(key, environment)
        if not ASAN_EXES:
            counted = self.tool_call(
                "run_counted",
                checkpoint=str(self.default["checkpoint"]),
                reference=str(self.default["reference"]),
                executables=[str(EXES[0])], steps=RUN_STEPS,
                stage="worktree", shape=list(fx.SHAPE),
                ffn_shape=list(fx.FFN_SHAPE), test_shape=True,
                asan_exes=[], asan_preload=str(self.root / "dummy.so"),
                executor_env=TOOL_ENVS)
            self.assertFalse(counted["accepted"])
            self.assertEqual(counted["code"], "argument")
        self.assertNotIn("LD_PRELOAD", os.environ)

    def test_parent_preload_rejected_and_executor_environment_is_not_leaked(self):
        self.assertNotIn("LD_PRELOAD", os.environ)
        result = self.tool_call(
            "parent_preload",
            checkpoint=str(self.default["checkpoint"]),
            reference=str(self.default["reference"]),
            executables=[str(EXES[0])], steps=RUN_STEPS,
            stage="worktree", shape=list(fx.SHAPE),
            ffn_shape=list(fx.FFN_SHAPE), test_shape=True,
            executor_env=TOOL_ENVS)
        self.assertFalse(result["accepted"], result)
        self.assertEqual(result["profile"]["runtime"], 0)
        self.assertIn(result["code"], {"argument", "identity", "io",
                                       "executor", "protocol"})
        self.assertNotIn("LD_PRELOAD", os.environ)

    # ---------------------------------------------------------- artifacts
    def test_artifacts_nested_raw_retained_and_report_mode(self):
        artifacts = self.root / "new-artifacts"
        result = self.run_tool(executables=EXES, artifacts=artifacts)
        self.assertTrue(result["pass"], result)
        self.assertTrue(artifacts.is_dir())
        files = [path for path in artifacts.rglob("*") if path.is_file()]
        self.assertTrue(files)
        for path in files:
            self.assertEqual(path.stat().st_mode & 0o077, 0, path)
        self.assertTrue((artifacts / "inputs.bin").is_file())
        for trace in (0, 1):
            self.assertTrue(
                (artifacts / f"run-trace{trace}.descriptor").is_file())
        for index, executor in enumerate(result.get("executors") or []):
            for mode in executor.get("modes") or []:
                stem = f"exec{index}-trace{mode['trace']}"
                self.assert_raw_artifacts(artifacts, mode["process"], stem)
        existing = self.root / "existing-artifacts"
        existing.mkdir()
        failure = self.failure({"argument", "io"}, self.run_tool,
                               executables=[EXES[0]], artifacts=existing)
        self.assertEqual(failure.report.get("processes", []), [])

        report_path = self.root / "report.json"
        self.tool_call("write_report", path=str(report_path))
        self.assertTrue(report_path.is_file())
        self.assertEqual(fx.primary_file_mode(report_path), 0o600)
        self.assertRaises(
            ToolFailure, self.tool_call, "write_report", path=str(report_path))
        existing_report = self.root / "existing-report.json"
        existing_report.write_text("{}")
        self.assertRaises(
            ToolFailure, self.tool_call, "write_report",
            path=str(existing_report))
        self.assertEqual(existing_report.read_text(), "{}")
        for target in (existing_report, Path(self.default["checkpoint"]) /
                       "nested-report.json"):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = _cli_main([
                    "--checkpoint", str(self.default["checkpoint"]),
                    "--reference", str(self.default["reference"]),
                    "--exe", str(EXES[0]), "--report", str(target)])
            self.assertEqual(code, 2)
        self.assertEqual(existing_report.read_text(), "{}")
        self.assertFalse((Path(self.default["checkpoint"]) /
                          "nested-report.json").exists())

    # ------------------------------------------------------------ harness
    def test_case_filters_every_match_json_summary_and_no_skip(self):
        loader = unittest.TestLoader()
        cases = list(loader.loadTestsFromTestCase(type(self)))
        self.assertGreater(len(cases), 0)
        suite = gather(argparse.Namespace(case=["test_public_contract"]))
        self.assertIsNotNone(suite)
        self.assertGreater(suite.countTestCases(), 0)
        for case in (["test_public_contract", "__definitely_absent__"],
                     ["__definitely_absent__"], [""]):
            self.assertIsNone(gather(argparse.Namespace(case=case)))
        self.assertIsNotNone(gather(argparse.Namespace(case=[])))
        duplicate = fx.process(
            [sys.executable, str(SCRIPT), "--exe", str(EXES[0]),
             "--case", "test_public_contract",
             "--case", "test_public_contract"], timeout=120)
        self.assertEqual(duplicate["returncode"], 2, duplicate["stderr"])
        self.assertIn((MARKER + " 0").encode(), duplicate["stdout"])
        unknown = fx.process(
            [sys.executable, str(SCRIPT), "--exe", str(EXES[0]),
             "--unknown-option"], timeout=120)
        self.assertEqual(unknown["returncode"], 2, unknown["stderr"])
        missing = fx.process(
            [sys.executable, str(SCRIPT), "--exe", str(self.root / "missing")],
            timeout=120)
        self.assertEqual(missing["returncode"], 2, missing["stderr"])
        unmatched = fx.process(
            [sys.executable, str(SCRIPT), "--exe", str(EXES[0]),
             "--case", "__definitely_absent__"], timeout=120)
        self.assertEqual(unmatched["returncode"], 2, unmatched["stderr"])
        self.assertIn((MARKER + " 0").encode(), unmatched["stdout"])
        selected = gather(argparse.Namespace(
            case=["test_public_contract_layer_binding_and_decoy"]))
        expected_count = selected.countTestCases()
        summary = fx.process(
            [sys.executable, "-I", str(SCRIPT), "--exe", str(EXES[0]),
             "--case", "test_public_contract_layer_binding_and_decoy",
             "--json"], timeout=1800)
        self.assertEqual(summary["returncode"], 0, summary["stderr"])
        self.assertIn((MARKER + f" {expected_count}").encode(),
                      summary["stdout"])
        self.assertIn(SUMMARY_MARKER.encode(), summary["stdout"])
        payload = json.loads(summary["stdout"].decode().splitlines()[-1])
        self.assertTrue(payload["success"], payload)
        self.assertEqual(payload["cases"], expected_count)
        self.assertEqual(payload["skipped"], 0)
        self.assertTrue(payload["identities_complete"], payload)
        self.assertEqual(payload["identity_drift"], [], payload)
        identities = payload["identities"]
        for name in ("test", "fixture", "tool", "executor_source"):
            self.assertFalse(identities[name].get("missing"), name)
            self.assertEqual(identities[name]["sha256"],
                             _sha(Path(identities[name]["path"]).read_bytes()),
                             name)
        self.assertTrue(identities["executables"])
        self.assertTrue(identities["fixtures"])
        self.assertTrue(identities["reference"])
        for record in identities["reference"]:
            self.assertFalse(record.get("missing"), record)
            self.assertEqual(record["sha256"],
                             _sha(Path(record["path"]).read_bytes()), record)

    def test_no_skip_no_tool_import_and_single_reference_trace(self):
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
                    self.assertNotEqual(alias.name, "tools.ckpt_ratio1_block")
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "tools.ckpt_ratio1_block")
        fixture_tree = ast.parse(FIXTURE.read_text())
        top_names = set()
        for node in fixture_tree.body:
            if isinstance(node, ast.Import):
                top_names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                top_names.update(f"{module}.{alias.name}"
                                 for alias in node.names)
        self.assertNotIn("tools.ckpt_ratio1_block", top_names)
        self.assertNotIn("ref.ratio1_block", top_names)
        self.assertIn("ckpt_ratio1_attention_fixture", top_names)
        self.assertIn("ratio1_attention_sublayer_ckpt_fixture", top_names)
        source = FIXTURE.read_text()
        self.assertIn("from ref import ratio1_block as ref_block", source)
        self.assertIn("observe=True", source)
        self.assertEqual(fx.TRACE_FIELDS,
                         ("attention_residual_bf16", "attention_pre_bits"))
        self.assertNotIn("collapsed_bf16", fx.TRACE_FIELDS)
        self.assertNotIn("normalized_bf16", fx.TRACE_FIELDS)

    def test_record_result_failed_subtest_keeps_parent_and_traceback(self):
        class Sample(unittest.TestCase):
            def test_failure(self):
                for index in range(2):
                    with self.subTest(index=index):
                        if index:
                            self.assertEqual(1, 2, "P0065 subtest")

        stream = io.StringIO()
        suite = unittest.TestLoader().loadTestsFromTestCase(Sample)
        result = unittest.TextTestRunner(
            stream=stream, verbosity=0, resultclass=fx.BlockRecordingResult
        ).run(suite)
        identifiers = [identifier for identifier, _ in result.records]
        self.assertEqual(identifiers, [Sample("test_failure").id()])
        self.assertEqual(result.subtest_status.get(identifiers[0]), "fail")
        self.assertEqual(len(result.subtest_failures), 1)
        record = result.subtest_failures[0]
        self.assertEqual(record["test"], identifiers[0])
        self.assertEqual(record["status"], "fail")
        self.assertIn("AssertionError", record["traceback"])
        self.assertIn("test_failure", record["traceback"])
        self.assertIn("P0065 subtest", record["traceback"])
        summary = fx.summarize(
            SUMMARY_MARKER, result, SCRIPT, TOOL, EXEC_SOURCE, EXES)
        self.assertFalse(summary["success"])
        self.assertEqual(summary["failed_subtests"][0]["test"],
                         identifiers[0])


def _cli_main(argv):
    """Invoke the tool CLI in a child so its fresh-process gate runs."""
    completed = fx.process([sys.executable, str(TOOL), *argv], timeout=1200)
    return completed["returncode"]


def gather(arguments):
    loader = unittest.TestLoader()
    tests = list(loader.loadTestsFromTestCase(Ratio1BlockCheckpointTests))
    wanted = list(getattr(arguments, "case", []))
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
    failed_subtest = any(
        status in ("fail", "error")
        for status in getattr(result, "subtest_status", {}).values())
    return 0 if (result.wasSuccessful() and not result.skipped
                 and not failed_subtest) else 1


def main(argv=None):
    global EXES, ASAN_EXES, PRELOAD, ENVS, TOOL_ENVS, ARTIFACTS
    parser = argparse.ArgumentParser(
        description="P0065 layer.20 ratio-1 Full Block checkpoint parity")
    parser.add_argument("--exe", action="append", required=True, type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--preload", "--asan-preload", dest="preload",
                        type=Path)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    arguments = parser.parse_args(argv)
    EXES = [path.resolve() for path in arguments.exe]
    if any(not path.is_file() for path in EXES):
        parser.error("all executors must exist")
    sanitized = [path.resolve() for path in arguments.asan_exe]
    if sanitized and (not arguments.preload or not arguments.preload.is_file()):
        parser.error("--asan-exe requires an existing --preload")
    if any(path not in EXES for path in sanitized):
        parser.error("--asan-exe must identify a supplied --exe")
    ASAN_EXES = set(sanitized)
    PRELOAD = arguments.preload.resolve() if arguments.preload else None
    ENVS = {str(path): {
        "LD_PRELOAD": str(PRELOAD),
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
        verbosity=2, resultclass=fx.BlockRecordingResult).run(suite)
    code = _exit_code(result)
    if arguments.json:
        summary = fx.summarize(SUMMARY_MARKER, result, SCRIPT, TOOL,
                               EXEC_SOURCE, EXES, ARTIFACTS,
                               identities_start=identities_start)
        print(f"{SUMMARY_MARKER} " + json.dumps(summary), flush=True)
        print(json.dumps(summary), flush=True)
        if not summary["success"]:
            code = 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
