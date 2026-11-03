#!/usr/bin/env python3
"""P0061 layer.20 ratio-1 runtime checkpoint continuation and harness gates.

The synthetic checkpoint is the accepted P0058 twenty-tensor binding: thirteen
main-attention tensors (raw FP8 ``wo_a`` plus scale), three retrieval tensors
and four upstream ``ratio1_kv`` BF16 tensors.  This test adds only the new
runtime surface: the ``P61SEQ01`` artificial input stream, the canonical empty
state driven continuously through the new step entry, and the committed
five-field state plus formal attention products.

Truth is built by ``ratio1_attention_runtime_ckpt_fixture`` without reading
tool output.  The L64 wire shape uses the directed independent expectation
modules; the L96 wire shape, whose non-square head width the directed sparse
oracle does not certify, uses the accepted upper-level ``ref`` runtime chain.
The tool's binding selector, oracle, parser and report are never an
expectation.

Run after ``df_ratio1_attention_runtime_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_ratio1_attention_runtime.py --exe <exe>
    python3 tests/tools/test_ckpt_ratio1_attention_runtime.py \\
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

import ratio1_attention_runtime_ckpt_fixture as fx  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_ratio1_attention_runtime.py"
EXEC_SOURCE = ROOT / "tests" / "attn" / "ratio1_attention_runtime_ckpt_exec.cpp"
PROGRAM = "ratio1_attention_runtime_ckpt_exec"
MARKER = "P0061_CKPT_RATIO1_ATTENTION_RUNTIME_CASES"
SUMMARY_MARKER = MARKER + "_SUMMARY"
RUN_STEPS = 5

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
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
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, @ROOT@)
request = json.load(sys.stdin)
action = request["action"]

TOOL_NAME = "tools.ckpt_ratio1_attention_runtime"
TOOL_PATH = Path(@ROOT@) / "tools/ckpt_ratio1_attention_runtime.py"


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


def _target(path):
    value = tool
    for name in path.split("."):
        value = getattr(value, name, None)
        if value is None:
            return None
    return value


def profiled(function):
    paths = {
        "runtime": "_runtime_step",
        "oracle": "oracle_steps",
        "convert": "verify_conversion",
        "dequant": "previous.ref_dequant.dequantize_fp8_weights",
        "load_bindings": "load_bindings",
        "load_converted": "_load_converted",
    }
    targets = {}
    for label, path in paths.items():
        value = _target(path)
        code = getattr(value, "__code__", None)
        if code is not None:
            targets[code] = label
    counts = {label: 0 for label in paths}

    def profiler(frame, event, _argument):
        if event == "call":
            label = targets.get(frame.f_code)
            if label is not None:
                counts[label] += 1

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
    shape = request.get("shape")
    if shape:
        return tool.load_bindings(request["checkpoint"],
                                  request.get("reference"), tuple(shape))
    return tool.load_bindings(request["checkpoint"], request.get("reference"))


def converted(binding, shape):
    path = request["converted"]
    verification = tool.verify_conversion(binding, path, shape)
    return tool._load_converted(
        path, binding, {"stdout": "", "stderr": "", "returncode": 0,
                        "completed": True}, verification, shape)


def run_kwargs(values):
    kwargs = dict(steps=values["steps"], stage=values.get("stage", "worktree"),
                  shape=tuple(values["shape"]),
                  test_shape=values.get("test_shape", False))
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


try:
    if action == "preloaded_import":
        import ref.ratio1_attention_runtime  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_kv":
        import ref.ratio1_kv  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_base":
        import tools.ckpt_ratio1_attention  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_self":
        sys.modules[TOOL_NAME] = types.ModuleType(TOOL_NAME)
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    else:
        tool = load_tool()
        shape = tuple(request.get("shape", ()))
        if action == "import_only":
            result = {"modules": sorted(
                name for name in sys.modules
                if name == TOOL_NAME or name.startswith("ref."))}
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
        elif action == "initial_state":
            result = {"state": encode(tool.initial_state(shape))}
        elif action == "input_tokens":
            result = {"tokens": [list(row) for row in
                                 tool.input_tokens(request["steps"], shape)]}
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
            result = {"verification": tool.verify_conversion(
                binding, request["converted"], shape)}
        elif action == "oracle_steps":
            binding = bindings()
            value = converted(binding, shape)
            observed, counts, error = profiled(
                lambda: tool.oracle_steps(
                    [tuple(row) for row in request["tokens"]], binding,
                    request["steps"], value, shape))
            if error is not None:
                raise error
            result = {"steps": encode(observed), "profile": counts}
        elif action in ("run_counted", "run_fault"):
            if request.get("binding_drift"):
                original_load = tool.load_bindings

                def changed(checkpoint, reference=None, shape=shape):
                    binding = original_load(checkpoint, reference, shape)
                    tensors = dict(binding.tensors)
                    name = next(iter(tensors))
                    tensor = tensors[name]
                    tensors[name] = dataclasses.replace(
                        tensor, offset=tensor.offset + 2)
                    return dataclasses.replace(binding, tensors=tensors)

                tool.load_bindings = changed
            injected = {"done": False, "target": None}
            if request.get("fault"):
                paths = {
                    "runtime": "_runtime_step",
                    "oracle": "oracle_steps",
                    "initial_state": "initial_state",
                    "convert": "verify_conversion",
                    "dequant": "previous.ref_dequant.dequantize_fp8_weights",
                    "load_bindings": "load_bindings",
                    "load_converted": "_load_converted",
                }
                parent_path, _, name = paths[request["target"]].rpartition(".")
                owner = tool if not parent_path else _target(parent_path)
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
            report, counts, error = profiled(
                lambda: tool.run(
                    request["checkpoint"], request.get("reference"),
                    request["executables"], **run_kwargs(request)))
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


class Ratio1RuntimeCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="p0061-ckpt-runtime-")
        cls.root = Path(cls.temp.name)
        cls.cases = {}
        for shape in fx.SMALL_SHAPES:
            name = f"shape-{shape[3]}"
            directory = cls.root / name
            checkpoint, reference, truth = fx.build_checkpoint(
                directory / "valid", shape=shape)
            tokens = fx.tokens_for(RUN_STEPS, shape)
            witness = {
                "shape": shape, "checkpoint": checkpoint,
                "reference": reference, "truth": truth, "tokens": tokens,
                "inputs": fx.write_inputs(directory / "inputs.bin", tokens),
                "converted": fx.write_converted_wo_a(
                    directory / "wo_a.bf16", truth, shape),
                "descriptors": {},
                "expected": None,
            }
            for trace in (0, 1):
                path = directory / f"run-trace{trace}.descriptor"
                witness["descriptors"][trace] = fx.write_descriptor(
                    path, fx.build_descriptor(truth, shape, RUN_STEPS, trace))
            cls.cases[shape] = witness
        cls.default = cls.cases[fx.SHAPE]
        cls.report = None
        cls.profile = None
        cls.report_error = None

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def witness(self, shape=None):
        return type(self).default if shape is None else type(self).cases[shape]

    def expected(self, shape=None):
        witness = self.witness(shape)
        if witness["expected"] is None:
            witness["expected"] = fx.reference_steps(
                witness["tokens"], witness["truth"], witness["shape"])
        return witness["expected"]

    def tool_call(self, action, **payload):
        return tool_call(action, **payload)

    def run_tool(self, witness=None, executables=None, steps=RUN_STEPS,
                 stage="worktree", artifacts=None, **extra):
        witness = self.witness() if witness is None else witness
        payload = dict(
            checkpoint=str(witness["checkpoint"]),
            reference=str(witness["reference"]),
            executables=([str(EXES[0])] if executables is None
                         else [str(item) for item in executables]),
            steps=steps, stage=stage, shape=list(witness["shape"]),
            test_shape=True, executor_env=TOOL_ENVS,
            asan_exes=[str(path) for path in ASAN_EXES],
            asan_preload=(None if ASAN_PRELOAD is None
                          else str(ASAN_PRELOAD)),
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
                    shape=list(cls.default["shape"]), test_shape=True,
                    executor_env=TOOL_ENVS,
                    asan_exes=[str(path) for path in ASAN_EXES],
                    asan_preload=(None if ASAN_PRELOAD is None
                                  else str(ASAN_PRELOAD)),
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
        if codes is not None:
            self.assertIn(failure.code, codes, str(failure))
        self.assertNotIn("skip", failure.detail.lower())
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
            self.witness(shape)["shape"] if shape is not None else fx.SHAPE)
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
        base = Path(EXES[0]).absolute()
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
               "    print('p0061-ratio1-attention-runtime-ckpt-v1 response "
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
    def test_binding_exact_twenty_layer20_tensors_no_wgate(self):
        witness = self.default
        result = self.tool_call(
            "load_bindings", checkpoint=str(witness["checkpoint"]),
            reference=str(witness["reference"]), shape=list(witness["shape"]))
        tensors = result["tensors"]
        self.assertEqual(tuple(tensors), fx.DESCRIPTOR_ORDER)
        self.assertEqual(len(tensors), 20)
        self.assertEqual(len(fx.MAIN_ORDER), 13)
        self.assertEqual(len(fx.RETRIEVAL_ORDER), 3)
        self.assertEqual(len(fx.UPSTREAM_ORDER), 4)
        joined = " ".join(tensors)
        for forbidden in ("wgate", "wo_a.bf16"):
            self.assertNotIn(forbidden, joined)
        self.assertEqual(tuple(result["shape"]), witness["shape"])
        for name in fx.DESCRIPTOR_ORDER:
            record = tensors[name]
            path, offset, length, dtype, dims = fx.raw_offsets(
                witness["checkpoint"], name)
            self.assertEqual(record["offset"], offset, name)
            self.assertEqual(record["length"], length, name)
            self.assertEqual(record["dtype"], dtype, name)
            self.assertEqual(tuple(record["shape"]), dims, name)
            self.assertEqual(len(record["codes"]), fx._product(dims))
            self.assertEqual(record["payload_sha256"],
                             _sha(witness["truth"][name]["payload"]))
            self.assertEqual(record["read"]["sha256"],
                             _sha(witness["truth"][name]["payload"]))

    def test_layout_small_and_model_shapes(self):
        for shape in (fx.MODEL_SHAPE, *fx.SMALL_SHAPES):
            independent = fx.layout(shape)
            declared = self.tool_call(
                "layout", shape=list(shape))["layout"]
            self.assertEqual(set(declared), set(fx.DESCRIPTOR_ORDER))
            for name in fx.DESCRIPTOR_ORDER:
                runtime, dims, storage, nbytes = independent[name]
                got = declared[name]
                self.assertEqual(tuple(got[1]), dims, name)
                self.assertEqual(got[2], storage, name)
                self.assertEqual(got[3], nbytes, name)
        model = self.tool_call("layout", shape=list(fx.MODEL_SHAPE))["layout"]
        self.assertEqual(tuple(model[fx.WQA][1]), (1280, 5120))
        self.assertEqual(model[fx.WQB][3], 32768 * 1280)
        self.assertEqual(tuple(model[fx.WOA][1]), (8192, 4096))
        self.assertEqual(model[fx.WOA][3], 8192 * 4096)
        converted = fx.conversion_layout(fx.MODEL_SHAPE)
        self.assertEqual(converted["bytes"], 8192 * 4096 * 2)
        self.assertEqual(converted["elements"], 8192 * 4096)

    def test_binding_wrong_name_dtype_shape_length_truncate(self):
        def rename(entries):
            entries["layers.19.attn.wq_a.weight"] = entries.pop(fx.WQA)
            return entries

        def drop(entries):
            entries.pop(fx.IWPROJ)
            return entries

        def retype(entries):
            entries[fx.WQB]["dtype"] = "BF16"
            entries[fx.WQB]["payload"] = bytes(
                len(entries[fx.WQB]["payload"]) * 2)
            return entries

        def reshape(entries):
            entries[fx.IWQB]["shape"] = (fx.SHAPE[6], fx.SHAPE[1])
            return entries

        def short_header(entries):
            entries[fx.WKV]["header_offsets"] = (
                0, len(entries[fx.WKV]["payload"]) - 1)
            return entries

        cases = (("layer", dict(mutate=rename)),
                 ("drop", dict(mutate=drop)),
                 ("dtype", dict(mutate=retype)),
                 ("shape", dict(mutate=reshape)),
                 ("length", dict(mutate=short_header)),
                 ("alias", dict(alias_offsets=True)),
                 ("truncated", dict(truncate_name=fx.WOA)))
        codes = {"dtype", "matrix", "shape", "descriptor", "binding",
                 "length", "row_layout", "structure", "size_mismatch",
                 "io", "incomplete_buffer", "offset", "offset_gap",
                 "overlap", "alias", "missing", "unexpected", "index_json",
                 "index_unknown_shard", "index_extra_tensor", "short_read"}
        for label, options in cases:
            with self.subTest(label=label):
                checkpoint, reference, _ = fx.build_checkpoint(
                    self.root / ("bad-" + label), **options)
                self.failure(codes, self.tool_call, "load_bindings",
                             checkpoint=str(checkpoint),
                             reference=str(reference),
                             shape=list(fx.SHAPE))

    def test_wo_a_conversion_independent_bytes(self):
        witness = self.default
        expected = fx.conversion_expectation(
            witness["truth"], witness["shape"])
        result = self.tool_call(
            "verify_conversion", checkpoint=str(witness["checkpoint"]),
            reference=str(witness["reference"]), shape=list(witness["shape"]),
            converted=str(witness["converted"]["path"]))
        verification = result["verification"]
        self.assertTrue(verification["pass"])
        self.assertEqual(verification["elements"],
                         fx.conversion_layout(witness["shape"])["elements"])
        self.assertEqual(verification["bytes"], len(expected["data"]))
        self.assertEqual(verification["sha256"],
                         expected["converted_sha256"])
        self.assertNotEqual(expected["converted_sha256"],
                            _sha(witness["truth"][fx.WOA]["payload"]
                                 + witness["truth"][fx.WOA_SCALE]["payload"]))

    # ------------------------------------------------------ shared real chain
    def test_canonical_empty_state_and_artificial_inputs(self):
        for shape in fx.SMALL_SHAPES:
            witness = self.witness(shape)
            state = self.tool_call(
                "initial_state", shape=list(shape))["state"]
            self.assertEqual(state["next_position"], 0)
            for name in fx.STATE_FIELDS:
                self.assertEqual(state[name], [], name)
            tokens = self.tool_call(
                "input_tokens", steps=RUN_STEPS, shape=list(shape))["tokens"]
            self.assertEqual(len(tokens), RUN_STEPS)
            self.assertEqual(len({tuple(row) for row in tokens}), RUN_STEPS)
            for position, row in enumerate(tokens):
                self.assertEqual(len(row), shape[0])
                self.assertEqual(tuple(row), witness["tokens"][position])
                self.assertTrue(all((code & 0x7F80) != 0x7F80
                                    for code in row))
            self.assertEqual(witness["inputs"]["bytes"],
                             16 + RUN_STEPS * shape[0] * 2)
            self.assertEqual(
                Path(witness["inputs"]["path"]).read_bytes()[:8], fx.MAGIC)
            self.assertEqual(fx.primary_file_mode(witness["inputs"]["path"]),
                             0o600)

    def test_continuous_runtime_l64_independent_expectation(self):
        self._continuous(fx.SHAPE)

    def test_continuous_runtime_l96_reference_expectation(self):
        self._continuous(fx.WIDE_SHAPE)

    def _continuous(self, shape):
        witness = self.witness(shape)
        expected = self.expected(shape)
        self.assertEqual(fx.oracle_kind(shape),
                         "independent" if shape[3] == 64 else "reference")
        for trace in (0, 1):
            with self.subTest(trace=trace):
                completed = self.invoke(witness=witness, trace=trace)
                self.assertEqual(completed["returncode"], 0,
                                 completed["stderr"])
                self.assertEqual(completed["stderr"], b"")
                parsed = fx.parse_response(
                    completed["stdout"].decode("utf-8"), steps=RUN_STEPS,
                    trace=trace, shape=shape)
                total = self.assert_chain(parsed, expected, trace, shape)
                self.assertGreater(total, 0)
                self.assertEqual(parsed["header"]["trace"], trace)
                self.assertEqual(parsed["header"]["layer"], fx.LAYER)
                for position, record in enumerate(parsed["steps"]):
                    self.assertEqual(record["next"], position + 1)
                    self.assertEqual(record["pool_position"], position)
                    self.assertEqual(record["pool_visible"], position + 1)
                    if trace == 0:
                        self.assertNotIn("qr_bf16", record)
                    else:
                        self.assertEqual(len(record["qr_bf16"]), shape[1])

    def test_full_valid_state_formal_pool_output_and_qr(self):
        witness = self.default
        expected = self.expected()
        completed = self.invoke(trace=1)
        self.assertEqual(completed["returncode"], 0, completed["stderr"])
        parsed = fx.parse_response(
            completed["stdout"].decode("utf-8"), steps=RUN_STEPS, trace=1,
            shape=witness["shape"])
        last = parsed["steps"][-1]
        wanted = expected[-1]
        counts = fx.field_count(witness["shape"], RUN_STEPS - 1)
        self.assertEqual(last["next"], RUN_STEPS)
        self.assertEqual(last["pool_position"], RUN_STEPS - 1)
        self.assertEqual(last["pool_visible"], RUN_STEPS)
        self.assertEqual(len(last["main_packed"]), counts["main_packed"])
        self.assertEqual(len(last["main_scales"]), counts["main_scales"])
        self.assertEqual(len(last["index_packed"]), counts["index_packed"])
        self.assertEqual(len(last["index_scales"]), counts["index_scales"])
        self.assertEqual(len(last["swa_bf16"]), counts["swa_bf16"])
        self.assertEqual(last["swa_bf16"],
                         wanted["swa_bf16"])
        self.assertEqual(len(last["hidden_bf16"]), witness["shape"][0])
        self.assertEqual(len(last["current_kv_bf16"]), witness["shape"][3])
        self.assertEqual(len(last["selected"]),
                         min(fx.TOPK, RUN_STEPS))
        self.assertEqual(len(last["candidate_blocks"]),
                         fx.geometry(RUN_STEPS - 1)["pool_blocks"])
        self.assertEqual(len(last["qr_bf16"]), witness["shape"][1])
        previous = expected[-2]
        self.assertEqual(last["main_packed"][:len(previous["main_packed"])],
                         previous["main_packed"])
        self.assertEqual(last["index_scales"][:len(previous["index_scales"])],
                         previous["index_scales"])

    def test_source_closure_includes_executor_and_production_fixtures(self):
        report = self.shared()
        window = report.get("evidence_window") or {}
        start = window.get("start") or {}
        sources = {record.get("relative"): record
                   for record in start.get("sources") or []}
        required = (
            "tests/attn/ratio1_attention_runtime_ckpt_exec.cpp",
            "tests/attn/ratio1_attention_production_fixture.h",
            "tests/attn/ratio1_kv_production_fixture.h",
        )
        for relative in required:
            self.assertIn(relative, sources, sorted(sources))
            self.assertEqual(sources[relative].get("sha256"),
                             _sha((ROOT / relative).read_bytes()), relative)

    def test_ordinary_and_trace_share_one_oracle_all_executors(self):
        report = self.shared()
        self.assertTrue(report["pass"])
        self.assertEqual(self.profile["runtime"], RUN_STEPS)
        self.assertEqual(self.profile["oracle"], 1)
        self.assertEqual(self.profile["convert"], 1)
        expected = self.expected()
        for executable in EXES:
            for trace in (0, 1):
                completed = self.invoke(trace=trace)
                self.assertEqual(completed["returncode"], 0,
                                 completed["stderr"])
                parsed = fx.parse_response(
                    completed["stdout"].decode("utf-8"), steps=RUN_STEPS,
                    trace=trace, shape=fx.SHAPE)
                self.assert_chain(parsed, expected, trace)
        executors = report.get("executors") or []
        if executors:
            self.assertEqual(len(executors), len(EXES))
            for record in executors:
                self.assertTrue(record.get("pass"), record)
                modes = record.get("modes") or []
                self.assertEqual([mode.get("trace") for mode in modes],
                                 [0, 1])

    def test_executor_positive_control_then_descriptor_tamper(self):
        valid = self.invoke(trace=1)
        self.assertEqual(valid["returncode"], 0, valid["stderr"])
        parsed = fx.parse_response(
            valid["stdout"].decode("utf-8"), steps=RUN_STEPS, trace=1,
            shape=fx.SHAPE)
        self.assert_chain(parsed, self.expected(), 1)
        self.assert_rejected(
            self.invoke(trace=1, argv=[
                "run",
                "--descriptor", self.default["descriptors"][1]["path"],
                "--inputs", self.default["inputs"]["path"],
                "--converted-wo-a", self.default["converted"]["path"],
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
            "header-layer": edit_header("layer", 19),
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
            "header-order": "order", "header-layer": "layer",
            "header-steps": "steps", "header-trace": "trace",
            "row-order": "key", "row-key": "key", "row-dtype": "dtype",
            "row-shape": "shape", "row-path": "hex", "row-offset": "interval",
            "row-length": "length", "row-missing": "rows",
            "row-extra": "rows",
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
                ("input-magic", b"P61SEQ00" + payload[8:], "magic"),
                ("input-length", payload[:-2], "length"),
                ("input-short", payload[:12], "length"),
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
                        self.invoke(trace=1, converted=target),
                        contains=("converted", "length", "wo_a"))

    # ------------------------------------------------------ response protocol
    def test_response_protocol_field_shape_and_metadata(self):
        transforms = {
            "header-order": (
                "lines[0] = lines[0].replace(b'd=32 r=32', b'r=32 d=32')"),
            "header-layer": (
                "lines[0] = lines[0].replace(b'layer=20', b'layer=19')"),
            "header-steps": (
                "lines[0] = lines[0].replace(b'steps=5', b'steps=4')"),
            "header-trace": (
                "lines[0] = lines[0].replace(b'trace=0', b'trace=1')"),
            "step-number": (
                "lines[1] = lines[1].replace(b' step 0 ', b' step 9 ', 1)"),
            "meta-next": (
                "lines[1] = lines[1].replace(b'next=1', b'next=2', 1)"),
            "meta-pool-position": (
                "lines[1] = lines[1].replace(b'pool_position=0', "
                "b'pool_position=1', 1)"),
            "meta-pool-visible": (
                "lines[1] = lines[1].replace(b'pool_visible=1', "
                "b'pool_visible=2', 1)"),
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
                "    if part.startswith(b'selected='):\n"
                "        parts[i] = part[:-8]\n"
                "lines[1] = b' ; '.join(parts)"),
            "field-count-long": (
                "parts = lines[1].split(b' ; ')\n"
                "for i, part in enumerate(parts):\n"
                "    if part.startswith(b'hidden_bf16='):\n"
                "        parts[i] = part + b'00'\n"
                "lines[1] = b' ; '.join(parts)"),
            "field-width": (
                "parts = lines[1].split(b' ; ')\n"
                "for i, part in enumerate(parts):\n"
                "    if part.startswith(b'hidden_bf16='):\n"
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
                      "b'p0061-ratio1-attention-runtime-ckpt-v1 response ', "
                      "b'', 1)")
        failure = self.failure({"protocol", "mismatch"}, self.run_tool,
                               executables=[path])
        self.assertIn("header", failure.detail.lower())

    def test_executor_raw_faults_and_launch_failure_preserve_evidence(self):
        for label, fault, expected_stdout, status in (
                ("exit", "exit", b"partial", 3),
                ("empty", "empty", b"", 0),
                ("garbage", "garbage", b"garbage\n", 0),
                ("partial", "partial",
                 b"p0061-ratio1-attention-runtime-ckpt-v1 response op=run", 0)):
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

    # ----------------------------------------------------- identity gates
    def test_preloaded_modules_missing_material_and_identity_drift(self):
        self.failure({None, "identity"}, self.tool_call, "preloaded_import")
        self.failure({None, "identity"}, self.tool_call, "preloaded_kv")
        self.failure({None}, self.tool_call, "preloaded_base")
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

    def test_key_callable_rebind_and_code_drift_before_runtime(self):
        witness = self.default
        for target in ("runtime", "oracle", "initial_state", "convert",
                       "dequant", "load_bindings", "load_converted"):
            for fault in ("rebind", "code"):
                with self.subTest(target=target, fault=fault):
                    counted = self.failure(
                        {"identity"}, self.run_tool,
                        witness=witness, executables=[EXES[0]],
                        fault=fault, target=target)
                    self.assertIsNotNone(counted.report)

    def test_binding_payload_and_source_drift_stop_before_runtime(self):
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.default["checkpoint"]),
            reference=str(self.default["reference"]), executables=[str(EXES[0])],
            steps=RUN_STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, binding_drift=True, executor_env=TOOL_ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "identity")
        self.assertEqual(counted["profile"]["runtime"], 0)
        self.assertIsNotNone(counted["report"])

    # ------------------------------------------------------------- ASan
    def test_asan_preload_is_scoped_to_marked_child_only(self):
        self.assertNotIn("LD_PRELOAD", os.environ)
        report = self.shared()
        self.assertTrue(report["pass"])
        asan = {str(path) for path in ASAN_EXES}
        conversion_environment = (report.get("conversion") or {}).get(
            "process", {}).get("environment", {})
        if str(Path(EXES[0]).resolve()) in asan:
            self.assertEqual(conversion_environment.get("LD_PRELOAD"),
                             str(ASAN_PRELOAD))
        else:
            self.assertNotIn("LD_PRELOAD", conversion_environment)
        strict_options = {
            "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1:exitcode=86",
            "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
        }
        if str(Path(EXES[0]).resolve()) in asan:
            for key, value in strict_options.items():
                self.assertEqual(conversion_environment.get(key), value)
        for record in report.get("executors") or []:
            for mode in record.get("modes") or []:
                environment = (mode.get("process") or {}).get(
                    "environment", {})
                if record.get("path") in asan:
                    self.assertTrue(record.get("asan"))
                    self.assertEqual(environment.get("LD_PRELOAD"),
                                     str(ASAN_PRELOAD))
                    for key, value in strict_options.items():
                        self.assertEqual(environment.get(key), value)
                else:
                    self.assertFalse(record.get("asan"))
                    self.assertNotIn("LD_PRELOAD", environment)
                    for key in strict_options:
                        self.assertNotIn(key, environment)
        if not ASAN_EXES:
            preload = self.root / "dummy-preload.so"
            preload.write_bytes(b"not loaded")
            counted = self.tool_call(
                "run_counted", checkpoint=str(self.default["checkpoint"]),
                reference=str(self.default["reference"]),
                executables=[str(EXES[0])], steps=RUN_STEPS,
                stage="worktree", shape=list(fx.SHAPE), test_shape=True,
                asan_exes=[], asan_preload=str(preload),
                executor_env=TOOL_ENVS)
            self.assertFalse(counted["accepted"])
            self.assertEqual(counted["code"], "argument")
        self.assertNotIn("LD_PRELOAD", os.environ)

    # ------------------------------------------------------------- harness
    def test_new_artifacts_directory_and_private_raw_evidence(self):
        artifacts = self.root / "new-artifacts"
        result = self.run_tool(executables=EXES, artifacts=artifacts)
        self.assertTrue(result["pass"], result)
        self.assertTrue(artifacts.is_dir())
        for path in artifacts.rglob("*"):
            if path.is_file():
                self.assertEqual(path.stat().st_mode & 0o077, 0, path)
        existing = self.root / "existing-artifacts"
        existing.mkdir()
        failure = self.failure({"argument", "io"}, self.run_tool,
                               executables=[EXES[0]], artifacts=existing)
        self.assertEqual(failure.report.get("processes", []), [])

    def test_case_filter_requires_every_substring_and_json_summary(self):
        all_tests = unittest.TestLoader().loadTestsFromTestCase(
            type(self))
        self.assertGreater(all_tests.countTestCases(), 0)
        suite = gather(argparse.Namespace(case=["test_continuous_runtime"]))
        self.assertIsNotNone(suite)
        self.assertGreater(suite.countTestCases(), 0)
        for case in (["test_continuous_runtime", "__definitely_absent__"],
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
                        alias.name, "tools.ckpt_ratio1_attention_runtime")
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(
                    node.module, "tools.ckpt_ratio1_attention_runtime")
        fixture_path = SCRIPT.parent / "ratio1_attention_runtime_ckpt_fixture.py"
        fixture_tree = ast.parse(fixture_path.read_text())
        names = set()
        for node in ast.walk(fixture_tree):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names.update(f"{module}.{alias.name}" for alias in node.names)
        self.assertNotIn("tools.ckpt_ratio1_attention_runtime", names)
        self.assertIn("ratio1_attention_runtime_expected", names)
        self.assertIn("ckpt_ratio1_attention_fixture", names)


def gather(arguments):
    loader = unittest.TestLoader()
    tests = list(loader.loadTestsFromTestCase(Ratio1RuntimeCheckpointTests))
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
        description="P0061 layer.20 ratio-1 runtime checkpoint parity")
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
