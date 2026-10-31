#!/usr/bin/env python3
"""P0058 layer.20 ratio-1 Full-attention checkpoint binding and closure.

The synthetic checkpoint is written only by ``ckpt_ratio1_attention_fixture``
from local config, shard headers and raw bytes.  It contains exactly the twenty
layer.20 tensors in the frozen order: thirteen main-attention tensors (raw FP8
``wo_a`` weight and scale included), three retrieval tensors and four upstream
``ratio1_kv`` BF16 tensors.  No ``wgate`` is written and compressor weights stay
BF16.

Truth is one independent fixture composition: at every step the ordinary
``ref/ratio1_kv.py`` formal row is appended to both histories first, the prior
formal ``current_kv`` maintains the SWA window, and only then
``ref/ratio1_attention.py`` runs.  The tool's binding selector, oracle, parser
and report are never used to build an expectation.

Run after ``df_ratio1_attention_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_ratio1_attention.py --exe <executor>
    python3 tests/tools/test_ckpt_ratio1_attention.py \\
        --exe <debug> --exe <release> --exe <asan> \\
        --asan-exe <asan> --asan-preload <libasan.so> --artifacts <newdir>

Every child goes through the fixture's raw process seal.  No case skips;
missing material, protocol, identity, executor and harness faults are non-zero.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT.parent))

import ckpt_ratio1_attention_fixture as fx  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_ratio1_attention.py"
EXEC_SOURCE = ROOT / "tests" / "attn" / "ratio1_attention_ckpt_exec.cpp"
PROGRAM = "ratio1_attention_ckpt_exec"
MARKER = "P0058_CKPT_RATIO1_ATTENTION_CASES"
SUMMARY_MARKER = MARKER + "_SUMMARY"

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
import json
import sys
import types

sys.dont_write_bytecode = True
sys.path.insert(0, @ROOT@)
request = json.load(sys.stdin)
action = request["action"]

from pathlib import Path

TOOL_NAME = "tools.ckpt_ratio1_attention"
TOOL_PATH = Path(@ROOT@) / "tools/ckpt_ratio1_attention.py"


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


def profiled(function):
    targets = {}
    for label, target in (
            ("kv", tool._kv_step),
            ("attention", tool._attention_trace),
            ("oracle", tool.oracle_steps),
            ("convert", tool.verify_conversion),
            ("dequant", tool.ref_dequant.dequantize_fp8_weights)):
        code = getattr(target, "__code__", None)
        if code is not None:
            targets[code] = label
    counts = {label: 0 for label in
              ("kv", "attention", "oracle", "convert", "dequant")}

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
    if values.get("executor_env"):
        kwargs["executor_env"] = values["executor_env"]
    if values.get("artifacts"):
        kwargs["artifacts"] = Path(values["artifacts"])
    kwargs["asan_exes"] = [Path(path) for path in values.get("asan_exes", [])]
    if values.get("asan_preload"):
        kwargs["asan_preload"] = Path(values["asan_preload"])
    return kwargs


try:
    if action == "preloaded_import":
        import ref.ratio1_attention  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_kv":
        import ref.ratio1_kv  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_base":
        import tools.ckpt_compressor  # noqa: F401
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
        elif action == "input_tokens":
            result = {"tokens": [list(row) for row in
                                 tool.input_tokens(request["steps"], shape)]}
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
                binding, request["converted"], shape)}
        elif action == "verify_binding_codes":
            root, revision, descriptors = tool._selected_snapshot(
                request["checkpoint"], request.get("reference"), shape)
            binding = tool.load_bindings(
                request["checkpoint"], request.get("reference"), shape)
            digests = tool._payload_digests(binding)
            if request.get("tamper"):
                tensors = dict(binding.tensors)
                name = next(iter(tensors))
                tensor = tensors[name]
                codes = list(tensor.codes)
                codes[0] = (codes[0] + 7) & 0xFF
                tensors[name] = dataclasses.replace(tensor, codes=tuple(codes))
                binding = dataclasses.replace(binding, tensors=tensors)
            try:
                tool._verify_binding_codes(binding, descriptors, digests)
                result = {"accepted": True}
            except BaseException as error:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error)}
        elif action == "verify_converted_codes":
            binding = bindings()
            verification = tool.verify_conversion(
                binding, request["converted"], shape)
            converted = tool._load_converted(
                request["converted"], binding,
                {"stdout": "", "stderr": "", "returncode": 0,
                 "completed": True}, verification, shape)
            if request.get("tamper"):
                converted = copy.copy(converted)
                codes = list(converted.codes)
                codes[0] ^= 1
                converted.codes = tuple(codes)
            try:
                tool._verify_converted_codes(converted, binding, shape)
                result = {"accepted": True}
            except BaseException as error:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error)}
        elif action == "formal_gate":
            tool._FORMAL_CONSUMED = True
            try:
                tool.run(
                    request["checkpoint"], request.get("reference"),
                    request["executables"], steps=1, stage="formal",
                    shape=tuple(request["shape"]), test_shape=False)
                result = {"accepted": True}
            except BaseException as error:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error),
                          "report": getattr(error, "report", None)}
        elif action == "descriptor":
            binding = bindings()
            sequence = {"path": request["sequence"], "bytes": 0,
                        "sha256": "0" * 64, "steps": request["steps"]}
            result = {"descriptor": tool.descriptor_text(
                binding, request["steps"], request["trace"],
                type("Converted", (), {"path": request["converted"]})(),
                shape, sequence)}
        elif action == "oracle_steps":
            binding = bindings()
            value = converted(binding, shape)
            observed, counts, error = profiled(
                lambda: tool.oracle_steps(
                    [tuple(row) for row in request["tokens"]], binding,
                    request["steps"], value, shape))
            if error is not None:
                raise error
            result = {"steps": observed, "profile": counts}
        elif action == "run_counted":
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
            if request.get("dirty_drift"):
                original_identity = tool._identity

                def dirty_identity(*args, **kwargs):
                    return {"git": {"git_sha": "0" * 40, "version": "test",
                                    "dirty": True,
                                    "status_entries": ["forced-dirty"],
                                    "excluded_checkpoint_entries": []},
                            "sources": [], "modules": {}, "callables": {},
                            "self_code": {}, "binaries": [],
                            "checkpoint": {}}

                tool._identity = dirty_identity
            report, counts, error = profiled(
                lambda: tool.run(
                    request["checkpoint"], request.get("reference"),
                    request["executables"], **run_kwargs(request)))
            if error is not None:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error),
                          "report": getattr(error, "report", None),
                          "profile": counts}
            else:
                result = {"accepted": True, "report": report,
                          "profile": counts}
        elif action == "run_counted_fault":
            injected = {"done": False, "target": None}

            def progress(phase, detail=None, **kwargs):
                if injected["done"] or phase != request["phase"]:
                    return
                targets = {
                    "kv": (tool, "_kv_step"),
                    "attention": (tool, "_attention_trace"),
                    "oracle": (tool, "oracle_steps"),
                    "convert": (tool, "verify_conversion"),
                    "dequant": (tool.ref_dequant, "dequantize_fp8_weights"),
                    "load_bindings": (tool, "load_bindings"),
                    "load_converted": (tool, "_load_converted"),
                }
                module, attribute = targets[request["target"]]
                original = getattr(module, attribute)
                if request["fault"] == "rebind":
                    def replacement(*args, **kwargs):
                        return original(*args, **kwargs)
                    setattr(module, attribute, replacement)
                    injected["target"] = repr(replacement)
                elif request["fault"] == "code":
                    original.__code__ = _code_drift.__code__
                    injected["target"] = "code"
                else:
                    return
                injected["done"] = True

            values = dict(request)
            values["progress"] = progress
            kwargs = run_kwargs(values)
            kwargs["progress"] = progress
            report, counts, error = profiled(
                lambda: tool.run(
                    request["checkpoint"], request.get("reference"),
                    request["executables"], **kwargs))
            if error is not None:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error),
                          "report": getattr(error, "report", None),
                          "profile": counts, "injected": injected["done"]}
            else:
                result = {"accepted": True, "report": report,
                          "profile": counts, "injected": injected["done"]}
        elif action == "run_fault":
            injected = {"done": False}

            def progress(phase, detail=None, **kwargs):
                if injected["done"] or phase != request["phase"]:
                    return
                if request["fault"] == "payload":
                    path = Path(request["path"])
                    with path.open("r+b") as stream:
                        stream.seek(request["offset"])
                        value = stream.read(1)
                        stream.seek(request["offset"])
                        stream.write(bytes([value[0] ^ 1]))
                elif request["fault"] == "source":
                    Path(request["extra_source"]).write_text(
                        "changed source identity\n")
                else:
                    return
                injected["done"] = True

            kwargs = run_kwargs(request)
            kwargs["progress"] = progress
            report, counts, error = profiled(
                lambda: tool.run(
                    request["checkpoint"], request.get("reference"),
                    request["executables"], **kwargs))
            if error is not None:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error),
                          "report": getattr(error, "report", None),
                          "profile": counts, "injected": injected["done"]}
            else:
                result = {"accepted": True, "report": report,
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


class Ratio1AttentionCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="p0058-ckpt-attention-")
        cls.root = Path(cls.temp.name)
        cls.checkpoint, cls.reference, cls.truth = fx.build_checkpoint(
            cls.root / "valid")
        cls.tokens = fx.tokens_for(fx.STEPS, fx.SHAPE)
        cls._expected = None
        cls.converted = fx.write_converted_wo_a(
            cls.root / "converted.bf16", cls.truth, fx.SHAPE)
        cls.inputs = fx.write_inputs(cls.root / "inputs.bin", cls.tokens)
        cls.descriptors = {}
        for trace in (0, 1):
            path = cls.root / f"run-trace{trace}.descriptor"
            entry = fx.write_descriptor(
                path, fx.build_descriptor(cls.truth, fx.SHAPE, fx.STEPS,
                                          trace))
            cls.descriptors[trace] = entry
        cls.report = None
        cls.profile = None
        cls.report_error = None

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def expected_records(self):
        cls = type(self)
        if cls._expected is None:
            cls._expected = fx.reference_steps(cls.tokens, cls.truth, fx.SHAPE)
        return cls._expected

    def tool_call(self, action, **payload):
        return tool_call(action, **payload)

    def run_tool(self, checkpoint=None, reference=None, executables=None,
                 steps=fx.STEPS, stage="worktree", shape=fx.SHAPE,
                 test_shape=True, executor_env=None, artifacts=None):
        result = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint if checkpoint is None
                                          else checkpoint),
            reference=str(self.reference if reference is None else reference),
            executables=([str(EXES[0])] if executables is None
                         else [str(item) for item in executables]),
            steps=steps, stage=stage, shape=list(shape),
            test_shape=test_shape,
            executor_env=(TOOL_ENVS if executor_env is None else executor_env),
            asan_exes=[str(path) for path in ASAN_EXES],
            asan_preload=(None if ASAN_PRELOAD is None
                          else str(ASAN_PRELOAD)),
            artifacts=(None if artifacts is None else str(artifacts)))
        if not result.get("accepted"):
            raise ToolFailure(result)
        return result["report"]

    def shared_report(self):
        cls = type(self)
        if cls.report_error is not None:
            raise AssertionError(cls.report_error)
        if cls.report is None:
            artifacts = cls.root / "tool-artifacts"
            try:
                result = self.tool_call(
                    "run_counted", checkpoint=str(cls.checkpoint),
                    reference=str(cls.reference),
                    executables=[str(item) for item in EXES],
                    steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
                    test_shape=True, executor_env=TOOL_ENVS,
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

    def invoke(self, executable=None, trace=0, descriptor=None, inputs=None,
               converted=None, argv=None):
        executable = Path(EXES[0] if executable is None else executable)
        environment = dict(ENVS.get(str(executable.absolute()), {}))
        arguments = ["run",
                     "--descriptor", str(descriptor or
                                        self.descriptors[trace]["path"]),
                     "--inputs", str(inputs or self.inputs["path"]),
                     "--converted-wo-a", str(converted or
                                             self.converted["path"]),
                     "--trace", str(trace)]
        return fx.process([executable, *(argv if argv is not None else arguments)],
                          payload=None, timeout=600, env=environment)

    def assert_chain(self, parsed, expected, trace):
        total, fields = fx.compare_records(parsed, expected, trace, fx.SHAPE)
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

    def assert_raw_artifacts(self, directory, process, stem="exec0-trace0"):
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

    def fake_run(self, name, fault=None, transform="", after="",
                 convert_transform=""):
        path = self.root / name
        base = Path(EXES[0]).absolute()
        source = (
            f"#!{sys.executable}\n"
            "import os, subprocess, sys\n"
            "args = sys.argv[1:]\n"
            f"base = {str(base)!r}\n"
            f"env = {{**os.environ, **{ENVS.get(str(base), {})!r}}}\n"
            "if args[:1] == ['convert-woa']:\n"
            "    process = subprocess.run([base, *args], capture_output=True, "
            "env=env)\n"
            "    out = process.stdout\n"
            + ("    " + convert_transform.replace("\n", "\n    ") + "\n"
               if convert_transform else "")
            + "    sys.stdout.buffer.write(out)\n"
            "    sys.stderr.buffer.write(process.stderr)\n"
            "    sys.exit(process.returncode)\n"
            + (f"if {fault!r} == 'exit':\n    print('partial', end='')\n"
               "    sys.exit(3)\n"
               if fault == "exit" else "")
            + (f"if {fault!r} == 'empty':\n    sys.exit(0)\n"
               if fault == "empty" else "")
            + (f"if {fault!r} == 'garbage':\n    print('garbage')\n"
               "    sys.exit(0)\n" if fault == "garbage" else "")
            + (f"if {fault!r} == 'partial':\n"
               "    print('ratio1-attention-ckpt-v1 response op=run', "
               "end='')\n    sys.exit(0)\n" if fault == "partial" else "")
            + "process = subprocess.run([base, *args], capture_output=True, "
              "env=env)\n"
              "if process.returncode or process.stderr:\n"
              "    sys.stderr.buffer.write(process.stderr)\n"
              "    sys.exit(process.returncode or 1)\n"
              "lines = process.stdout.splitlines()\n"
            + (transform + "\n" if transform else "")
            + "sys.stdout.buffer.write(b'\\n'.join(lines) + b'\\n')\n"
            + (after + "\n" if after else "")
        )
        path.write_text(source)
        path.chmod(0o755)
        return path

    # ------------------------------------------------------------- binding
    def test_binding_exact_twenty_layer20_tensors_no_wgate(self):
        result = self.tool_call(
            "load_bindings", checkpoint=str(self.checkpoint),
            reference=str(self.reference), shape=list(fx.SHAPE))
        tensors = result["tensors"]
        self.assertEqual(tuple(tensors), fx.DESCRIPTOR_ORDER)
        self.assertEqual(len(tensors), 20)
        self.assertEqual(len(fx.MAIN_ORDER), 13)
        self.assertEqual(len(fx.RETRIEVAL_ORDER), 3)
        self.assertEqual(len(fx.UPSTREAM_ORDER), 4)
        joined = " ".join(tensors)
        for forbidden in ("wgate", "wo_a.bf16"):
            self.assertNotIn(forbidden, joined)
        self.assertEqual(tuple(result["shape"]), fx.SHAPE)
        for name in fx.DESCRIPTOR_ORDER:
            record = tensors[name]
            path, offset, length, dtype, dims = fx.raw_offsets(
                self.checkpoint, name)
            self.assertEqual(record["name"], name)
            self.assertEqual(record["path"], path)
            self.assertEqual(record["offset"], offset, name)
            self.assertEqual(record["length"], length, name)
            self.assertEqual(record["dtype"], dtype, name)
            self.assertEqual(tuple(record["shape"]), dims, name)
            self.assertEqual(len(record["codes"]), fx.product(dims))
            self.assertEqual(record["payload_sha256"],
                             _sha(self.truth[name]["payload"]))
            self.assertEqual(record["read"]["sha256"],
                             _sha(self.truth[name]["payload"]))
            if dtype == "BF16":
                self.assertEqual(record["widened_sha256"],
                                 _sha(fx.widened(self.truth[name]["payload"])))
            else:
                self.assertIsNone(record["widened_sha256"])

    def test_layout_matches_independent_bytes_for_model_and_small_shapes(self):
        for shape in (fx.MODEL_SHAPE, fx.SHAPE, fx.WIDE_SHAPE):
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
        self.assertEqual(tuple(model[fx.CWKV][1]), (512, 5120))
        converted = fx.conversion_layout(fx.MODEL_SHAPE)
        self.assertEqual(converted["bytes"], 8192 * 4096 * 2)
        self.assertEqual(converted["elements"], 8192 * 4096)

    def test_binding_wrong_name_layer_dtype_shape_length_alias_truncate(self):
        def rename(entries):
            entries["layers.19.attn.wq_a.weight"] = entries.pop(fx.WQA)
            return entries

        def drop(entries):
            entries.pop(fx.IWPROJ)
            return entries

        def wrong_suffix(entries):
            entries[fx.CWKV + ".extra"] = entries.pop(fx.CWKV)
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

        def beyond(entries):
            length = len(entries[fx.WKV]["payload"])
            entries[fx.WKV]["header_offsets"] = (1 << 20, (1 << 20) + length)
            return entries

        cases = (("layer", dict(mutate=rename)),
                 ("drop", dict(mutate=drop)),
                 ("suffix", dict(mutate=wrong_suffix)),
                 ("dtype", dict(mutate=retype)),
                 ("shape", dict(mutate=reshape)),
                 ("length", dict(mutate=short_header)),
                 ("beyond", dict(mutate=beyond)),
                 ("alias", dict(alias_offsets=True)),
                 ("truncated", dict(truncate_name=fx.WOA)))
        codes = {"dtype", "matrix", "shape", "descriptor", "binding",
                 "length", "row_layout", "structure", "size_mismatch",
                 "io", "incomplete_buffer", "offset", "offset_gap", "overlap",
                 "alias", "missing", "unexpected", "index_json",
                 "index_unknown_shard", "index_extra_tensor", "short_read"}
        for label, options in cases:
            with self.subTest(label=label):
                checkpoint, reference, _ = fx.build_checkpoint(
                    self.root / ("bad-" + label), **options)
                self.failure(codes, self.tool_call, "load_bindings",
                             checkpoint=str(checkpoint),
                             reference=str(reference), shape=list(fx.SHAPE))

        def missing_shard(weight_map):
            weight_map[fx.IWK] = "missing.safetensors"

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "missing-shard", index_mutate=missing_shard)
        self.failure(codes, self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(fx.SHAPE))

        def escape(weight_map):
            weight_map[fx.CWKV] = "../evil.safetensors"

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "escape", index_mutate=escape)
        self.failure({"index_path", "index_json", "structure", "io"},
                     self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(fx.SHAPE))

    def test_decoys_and_wrong_layer_are_ignored_by_name(self):
        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "decoys", extras=(
                ("layers.20.attn.wo_a.bf16", "BF16",
                 (fx.SHAPE[4] * fx.SHAPE[5], fx.SHAPE[2] * fx.SHAPE[3] //
                  fx.SHAPE[4]), 13),
            ))
        result = self.tool_call(
            "load_bindings", checkpoint=str(checkpoint),
            reference=str(reference), shape=list(fx.SHAPE))
        self.assertEqual(tuple(result["tensors"]), fx.DESCRIPTOR_ORDER)
        for name in fx.DESCRIPTOR_ORDER:
            self.assertEqual(result["tensors"][name]["payload_sha256"],
                             _sha(truth[name]["payload"]))
        self.assertNotIn(fx.CWGATE, result["tensors"])
        self.assertNotIn("layers.20.attn.wo_a.bf16", result["tensors"])

        extra_shard = checkpoint / "model-extra.safetensors"
        extra_shard.write_bytes(b"not a safetensors shard")
        corrupt = self.tool_call(
            "load_bindings", checkpoint=str(checkpoint),
            reference=str(reference), shape=list(fx.SHAPE))
        self.assertEqual(tuple(corrupt["tensors"]), fx.DESCRIPTOR_ORDER)

    def test_short_read_nonfinite_and_bf16_compressor_not_widened(self):
        def odd(entries):
            entries[fx.CNORM]["header_offsets"] = (
                0, len(entries[fx.CNORM]["payload"]) - 1)
            return entries

        def inf(entries):
            payload = bytearray(entries[fx.CWKV]["payload"])
            payload[0:2] = (0x7F80).to_bytes(2, "little")
            entries[fx.CWKV]["payload"] = bytes(payload)
            return entries

        def nan(entries):
            payload = bytearray(entries[fx.IWK]["payload"])
            payload[0:2] = (0x7FC0).to_bytes(2, "little")
            entries[fx.IWK]["payload"] = bytes(payload)
            return entries

        def nan_scale(entries):
            payload = bytearray(entries[fx.WQA_SCALE]["payload"])
            payload[0] = 0xFF
            entries[fx.WQA_SCALE]["payload"] = bytes(payload)
            return entries

        for label, mutate, codes in (
                ("odd", odd, {"size_mismatch", "offset_gap", "structure",
                              "descriptor", "length", "row_layout"}),
                ("inf", inf, {"payload", "widening"}),
                ("nan", nan, {"payload", "widening"}),
                ("nan-scale", nan_scale, {"payload", "scale"})):
            with self.subTest(label=label):
                checkpoint, reference, _ = fx.build_checkpoint(
                    self.root / ("payload-" + label), mutate=mutate)
                self.failure(codes, self.tool_call, "load_bindings",
                             checkpoint=str(checkpoint),
                             reference=str(reference), shape=list(fx.SHAPE))

    # ---------------------------------------------------------- conversion
    def test_wo_a_conversion_independent_bytes_and_immutable_guards(self):
        expected = fx.conversion_expectation(self.truth, fx.SHAPE)
        self.assertEqual(len(expected["data"]),
                         fx.conversion_layout(fx.SHAPE)["bytes"])
        self.assertNotEqual(expected["converted_sha256"],
                            _sha(self.truth[fx.WOA]["payload"]
                                 + self.truth[fx.WOA_SCALE]["payload"]))
        result = self.tool_call(
            "verify_conversion", checkpoint=str(self.checkpoint),
            reference=str(self.reference), shape=list(fx.SHAPE),
            converted=str(self.converted["path"]))
        verification = result["verification"]
        self.assertTrue(verification["pass"])
        self.assertEqual(verification["elements"],
                         fx.conversion_layout(fx.SHAPE)["elements"])
        self.assertEqual(verification["bytes"], len(expected["data"]))
        self.assertEqual(verification["sha256"],
                         expected["converted_sha256"])

        report = self.shared_report()
        conversion = report["conversion"]
        self.assertEqual(conversion["raw"]["weight"]["payload_sha256"],
                         _sha(self.truth[fx.WOA]["payload"]))
        self.assertEqual(conversion["raw"]["scale"]["payload_sha256"],
                         _sha(self.truth[fx.WOA_SCALE]["payload"]))
        self.assertEqual(conversion["converted"]["sha256"],
                         expected["converted_sha256"])
        self.assertEqual(conversion["converted"]["bytes"],
                         len(expected["data"]))
        self.assertTrue(conversion["verification"]["pass"])
        self.assertEqual(conversion["verification"]["elements"],
                         expected["elements"])
        for name in fx.DESCRIPTOR_ORDER:
            path, offset, length, _, _ = fx.raw_offsets(self.checkpoint, name)
            self.assertEqual(Path(path).read_bytes()[offset:offset + length],
                             self.truth[name]["payload"], name)

        def extreme(entries):
            entries[fx.WOA]["payload"] = bytes(
                [0x7E] * len(entries[fx.WOA]["payload"]))
            entries[fx.WOA_SCALE]["payload"] = bytes(
                [0xFE] * len(entries[fx.WOA_SCALE]["payload"]))
            return entries

        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "inf-conversion", mutate=extreme)
        output = self.root / "inf-converted.bf16"
        descriptor = self.root / "inf-convert.descriptor"
        fx.write_descriptor(descriptor, fx.conversion_descriptor(
            truth, output, fx.SHAPE))
        completed = fx.process(
            [EXES[0], "convert-woa", "--descriptor", str(descriptor)],
            payload=None, timeout=600, env=ENVS.get(str(EXES[0]), {}))
        self.assert_rejected(completed,
                             contains=("executor", "non-finite", "conversion"))
        self.assertFalse(output.exists())

    def test_memory_gates_reject_tampered_codes_before_oracle(self):
        common = dict(checkpoint=str(self.checkpoint),
                      reference=str(self.reference), shape=list(fx.SHAPE),
                      converted=str(self.converted["path"]))
        for action in ("verify_binding_codes", "verify_converted_codes"):
            with self.subTest(action=action, tamper=False):
                result = self.tool_call(action, **common)
                self.assertTrue(result["accepted"], result)
            with self.subTest(action=action, tamper=True):
                result = self.tool_call(action, tamper=True, **common)
                self.assertFalse(result["accepted"], result)
                self.assertEqual(result["code"], "identity")

    def test_formal_fresh_process_gate_rejects_consumed_state(self):
        result = self.tool_call(
            "formal_gate", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            shape=list(fx.MODEL_SHAPE))
        self.assertFalse(result["accepted"], result)
        self.assertEqual(result["code"], "argument")
        self.assertIn("fresh process", result["detail"].lower())
        self.assertIn("first run", result["detail"].lower())

    def test_convert_response_is_exact_before_oracle(self):
        path = self.fake_run(
            "bad-convert-response",
            convert_transform="out = out.replace(b'ok ; ', b'OK ; ', 1)")
        failure = self.failure({"protocol", "conversion"},
                               self.run_tool, executables=[path])
        self.assertEqual(failure.report["processes"][-1]["context"],
                         "convert-woa")
        self.assertNotIn("oracle", failure.report)

    def test_hidden_nan_class_is_the_only_relaxed_field(self):
        def record(hidden=(0x3F80,), current=(0x3F80,)):
            value = {name: 0 for name in fx.META_FIELDS}
            value.update(position=0, n=1, rows=1, selected_rows=1, blocks=1,
                         pool_blocks=1, kv_position=0, pool_position=0,
                         pool_visible=1)
            for name in fx.STEP_ORDER:
                if name not in value:
                    value[name] = ()
            value["hidden_bf16"] = hidden
            value["current_kv_bf16"] = current
            for name in fx.HASH_FIELDS:
                value[name] = "0" * 16
            return value

        def compare(got, want):
            fx.compare_records([got], [want], 0, fx.SHAPE)

        compare(record(hidden=(0x7FC1,)), record(hidden=(0x7FC2,)))
        for got, want in (
                (record(hidden=(0x3F81,)), record(hidden=(0x3F80,))),
                (record(hidden=(0x7F80,)), record(hidden=(0x7FC2,))),
                (record(hidden=(0x8000,)), record(hidden=(0x0000,))),
                (record(current=(0x7FC1,)), record(current=(0x7FC2,))),
                (record(hidden=(0x10000,)), record(hidden=(0x10000,))),
                (record(hidden=(True,)), record(hidden=(True,)))):
            with self.subTest(value=got["hidden_bf16"]):
                with self.assertRaises(AssertionError):
                    compare(got, want)

    # ------------------------------------------------------ shared real chain
    def test_main_success_all_executors_ordinary_trace_share_one_oracle(self):
        report = self.shared_report()
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], fx.PLAN)
        self.assertEqual(report["requested_stage"], "worktree")
        self.assertEqual(report["stage"], "worktree")
        self.assertTrue(report["test_shape"])
        self.assertFalse(report["formal_clean"])
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")
        self.assertEqual(report["steps"], fx.STEPS)
        self.assertEqual(report["layer"], fx.LAYER)
        self.assertEqual(report["counts"]["bound_tensors"], 20)
        self.assertEqual(report["counts"]["run_rows"], 20)
        self.assertEqual(report["counts"]["converted_payloads"], 1)
        self.assertEqual(len(report["binding"]), 20)
        self.assertEqual(set(report["binding"]), set(fx.SHORT_ORDER))
        self.assertEqual(len(report["inputs"]), fx.STEPS)
        self.assertGreater(report["comparisons"]["total"], 0)
        self.assertEqual(report["dirty"], report["initial_git"]["dirty"])
        self.assertEqual(report["git_sha"], report["initial_git"]["git_sha"])
        self.assertEqual(report["version"], report["initial_git"]["version"])
        window = report["evidence_window"]
        self.assertTrue(window["stable"])
        self.assertEqual(window["initial"], window["start"])
        self.assertEqual(window["start"], window["end"])
        self.assertTrue(window["boundaries"])
        self.assertEqual(len(report["executors"]), len(EXES))
        self.assertEqual(len(report["processes"]), len(EXES) * 2 + 1)
        expected = self.expected_records()
        for record in report["executors"]:
            self.assertTrue(record["pass"])
            self.assertEqual(record["asan"], record["path"] in
                             {str(path) for path in ASAN_EXES})
            self.assertEqual(len(record["modes"]), 2)
            self.assertEqual({mode["trace"] for mode in record["modes"]},
                             {0, 1})
            for mode in record["modes"]:
                self.assertTrue(mode["pass"])
                self.assertEqual(mode["asan"], record["asan"])
                self.assertGreater(mode["comparisons"], 0)
                self.assertTrue(mode["fields"])
                process = mode["process"]
                parsed = fx.parse_response(
                    process["stdout"], steps=fx.STEPS, trace=mode["trace"],
                    shape=fx.SHAPE)
                total, _ = fx.compare_records(
                    parsed, expected, mode["trace"], fx.SHAPE)
                self.assertGreater(total, 0)
                self.assertEqual(process["returncode"], 0)
                self.assertEqual(process["stderr"], "")
                self.assertTrue(process["completed"])
                self.assertEqual(process["status"], "exited")
                self.assertEqual(process["stdout"],
                                 bytes.fromhex(process["stdout_hex"]).decode())
                self.assertEqual(process["stderr_hex"], "")
                converted_process = report["conversion"]["process"]
                self.assertEqual(converted_process["returncode"], 0)
                self.assertTrue(converted_process["stdout"].startswith("ok ; "))

    def test_shared_oracle_profile_and_upstream_first_append(self):
        report = self.shared_report()
        oracle = report["oracle"]
        self.assertEqual(oracle["steps"], fx.STEPS)
        self.assertEqual(oracle["upstream_calls"], fx.STEPS)
        self.assertEqual(oracle["attention_trace_calls"], fx.STEPS)
        self.assertIn("ratio1_kv", oracle["source"])
        self.assertIn("ratio1_attention", oracle["source"])
        self.assertIn("one", oracle["reuse"].lower())
        self.assertIn("append", oracle["history"].lower())
        self.assertEqual(len(oracle["records"]), fx.STEPS)
        self.assertEqual(self.profile["kv"], fx.STEPS)
        self.assertEqual(self.profile["attention"], fx.STEPS)
        self.assertEqual(self.profile["oracle"], 1)
        self.assertEqual(self.profile["convert"], 1)
        for position, (record, wanted) in enumerate(
                zip(oracle["records"], self.expected_records())):
            self.assertEqual(record["position"], position)
            self.assertEqual(record["n"], wanted["n"])
            self.assertEqual(record["rows"], wanted["rows"])
            self.assertEqual(record["selected_rows"],
                             wanted["selected_rows"])
            self.assertEqual(record["history_main_fnv"],
                             wanted["history_main_fnv"])
            self.assertEqual(record["history_index_fnv"],
                             wanted["history_index_fnv"])
            self.assertEqual(record["history_swa_fnv"],
                             wanted["history_swa_fnv"])
            for name in ("kv_main_packed", "kv_main_scales",
                         "kv_index_packed", "kv_index_scales",
                         "hidden_bf16", "current_kv_bf16", "selected",
                         "candidate_blocks", *fx.TRACE_FIELDS):
                digits = fx.FIELD_WIDTH[name] * 2
                self.assertEqual(
                    record[name],
                    [f"{value:0{digits}x}" for value in wanted[name]], name)

    def test_direct_executor_ordinary_and_trace_match_independent_fixture(self):
        for trace in (0, 1):
            with self.subTest(trace=trace):
                completed = self.invoke(trace=trace)
                self.assertEqual(completed["returncode"], 0, completed["stderr"])
                self.assertEqual(completed["stderr"], b"")
                parsed = fx.parse_response(
                    completed["stdout"].decode("utf-8"), steps=fx.STEPS,
                    trace=trace, shape=fx.SHAPE)
                self.assert_chain(parsed, self.expected_records(), trace)
                self.assertEqual(parsed["header"]["trace"], trace)
                self.assertEqual(parsed["header"]["layer"], fx.LAYER)
                for name in ("selected", "candidate_blocks", "indices"):
                    if name in parsed["steps"][0]:
                        self.assertTrue(all(
                            0 <= value <= 0xFFFFFFFF
                            for value in parsed["steps"][0][name]), name)

    def test_wide_shape_carries_all_lengths_and_trace_seams(self):
        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "wide", shape=fx.WIDE_SHAPE)
        tokens = fx.tokens_for(fx.STEPS, fx.WIDE_SHAPE)
        expected = fx.reference_steps(tokens, truth, fx.WIDE_SHAPE)
        converted = fx.write_converted_wo_a(
            self.root / "wide.bf16", truth, fx.WIDE_SHAPE)
        inputs = fx.write_inputs(self.root / "wide-inputs.bin", tokens)
        path = self.root / "wide.descriptor"
        descriptor = fx.write_descriptor(
            path, fx.build_descriptor(truth, fx.WIDE_SHAPE, fx.STEPS, 1))
        completed = self.invoke(
            trace=1, descriptor=descriptor["path"], inputs=inputs["path"],
            converted=converted["path"])
        self.assertEqual(completed["returncode"], 0, completed["stderr"])
        parsed = fx.parse_response(
            completed["stdout"].decode("utf-8"), steps=fx.STEPS, trace=1,
            shape=fx.WIDE_SHAPE)
        self.assert_chain(parsed, expected, 1)
        counts = fx.field_count(fx.WIDE_SHAPE, 0)
        first = parsed["steps"][0]
        self.assertEqual(len(first["kv_main_packed"]), 96 // 2)
        self.assertEqual(len(first["kv_index_packed"]), 96 // 2)
        self.assertEqual(len(first["qr_bf16"]), fx.WIDE_SHAPE[1])
        self.assertEqual(len(first["candidates_bf16"]),
                         counts["candidates_bf16"])

    def test_inputs_are_artificial_finite_bf16_and_not_prior_outputs(self):
        report = self.shared_report()
        self.assertEqual(len(report["inputs"]), fx.STEPS)
        rows = set()
        for position, record in enumerate(report["inputs"]):
            self.assertEqual(record["position"], position)
            self.assertEqual(record["elements"], fx.SHAPE[0])
            token = tuple(int(code, 16) for code in record["codes"])
            self.assertEqual(token, self.tokens[position])
            self.assertEqual(record["sha256"], _sha(b"".join(
                code.to_bytes(2, "little") for code in token)))
            rows.add(token)
        self.assertEqual(len(rows), fx.STEPS)
        for token in rows:
            self.assertGreater(len(set(token)), 1)
            self.assertTrue(all((code & 0x7F80) != 0x7F80 for code in token))
        recipe = report["input_recipe"]
        semantics = recipe["semantics"].lower()
        self.assertIn("artificial", semantics)
        self.assertIn("same x", semantics)
        self.assertIn("no prior hidden", semantics)
        self.assertNotIn("wgate", semantics)

    # ----------------------------------------------------- identity gates
    def test_binding_source_module_window_and_toolself_drift(self):
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, binding_drift=True, executor_env=TOOL_ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "identity")
        self.assertIsNotNone(counted["report"])
        self.assertEqual(counted["profile"]["oracle"], 0)
        self.assertNotIn("oracle", counted["report"])
        for action, codes in (("source_drift", {"identity"}),
                              ("self_source_check", {None, "identity"}),
                              ("module_drift", {"identity"}),
                              ("self_loader_drift", {"identity"})):
            with self.subTest(action=action):
                failure = self.failure(codes, self.tool_call, action)
                self.assertNotIn("skip", failure.detail.lower())

    def test_key_callable_rebind_and_code_drift_before_oracle(self):
        for target in ("kv", "attention", "oracle", "convert", "dequant",
                       "load_bindings", "load_converted"):
            for fault in ("rebind", "code"):
                with self.subTest(target=target, fault=fault):
                    counted = self.tool_call(
                        "run_counted_fault",
                        checkpoint=str(self.checkpoint),
                        reference=str(self.reference),
                        executables=[str(EXES[0])], steps=fx.STEPS,
                        stage="worktree", shape=list(fx.SHAPE),
                        test_shape=True, phase="binding", fault=fault,
                        target=target, executor_env=TOOL_ENVS)
                    self.assertTrue(counted["injected"])
                    self.assertFalse(counted["accepted"])
                    self.assertEqual(counted["code"], "identity")
                    self.assertEqual(counted["profile"]["oracle"], 0)
                    self.assertNotIn("oracle", counted["report"])

    def test_fresh_source_only_loader_rejects_preloaded_references(self):
        result = self.tool_call("import_only")
        self.assertIn("tools.ckpt_ratio1_attention", result["modules"])
        for module in ("ref.ratio1_attention", "ref.ratio1_kv",
                       "ref.candidate_indexer", "ref.dequant",
                       "ref.fp8_linear", "ref.rope"):
            self.assertIn(module, result["modules"])
        for action, module in (("preloaded_import", "ref.ratio1_attention"),
                               ("preloaded_kv", "ref.ratio1_kv")):
            with self.subTest(action=action):
                failure = self.failure({None, "identity"}, self.tool_call,
                                       action)
                self.assertIn(module, failure.detail)
        failure = self.failure({None}, self.tool_call, "preloaded_base")
        self.assertIn("loaded before", failure.detail)
        self.assertIn("tools.ckpt_compressor", failure.detail)
        failure = self.failure({None}, self.tool_call, "preloaded_self")
        self.assertIn("loaded before", failure.detail)
        modules = self.tool_call("module_identities")["modules"]
        for identity in modules.values():
            self.assertEqual(identity.get("loader"), "source-only")
            self.assertFalse(identity.get("preloaded_before_import", True))

    def test_formal_dirty_and_test_shape_gates_stop_before_oracle(self):
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="formal", shape=list(fx.SHAPE),
            test_shape=True, executor_env=TOOL_ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "argument")
        self.assertIsNotNone(counted["report"])
        self.assertEqual(counted["profile"]["oracle"], 0)
        self.assertNotIn("oracle", counted["report"])

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "formal-header", shape=fx.MODEL_SHAPE, sparse=True)
        counted = self.tool_call(
            "run_counted", checkpoint=str(checkpoint),
            reference=str(reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="formal", shape=list(fx.MODEL_SHAPE),
            test_shape=False, dirty_drift=True, executor_env=TOOL_ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "dirty")
        self.assertEqual(counted["profile"]["oracle"], 0)
        self.assertFalse(counted["report"]["pass"])
        self.assertEqual(counted["report"]["failure"]["code"], "dirty")
        self.assertEqual(counted["report"]["failure"]["stage"],
                         "identity_initial")
        self.assertNotIn("oracle", counted["report"])

    def test_payload_and_source_drift_preserve_raw_process(self):
        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "payload-drift")
        counted = self.tool_call(
            "run_fault", checkpoint=str(checkpoint),
            reference=str(reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, phase="binding", fault="payload",
            path=str(truth[fx.WKV]["shard"]),
            offset=truth[fx.WKV]["offset"], executor_env=TOOL_ENVS,
            asan_exes=[str(path) for path in ASAN_EXES],
            asan_preload=(None if ASAN_PRELOAD is None
                          else str(ASAN_PRELOAD)))
        self.assertTrue(counted["injected"])
        self.assertFalse(counted["accepted"])
        self.assertIn(counted["code"], {"identity", "payload"})
        self.assertEqual(counted["profile"]["oracle"], 0)

        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "post-oracle-drift")
        counted = self.tool_call(
            "run_fault", checkpoint=str(checkpoint),
            reference=str(reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, phase="oracle_done", fault="payload",
            path=str(truth[fx.WKV]["shard"]),
            offset=truth[fx.WKV]["offset"], executor_env=TOOL_ENVS,
            asan_exes=[str(path) for path in ASAN_EXES],
            asan_preload=(None if ASAN_PRELOAD is None
                          else str(ASAN_PRELOAD)))
        self.assertTrue(counted["injected"])
        self.assertFalse(counted["accepted"])
        self.assertIn(counted["code"], {"identity", "executor", "payload"})
        self.assertTrue(counted["report"])
        self.assertFalse(counted["report"].get("pass", True))
        self.assertEqual(counted["report"]["evidence_class"], "none")

    # ---------------------------------------------------------- protocol
    def test_executor_positive_control_then_targeted_descriptor_tamper(self):
        valid = self.invoke(trace=1)
        self.assertEqual(valid["returncode"], 0, valid["stderr"])
        self.assertEqual(valid["stderr"], b"")
        parsed = fx.parse_response(
            valid["stdout"].decode("utf-8"), steps=fx.STEPS, trace=1,
            shape=fx.SHAPE)
        self.assert_chain(parsed, self.expected_records(), 1)
        self.assert_rejected(
            self.invoke(trace=1, argv=[
                "run",
                "--descriptor", self.descriptors[1]["path"],
                "--inputs", self.inputs["path"],
                "--converted-wo-a", self.converted["path"],
                "--trace", "1",
                "--bogus",
            ]),
            contains="unknown command-line argument")

        lines = self.descriptors[1]["path"]
        base = Path(lines).read_text().splitlines()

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
            "header-order": "order",
            "header-layer": "layer",
            "header-steps": "steps",
            "header-trace": "trace",
            "row-order": "key",
            "row-key": "key",
            "row-dtype": "dtype",
            "row-shape": "shape",
            "row-path": "hex",
            "row-offset": "interval",
            "row-length": "length",
            "row-missing": "rows",
            "row-extra": "rows",
        }
        for label, text in variants.items():
            with self.subTest(label=label):
                target = self.root / (label + ".descriptor")
                target.write_text(text)
                self.assert_rejected(
                    self.invoke(trace=1, descriptor=target),
                    contains=keywords[label])

        for label, body, keyword in (
                ("input-magic",
                 b"P58INP00" + Path(self.inputs["path"]).read_bytes()[8:],
                 ("magic", "input")),
                ("input-length", Path(self.inputs["path"]).read_bytes()[:-2],
                 ("length", "input")),
                ("converted-length", b"\0\0",
                 ("converted", "length", "wo_a"))):
            with self.subTest(label=label):
                target = self.root / (label + ".bin")
                target.write_bytes(body)
                if label == "input-magic":
                    self.assert_rejected(
                        self.invoke(trace=1, inputs=target), contains=keyword)
                elif label == "input-length":
                    self.assert_rejected(
                        self.invoke(trace=1, inputs=target), contains=keyword)
                else:
                    self.assert_rejected(
                        self.invoke(trace=1, converted=target),
                        contains=keyword)

    def test_response_protocol_order_width_count_and_position(self):
        transforms = {
            "header-order": (
                "lines[0] = lines[0].replace(b'd=32 r=32', b'r=32 d=32')"),
            "header-layer": (
                "lines[0] = lines[0].replace(b'layer=20', b'layer=19')"),
            "header-steps": (
                "lines[0] = lines[0].replace(b'steps=9', b'steps=8')"),
            "header-trace": (
                "lines[0] = lines[0].replace(b'trace=0', b'trace=1')"),
            "step-number": (
                "lines[1] = lines[1].replace(b' step 0 ', b' step 9 ', 1)"),
            "meta-n": (
                "lines[1] = lines[1].replace(b' n=1 ', b' n=2 ', 1)"),
            "field-order": (
                "parts = lines[1].split(b' ; ')\n"
                "parts[1], parts[2] = parts[2], parts[1]\n"
                "lines[1] = b' ; '.join(parts)"),
            "field-missing": (
                "parts = lines[1].split(b' ; ')\n"
                "lines[1] = b' ; '.join(parts[:-1])"),
            "field-duplicate": "lines[1] = lines[1] + b' ; selected=00000000'",
            "field-width-short": (
                "parts = lines[1].split(b' ; ')\n"
                "for i, part in enumerate(parts):\n"
                "    if part.startswith(b'hidden_bf16='):\n"
                "        parts[i] = part[:-2]\n"
                "lines[1] = b' ; '.join(parts)"),
            "field-width-long": (
                "parts = lines[1].split(b' ; ')\n"
                "for i, part in enumerate(parts):\n"
                "    if part.startswith(b'hidden_bf16='):\n"
                "        parts[i] = part + b'00'\n"
                "lines[1] = b' ; '.join(parts)"),
            "field-uppercase": (
                "lines[1] = lines[1].replace(b'hidden_bf16=', "
                "b'hidden_bf16=A', 1)"),
            "position": (
                "lines[1] = lines[1].replace(b'position=0', "
                "b'position=9', 1)"),
            "step-count": "lines = lines[:-1]",
            "trailing-blank": "lines = lines + [b'']",
            "extra-line": "lines = lines + [b'garbage']",
        }
        for label, transform in transforms.items():
            path = self.fake_run(label, transform=transform)
            with self.subTest(label=label):
                failure = self.failure({"protocol", "mismatch"},
                                       self.run_tool, executables=[path])
                self.assertTrue(failure.report["processes"])
                self.assertEqual(
                    failure.report["processes"][-1]["returncode"], 0)
        path = self.fake_run(
            "no-prefix",
            transform="lines[0] = lines[0].replace(b'ratio1-attention-ckpt-v1 "
                      "response ', b'', 1)")
        failure = self.failure({"protocol", "mismatch"}, self.run_tool,
                               executables=[path])
        self.assertIn("header", failure.detail.lower())

    # ---------------------------------------------------------- raw faults
    def test_executor_faults_preserve_raw_stdout_stderr_returncode(self):
        for label, fault in (("exit", "exit"), ("empty", "empty"),
                             ("garbage", "garbage"), ("partial", "partial")):
            path = self.fake_run(label, fault=fault)
            with self.subTest(label=label):
                artifacts = self.root / (label + "-artifacts")
                failure = self.failure(
                    {"executor", "protocol", "io", "mismatch"},
                    self.run_tool, executables=[path], artifacts=artifacts)
                process_record = failure.report["processes"][-1]
                self.assertTrue(process_record["completed"])
                self.assertEqual(process_record["status"], "exited")
                self.assertIsInstance(process_record["returncode"], int)
                raw = bytes.fromhex(process_record["stdout_hex"])
                self.assertEqual(
                    raw.decode("utf-8", errors="replace"),
                    process_record["stdout"])
                self.assertEqual(
                    bytes.fromhex(process_record["stderr_hex"]).decode(
                        "utf-8", errors="replace"), process_record["stderr"])
                expected_stdout = {
                    "exit": b"partial",
                    "empty": b"",
                    "garbage": b"garbage\n",
                    "partial": b"ratio1-attention-ckpt-v1 response op=run",
                }[fault]
                self.assertEqual(raw, expected_stdout)
                self.assertEqual(process_record["stdout_hex"],
                                 expected_stdout.hex())
                self.assertEqual(process_record["stderr_hex"], "")
                self.assertEqual(process_record["returncode"],
                                 3 if fault == "exit" else 0)
                self.assert_raw_artifacts(artifacts, process_record)

        for name, stdout, stderr, status, code, reason in (
                ("bad-exit", bytes.fromhex("ff"), bytes.fromhex("fe"), 7,
                 "executor", "exit"),
                ("bad-stdout", bytes.fromhex("ff"), b"", 0, "protocol",
                 "encoding"),
                ("bad-stderr", b"", bytes.fromhex("fe"), 0, "executor",
                 "stderr")):
            with self.subTest(case=name):
                path = self.root / name
                path.write_text(
                    f"#!{sys.executable}\nimport os\n"
                    f"os.write(1, {stdout!r})\nos.write(2, {stderr!r})\n"
                    f"raise SystemExit({status})\n")
                path.chmod(0o755)
                failure = self.failure({code}, self.run_tool,
                                       executables=[path])
                process_record = failure.report["processes"][-1]
                self.assertEqual(process_record["status"], "exited")
                self.assertEqual(process_record["returncode"], status)
                self.assertEqual(process_record["stdout_hex"], stdout.hex())
                self.assertEqual(process_record["stderr_hex"], stderr.hex())
                self.assertEqual(process_record["failure"], reason)

    def test_timeout_launch_oserror_and_missing_executor_are_distinct(self):
        path = self.root / "timeout"
        path.write_text(
            f"#!{sys.executable}\nimport sys, time\n"
            "sys.stdout.write('early'); sys.stdout.flush()\n"
            "time.sleep(30)\n")
        path.chmod(0o755)
        completed = fx.process([path], payload=None, timeout=0.2)
        self.assertTrue(completed["timed_out"])
        self.assertEqual(completed["stdout"], b"early")
        self.assertEqual(completed["stdout_sha256"], _sha(b"early"))

        nonexec = self.root / "not-executable"
        nonexec.write_text("not an executable\n")
        nonexec.chmod(0o644)
        launch = fx.process([nonexec], payload=b"", timeout=5)
        self.assertIsNone(launch["returncode"])
        self.assertTrue(launch["error"])
        failure = self.failure({"executor", "io"}, self.run_tool,
                               executables=[nonexec])
        process_record = failure.report["processes"][-1]
        self.assertEqual(process_record["status"], "launch")
        self.assertIsNone(process_record["returncode"])

        failure = self.failure({"io", "argument"}, self.run_tool,
                               executables=[self.root / "missing-executor"])
        self.assertEqual(failure.report.get("processes", []), [])

    def test_new_artifacts_directory_persists_raw_evidence(self):
        artifacts = self.root / "new-artifacts"
        report = self.run_tool(executables=EXES, artifacts=artifacts)
        self.assertTrue(report["pass"])
        self.assertEqual(Path(report["artifacts"]["directory"]), artifacts)
        self.assertTrue((artifacts / "inputs.bin").is_file())
        for trace in (0, 1):
            self.assertTrue(
                (artifacts / f"run-trace{trace}.descriptor").is_file())
        requests = sorted(artifacts.glob("exec*-trace*.descriptor"))
        stdout = sorted(artifacts.glob("exec*-trace*.stdout.bin"))
        stderr = sorted(artifacts.glob("exec*-trace*.stderr.bin"))
        records = sorted(artifacts.glob("exec*-trace*.process.json"))
        self.assertEqual(len(requests), len(EXES) * 2)
        self.assertEqual(len(stdout), len(EXES) * 2)
        self.assertEqual(len(stderr), len(EXES) * 2)
        self.assertEqual(len(records), len(EXES) * 2)
        first = requests[0].read_text()
        self.assertTrue(first.startswith("head ratio1-attention-ckpt-v1 "))
        self.assertEqual(first.count("\nrow "), 20)
        raw = json.loads(records[0].read_text())
        self.assertEqual(raw["returncode"], 0)
        self.assertIn("stdout_hex", process := report["executors"][0][
            "modes"][0]["process"])
        self.assertEqual(stdout[0].read_bytes(), bytes.fromhex(process["stdout_hex"]))
        self.assertEqual(stderr[0].read_bytes(), b"")

        existing = self.root / "existing-artifacts"
        existing.mkdir()
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, artifacts=str(existing), executor_env=TOOL_ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "argument")
        self.assertEqual(counted["profile"]["oracle"], 0)
        inside = self.checkpoint / "inside-artifacts"
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, artifacts=str(inside), executor_env=TOOL_ENVS)
        self.assertFalse(counted["accepted"])
        self.assertIn(counted["code"], {"argument", "io"})
        self.assertFalse(inside.exists())

    def test_report_target_exclusive_and_outside_checkpoint(self):
        script = str(Path(__file__).resolve())
        exe = self.root / "runner-exe"
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
        helped = fx.process([sys.executable, script, "--help"],
                            payload=None, timeout=120)
        self.assertEqual(helped["returncode"], 0, helped["stderr"])
        for forbidden in ("--allow-dirty", "--test-shape", "--control"):
            self.assertNotIn(forbidden, helped["stdout"].decode())
        for target in (self.root / "existing.json",
                       self.checkpoint / "inside.json"):
            if target.parent == self.root:
                target.write_text("keep")
            process = fx.process(
                [sys.executable, str(TOOL), "--checkpoint", str(self.checkpoint),
                 "--exe", str(exe), "--reference", str(self.reference),
                 "--report", str(target)],
                payload=None, timeout=120)
            with self.subTest(target=target):
                self.assertEqual(process["returncode"], 2, process["stderr"])
                self.assertIn("already exists" if target.parent == self.root
                              else "inside checkpoint",
                              process["stderr"].decode())
        self.assertEqual((self.root / "existing.json").read_text(), "keep")
        self.assertFalse((self.checkpoint / "inside.json").exists())

    # ------------------------------------------------------------- ASan
    def test_asan_preload_is_scoped_to_marked_child_only(self):
        self.assertNotIn("LD_PRELOAD", os.environ)
        report = self.shared_report()
        self.assertTrue(report["pass"])
        asan = {str(path) for path in ASAN_EXES}
        conversion_environment = report["conversion"]["process"].get(
            "environment", {})
        if str(Path(EXES[0]).resolve()) in asan:
            self.assertEqual(conversion_environment.get("LD_PRELOAD"),
                             str(ASAN_PRELOAD))
        else:
            self.assertNotIn("LD_PRELOAD", conversion_environment)
        for record in report["executors"]:
            for mode in record["modes"]:
                environment = mode["process"].get("environment", {})
                if record["path"] in asan:
                    self.assertTrue(record["asan"])
                    self.assertEqual(environment.get("LD_PRELOAD"),
                                     str(ASAN_PRELOAD))
                else:
                    self.assertFalse(record["asan"])
                    self.assertNotIn("LD_PRELOAD", environment)
        if not ASAN_EXES:
            preload = self.root / "dummy-preload.so"
            preload.write_bytes(b"not loaded")
            counted = self.tool_call(
                "run_counted", checkpoint=str(self.checkpoint),
                reference=str(self.reference), executables=[str(EXES[0])],
                steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
                test_shape=True, asan_exes=[], asan_preload=str(preload),
                executor_env=TOOL_ENVS)
            self.assertFalse(counted["accepted"])
            self.assertEqual(counted["code"], "argument")
        self.assertNotIn("LD_PRELOAD", os.environ)

    # ------------------------------------------------------------- harness
    def test_case_filter_requires_every_substring_and_cli_is_strict(self):
        suite = gather(argparse.Namespace(case=["test_main_success"]))
        self.assertIsNotNone(suite)
        self.assertGreater(suite.countTestCases(), 0)
        suite = gather(argparse.Namespace(
            case=["test_main_success", "__definitely_absent__"]))
        self.assertIsNone(suite)
        suite = gather(argparse.Namespace(case=["__definitely_absent__"]))
        self.assertIsNone(suite)
        missing = fx.process(
            [sys.executable, str(SCRIPT), "--exe",
             str(self.root / "missing")], timeout=120)
        self.assertEqual(missing["returncode"], 2, missing["stderr"])
        existing = self.root / "cli-artifacts"
        existing.mkdir()
        completed = fx.process(
            [sys.executable, str(SCRIPT), "--exe", str(EXES[0]),
             "--artifacts", str(existing)], timeout=120)
        self.assertEqual(completed["returncode"], 2, completed["stderr"])
        asan = fx.process(
            [sys.executable, str(SCRIPT), "--exe", str(EXES[0]),
             "--asan-exe", str(EXES[0])], timeout=120)
        self.assertEqual(asan["returncode"], 2, asan["stderr"])
        unmatched = fx.process(
            [sys.executable, str(SCRIPT), "--exe", str(EXES[0]),
             "--case", "__definitely_absent__"], timeout=120)
        self.assertEqual(unmatched["returncode"], 2, unmatched["stderr"])
        self.assertIn((MARKER + " 0").encode(), unmatched["stdout"])
        summary = fx.process(
            [sys.executable, str(SCRIPT), "--exe", str(EXES[0]),
             "--case", "test_summary_marker_fields_and_controls", "--json"],
            timeout=300)
        self.assertEqual(summary["returncode"], 0, summary["stderr"])
        self.assertIn((MARKER + " 1").encode(), summary["stdout"])
        self.assertIn(SUMMARY_MARKER.encode(), summary["stdout"])
        payload = json.loads(summary["stdout"].decode().splitlines()[-1])
        self.assertTrue(payload["success"])
        self.assertEqual(payload["cases"], 1)

    def test_summary_marker_fields_and_controls(self):
        class FakeTest:
            def __init__(self, identity):
                self.identity = identity

            def id(self):
                return self.identity

        passed = types.SimpleNamespace(
            failures=[], errors=[], skipped=[], subtest_status={},
            records=[("test_a", 0.25)])
        summary = fx.summarize(SUMMARY_MARKER, passed, SCRIPT, TOOL,
                               EXEC_SOURCE, [])
        self.assertEqual(summary["marker"], SUMMARY_MARKER)
        self.assertEqual(summary["cases"], 1)
        self.assertEqual(summary["passed"], 1)
        self.assertTrue(summary["success"])
        self.assertEqual(summary["failures"], 0)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(summary["skipped"], 0)
        fake = types.SimpleNamespace(
            failures=[(FakeTest("test_b"), "")],
            errors=[(FakeTest("test_c"), "")],
            skipped=[(FakeTest("test_d"), "")],
            subtest_status={"test_e": "fail"},
            records=[("test_b", 0.1), ("test_c", 0.1), ("test_d", 0.1),
                     ("test_e", 0.1)])
        summary = fx.summarize(SUMMARY_MARKER, fake, SCRIPT, TOOL,
                               EXEC_SOURCE, [])
        self.assertFalse(summary["success"])
        self.assertEqual(summary["failures"], 1)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["skipped"], 1)
        self.assertEqual(summary["passed"], 0)
        statuses = {item["id"]: item["status"] for item in summary["tests"]}
        self.assertEqual(statuses["test_b"], "fail")
        self.assertEqual(statuses["test_c"], "error")
        self.assertEqual(statuses["test_d"], "skip")
        self.assertEqual(statuses["test_e"], "fail")

    def test_no_skip_no_module_scope_tool_import_and_fixture_direction(self):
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
                    self.assertNotEqual(alias.name, "tools.ckpt_ratio1_attention")
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "tools.ckpt_ratio1_attention")
        fixture_tree = ast.parse(
            (SCRIPT.parent / "ckpt_ratio1_attention_fixture.py").read_text())
        names = set()
        for node in ast.walk(fixture_tree):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names.update(f"{module}.{alias.name}" for alias in node.names)
        self.assertNotIn("tools.ckpt_ratio1_attention", names)
        self.assertIn("ref.ratio1_attention", names)
        self.assertIn("ref.ratio1_kv", names)


def gather(arguments):
    loader = unittest.TestLoader()
    tests = list(loader.loadTestsFromTestCase(Ratio1AttentionCheckpointTests))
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
        description="P0058 layer.20 ratio-1 attention checkpoint parity")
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
