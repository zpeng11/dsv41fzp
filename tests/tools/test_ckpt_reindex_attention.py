#!/usr/bin/env python3
"""P0059 layer.20 -> layer.24 reindex-attention checkpoint binding and closure.

The synthetic checkpoint is written only by
``ckpt_reindex_attention_fixture`` from local config, shard headers and raw
bytes.  It contains exactly the twenty layer.20 source tensors from the accepted
P0058 binding plus sixteen layer.24 consumer tensors: thirteen main-attention
and three retrieval tensors.  Raw ``wo_a`` weights stay raw in each layer; the
consumer compressor and index-K production weights are not selected or read.

Truth is one independent fixture composition.  At every step the ordinary
``ref/ratio1_kv.py`` formal source row is appended to the shared two-way history,
the actual ``ref/ratio1_attention.py`` trace produces the formal source pool,
and the consumer's own ``ref/reindex_attention.py`` trace consumes that unchanged
pool on the consumer token and the consumer's own local SWA history.  Each layer
advances only its own formal ``current_kv``.  The tool's binding selector,
oracle, parser and report are never used to build an expectation.

Run after ``df_reindex_attention_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_reindex_attention.py --exe <executor>
    python3 tests/tools/test_ckpt_reindex_attention.py \\
        --exe <debug> --exe <release> --exe <asan> \\
        --asan-exe <asan> --asan-preload <libasan.so> --artifacts <newdir>

Every child goes through the fixture's raw process seal.  No case skips; missing
material, protocol, identity, executor and harness faults are non-zero.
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

import ckpt_reindex_attention_fixture as fx  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_reindex_attention.py"
EXEC_SOURCE = ROOT / "tests" / "attn" / "reindex_attention_ckpt_exec.cpp"
PROGRAM = "reindex_attention_ckpt_exec"
MARKER = "P0059_CKPT_REINDEX_ATTENTION_CASES"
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

TOOL_NAME = "tools.ckpt_reindex_attention"
TOOL_PATH = Path(@ROOT@) / "tools/ckpt_reindex_attention.py"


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


def profiled(tool, function, return_drift=None):
    targets = {}
    pairs = (
        ("ratio1_kv", tool.previous.ref_ratio1_kv._ratio1_kv),
        ("source_attention", tool.ref_ratio1_attention._ratio1_attention),
        ("consumer_attention", tool.ref_reindex._reindex_attention),
        ("dequant", tool.previous.ref_dequant.dequantize_fp8_weights),
        ("oracle", tool.oracle_steps),
        ("run", tool.run),
        ("convert", tool.verify_conversion),
    )
    for label, target in pairs:
        code = getattr(target, "__code__", None)
        if code is not None:
            targets[code] = label
    counts = {label: 0 for label, _ in pairs}

    def profiler(frame, event, argument):
        if event == "call":
            label = targets.get(frame.f_code)
            if label is not None:
                counts[label] += 1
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
                  stage=values.get("stage", "worktree"),
                  shape=tuple(values["shape"]),
                  test_shape=values.get("test_shape", False))
    tokens = values.get("input_tokens")
    if tokens is not None:
        kwargs["input_tokens"] = {
            "source": [tuple(row) for row in tokens["source"]],
            "consumer": [tuple(row) for row in tokens["consumer"]]}
    if values.get("executor_env"):
        kwargs["executor_env"] = values["executor_env"]
    if values.get("artifacts"):
        kwargs["artifacts"] = Path(values["artifacts"])
    kwargs["asan_exes"] = [Path(path) for path in values.get("asan_exes", [])]
    if values.get("asan_preload"):
        kwargs["asan_preload"] = Path(values["asan_preload"])
    if values.get("executor_sources"):
        kwargs["executor_sources"] = [Path(path)
                                      for path in values["executor_sources"]]
    return kwargs


try:
    if action == "preloaded_ref":
        import ref.reindex_attention  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_attention":
        import ref.ratio1_attention  # noqa: F401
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
                binding, request["converted"],
                role=request.get("role", "source"), shape=shape)}
        elif action == "descriptor":
            binding = bindings()
            result = {"descriptor": tool.descriptor_text(
                binding, request["steps"], request["trace"], shape)}
        elif action == "run_counted":
            return_drift = None
            type_injected = False
            if request.get("binding_drift"):
                mode = request["binding_drift"]
                return_drift = {
                    "code": tool.load_bindings.__code__, "done": False,
                    "mode": mode if isinstance(mode, str) else "offset"}
            if request.get("type_drift"):
                tool.Binding = type("DriftedBinding", (), {})
                type_injected = True
            report, counts, error = profiled(
                tool, lambda: tool.run(
                    request["checkpoint"], request.get("reference"),
                    request["executables"], **run_kwargs(request)),
                return_drift)
            injected = type_injected or (
                False if return_drift is None else return_drift["done"])
            if error is not None:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error),
                          "report": getattr(error, "report", None),
                          "profile": counts, "injected": injected}
            else:
                result = {"accepted": True, "report": report,
                          "profile": counts, "injected": injected}
        elif action == "run_counted_fault":
            targets = {
                "ratio1_kv": (tool.previous.ref_ratio1_kv, "_ratio1_kv"),
                "source_attention": (tool.ref_ratio1_attention,
                                     "_ratio1_attention"),
                "consumer_attention": (tool.ref_reindex,
                                       "_reindex_attention"),
                "score_row": (tool.ref_reindex, "_score_row"),
                "dequant": (tool.previous.ref_dequant,
                            "dequantize_fp8_weights"),
                "oracle": (tool, "oracle_steps"),
                "load_bindings": (tool, "load_bindings"),
                "verify_conversion": (tool, "verify_conversion"),
            }
            module, attribute = targets[request["target"]]
            original_callable = getattr(module, attribute)
            if request["fault"] == "rebind":
                def replacement(*args, **kwargs):
                    return original_callable(*args, **kwargs)
                setattr(module, attribute, replacement)
            elif request["fault"] == "code":
                original_callable.__code__ = _code_drift.__code__
            else:
                raise AssertionError("unknown fault " + request["fault"])
            report, counts, error = profiled(
                tool, lambda: tool.run(
                    request["checkpoint"], request.get("reference"),
                    request["executables"], **run_kwargs(request)))
            if error is not None:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error),
                          "report": getattr(error, "report", None),
                          "profile": counts, "injected": True}
            else:
                result = {"accepted": True, "report": report,
                          "profile": counts, "injected": True}
        elif action == "run_fault":
            injected = {"done": False}

            def progress(phase, detail=None, **kwargs):
                if injected["done"] or phase != request["phase"]:
                    return
                kind = request["fault"]
                if kind == "payload":
                    path = Path(request["path"])
                    with path.open("r+b") as stream:
                        stream.seek(request["offset"])
                        value = stream.read(1)
                        stream.seek(request["offset"])
                        stream.write(bytes([value[0] ^ 1]))
                elif kind == "source":
                    Path(request["extra_source"]).write_text(
                        "changed source identity\n")
                else:
                    return
                injected["done"] = True

            kwargs = run_kwargs(request)
            kwargs["progress"] = progress
            report, counts, error = profiled(
                tool, lambda: tool.run(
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


def _bits_sha(values, width):
    return hashlib.sha256(b"".join(
        (int(value) & ((1 << (width * 8)) - 1)).to_bytes(width, "little")
        for value in values)).hexdigest()


def _hex_image(values, width):
    digits = width * 2
    return [f"{int(value) & ((1 << (width * 8)) - 1):0{digits}x}"
            for value in values]


def _filtered_tool_env(paths):
    """Keep only sanitizer environment for executables selected by this call."""
    selected = {str(Path(item).absolute()) for item in paths}
    return {key: value for key, value in TOOL_ENVS.items()
            if key in selected}


def probe(action, timeout=3600, **request):
    return fx.process([sys.executable, "-c", DRIVER],
                      payload={"action": action, **request},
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


class ReindexAttentionCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="p0059-ckpt-reindex-attn-")
        cls.root = Path(cls.temp.name)
        cls.checkpoint, cls.reference, cls.truth = fx.build_checkpoint(
            cls.root / "valid")
        cls.source = fx.tokens_for(fx.STEPS, fx.SHAPE)
        cls.consumer = fx.consumer_tokens(fx.STEPS, fx.SHAPE)
        cls._expected = None
        cls.converted = {
            "source": fx.write_converted_wo_a(
                cls.root / "source.bf16", cls.truth, fx.SHAPE, "source"),
            "consumer": fx.write_converted_wo_a(
                cls.root / "consumer.bf16", cls.truth, fx.SHAPE, "consumer"),
        }
        cls.inputs = fx.write_inputs(cls.root / "inputs.bin",
                                     cls.source, cls.consumer)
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
            cls._expected = fx.reference_steps(
                cls.source, cls.consumer, cls.truth, fx.SHAPE)
        return cls._expected

    def tool_call(self, action, **payload):
        return tool_call(action, **payload)

    def tokens_pair(self, steps, shape):
        return (fx.tokens_for(steps, shape),
                fx.consumer_tokens(steps, shape))

    def run_tool(self, checkpoint=None, reference=None, executables=None,
                 steps=fx.STEPS, stage="worktree", shape=fx.SHAPE,
                 test_shape=True, source=None, consumer=None,
                 executor_env=None, artifacts=None):
        source, consumer = (self.tokens_pair(steps, shape)
                            if source is None or consumer is None
                            else (source, consumer))
        selected = ([EXES[0]] if executables is None
                    else [Path(item) for item in executables])
        selected_paths = {str(Path(item).absolute()) for item in selected}
        asan_exes = [path for path in ASAN_EXES
                     if str(path) in selected_paths]
        preload = ASAN_PRELOAD if asan_exes else None
        environment = (_filtered_tool_env(selected) if executor_env is None
                       else executor_env)
        result = self.tool_call(
            "run_counted",
            checkpoint=str(self.checkpoint if checkpoint is None
                           else checkpoint),
            reference=str(self.reference if reference is None else reference),
            executables=[str(item) for item in selected],
            steps=steps, stage=stage, shape=list(shape),
            test_shape=test_shape,
            input_tokens={"source": [list(row) for row in source],
                          "consumer": [list(row) for row in consumer]},
            executor_env=environment,
            asan_exes=[str(path) for path in asan_exes],
            asan_preload=(None if preload is None else str(preload)),
            artifacts=(None if artifacts is None else str(artifacts)))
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
                    "run_counted", checkpoint=str(cls.checkpoint),
                    reference=str(cls.reference),
                    executables=[str(item) for item in EXES],
                    steps=fx.STEPS, stage="worktree",
                    shape=list(fx.SHAPE), test_shape=True,
                    input_tokens={
                        "source": [list(row) for row in cls.source],
                        "consumer": [list(row) for row in cls.consumer]},
                    executor_env=TOOL_ENVS,
                    asan_exes=[str(path) for path in ASAN_EXES],
                    asan_preload=(None if ASAN_PRELOAD is None
                                  else str(ASAN_PRELOAD)),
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

    def invoke(self, executable=None, trace=0, descriptor=None, inputs=None,
               converted_source=None, converted_consumer=None, argv=None,
               cwd="/tmp"):
        executable = Path(EXES[0] if executable is None else executable)
        environment = dict(ENVS.get(str(executable.absolute()), {}))
        arguments = [
            "run",
            "--descriptor", str(descriptor or self.descriptors[trace]["path"]),
            "--inputs", str(inputs or self.inputs["path"]),
            "--converted-wo-a", str(converted_source or
                                    self.converted["source"]["path"]),
            "--converted-consumer-wo-a", str(
                converted_consumer or self.converted["consumer"]["path"]),
            "--trace", str(trace)]
        return fx.process(
            [executable, *(argv if argv is not None else arguments)],
            payload=None, timeout=600, cwd=cwd, env=environment)

    def assert_chain(self, parsed, expected, trace, shape=fx.SHAPE):
        total, fields = fx.compare_records(parsed, expected, trace, shape)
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
               "    print('reindex-attention-ckpt-v1 response op=run', "
               "end='')\n    sys.exit(0)\n" if fault == "partial" else "")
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
            + (f"if {drift!r} == 'executor':\n"
               "    with open(__file__, 'a') as stream:\n"
               "        stream.write('\\n# executor drift\\n')\n"
               if drift == "executor" else "")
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
            "load_bindings", checkpoint=str(self.checkpoint),
            reference=str(self.reference), shape=list(fx.SHAPE))
        tensors = result["tensors"]
        self.assertEqual(tuple(tensors), fx.TENSOR_ORDER)
        self.assertEqual(len(tensors), 36)
        self.assertEqual(len(set(tensors) & set(fx.SOURCE_ORDER)), 20)
        self.assertEqual(len(set(tensors) & set(fx.CONSUMER_ORDER)), 16)
        self.assertEqual(len(fx.TENSOR_MAIN_ORDER), 13)
        self.assertEqual(len(fx.TENSOR_RETRIEVAL_ORDER), 3)
        joined = " ".join(tensors).lower()
        for forbidden in ("wgate", "layers.19.", "layers.25.",
                          f"{fx.CONSUMER_PREFIX}.compressor",
                          f"{fx.CONSUMER_INDEXER}.wk",
                          f"{fx.CONSUMER_INDEXER}.k_norm"):
            self.assertNotIn(forbidden, joined)
        self.assertEqual(tuple(result["shape"]), fx.SHAPE)
        for name in fx.TENSOR_ORDER:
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
        for source, consumer in zip(fx.SOURCE_ORDER[:16],
                                    fx.CONSUMER_ORDER):
            self.assertEqual(tensors[consumer]["shape"],
                             tensors[source]["shape"], consumer)
            self.assertEqual(tensors[consumer]["dtype"],
                             tensors[source]["dtype"], consumer)
        # The accepted periodic payload recipes may legally collide.  Role
        # identity is asserted on representative materials that do not collide.
        for source, consumer in (
                (fx.WQB, fx.CONSUMER_ORDER[2]),
                (fx.WQA_SCALE, fx.CONSUMER_ORDER[1]),
                (fx.WKV, fx.CONSUMER_ORDER[4]),
                (fx.IWPROJ, fx.CONSUMER_ORDER[15])):
            self.assertNotEqual(self.truth[source]["payload"],
                                self.truth[consumer]["payload"], consumer)

    def test_layout_matches_independent_bytes_for_model_and_small_shapes(self):
        for shape in (fx.MODEL_SHAPE, fx.SHAPE, fx.WIDE_SHAPE):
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
        self.assertEqual(tuple(model[fx.WQA][1]), (1280, 5120))
        self.assertEqual(tuple(model[fx.CWKV][1]), (512, 5120))
        self.assertEqual(tuple(model[fx.WQB][1]), (32768, 1280))
        self.assertEqual(tuple(model[fx.WOA][1]), (8192, 4096))
        consumer_woa = fx.CONSUMER_ORDER[6]
        consumer_woa_scale = fx.CONSUMER_ORDER[7]
        self.assertEqual(tuple(model[consumer_woa][1]), (8192, 4096))
        self.assertEqual(tuple(model[consumer_woa_scale][1]), (256, 128))
        self.assertNotIn(f"{fx.CONSUMER_PREFIX}.compressor.wkv.weight", model)
        converted = fx.conversion_layout(fx.MODEL_SHAPE)
        self.assertEqual(converted["bytes"], 8192 * 4096 * 2)
        self.assertEqual(converted["elements"], 8192 * 4096)

    def test_binding_wrong_name_layer_dtype_shape_length_alias_truncate(self):
        def rename_source(entries):
            entries["layers.19.attn.wq_a.weight"] = entries.pop(fx.WQA)
            return entries

        def rename_consumer(entries):
            entries["layers.25.attn.wq_a.weight"] = entries.pop(
                fx.CONSUMER_ORDER[0])
            return entries

        def drop_consumer(entries):
            entries.pop(fx.CONSUMER_ORDER[15])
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
            entries[fx.CONSUMER_ORDER[13]]["shape"] = (
                fx.SHAPE[6], fx.SHAPE[1])
            return entries

        def short_header(entries):
            entries[fx.WKV]["header_offsets"] = (
                0, len(entries[fx.WKV]["payload"]) - 1)
            return entries

        def beyond(entries):
            length = len(entries[fx.WKV]["payload"])
            entries[fx.WKV]["header_offsets"] = (1 << 20, (1 << 20) + length)
            return entries

        cases = (("source-layer", dict(mutate=rename_source)),
                 ("consumer-layer", dict(mutate=rename_consumer)),
                 ("consumer-drop", dict(mutate=drop_consumer)),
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

    def test_consumer_production_tensors_absent_and_decoys_ignored(self):
        def drop_production(entries):
            for name in (
                    f"{fx.CONSUMER_PREFIX}.compressor.wkv.weight",
                    f"{fx.CONSUMER_PREFIX}.compressor.norm.weight",
                    f"{fx.CONSUMER_PREFIX}.compressor.wgate.weight",
                    f"{fx.CONSUMER_INDEXER}.wk.weight",
                    f"{fx.CONSUMER_INDEXER}.k_norm.weight"):
                entries.pop(name, None)
            return entries

        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "selective", mutate=drop_production, extras=(
                ("layers.20.attn.wo_a.bf16", "BF16",
                 (fx.SHAPE[4] * fx.SHAPE[5], fx.SHAPE[2] * fx.SHAPE[3] //
                  fx.SHAPE[4]), 13),
            ))
        (checkpoint / "model-unreferenced.safetensors").write_bytes(
            b"not a referenced safetensors shard")
        result = self.tool_call(
            "load_bindings", checkpoint=str(checkpoint),
            reference=str(reference), shape=list(fx.SHAPE))
        self.assertEqual(tuple(result["tensors"]), fx.TENSOR_ORDER)
        for name in fx.TENSOR_ORDER:
            self.assertEqual(result["tensors"][name]["payload_sha256"],
                             _sha(truth[name]["payload"]))
        joined = " ".join(result["tensors"]).lower()
        self.assertNotIn(f"{fx.CONSUMER_PREFIX}.compressor", joined)
        self.assertNotIn(f"{fx.CONSUMER_INDEXER}.wk", joined)
        self.assertNotIn(f"{fx.CONSUMER_INDEXER}.k_norm", joined)
        self.assertNotIn("layers.19.", joined)
        self.assertNotIn("wo_a.bf16", joined)
        descriptor_text = fx.build_descriptor(truth, fx.SHAPE, fx.STEPS, 0)
        self.assertEqual(descriptor_text.count("\nrow "), 36)
        self.assertNotIn(f"{fx.CONSUMER_PREFIX}.compressor", descriptor_text)
        self.assertNotIn(f"{fx.CONSUMER_INDEXER}.wk", descriptor_text)
        self.assertNotIn(f"{fx.CONSUMER_INDEXER}.k_norm", descriptor_text)

    def test_decoys_and_wrong_layer_are_ignored_by_name(self):
        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "decoys")
        result = self.tool_call(
            "load_bindings", checkpoint=str(checkpoint),
            reference=str(reference), shape=list(fx.SHAPE))
        self.assertEqual(tuple(result["tensors"]), fx.TENSOR_ORDER)
        for name in fx.TENSOR_ORDER:
            self.assertEqual(result["tensors"][name]["payload_sha256"],
                             _sha(truth[name]["payload"]))
        self.assertNotIn(fx.CWGATE, result["tensors"])
        self.assertNotIn("layers.20.attn.wo_a.bf16", result["tensors"])

        extra_shard = checkpoint / "model-extra.safetensors"
        extra_shard.write_bytes(b"not a safetensors shard")
        corrupt = self.tool_call(
            "load_bindings", checkpoint=str(checkpoint),
            reference=str(reference), shape=list(fx.SHAPE))
        self.assertEqual(tuple(corrupt["tensors"]), fx.TENSOR_ORDER)

    # ---------------------------------------------------------- conversion
    def test_two_wo_a_conversions_independent_bytes_and_full_payload(self):
        expectations = {
            role: fx.conversion_expectation(self.truth, fx.SHAPE, role)
            for role in ("source", "consumer")}
        for role, expected in expectations.items():
            self.assertEqual(len(expected["data"]),
                             fx.conversion_layout(fx.SHAPE)["bytes"])
            self.assertEqual(expected["converted_sha256"],
                             self.converted[role]["sha256"])
            self.assertEqual(expected["elements"],
                             fx.conversion_layout(fx.SHAPE)["elements"])
            self.assertNotEqual(expected["converted_sha256"],
                                expected["raw_weight_sha256"])
            result = self.tool_call(
                "verify_conversion", checkpoint=str(self.checkpoint),
                reference=str(self.reference), shape=list(fx.SHAPE),
                converted=str(self.converted[role]["path"]), role=role)
            verification = result["verification"]
            self.assertTrue(verification["pass"])
            self.assertEqual(verification["elements"], expected["elements"])
            self.assertEqual(verification["bytes"], len(expected["data"]))
            self.assertEqual(verification["sha256"],
                             expected["converted_sha256"])
        self.assertNotEqual(expectations["source"]["converted_sha256"],
                            expectations["consumer"]["converted_sha256"])

        report = self.shared_report()
        self.assertEqual(report["counts"]["converted_payloads"], 2)
        contexts = [process["context"] for process in report["processes"]]
        self.assertEqual(contexts.count("convert-source-woa"), 1)
        self.assertEqual(contexts.count("convert-consumer-woa"), 1)
        for role, expected in expectations.items():
            conversion = report["conversion"][role]
            self.assertEqual(Path(conversion["executor"]),
                             Path(EXES[0]).resolve())
            self.assertEqual(conversion["raw"]["weight"]["payload_sha256"],
                             expected["raw_weight_sha256"])
            self.assertEqual(conversion["raw"]["scale"]["payload_sha256"],
                             expected["raw_scale_sha256"])
            self.assertEqual(conversion["converted"]["sha256"],
                             expected["converted_sha256"])
            self.assertEqual(conversion["converted"]["bytes"],
                             len(expected["data"]))
            self.assertTrue(conversion["verification"]["pass"])
            self.assertEqual(conversion["verification"]["elements"],
                             expected["elements"])
            self.assertEqual(conversion["process"]["returncode"], 0)
            self.assertTrue(conversion["process"]["stdout"].startswith("ok ; "))
            self.assertEqual(conversion["process"]["stderr"], "")
        self.assertNotEqual(report["conversion"]["source"]["converted"]["path"],
                            report["conversion"]["consumer"]["converted"]["path"])

    def test_conversion_nonfinite_roles_are_rejected_without_output(self):
        for role in ("source", "consumer"):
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
                [EXES[0], "convert-source-woa" if role == "source"
                 else "convert-consumer-woa", "--descriptor", str(descriptor)],
                payload=None, timeout=600, env=ENVS.get(str(EXES[0]), {}))
            self.assert_rejected(completed,
                                 contains=("conversion", "non-finite"))
            self.assertFalse(output.exists())

    def test_convert_response_is_exact_before_oracle(self):
        path = self.fake_run(
            "bad-convert-response",
            convert_transform="out = out.replace(b'ok ; ', b'OK ; ', 1)")
        failure = self.failure({"protocol", "conversion"},
                               self.run_tool, executables=[path])
        self.assertTrue(failure.report["processes"])
        self.assertEqual(failure.report["processes"][-1]["context"],
                         "convert-source-woa")
        self.assertNotIn("oracle", failure.report)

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
        self.assertEqual(report["counts"]["bound_tensors"], 36)
        self.assertEqual(report["counts"]["run_rows"], 36)
        self.assertEqual(report["counts"]["converted_payloads"], 2)
        self.assertEqual(len(report["binding"]), 36)
        self.assertEqual(set(report["binding"]), set(fx.SHORT_ORDER))
        self.assertEqual(set(report["inputs"]), {"source", "consumer"})
        self.assertEqual(report["dirty"], report["initial_git"]["dirty"])
        self.assertEqual(report["git_sha"], report["initial_git"]["git_sha"])
        self.assertEqual(report["version"], report["initial_git"]["version"])
        window = report["evidence_window"]
        self.assertTrue(window["stable"])
        self.assertEqual(window["initial"], window["start"])
        self.assertEqual(window["start"], window["end"])
        self.assertEqual(len(report["executors"]), len(EXES))
        self.assertEqual(len(report["processes"]), len(EXES) * 2 + 2)
        expected = self.expected_records()
        expected_mode = {}
        expected_full = {}
        for trace in (0, 1):
            names_all = fx.STEP_ORDER + (fx.TRACE_FIELDS if trace else ())
            names = tuple(
                name for name in names_all
                if name not in fx.SCALAR_FIELDS and name not in fx.HASH_FIELDS)
            expected_mode[trace] = sum(
                len(record[name]) for record in expected for name in names)
            expected_full[trace] = sum(
                1 if name in fx.SCALAR_FIELDS or name in fx.HASH_FIELDS
                else len(record[name])
                for record in expected for name in names_all)
        aggregate = 0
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
                trace = mode["trace"]
                names = tuple(
                    name for name in (
                        fx.STEP_ORDER + (fx.TRACE_FIELDS if trace else ()))
                    if name not in fx.SCALAR_FIELDS
                    and name not in fx.HASH_FIELDS)
                self.assertEqual(mode["comparisons"], expected_mode[trace])
                self.assertTrue(mode["fields"])
                counted = 0
                for position, want in enumerate(expected):
                    fields = mode["fields"][str(position)]
                    for name in names:
                        self.assertEqual(fields[name]["elements"],
                                         len(want[name]), name)
                        counted += len(want[name])
                self.assertEqual(counted, expected_mode[trace])
                process = mode["process"]
                parsed = fx.parse_response(
                    process["stdout"], steps=fx.STEPS,
                    trace=mode["trace"], shape=fx.SHAPE)
                total, _ = fx.compare_records(
                    parsed, expected, mode["trace"], fx.SHAPE)
                self.assertEqual(total, expected_full[trace])
                aggregate += expected_mode[trace]
                self.assertEqual(process["returncode"], 0)
                self.assertEqual(process["stderr"], "")
                self.assertTrue(process["completed"])
                self.assertEqual(process["status"], "exited")
                self.assertEqual(process["stdout"],
                                 bytes.fromhex(process["stdout_hex"]).decode())
                self.assertEqual(process["stderr_hex"], "")
        self.assertEqual(report["comparisons"]["total"], aggregate)

    def test_shared_oracle_profile_and_dual_local_history(self):
        report = self.shared_report()
        self.assertEqual(self.profile["ratio1_kv"], fx.STEPS)
        self.assertEqual(self.profile["source_attention"], fx.STEPS)
        self.assertEqual(self.profile["consumer_attention"], fx.STEPS)
        self.assertEqual(self.profile["oracle"], 1)
        self.assertEqual(self.profile["run"], 1)
        self.assertEqual(self.profile["convert"], 2)
        self.assertGreater(self.profile["dequant"], 0)
        oracle = report["oracle"]
        self.assertEqual(oracle["steps"], fx.STEPS)
        self.assertEqual(oracle["upstream_calls"], fx.STEPS)
        self.assertEqual(oracle["source_attention_trace_calls"], fx.STEPS)
        self.assertEqual(oracle["consumer_attention_trace_calls"], fx.STEPS)
        self.assertIn("ratio1_kv", oracle["source"])
        self.assertIn("ratio1_attention", oracle["source"])
        self.assertIn("reindex_attention", oracle["source"])
        self.assertIn("one", oracle["reuse"].lower())
        self.assertIn("shared", oracle["reuse"].lower())
        self.assertEqual(len(oracle["records"]), fx.STEPS)
        for position, (record, want) in enumerate(
                zip(oracle["records"], self.expected_records())):
            self.assertEqual(record["position"], position)
            for name in ("n", "rows", "selected_rows", "blocks", "pool_blocks",
                         "kv_position", "pool_position", "pool_visible",
                         "c_pool_position", "c_pool_visible",
                         "c_selection_position", "c_selection_visible"):
                self.assertEqual(record[name], want[name], name)
            for name in fx.HASH_FIELDS:
                self.assertEqual(record[name], want[name], name)
            for name in fx.STEP_ORDER + fx.TRACE_FIELDS:
                if name in fx.SCALAR_FIELDS or name in fx.HASH_FIELDS:
                    continue
                self.assertEqual(
                    record[name],
                    _hex_image(want[name], fx.FIELD_WIDTH[name]), name)
        expected = self.expected_records()
        for record in expected[1:]:
            self.assertNotEqual(record["history_swa_fnv"],
                                record["c_history_swa_fnv"])
        for record in expected:
            self.assertNotEqual(record["hidden_bf16"],
                                record["c_hidden_bf16"])
            self.assertNotEqual(record["current_kv_bf16"],
                                record["c_current_kv_bf16"])

    def test_direct_executor_ordinary_and_trace_match_independent_fixture(self):
        for trace in (0, 1):
            with self.subTest(trace=trace):
                completed = self.invoke(trace=trace)
                self.assertEqual(completed["returncode"], 0,
                                 completed["stderr"])
                self.assertEqual(completed["stderr"], b"")
                parsed = fx.parse_response(
                    completed["stdout"].decode("utf-8"), steps=fx.STEPS,
                    trace=trace, shape=fx.SHAPE)
                self.assert_chain(parsed, self.expected_records(), trace)
                self.assertEqual(parsed["header"]["source"],
                                 fx.SOURCE_LAYER)
                self.assertEqual(parsed["header"]["consumer"],
                                 fx.CONSUMER_LAYER)
                self.assertEqual(parsed["header"]["trace"], trace)
                self.assertNotIn("layer", parsed["header"])
                for name in ("selected", "candidate_blocks", "indices",
                             "c_selected"):
                    if name in parsed["steps"][0]:
                        self.assertTrue(all(
                            0 <= value <= 0xFFFFFFFF
                            for value in parsed["steps"][0][name]), name)

    def test_nine_steps_cross_block_and_consumer_pool_handoff(self):
        report = self.shared_report()
        expected = self.expected_records()
        self.assertEqual(len(expected), 9)
        last = expected[-1]
        self.assertEqual(last["rows"], 9)
        self.assertEqual(last["blocks"], 2)
        self.assertEqual(last["pool_blocks"], 2)
        self.assertEqual(last["candidate_blocks"], (0, 1))
        self.assertEqual(last["pool_visible"], 9)
        self.assertEqual(last["c_pool_visible"], 9)
        self.assertEqual(last["c_selection_visible"], 9)
        self.assertEqual(len(last["c_selected"]), 9)
        mode = next(mode for record in report["executors"]
                    for mode in record["modes"] if mode["trace"] == 1)
        parsed = fx.parse_response(
            mode["process"]["stdout"], steps=fx.STEPS, trace=1,
            shape=fx.SHAPE)
        self.assert_chain(parsed, expected, 1)
        self.assertEqual(parsed["steps"][-1]["blocks"], 2)
        self.assertEqual(parsed["steps"][-1]["pool_blocks"], 2)
        self.assertEqual(parsed["steps"][-1]["c_pool_visible"], 9)
        self.assertEqual(parsed["steps"][-1]["c_selection_visible"], 9)
        self.assertEqual(len(parsed["steps"][-1]["c_selected"]), 9)

    def test_wide_shape_96_carries_all_lengths_and_trace_seams(self):
        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "wide", shape=fx.WIDE_SHAPE)
        source, consumer = self.tokens_pair(fx.STEPS, fx.WIDE_SHAPE)
        expected = fx.reference_steps(source, consumer, truth,
                                      fx.WIDE_SHAPE)
        converted = {
            "source": fx.write_converted_wo_a(
                self.root / "wide-source.bf16", truth, fx.WIDE_SHAPE,
                "source"),
            "consumer": fx.write_converted_wo_a(
                self.root / "wide-consumer.bf16", truth, fx.WIDE_SHAPE,
                "consumer"),
        }
        inputs = fx.write_inputs(
            self.root / "wide-inputs.bin", source, consumer)
        path = self.root / "wide.descriptor"
        descriptor = fx.write_descriptor(
            path, fx.build_descriptor(truth, fx.WIDE_SHAPE, fx.STEPS, 1))
        completed = self.invoke(
            trace=1, descriptor=descriptor["path"], inputs=inputs["path"],
            converted_source=converted["source"]["path"],
            converted_consumer=converted["consumer"]["path"])
        self.assertEqual(completed["returncode"], 0, completed["stderr"])
        parsed = fx.parse_response(
            completed["stdout"].decode("utf-8"), steps=fx.STEPS, trace=1,
            shape=fx.WIDE_SHAPE)
        self.assert_chain(parsed, expected, 1, fx.WIDE_SHAPE)
        counts = fx.field_count(fx.WIDE_SHAPE, 0)
        first = parsed["steps"][0]
        self.assertEqual(len(first["kv_main_packed"]), 96 // 2)
        self.assertEqual(len(first["kv_index_packed"]), 96 // 2)
        self.assertEqual(len(first["qr_bf16"]), fx.WIDE_SHAPE[1])
        self.assertEqual(len(first["c_qr_bf16"]), fx.WIDE_SHAPE[1])
        self.assertEqual(len(first["candidates_bf16"]),
                         counts["candidates_bf16"])
        self.assertEqual(len(first["c_candidates_bf16"]),
                         counts["c_candidates_bf16"])

    def test_consumer_inputs_are_distinct_and_artificial(self):
        report = self.shared_report()
        self.assertEqual(set(report["inputs"]), {"source", "consumer"})
        for role, tokens in (("source", self.source),
                             ("consumer", self.consumer)):
            rows = self._input_rows(report, role)
            self.assertEqual(len(rows), fx.STEPS)
            for position, (codes, token) in enumerate(zip(rows, tokens)):
                self.assertEqual(tuple(codes), tuple(token), (role, position))
            self.assertTrue(all(len(set(token)) > 1 for token in rows))
            self.assertTrue(all((code & 0x7F80) != 0x7F80
                                for row in rows for code in row))
        self.assertNotEqual([tuple(row) for row in self.source],
                            [tuple(row) for row in self.consumer])
        self.assertNotEqual(self.source[0], self.consumer[0])
        recipe = report.get("input_recipe", {})
        semantics = str(recipe.get("semantics", "")).lower()
        if semantics:
            self.assertIn("artificial", semantics)
            self.assertTrue("independent" in semantics or "own" in semantics,
                            semantics)

    def _input_rows(self, report, role):
        value = report["inputs"][role]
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
        width = len(flat) // fx.STEPS
        return [tuple(flat[offset:offset + width])
                for offset in range(0, len(flat), width)]

    def test_hidden_nan_class_only_and_finite_current_seams(self):
        def record(**overrides):
            value = {name: 0 for name in fx.SCALAR_FIELDS}
            value.update(position=0, n=1, rows=1, selected_rows=1, blocks=1,
                         pool_blocks=1, kv_position=0, pool_position=0,
                         pool_visible=1, c_pool_position=0, c_pool_visible=1,
                         c_selection_position=0, c_selection_visible=1)
            for name in fx.STEP_ORDER + fx.TRACE_FIELDS:
                if name not in value and name not in fx.HASH_FIELDS:
                    value[name] = ()
            for name in fx.HASH_FIELDS:
                value[name] = "0" * 16
            value.update(overrides)
            return value

        def compare(got, want, trace=0):
            fx.compare_records([got], [want], trace, fx.SHAPE)

        compare(record(hidden_bf16=(0x7FC1,)),
                record(hidden_bf16=(0x7FC2,)))
        compare(record(c_hidden_bf16=(0x7FC1,)),
                record(c_hidden_bf16=(0x7FC2,)))
        for got, want, trace in (
                (record(hidden_bf16=(0x3F81,)),
                 record(hidden_bf16=(0x3F80,)), 0),
                (record(hidden_bf16=(0x7F80,)),
                 record(hidden_bf16=(0x7FC2,)), 0),
                (record(hidden_bf16=(0x8000,)),
                 record(hidden_bf16=(0x0000,)), 0),
                (record(current_kv_bf16=(0x7FC1,)),
                 record(current_kv_bf16=(0x7FC2,)), 0),
                (record(c_current_kv_bf16=(0x7FC1,)),
                 record(c_current_kv_bf16=(0x7FC2,)), 0),
                (record(attention_bf16=(0x7FC1,)),
                 record(attention_bf16=(0x7FC2,)), 1),
                (record(c_attention_bf16=(0x7FC1,)),
                 record(c_attention_bf16=(0x7FC2,)), 1),
                (record(hidden_bf16=(0x10000,)),
                 record(hidden_bf16=(0x10000,)), 0),
                (record(hidden_bf16=(True,)),
                 record(hidden_bf16=(True,)), 0)):
            with self.subTest(value=got):
                with self.assertRaises(AssertionError):
                    compare(got, want, trace)

    # ----------------------------------------------------- identity gates
    def test_binding_source_module_window_and_toolself_drift(self):
        self.assertTrue(self.shared_report()["pass"])
        common = dict(
            checkpoint=str(self.checkpoint), reference=str(self.reference),
            executables=[str(EXES[0])], steps=fx.STEPS, stage="worktree",
            shape=list(fx.SHAPE), test_shape=True,
            executor_env=_filtered_tool_env([EXES[0]]),
            input_tokens={
                "source": [list(row) for row in self.source],
                "consumer": [list(row) for row in self.consumer]})
        for mode, detail in (("offset", "binding tensor differs"),
                             ("delete", "tensor set differs")):
            with self.subTest(binding_drift=mode):
                counted = self.tool_call(
                    "run_counted", binding_drift=mode, **common)
                self.assertFalse(counted["accepted"])
                self.assertEqual(counted["code"], "identity")
                self.assertTrue(counted["injected"])
                self.assertIsNotNone(counted["report"])
                self.assertEqual(counted["report"]["failure"]["stage"],
                                 "binding")
                self.assertIn(detail,
                              counted["report"]["failure"]["detail"].lower())
                self.assertEqual(counted["profile"]["oracle"], 0)
                self.assertNotIn("oracle", counted["report"])
        counted = self.tool_call("run_counted", type_drift=True, **common)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "identity")
        self.assertTrue(counted["injected"])
        self.assertIsNotNone(counted["report"])
        self.assertEqual(counted["report"]["failure"]["stage"],
                         "identity_initial")
        self.assertIn("type identity changed",
                      counted["report"]["failure"]["detail"].lower())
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
        self.assertTrue(self.shared_report()["pass"])
        for target in ("ratio1_kv", "source_attention", "consumer_attention",
                       "score_row", "dequant", "oracle", "load_bindings",
                       "verify_conversion"):
            for fault in ("rebind", "code"):
                with self.subTest(target=target, fault=fault):
                    counted = self.tool_call(
                        "run_counted_fault",
                        checkpoint=str(self.checkpoint),
                        reference=str(self.reference),
                        executables=[str(EXES[0])], steps=fx.STEPS,
                        stage="worktree", shape=list(fx.SHAPE),
                        test_shape=True, fault=fault, target=target,
                        executor_env=_filtered_tool_env([EXES[0]]),
                        input_tokens={
                            "source": [list(row) for row in self.source],
                            "consumer": [list(row) for row in self.consumer]})
                    self.assertTrue(counted["injected"])
                    self.assertFalse(counted["accepted"])
                    self.assertEqual(counted["code"], "identity")
                    self.assertEqual(counted["profile"]["oracle"], 0)
                    self.assertNotIn("oracle", counted["report"])

    def test_fresh_source_only_loader_rejects_preloaded_references(self):
        self.assertTrue(self.shared_report()["pass"])
        result = self.tool_call("import_only")
        self.assertIn("tools.ckpt_reindex_attention", result["modules"])
        for module in ("ref.reindex_attention", "ref.ratio1_attention",
                       "ref.ratio1_kv", "ref.dequant", "ref.fp8_linear",
                       "ref.bf16_grouped_linear", "ref.full_indexer",
                       "ref.candidate_indexer", "ref.rope"):
            self.assertIn(module, result["modules"])
        for action, module in (
                ("preloaded_ref", "ref.reindex_attention"),
                ("preloaded_attention", "ref.ratio1_attention"),
                ("preloaded_kv", "ref.ratio1_kv")):
            with self.subTest(action=action):
                failure = self.failure({None, "identity"}, self.tool_call,
                                       action)
                self.assertEqual(failure.kind, "RuntimeError")
                self.assertIn(
                    "required reference modules were loaded before this tool",
                    failure.detail)
                if action == "preloaded_ref":
                    # Importing ref.reindex_attention first loads its accepted
                    # transitive references; the old source gate rejects those.
                    self.assertIn("ref.dequant", failure.detail)
                else:
                    self.assertIn(module, failure.detail)
        failure = self.failure({None}, self.tool_call, "preloaded_self")
        self.assertIn("loaded before", failure.detail)
        modules = self.tool_call("module_identities")["modules"]
        for identity in modules.values():
            self.assertEqual(identity.get("loader"), "source-only")
            self.assertFalse(identity.get("preloaded_before_import", True))

    def test_formal_dirty_and_test_shape_gates_stop_before_oracle(self):
        self.assertTrue(self.shared_report()["pass"])
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="formal", shape=list(fx.SHAPE),
            test_shape=True, executor_env=_filtered_tool_env([EXES[0]]),
            input_tokens={
                "source": [list(row) for row in self.source],
                "consumer": [list(row) for row in self.consumer]})
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "argument")
        self.assertIsNotNone(counted["report"])
        self.assertEqual(counted["profile"]["oracle"], 0)
        self.assertNotIn("oracle", counted["report"])

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "formal-header", shape=fx.MODEL_SHAPE, sparse=True)
        probe_file = ROOT / "tests/tools/_p0059_dirty_probe.py"
        created = False
        try:
            status = subprocess.run(
                ["git", "-C", str(ROOT), "status", "--porcelain"],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(status.returncode, 0, status.stderr)
            if not status.stdout.strip():
                with probe_file.open("x") as stream:
                    stream.write("P0059 temporary dirty probe\n")
                created = True
            source, consumer = self.tokens_pair(fx.STEPS, fx.MODEL_SHAPE)
            counted = self.tool_call(
                "run_counted", checkpoint=str(checkpoint),
                reference=str(reference), executables=[str(EXES[0])],
                steps=fx.STEPS, stage="formal", shape=list(fx.MODEL_SHAPE),
                test_shape=False,
                executor_env=_filtered_tool_env([EXES[0]]),
                input_tokens={
                    "source": [list(row) for row in source],
                    "consumer": [list(row) for row in consumer]})
            self.assertFalse(counted["accepted"])
            self.assertEqual(counted["code"], "dirty")
            self.assertEqual(counted["profile"]["oracle"], 0)
            self.assertFalse(counted["report"]["pass"])
            self.assertEqual(counted["report"]["failure"]["code"], "dirty")
            self.assertEqual(counted["report"]["failure"]["stage"],
                             "identity_initial")
            self.assertNotIn("oracle", counted["report"])
            self.assertEqual(counted["report"]["evidence_class"], "none")
        finally:
            if created and probe_file.exists():
                probe_file.unlink()

    def test_payload_converted_input_and_executor_drift_preserve_raw(self):
        self.assertTrue(self.shared_report()["pass"])
        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "payload-drift")
        counted = self.tool_call(
            "run_fault", checkpoint=str(checkpoint),
            reference=str(reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, phase="binding", fault="payload",
            path=str(truth[fx.WKV]["shard"]),
            offset=truth[fx.WKV]["offset"],
            executor_env=_filtered_tool_env([EXES[0]]),
            input_tokens={
                "source": [list(row) for row in self.source],
                "consumer": [list(row) for row in self.consumer]})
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
            offset=truth[fx.WKV]["offset"],
            executor_env=_filtered_tool_env([EXES[0]]),
            input_tokens={
                "source": [list(row) for row in self.source],
                "consumer": [list(row) for row in self.consumer]})
        self.assertTrue(counted["injected"])
        self.assertFalse(counted["accepted"])
        self.assertIn(counted["code"], {"identity", "executor", "payload"})
        self.assertTrue(counted["report"])
        self.assertFalse(counted["report"].get("pass", True))
        self.assertEqual(counted["report"]["evidence_class"], "none")

        valid = self.invoke(trace=1)
        self.assertEqual(valid["returncode"], 0, valid["stderr"])
        for drift in ("input", "converted", "executor"):
            path = self.fake_run("drift-" + drift, drift=drift)
            with self.subTest(drift=drift):
                failure = self.failure({"identity"}, self.run_tool,
                                       executables=[path])
                self.assertTrue(failure.report["processes"])
                self.assertEqual(
                    failure.report["processes"][-1]["returncode"], 0)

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
                "--converted-wo-a", self.converted["source"]["path"],
                "--converted-consumer-wo-a",
                self.converted["consumer"]["path"],
                "--trace", "1",
                "--bogus",
            ]),
            contains="unknown")

        base = Path(self.descriptors[1]["path"]).read_text().splitlines()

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
            "header-consumer": edit_header("consumer", 23),
            "header-steps": edit_header("steps", 64),
            "header-trace": edit_header("trace", 2),
            "header-missing": "\n".join(
                [base[0].replace(" source=20", "", 1)] + base[1:]) + "\n",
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
        for label, text in variants.items():
            with self.subTest(label=label):
                target = self.root / (label + ".descriptor")
                target.write_text(text)
                self.assert_rejected(self.invoke(trace=1, descriptor=target))

        for label, body, keyword in (
                ("input-magic",
                 b"P59INP00" + Path(self.inputs["path"]).read_bytes()[8:],
                 ("magic", "input")),
                ("input-length", Path(self.inputs["path"]).read_bytes()[:-2],
                 ("length", "input")),
                ("converted-source-length", b"\0\0",
                 ("converted", "length", "wo_a")),
                ("converted-consumer-length", b"\0\0",
                 ("converted", "length", "wo_a"))):
            with self.subTest(label=label):
                target = self.root / (label + ".bin")
                target.write_bytes(body)
                if label.startswith("input"):
                    self.assert_rejected(
                        self.invoke(trace=1, inputs=target), contains=keyword)
                elif label == "converted-source-length":
                    self.assert_rejected(
                        self.invoke(trace=1, converted_source=target),
                        contains=keyword)
                else:
                    self.assert_rejected(
                        self.invoke(trace=1, converted_consumer=target),
                        contains=keyword)

    def test_response_protocol_order_width_count_and_position(self):
        transforms = {
            "header-order": (
                "lines[0] = lines[0].replace(b'd=32 r=32', b'r=32 d=32')"),
            "header-source": (
                "lines[0] = lines[0].replace(b'source=20', b'source=19')"),
            "header-consumer": (
                "lines[0] = lines[0].replace(b'consumer=24', b'consumer=23')"),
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
            "c-history-upper": (
                "lines[1] = lines[1].replace(b'c_history_main_fnv=', "
                "b'c_history_main_fnv=A', 1)"),
            "c-history-length": (
                "lines[1] = lines[1].replace(b'c_history_main_fnv=', "
                "b'c_history_main_fnv=0', 1)"),
            "c-pool-position": (
                "lines[1] = lines[1].replace(b' c_pool_position=0 ', "
                "b' c_pool_position=9 ', 1)"),
            "c-pool-visible": (
                "lines[1] = lines[1].replace(b' c_pool_visible=1 ', "
                "b' c_pool_visible=9 ', 1)"),
            "c-selected-order": (
                "for i, line in enumerate(lines):\n"
                "    if b' c_selected=' in line:\n"
                "        key = b' c_selected='\n"
                "        start = line.index(key) + len(key)\n"
                "        end = line.index(b' ;', start) if b' ;' in "
                "line[start:] else len(line)\n"
                "        value = line[start:end]\n"
                "        tokens = value.split(b' ')\n"
                "        if len(tokens) >= 2:\n"
                "            assert tokens[0] != tokens[1]\n"
                "            tokens[0], tokens[1] = tokens[1], tokens[0]\n"
                "            lines[i] = line[:start] + b' '.join(tokens) "
                "+ line[end:]\n"
                "            break"),
            "c-selected-length": (
                "for i, line in enumerate(lines):\n"
                "    if b' c_selected=' in line:\n"
                "        key = b' c_selected='\n"
                "        start = line.index(key) + len(key)\n"
                "        end = line.index(b' ;', start) if b' ;' in "
                "line[start:] else len(line)\n"
                "        lines[i] = line[:start] + line[start:end][:-8] + "
                "line[end:]\n"
                "        break"),
            "c-hidden-missing": (
                "for i, line in enumerate(lines):\n"
                "    if b' c_hidden_bf16=' in line:\n"
                "        import re\n"
                "        lines[i] = re.sub(b' ; c_hidden_bf16=[0-9a-f]*', "
                "b'', line, 1)\n"
                "        break"),
            "c-hidden-duplicate": (
                "lines[1] = lines[1] + b' ; c_hidden_bf16=0000'"),
            "c-field-order": (
                "parts = lines[1].split(b' ; ')\n"
                "for i, part in enumerate(parts):\n"
                "    if part.startswith(b'c_hidden_bf16='):\n"
                "        parts[i], parts[i + 1] = parts[i + 1], parts[i]\n"
                "        break\n"
                "lines[1] = b' ; '.join(parts)"),
            "extra-consumer-field": (
                "lines[1] = lines[1] + b' ; c_qr_bf16=0000'"),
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
                self.assertTrue(failure.detail)
        path = self.fake_run(
            "no-prefix",
            transform="lines[0] = lines[0].replace(b'reindex-attention-ckpt-v1 "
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
                    "partial": b"reindex-attention-ckpt-v1 response op=run",
                }[fault]
                self.assertEqual(raw, expected_stdout)
                self.assertEqual(process_record["stdout_hex"],
                                 expected_stdout.hex())
                self.assertEqual(process_record["stderr_hex"], "")
                self.assertEqual(process_record["returncode"],
                                 3 if fault == "exit" else 0)
                if "trace=0" in process_record["context"]:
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
                source = (
                    f"#!{sys.executable}\nimport os\n"
                    f"os.write(1, {stdout!r})\nos.write(2, {stderr!r})\n"
                    f"raise SystemExit({status})\n")
                compile(source, str(path), "exec")
                path.write_text(source)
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
        source = (
            f"#!{sys.executable}\nimport sys, time\n"
            "sys.stdout.write('early'); sys.stdout.flush()\n"
            "time.sleep(30)\n")
        compile(source, str(path), "exec")
        path.write_text(source)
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
        report = self.run_tool(executables=[EXES[0]], artifacts=artifacts)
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
        self.assertEqual(len(requests), 2)
        self.assertEqual(len(stdout), 2)
        self.assertEqual(len(stderr), 2)
        self.assertEqual(len(records), 2)
        first = requests[0].read_text()
        self.assertTrue(first.startswith("head reindex-attention-ckpt-v1 "))
        self.assertEqual(first.count("\nrow "), 36)
        self.assertNotIn("convert", first)
        raw = json.loads(records[0].read_text())
        self.assertEqual(raw["returncode"], 0)
        process = report["executors"][0]["modes"][0]["process"]
        self.assertIn("stdout_hex", process)
        self.assertEqual(stdout[0].read_bytes(),
                         bytes.fromhex(process["stdout_hex"]))
        self.assertEqual(stderr[0].read_bytes(), b"")

        existing = self.root / "existing-artifacts"
        existing.mkdir()
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, artifacts=str(existing),
            executor_env=_filtered_tool_env([EXES[0]]),
            input_tokens={
                "source": [list(row) for row in self.source],
                "consumer": [list(row) for row in self.consumer]})
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "argument")
        self.assertEqual(counted["profile"]["oracle"], 0)
        inside = self.checkpoint / "inside-artifacts"
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, artifacts=str(inside),
            executor_env=_filtered_tool_env([EXES[0]]),
            input_tokens={
                "source": [list(row) for row in self.source],
                "consumer": [list(row) for row in self.consumer]})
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
                [sys.executable, str(TOOL), "--checkpoint",
                 str(self.checkpoint), "--exe", str(exe),
                 "--reference", str(self.reference), "--report", str(target)],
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
        for role in ("source", "consumer"):
            process = report["conversion"][role]["process"]
            environment = process.get("environment", {})
            if str(Path(EXES[0]).resolve()) in asan:
                self.assertEqual(environment.get("LD_PRELOAD"),
                                 str(ASAN_PRELOAD))
            else:
                self.assertNotIn("LD_PRELOAD", environment)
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
                executor_env=_filtered_tool_env([EXES[0]]),
                input_tokens={
                    "source": [list(row) for row in self.source],
                    "consumer": [list(row) for row in self.consumer]})
            self.assertFalse(counted["accepted"])
            self.assertEqual(counted["code"], "argument")
        unmarked = self.root / "unmarked-executor"
        unmarked.write_text("#!/bin/sh\nexit 0\n")
        unmarked.chmod(0o755)
        for label, environment in (
                ("unmarked", {str(unmarked): {
                    "ASAN_OPTIONS": "detect_leaks=1"}}),
                ("unselected", {str(self.root / "unselected-executor"): {
                    "ASAN_OPTIONS": "detect_leaks=1"}})):
            with self.subTest(environment=label):
                counted = self.tool_call(
                    "run_counted", checkpoint=str(self.checkpoint),
                    reference=str(self.reference),
                    executables=[str(unmarked)], steps=fx.STEPS,
                    stage="worktree", shape=list(fx.SHAPE),
                    test_shape=True,
                    asan_exes=[str(path) for path in ASAN_EXES],
                    asan_preload=(None if ASAN_PRELOAD is None
                                  else str(ASAN_PRELOAD)),
                    executor_env=environment,
                    input_tokens={
                        "source": [list(row) for row in self.source],
                        "consumer": [list(row) for row in self.consumer]})
                self.assertFalse(counted["accepted"])
                self.assertEqual(counted["code"], "argument")
                self.assertEqual(counted["report"]["failure"]["stage"],
                                 "arguments")
                self.assertEqual(counted["report"]["processes"], [])
                self.assertEqual(counted["profile"]["oracle"], 0)
                self.assertNotIn("oracle", counted["report"])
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
                    self.assertNotEqual(alias.name,
                                        "tools.ckpt_reindex_attention")
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module,
                                    "tools.ckpt_reindex_attention")
        fixture_tree = ast.parse(
            (SCRIPT.parent / "ckpt_reindex_attention_fixture.py").read_text())
        names = set()
        for node in ast.walk(fixture_tree):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names.update(f"{module}.{alias.name}" for alias in node.names)
        self.assertNotIn("tools.ckpt_reindex_attention", names)
        self.assertIn("ref.reindex_attention", names)
        self.assertIn("ref.ratio1_attention", names)
        self.assertIn("ref.ratio1_kv", names)


def gather(arguments):
    loader = unittest.TestLoader()
    tests = list(loader.loadTestsFromTestCase(ReindexAttentionCheckpointTests))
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
        description="P0059 layer.20 -> layer.24 reindex-attention parity")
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
