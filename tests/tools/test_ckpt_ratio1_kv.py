#!/usr/bin/env python3
"""P0057 layer.20 ratio-1 main-KV / index-K checkpoint binding and parity.

The synthetic checkpoint is written by ``ckpt_ratio1_kv_fixture`` from local
config, shard headers and raw BF16 bytes.  It contains exactly the four
layer.20 weights owned by [docs/ATTENTION.md section 7.2]: Compressor ``wkv``/``norm`` and
Indexer ``wk``/``k_norm``.  No wgate, query, history or main-attention tensor is
read or constructed.

Expectations are one fresh ``ref/ratio1_kv.py`` call per position plus the
accepted ``ref/dequant.py`` reconstruction.  The tool's oracle, response parser
or report is never used to build an expectation.

Run after ``df_ratio1_kv_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_ratio1_kv.py --exe <executor>
    python3 tests/tools/test_ckpt_ratio1_kv.py \\
        --exe <debug> --exe <release> --exe <asan> \\
        --asan-exe <asan> --asan-preload <libasan.so> --artifacts <newdir>

Every child goes through the raw seal in the fixture.  No case skips; missing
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

import ckpt_ratio1_kv_fixture as fx  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_ratio1_kv.py"
EXEC_SOURCE = ROOT / "tests" / "attn" / "ratio1_kv_ckpt_exec.cpp"
PROGRAM = "ratio1_kv_ckpt_exec"
MARKER = "P0057_RATIO1_KV_CKPT_CASES"
SUMMARY_MARKER = MARKER + "_SUMMARY"

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
ENVS = {}
ARTIFACTS = None

DRIVER = r'''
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

TOOL_NAME = "tools.ckpt_ratio1_kv"
TOOL_PATH = Path(@ROOT@) / "tools/ckpt_ratio1_kv.py"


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


def _code(module_name, attribute):
    module = getattr(tool, module_name, None)
    value = getattr(module, attribute, None)
    return getattr(value, "__code__", None)


def profiled(function):
    """Count actual reference entry calls without replacing identities."""
    targets = {}
    for label, module_name, attribute in (
            ("ratio1", "ref_ratio1", "_ratio1_kv"),
            ("main_dequant", "ref_dequant", "dequantize_main_kv"),
            ("index_dequant", "ref_dequant", "dequantize_index_k"),
            ("oracle_steps", None, "oracle_steps")):
        if module_name is None:
            code = getattr(getattr(tool, attribute, None), "__code__", None)
        else:
            code = _code(module_name, attribute)
        if code is not None:
            targets[code] = label
    counts = {label: 0 for label in
              ("ratio1", "main_dequant", "index_dequant", "oracle_steps")}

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


def tokens():
    shape = request.get("shape")
    if shape:
        return tool.input_tokens(request["steps"], tuple(shape))
    return tool.input_tokens(request["steps"])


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
                if name == "tools.ckpt_ratio1_kv" or name.startswith("ref."))}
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
            result = {"tokens": [list(row) for row in tokens()]}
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
        elif action == "oracle_steps":
            observed, counts, error = profiled(
                lambda: tool.oracle_steps(
                    [tuple(row) for row in request["tokens"]],
                    bindings(), request["steps"],
                    tuple(request["shape"])))
            if error is not None:
                raise error
            result = {"steps": observed, "profile": counts}
        elif action == "request":
            result = {"request": tool.request(
                bindings(), [tuple(row) for row in request["tokens"]],
                request["steps"], request["trace"],
                test_shape=request.get("test_shape", False))}
        elif action == "read_response":
            parsed = tool.read_response(
                request["text"], bindings(), request["steps"],
                request["trace"], test_shape=request.get("test_shape", False))
            result = {"parsed": parsed}
        elif action == "compare_run":
            total, fields = tool.compare_run(
                request["parsed"], request["expected"], request["trace"],
                tuple(request["shape"]))
            result = {"total": total, "fields": fields}
        elif action == "run":
            report, counts, error = profiled(
                lambda: tool.run(
                    request["checkpoint"], request.get("reference"),
                    request["executables"], **run_kwargs(request)))
            if error is not None:
                raise error
            result = {"report": report, "profile": counts}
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

                def dirty_identity(checkpoint, descriptors, executables,
                                   reference):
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
            if request["fault"] == "payload":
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
            else:
                target_name = request["callable"]
                targets = {
                    "ratio1": (tool.ref_ratio1, "_ratio1_kv"),
                    "main_dequant": (tool.ref_dequant, "dequantize_main_kv"),
                    "index_dequant": (tool.ref_dequant, "dequantize_index_k"),
                    "oracle": (tool, "oracle_steps"),
                }
                module, attribute = targets[target_name]
                original_callable = getattr(module, attribute)

                def progress(phase, detail=None, **kwargs):
                    if injected["done"] or phase != request["phase"]:
                        return
                    if request["fault"] == "rebind":
                        def replacement(*args, **kwargs):
                            return original_callable(*args, **kwargs)
                        setattr(module, attribute, replacement)
                        injected["target"] = repr(replacement)
                    elif request["fault"] == "code":
                        original_callable.__code__ = _code_drift.__code__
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
                          "profile": counts,
                          "injected": injected["done"]}
            else:
                result = {"accepted": True, "report": report,
                          "profile": counts,
                          "injected": injected["done"]}
        elif action == "binding_drift":
            original = tool.load_bindings

            def changed(checkpoint, reference=None, shape=shape):
                binding = original(checkpoint, reference, shape)
                tensors = dict(binding.tensors)
                name = next(iter(tensors))
                tensor = tensors[name]
                tensors[name] = dataclasses.replace(
                    tensor, offset=tensor.offset + 2)
                return dataclasses.replace(binding, tensors=tensors)

            tool.load_bindings = changed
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
        elif action == "run_fault":
            injected = {"done": False}

            def progress(phase, detail=None, **kwargs):
                if injected["done"] or request["phase"] != phase:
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
                lambda: tool.run(
                    request["checkpoint"], request.get("reference"),
                    request["executables"], **kwargs))
            if error is not None:
                raise error
            result = {"report": report, "injected": injected["done"],
                      "profile": counts}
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
                      payload={"action": action, **request}, timeout=timeout)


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


class Ratio1KvCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="p0057-ckpt-ratio1-")
        cls.root = Path(cls.temp.name)
        cls.checkpoint, cls.reference, cls.truth = fx.build_checkpoint(
            cls.root / "valid")
        cls.tokens = fx.tokens_for(fx.STEPS, fx.SHAPE)
        cls.expected = fx.reference_steps(cls.tokens, cls.truth, fx.SHAPE)
        cls.report = None
        cls.profile = None
        cls.report_error = None

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def tool_call(self, action, **payload):
        return tool_call(action, **payload)

    def run_tool(self, checkpoint=None, reference=None, executables=None,
                 steps=fx.STEPS, stage="worktree", shape=fx.SHAPE,
                 test_shape=True, executor_env=None, artifacts=None):
        return self.tool_call(
            "run", checkpoint=str(self.checkpoint if checkpoint is None
                                  else checkpoint),
            reference=str(self.reference if reference is None else reference),
            executables=([str(EXES[0])] if executables is None
                         else [str(item) for item in executables]),
            steps=steps, stage=stage, shape=list(shape),
            test_shape=test_shape,
            executor_env=(ENVS if executor_env is None else executor_env),
            asan_exes=[str(path) for path in ASAN_EXES],
            asan_preload=(None if ASAN_PRELOAD is None
                          else str(ASAN_PRELOAD)),
            artifacts=(None if artifacts is None else str(artifacts)))["report"]

    def shared_report(self):
        cls = type(self)
        if cls.report_error is not None:
            raise AssertionError(cls.report_error)
        if cls.report is None:
            artifacts = cls.root / "tool-artifacts"
            try:
                result = self.tool_call(
                    "run", checkpoint=str(cls.checkpoint),
                    reference=str(cls.reference),
                    executables=[str(item) for item in EXES],
                    steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
                    test_shape=True, executor_env=ENVS,
                    asan_exes=[str(path) for path in ASAN_EXES],
                    asan_preload=(None if ASAN_PRELOAD is None
                                  else str(ASAN_PRELOAD)),
                    artifacts=str(artifacts))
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

    def invoke(self, request, executable=None, argv=None):
        executable = Path(EXES[0] if executable is None else executable)
        environment = dict(ENVS.get(str(executable.absolute()), {}))
        return fx.process([executable] + ([] if argv is None else list(argv)),
                          payload=request, timeout=600, env=environment)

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
        request = directory / f"{stem}.request.txt"
        stdout = directory / f"{stem}.stdout.bin"
        stderr = directory / f"{stem}.stderr.bin"
        record = directory / f"{stem}.process.json"
        for path in (request, stdout, stderr, record):
            self.assertTrue(path.is_file(), path)
        saved = json.loads(record.read_text())
        self.assertEqual(saved["returncode"], process["returncode"])
        self.assertEqual(saved["status"], process["status"])
        self.assertEqual(saved["request_sha256"], _sha(request.read_bytes()))
        self.assertEqual(saved["request_bytes"], len(request.read_bytes()))
        self.assertEqual(stdout.read_bytes(),
                         bytes.fromhex(process.get("stdout_bytes", "")))
        self.assertEqual(stderr.read_bytes(),
                         bytes.fromhex(process.get("stderr_bytes", "")))

    def fake_forward(self, name, transform="", after="", terminator="\n"):
        path = self.root / name
        base = Path(EXES[0]).absolute()
        source = (
            f"#!{sys.executable}\n"
            "import os, subprocess, sys\n"
            "data = sys.stdin.read()\n"
            f"process = subprocess.run([{str(base)!r}], input=data, text=True, "
            f"capture_output=True, env={{**os.environ, "
            f"**{ENVS.get(str(base), {})!r}}})\n"
            "if process.returncode or process.stderr:\n"
            "    sys.stderr.write(process.stderr)\n"
            "    sys.exit(process.returncode or 1)\n"
            "lines = process.stdout.splitlines()\n"
            + (transform + "\n" if transform else "")
            + f"sys.stdout.write('\\n'.join(lines) + {terminator!r})\n"
            + (after + "\n" if after else "")
        )
        path.write_text(source)
        path.chmod(0o755)
        return path

    # ------------------------------------------------------------- binding
    def test_binding_exact_four_layer20_tensors_no_wgate_query_or_attn_wkv(self):
        result = self.tool_call(
            "load_bindings", checkpoint=str(self.checkpoint),
            reference=str(self.reference), shape=list(fx.SHAPE))
        tensors = result["tensors"]
        self.assertEqual(set(tensors), set(fx.TENSOR_ORDER))
        self.assertEqual(len(tensors), 4)
        joined = " ".join(tensors)
        for forbidden in ("wgate", "wq_a", "q_norm", "attn.wkv", "wq_b"):
            self.assertNotIn(forbidden, joined)
        self.assertEqual(tuple(result["shape"]), fx.SHAPE)
        for name in fx.TENSOR_ORDER:
            record = tensors[name]
            path, offset, length = fx.raw_offsets(self.checkpoint, name)
            self.assertEqual(record["name"], name)
            self.assertEqual(record["path"], path)
            self.assertEqual(record["offset"], offset, name)
            self.assertEqual(record["length"], length, name)
            self.assertEqual(record["dtype"], fx.STORAGE[name], name)
            self.assertEqual(tuple(record["shape"]), self.truth[name]["shape"])
            self.assertEqual(len(record["codes"]),
                             fx.product(self.truth[name]["shape"]))
            self.assertEqual(record["payload_sha256"],
                             _sha(self.truth[name]["payload"]))
            self.assertEqual(record["read"]["sha256"],
                             _sha(self.truth[name]["payload"]))
            self.assertEqual(record["widened_sha256"],
                             _sha(fx.widened(self.truth[name]["payload"])))
        dim, head, index = fx.SHAPE
        self.assertEqual(self.truth[fx.WKV]["length"], head * dim * 2)
        self.assertEqual(self.truth[fx.NORM]["length"], head * 2)
        self.assertEqual(self.truth[fx.WK]["length"], index * head * 2)
        self.assertEqual(self.truth[fx.KNORM]["length"], index * 2)

    def test_layout_matches_independent_bytes_for_model_and_both_small_shapes(self):
        for shape in (fx.MODEL_SHAPE, fx.SHAPE, fx.ALT_SHAPE):
            independent = fx.layout(shape)
            declared = self.tool_call(
                "layout", shape=list(shape))["layout"]
            self.assertEqual(set(declared), set(fx.TENSOR_ORDER))
            for name in fx.TENSOR_ORDER:
                runtime, dims, storage, nbytes = independent[name]
                got = declared[name]
                self.assertEqual(tuple(got[1]), dims, name)
                self.assertEqual(got[2], storage, name)
                self.assertEqual(got[3], nbytes, name)
                self.assertEqual(got[0], runtime, name)
        model = self.tool_call("layout", shape=list(fx.MODEL_SHAPE))["layout"]
        self.assertEqual(tuple(model[fx.WKV][1]), (512, 5120))
        self.assertEqual(model[fx.WKV][3], 512 * 5120 * 2)
        self.assertEqual(tuple(model[fx.WK][1]), (128, 512))
        self.assertEqual(model[fx.WK][3], 128 * 512 * 2)

    def test_binding_wrong_name_layer_dtype_shape_length_alias_and_truncate(self):
        def rename(entries):
            entries["layers.19.attn.compressor.wkv.weight"] = entries.pop(
                fx.WKV)
            return entries

        def drop(entries):
            entries.pop(fx.KNORM)
            return entries

        def wrong_suffix(entries):
            entries[fx.WKV + ".extra"] = entries.pop(fx.WKV)
            return entries

        def retype(entries):
            entries[fx.WKV]["dtype"] = "F32"
            entries[fx.WKV]["payload"] = bytes(
                len(entries[fx.WKV]["payload"]) * 2)
            return entries

        def reshape(entries):
            entries[fx.WK]["shape"] = (fx.SHAPE[1], fx.SHAPE[2])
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
                 ("truncated", dict(truncate_role=fx.WKV)))
        codes = {"dtype", "matrix", "shape", "descriptor", "binding",
                 "length", "row_layout", "structure", "size_mismatch",
                 "io", "incomplete_buffer", "offset",
                 "offset_gap", "overlap", "alias", "missing", "unexpected",
                 "index_json", "index_unknown_shard", "index_extra_tensor"}
        for label, options in cases:
            with self.subTest(label=label):
                checkpoint, reference, _ = fx.build_checkpoint(
                    self.root / ("bad-" + label), **options)
                self.failure(codes, self.tool_call, "load_bindings",
                             checkpoint=str(checkpoint),
                             reference=str(reference), shape=list(fx.SHAPE))

        def missing_shard(weight_map):
            weight_map[fx.WK] = "missing.safetensors"

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "missing-shard", index_mutate=missing_shard)
        self.failure(codes, self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(fx.SHAPE))

        def escape(weight_map):
            weight_map[fx.WKV] = "../evil.safetensors"

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "escape", index_mutate=escape)
        self.failure({"index_path", "index_json", "structure", "io"},
                     self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(fx.SHAPE))

    def test_unrelated_shards_and_same_shape_decoys_are_ignored_by_name(self):
        extras = (
            (f"layers.20.attn.compressor.wgate.weight", "BF16",
             (fx.SHAPE[1], fx.SHAPE[0]), 11),
            (f"layers.20.attn.wq_a.weight", "BF16",
             (32, fx.SHAPE[0]), 17),
            (f"layers.20.attn.attn.wkv.weight", "BF16",
             (fx.SHAPE[1], fx.SHAPE[0]), 19),
            (f"layers.20.attn.compressor.wkv.extra", "BF16",
             (fx.SHAPE[1], fx.SHAPE[0]), fx.SEED[fx.WKV]),
        )
        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "decoys", extras=extras, isolate_extras=True)
        result = self.tool_call(
            "load_bindings", checkpoint=str(checkpoint),
            reference=str(reference), shape=list(fx.SHAPE))
        self.assertEqual(set(result["tensors"]), set(fx.TENSOR_ORDER))
        for name in fx.TENSOR_ORDER:
            self.assertEqual(result["tensors"][name]["payload_sha256"],
                             _sha(truth[name]["payload"]))
        for name, _, _, _ in extras:
            self.assertNotIn(name, result["tensors"])
        self.assertNotIn("wgate", " ".join(result["tensors"]))

        extra_shard = checkpoint / "model-extra.safetensors"
        self.assertTrue(extra_shard.is_file())
        extra_shard.write_bytes(b"not a safetensors shard")
        corrupt = self.tool_call(
            "load_bindings", checkpoint=str(checkpoint),
            reference=str(reference), shape=list(fx.SHAPE))
        self.assertEqual(set(corrupt["tensors"]), set(fx.TENSOR_ORDER))
        extra_shard.unlink()
        missing = self.tool_call(
            "load_bindings", checkpoint=str(checkpoint),
            reference=str(reference), shape=list(fx.SHAPE))
        self.assertEqual(set(missing["tensors"]), set(fx.TENSOR_ORDER))

        def rename(entries):
            entries["layers.19.attn.compressor.wkv.weight"] = entries.pop(
                fx.WKV)
            return entries

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "replaced", extras=extras, mutate=rename,
            isolate_extras=True)
        self.failure({"missing", "matrix", "binding", "structure"},
                     self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(fx.SHAPE))

    def test_checkpoint_config_index_duplicate_map_name_and_total_size(self):
        def config(root):
            checkpoint, reference, _ = fx.build_checkpoint(root)
            (checkpoint / "config.json").write_text(
                json.dumps({"dim": 1, "head_dim": 1, "index_head_dim": 1}))
            return checkpoint, reference

        checkpoint, reference = config(self.root / "config-mismatch")
        self.failure({"config_mismatch", "structure", "config_missing"},
                     self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(fx.SHAPE))

        checkpoint, reference, _ = fx.build_checkpoint(self.root / "dup-index")
        index_path = checkpoint / "model.safetensors.index.json"
        text = index_path.read_text()
        text = text.replace(
            f'"{fx.WKV}":', f'"{fx.WKV}": "model-00001-of-00003.safetensors", '
            f'"{fx.WKV}":', 1)
        index_path.write_text(text)
        self.failure({"duplicate_key", "index_json", "structure"},
                     self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(fx.SHAPE))

        def wrong_map(weight_map):
            other = next(name for name in weight_map
                         if name != fx.WKV)
            weight_map[fx.WKV] = weight_map[other]

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "wrong-map", index_mutate=wrong_map)
        self.failure({"index_wrong_shard", "matrix", "structure"},
                     self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(fx.SHAPE))

        def unknown(weight_map):
            weight_map["layers.20.attn.unknown.weight"] = next(
                iter(weight_map.values()))

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "unknown-name", index_mutate=unknown)
        result = self.tool_call(
            "load_bindings", checkpoint=str(checkpoint),
            reference=str(reference), shape=list(fx.SHAPE))
        self.assertEqual(set(result["tensors"]), set(fx.TENSOR_ORDER))

        def remove_selected(weight_map):
            weight_map.pop(fx.WKV)

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "missing-selected", index_mutate=remove_selected)
        self.failure({"index_missing_tensor", "matrix", "missing"},
                     self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(fx.SHAPE))

        checkpoint, reference, _ = fx.build_checkpoint(self.root / "total")
        index_path = checkpoint / "model.safetensors.index.json"
        data = json.loads(index_path.read_text())
        data["metadata"]["total_size"] += 1
        index_path.write_text(json.dumps(data))
        result = self.tool_call(
            "load_bindings", checkpoint=str(checkpoint),
            reference=str(reference), shape=list(fx.SHAPE))
        self.assertEqual(set(result["tensors"]), set(fx.TENSOR_ORDER))

    def test_byte_length_short_read_and_non_finite_payloads_rejected(self):
        def odd(entries):
            entries[fx.WKV]["header_offsets"] = (
                0, len(entries[fx.WKV]["payload"]) - 1)
            return entries

        def inf(entries):
            payload = bytearray(entries[fx.NORM]["payload"])
            payload[0:2] = (0x7F80).to_bytes(2, "little")
            entries[fx.NORM]["payload"] = bytes(payload)
            return entries

        def nan(entries):
            payload = bytearray(entries[fx.KNORM]["payload"])
            payload[0:2] = (0x7FC0).to_bytes(2, "little")
            entries[fx.KNORM]["payload"] = bytes(payload)
            return entries

        def wide(entries):
            entries[fx.WK]["shape"] = (fx.SHAPE[2], fx.SHAPE[1] + 16)
            return entries

        for label, mutate, codes in (
                ("odd", odd, {"size_mismatch", "offset_gap", "structure",
                              "descriptor", "length", "row_layout"}),
                ("inf", inf, {"payload", "widening"}),
                ("nan", nan, {"payload", "widening"}),
                ("wide", wide, {"matrix", "row_layout", "shape", "structure",
                                "size_mismatch"})):
            with self.subTest(label=label):
                checkpoint, reference, _ = fx.build_checkpoint(
                    self.root / ("payload-" + label), mutate=mutate)
                self.failure(codes, self.tool_call, "load_bindings",
                             checkpoint=str(checkpoint),
                             reference=str(reference), shape=list(fx.SHAPE))

    # --------------------------------------------------- shared real chain
    def test_main_success_all_executors_ordinary_and_trace_share_one_oracle(self):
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
        self.assertEqual(report["shape"], {"dim": fx.SHAPE[0],
                                           "head_dim": fx.SHAPE[1],
                                           "index_head_dim": fx.SHAPE[2]})
        self.assertEqual(report["environment_contract"], "ENV-A")
        self.assertEqual(len(report["binding"]), 4)
        self.assertEqual(set(report["binding"]),
                         set(fx.SHORT_ORDER))
        self.assertEqual(len(report["inputs"]), fx.STEPS)
        self.assertGreater(report["comparisons"]["total"], 0)
        self.assertEqual(report["dirty"], report["initial_git"]["dirty"])
        self.assertIn("status_entries", report)
        self.assertIn("excluded_checkpoint_entries", report)
        self.assertEqual(report["git_sha"], report["initial_git"]["git_sha"])
        self.assertEqual(report["version"], report["initial_git"]["version"])
        window = report["evidence_window"]
        self.assertTrue(window["stable"])
        self.assertEqual(window["initial"], window["start"])
        self.assertEqual(window["start"], window["end"])
        self.assertTrue(window["boundaries"])
        self.assertEqual(len(report["executors"]), len(EXES))
        self.assertEqual(len(report["processes"]), len(EXES) * 2)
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
                self.assertEqual(process["returncode"], 0)
                self.assertEqual(process["stderr"], "")
                self.assertTrue(process["completed"])
                self.assertEqual(process["status"], "exited")
                self.assertEqual(bytes.fromhex(process["stdout_bytes"]),
                                 process["stdout"].encode())
                self.assertEqual(bytes.fromhex(process["stderr_bytes"]), b"")
                self.assertEqual(process["request_sha256"],
                                 _sha(process["request_utf8"].encode()))
                self.assertEqual(process["request_bytes"],
                                 len(process["request_utf8"].encode()))

    def test_shared_oracle_records_and_single_call_profile(self):
        report = self.shared_report()
        oracle = report["oracle"]
        self.assertEqual(oracle["calls"], fx.STEPS)
        self.assertEqual(oracle["ordinary_calls"], 0)
        self.assertEqual(oracle["trace_calls"], fx.STEPS)
        self.assertEqual(oracle["reused_for_ordinary_steps"], fx.STEPS)
        self.assertIn("one", oracle["reuse"].lower())
        self.assertEqual(len(oracle["steps"]), fx.STEPS)
        for position, (record, wanted) in enumerate(
                zip(oracle["steps"], self.expected)):
            self.assertEqual(record["position"], position)
            for name in (fx.FORMAL_FIELDS + fx.TRACE_FIELDS
                         + fx.RECONSTRUCTED_FIELDS):
                digits = fx.FIELD_WIDTH[name] * 2
                self.assertEqual(
                    record[name],
                    [f"{value:0{digits}x}" for value in wanted[name]], name)
        dequant = fx.STEPS * (1 + len(report["processes"]))
        self.assertEqual(self.profile, {
            "ratio1": fx.STEPS, "main_dequant": dequant,
            "index_dequant": dequant, "oracle_steps": 1})
        self.assertIn("ratio1_kv", report["oracle"]["source"])

    def test_direct_executor_ordinary_and_trace_match_shared_composition(self):
        report = self.shared_report()
        for record in report["executors"]:
            for mode in record["modes"]:
                trace = mode["trace"]
                with self.subTest(trace=trace, executable=record["path"]):
                    parsed = fx.parse_response(
                        mode["process"]["stdout"], self.truth, fx.STEPS,
                        trace, True, fx.SHAPE)
                    self.assert_chain(parsed, self.expected, trace)
                    for number, name in enumerate(fx.TENSOR_ORDER):
                        echo = parsed["echoes"][fx.SHORT[name]]
                        self.assertEqual(echo["name"], name)
                        self.assertEqual(echo["file"], number)
                        self.assertEqual(echo["offset"],
                                         self.truth[name]["offset"])
                        self.assertEqual(echo["length"],
                                         self.truth[name]["length"])
                        self.assertEqual(echo["dtype"], "bf16")
                    self.assertEqual(parsed["header"],
                                     {"test": 1, "trace": trace,
                                      "layer": fx.LAYER})
                    self.assertEqual(parsed["steps"][0]["position"], 0)
                    self.assertEqual(parsed["steps"][-1]["position"],
                                     fx.STEPS - 1)
                    if trace:
                        self.assertEqual(
                            set(parsed["steps"][0]) - {"position"},
                            set(fx.FORMAL_FIELDS + fx.TRACE_FIELDS))
                    else:
                        self.assertEqual(
                            set(parsed["steps"][0]) - {"position"},
                            set(fx.FORMAL_FIELDS))

    def test_alternate_private_shape_carries_all_lengths_and_trace_seams(self):
        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "alt", shape=fx.ALT_SHAPE)
        tokens = fx.tokens_for(fx.STEPS, fx.ALT_SHAPE)
        expected = fx.reference_steps(tokens, truth, fx.ALT_SHAPE)
        report = self.run_tool(checkpoint=checkpoint, reference=reference,
                               shape=fx.ALT_SHAPE)
        self.assertTrue(report["pass"])
        mode = report["executors"][0]["modes"][1]
        self.assertEqual(mode["trace"], 1)
        parsed = fx.parse_response(
            mode["process"]["stdout"], truth, fx.STEPS, 1, True,
            fx.ALT_SHAPE)
        total, _ = fx.compare_records(parsed, expected, 1, fx.ALT_SHAPE)
        self.assertGreater(total, 0)
        dim, head, index = fx.ALT_SHAPE
        counts = fx.field_count(fx.ALT_SHAPE)
        self.assertEqual(len(parsed["steps"][0]["main_packed"]), head // 2)
        self.assertEqual(len(parsed["steps"][0]["main_scales"]), head // 16)
        self.assertEqual(len(parsed["steps"][0]["index_packed"]), index // 2)
        self.assertEqual(len(parsed["steps"][0]["index_scales"]), index // 32)
        for name in fx.TRACE_FIELDS:
            self.assertEqual(len(parsed["steps"][0][name]), counts[name], name)

    def test_inputs_are_independent_artificial_bf16_and_no_old_report(self):
        report = self.shared_report()
        self.assertEqual(len(report["inputs"]), fx.STEPS)
        rows = set()
        for position, (record, token) in enumerate(
                zip(report["inputs"], self.tokens)):
            self.assertEqual(record["position"], position)
            self.assertEqual(record["elements"], fx.SHAPE[0])
            self.assertEqual(tuple(int(code, 16) for code in record["codes"]),
                             token)
            self.assertEqual(record["sha256"], _sha(b"".join(
                code.to_bytes(2, "little") for code in token)))
            rows.add(token)
        self.assertEqual(len(rows), fx.STEPS)
        for token in rows:
            self.assertGreater(len(set(token)), 1)
            self.assertTrue(all((code & 0x7F80) != 0x7F80 for code in token))
        recipe = report["input_recipe"]
        self.assertIsInstance(recipe, dict)
        self.assertIn("source", recipe)
        self.assertIn("semantics", recipe)
        self.assertIn("deterministic bf16", recipe["source"].lower())
        semantics = recipe["semantics"].lower()
        self.assertIn("artificial", semantics)
        self.assertIn("independent", semantics)
        self.assertIn("never a prior step output", semantics)
        blob = f'{recipe["source"]} {recipe["semantics"]}'.lower()
        for old in ("p0056", "reindex", "candidate", "history", "wgate"):
            self.assertNotIn(old, blob)
        artifacts = Path(report["artifacts"]["directory"])
        requests = sorted(artifacts.glob("exec*-trace*.request.txt"))
        self.assertTrue(requests)
        request_text = requests[0].read_text(errors="replace").lower()
        self.assertNotIn("wgate", request_text)
        self.assertNotIn("wq_a", request_text)
        self.assertNotIn("history", request_text)
        self.assertEqual(request_text.count("input "), fx.STEPS)
        self.assertEqual(request_text.count("\nfile "), 4)

    # ----------------------------------------------------- identity gates
    def test_binding_source_module_and_toolself_drift_before_oracle(self):
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, binding_drift=True, executor_env=ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "identity")
        self.assertIsNotNone(counted["report"])
        self.assertEqual(counted["profile"]["oracle_steps"], 0)
        self.assertNotIn("oracle", counted["report"])
        for action, codes in (("source_drift", {"identity"}),
                              ("self_source_check", {None, "identity"}),
                              ("module_drift", {"identity"}),
                              ("self_loader_drift", {"identity"})):
            with self.subTest(action=action):
                failure = self.failure(codes, self.tool_call, action)
                self.assertNotIn("skip", failure.detail.lower())

    def test_key_callable_rebind_and_code_drift_before_oracle(self):
        for callable_name in ("ratio1", "main_dequant", "index_dequant",
                              "oracle"):
            for fault in ("rebind", "code"):
                with self.subTest(callable=callable_name, fault=fault):
                    counted = self.tool_call(
                        "run_counted_fault",
                        checkpoint=str(self.checkpoint),
                        reference=str(self.reference),
                        executables=[str(EXES[0])], steps=fx.STEPS,
                        stage="worktree", shape=list(fx.SHAPE),
                        test_shape=True, phase="binding", fault=fault,
                        callable=callable_name, executor_env=ENVS)
                    self.assertTrue(counted["injected"])
                    self.assertFalse(counted["accepted"])
                    self.assertEqual(counted["code"], "identity")
                    self.assertEqual(counted["profile"]["oracle_steps"], 0)
                    self.assertNotIn("oracle", counted["report"])

    def test_fresh_source_only_loader_rejects_preloaded_references(self):
        result = self.tool_call("import_only")
        self.assertIn("tools.ckpt_ratio1_kv", result["modules"])
        for module in ("ref.ratio1_kv", "ref.dequant", "ref.rope",
                       "ref.fp4_act_quant", "ref.mhc",
                       "ref.bf16_grouped_linear"):
            self.assertIn(module, result["modules"])
        failure = self.failure({None, "identity"}, self.tool_call,
                               "preloaded_import")
        self.assertIn("ref.ratio1_kv", failure.detail)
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
            test_shape=True, executor_env=ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "argument")
        self.assertIsNotNone(counted["report"])
        self.assertEqual(counted["profile"]["oracle_steps"], 0)
        self.assertNotIn("oracle", counted["report"])

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "formal-header", shape=fx.MODEL_SHAPE, sparse=True)
        counted = self.tool_call(
            "run_counted", checkpoint=str(checkpoint),
            reference=str(reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="formal", shape=list(fx.MODEL_SHAPE),
            test_shape=False, dirty_drift=True, executor_env=ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "dirty")
        self.assertEqual(counted["profile"]["oracle_steps"], 0)
        self.assertFalse(counted["report"]["pass"])
        self.assertEqual(counted["report"]["failure"]["code"], "dirty")
        self.assertEqual(counted["report"]["failure"]["stage"],
                         "identity_initial")
        self.assertNotIn("oracle", counted["report"])

        report = self.shared_report()
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")
        self.assertFalse(report["formal_clean"])

    def test_payload_and_executable_drift_preserve_raw_process(self):
        pre_checkpoint, pre_reference, pre_truth = fx.build_checkpoint(
            self.root / "payload-drift-pre")
        counted = self.tool_call(
            "run_counted_fault", checkpoint=str(pre_checkpoint),
            reference=str(pre_reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, phase="binding", fault="payload",
            path=str(pre_truth[fx.WKV]["shard"]),
            offset=pre_truth[fx.WKV]["offset"], callable="ratio1",
            executor_env=ENVS)
        self.assertTrue(counted["injected"])
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "identity")
        self.assertEqual(counted["profile"]["oracle_steps"], 0)
        self.assertNotIn("oracle", counted["report"])

        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "payload-drift")
        shard = truth[fx.WKV]["shard"]
        failure = self.failure(
            {"identity", "executor"}, self.tool_call, "run_fault",
            checkpoint=str(checkpoint), reference=str(reference),
            executables=[str(EXES[0])], steps=fx.STEPS, stage="worktree",
            shape=list(fx.SHAPE), test_shape=True, phase="oracle_done",
            fault="payload", path=str(shard),
            offset=truth[fx.WKV]["offset"], executor_env=ENVS)
        self.assertTrue(failure.report)
        self.assertFalse(failure.report.get("pass", True))
        self.assertEqual(failure.report["evidence_class"], "none")

        drifting = self.fake_forward(
            "drifting",
            after="with open(__file__, 'a') as handle:\n"
                  "    handle.write('\\n# drift\\n')")
        artifacts = self.root / "failure-artifacts"
        failure = self.failure(
            {"identity", "executor"}, self.tool_call, "run",
            checkpoint=str(self.checkpoint), reference=str(self.reference),
            executables=[str(drifting)], steps=fx.STEPS, stage="worktree",
            shape=list(fx.SHAPE), test_shape=True, asan_exes=[],
            asan_preload=None, executor_env=ENVS, artifacts=str(artifacts))
        self.assertTrue(failure.report["processes"])
        process = failure.report["processes"][-1]
        self.assertEqual(process["returncode"], 0)
        self.assertTrue(process["completed"])
        self.assertIn("request_sha256", process)
        modes = failure.report["executors"][0]["modes"]
        self.assertTrue(modes)
        self.assertFalse(modes[-1]["pass"])
        self.assertNotIn("comparisons", modes[-1])
        self.assertEqual(modes[-1]["process"]["returncode"], 0)
        requests = list(artifacts.glob("exec0-trace0.request.txt"))
        stdout = list(artifacts.glob("exec0-trace0.stdout.bin"))
        stderr = list(artifacts.glob("exec0-trace0.stderr.bin"))
        records = list(artifacts.glob("exec0-trace0.process.json"))
        self.assertEqual((len(requests), len(stdout), len(stderr),
                          len(records)), (1, 1, 1, 1))
        record = json.loads(records[0].read_text())
        self.assertEqual(record["returncode"], 0)
        self.assertEqual(record["request_sha256"],
                         _sha(requests[0].read_bytes()))
        self.assertEqual(stdout[0].read_bytes(),
                         bytes.fromhex(process["stdout_bytes"]))
        self.assertEqual(stderr[0].read_bytes(),
                         bytes.fromhex(process["stderr_bytes"]))

    # ---------------------------------------------------------- protocol
    def test_response_protocol_order_width_count_and_position_are_strict(self):
        transforms = {
            "header-order": (
                "import re\n"
                "m = re.match(r'(\\S+ response op=run test=\\S+) "
                "d=(\\S+) l=(\\S+) i=(\\S+) (.*)', lines[0])\n"
                "lines[0] = (m.group(1) + ' l=' + m.group(3) + ' d=' + "
                "m.group(2) + ' i=' + m.group(4) + ' ' + m.group(5))"),
            "header-test": (
                "lines[0] = lines[0].replace(' test=1 ', ' test=0 ', 1)"),
            "header-trace": (
                "lines[0] = lines[0].replace(' trace=0', ' trace=1', 1)"),
            "header-layer": (
                "lines[0] = lines[0].replace(' layer=20', ' layer=19', 1)"),
            "header-wide-d": (
                "lines[0] = lines[0].replace(' d=32 ', ' d=4294967296 ', 1)"),
            "tensor-order": "lines[1], lines[2] = lines[2], lines[1]",
            "tensor-extra": "lines[1] = lines[1] + ' extra=1'",
            "tensor-duplicate": "lines.insert(2, lines[1])",
            "tensor-name": (
                "lines[1] = lines[1].replace('layers.20.attn.compressor.wkv."
                "weight', 'layers.19.attn.compressor.wkv.weight', 1)"),
            "tensor-dtype": (
                "lines[1] = lines[1].replace(' dtype=bf16', ' dtype=f32', 1)"),
            "field-order": (
                "for i, line in enumerate(lines):\n"
                "    if ' main_packed=' in line:\n"
                "        parts = line.split(' ; ')\n"
                "        parts[1], parts[2] = parts[2], parts[1]\n"
                "        lines[i] = ' ; '.join(parts)\n"
                "        break"),
            "field-missing": (
                "for i, line in enumerate(lines):\n"
                "    if ' main_scales=' in line:\n"
                "        import re\n"
                "        lines[i] = re.sub(r' ; main_scales=[0-9a-f]*', '', "
                "line, 1)\n"
                "        break"),
            "field-duplicate": (
                "for i, line in enumerate(lines):\n"
                "    if ' main_packed=' in line:\n"
                "        lines[i] = line + ' ; main_packed=0000'\n"
                "        break"),
            "field-width-short": (
                "for i, line in enumerate(lines):\n"
                "    if ' main_packed=' in line:\n"
                "        key = ' main_packed='\n"
                "        start = line.index(key) + len(key)\n"
                "        end = line.index(' ;', start)\n"
                "        lines[i] = line[:start] + line[start:end][:-2] + "
                "line[end:]\n"
                "        break"),
            "field-width-long": (
                "for i, line in enumerate(lines):\n"
                "    if ' main_packed=' in line:\n"
                "        key = ' main_packed='\n"
                "        start = line.index(key) + len(key)\n"
                "        end = line.index(' ;', start)\n"
                "        lines[i] = line[:start] + line[start:end] + '00' + "
                "line[end:]\n"
                "        break"),
            "field-uppercase": (
                "for i, line in enumerate(lines):\n"
                "    if ' index_packed=' in line:\n"
                "        import re\n"
                "        match = re.search(r'index_packed=([0-9a-f]+)', line)\n"
                "        lines[i] = (line[:match.start(1)] + 'A' + "
                "line[match.start(1) + 1:])\n"
                "        break"),
            "position": (
                "for i, line in enumerate(lines):\n"
                "    if ' step=0 position=0' in line:\n"
                "        lines[i] = line.replace(' step=0 position=0', "
                "' step=0 position=9', 1)\n"
                "        break"),
            "step-count": "lines = lines[:-1]",
            "trailing-blank": "lines = lines + ['']",
        }
        keywords = {
            "header-order": "field order",
            "header-test": "header test mismatch",
            "header-trace": "header trace mismatch",
            "header-layer": "op or layer mismatch",
            "header-wide-d": "header d mismatch",
            "tensor-order": "tensor echo differs",
            "tensor-extra": "malformed",
            "tensor-duplicate": "response lines",
            "tensor-name": "tensor echo differs",
            "tensor-dtype": "tensor echo differs",
            "field-order": "field order",
            "field-missing": "fields",
            "field-duplicate": "fields",
            "field-width-short": "wrong length",
            "field-width-long": "wrong length",
            "field-uppercase": "wrong length",
            "position": "progression",
            "step-count": "response lines",
            "trailing-blank": "empty line",
        }
        for label, transform in transforms.items():
            path = self.fake_forward(label, transform=transform)
            with self.subTest(label=label):
                failure = self.failure({"protocol", "mismatch"},
                                       self.run_tool, executables=[path])
                self.assertTrue(failure.report["processes"])
                self.assertEqual(
                    failure.report["processes"][-1]["returncode"], 0)
                self.assertIn(keywords[label].lower(),
                              failure.detail.lower())
        path = self.fake_forward("no-final-lf", terminator="")
        failure = self.failure({"protocol", "mismatch"},
                               self.run_tool, executables=[path])
        self.assertEqual(failure.report["processes"][-1]["returncode"], 0)
        self.assertIn("lf-terminated", failure.detail.lower())
        path = self.fake_forward(
            "no-prefix", transform="lines = [line.replace('ratio1-kv-ckpt-v1 ', "
            "'', 1) for line in lines]")
        failure = self.failure({"protocol", "mismatch"},
                               self.run_tool, executables=[path])
        self.assertEqual(failure.report["processes"][-1]["returncode"], 0)
        self.assertIn("header", failure.detail.lower())

    def test_executor_positive_control_then_targeted_request_tamper(self):
        request = fx.build_request(
            self.truth, self.tokens, fx.STEPS, trace=1, test_shape=True,
            shape=fx.SHAPE)
        valid = self.invoke(request)
        self.assertEqual(valid["returncode"], 0, valid["stderr"])
        self.assertEqual(valid["stderr"], b"")
        self.assertTrue(valid["stdout"].startswith(
            (fx.PROTOCOL + " response op=run ").encode()))
        parsed = fx.parse_response(
            valid["stdout"].decode("utf-8"), self.truth, fx.STEPS, 1, True,
            fx.SHAPE)
        fx.compare_records(parsed, self.expected, 1, fx.SHAPE)
        self.assert_rejected(self.invoke(request, argv=["--bogus"]),
                             contains="no command-line arguments")

        lines = request.splitlines()

        def edit_header(name, value):
            pattern = re.compile(rf"(?<!\S){re.escape(name)}=\S+")
            changed, count = pattern.subn(f"{name}={value}", lines[0], count=1)
            self.assertEqual(count, 1)
            return [changed] + lines[1:]

        def edit_descriptor(key, position, value):
            body = list(lines)
            for index, line in enumerate(body):
                parts = line.split()
                if len(parts) == 6 and parts[0] == key:
                    parts[position] = str(value)
                    body[index] = " ".join(parts)
                    return body
            self.fail(f"no descriptor line for {key}")

        def without_descriptor(key):
            return [line for line in lines
                    if not line.startswith(key + " ")]

        def duplicate_descriptor(key):
            body = list(lines)
            for index, line in enumerate(body):
                if line.startswith(key + " "):
                    body.insert(index + 1, line)
                    return body
            self.fail(f"no descriptor line for {key}")

        def add_descriptor():
            body = list(lines)
            for index, line in enumerate(body):
                if line.startswith("knorm "):
                    body.insert(index + 1,
                                "extra bf16 layers.20.attn.extra.weight 4 0 2")
                    return body
            self.fail("no knorm descriptor")

        variants = {
            "header-test": edit_header("test", 0),
            "header-wide-d": edit_header("d", 4294967296),
            "header-wide-l": edit_header("l", 4294967296),
            "header-wide-i": edit_header("i", 4294967296),
            "header-zero-steps": edit_header("steps", 0),
            "header-wide-steps": edit_header("steps", 64),
            "header-bad-trace": edit_header("trace", 2),
            "header-layer": edit_header("layer", 21),
            "header-extra": [lines[0] + " extra=1"] + lines[1:],
            "descriptor-missing": without_descriptor("wkv"),
            "descriptor-duplicate": duplicate_descriptor("wkv"),
            "descriptor-extra": add_descriptor(),
            "descriptor-dtype": edit_descriptor("wkv", 1, "f32"),
            "descriptor-file": edit_descriptor("wkv", 3, 9),
            "descriptor-offset": edit_descriptor("wkv", 4, 1 << 20),
            "descriptor-length": edit_descriptor("wkv", 5, -1),
            "descriptor-name": edit_descriptor(
                "wkv", 2, "layers.19.attn.compressor.wkv.weight"),
        }
        variants["descriptor-badfile"] = [
            line.replace(lines[1].split()[2], "zz", 1)
            if line.startswith("file 0 ") else line for line in lines]
        variants["input-missing"] = [line for line in lines
                                     if not line.startswith("input 3 ")]
        duplicate_input = list(lines)
        duplicate_input.insert(5 + 4 + 2, lines[5 + 4 + 2])
        variants["input-duplicate"] = duplicate_input
        variants["input-noncontiguous"] = [
            line.replace("input 2 ", "input 9 ", 1)
            if line.startswith("input 2 ") else line for line in lines]
        variants["input-width"] = [
            line.replace("input 0 ", "input 0 0000 ", 1)
            if line.startswith("input 0 ") else line for line in lines]
        keywords = {
            "header-test": "test=0 fixes",
            "header-wide-d": "test=1 fixes",
            "header-wide-l": "test=1 fixes",
            "header-wide-i": "test=1 fixes",
            "header-zero-steps": "steps must be in",
            "header-wide-steps": "steps must be in",
            "header-bad-trace": "trace must be exactly 0 or 1",
            "header-layer": "layer must be the fixed",
            "header-extra": "head must specify exactly",
            "descriptor-missing": "out of the fixed order",
            "descriptor-duplicate": "out of the fixed order",
            "descriptor-extra": "unknown request line",
            "descriptor-dtype": "dtype breaks the BF16 binding",
            "descriptor-file": "file index breaks",
            "descriptor-offset": "short read",
            "descriptor-length": "length",
            "descriptor-name": "tensor name breaks",
            "descriptor-badfile": "file path",
            "input-missing": "input token indices",
            "input-duplicate": "input token indices",
            "input-noncontiguous": "input token indices",
            "input-width": "input token count",
        }
        for label, body in variants.items():
            with self.subTest(label=label):
                self.assert_rejected(self.invoke("\n".join(body) + "\n"),
                                     contains=keywords[label])

    # ---------------------------------------------------------- raw faults
    def test_executor_faults_preserve_raw_stdout_stderr_and_returncode(self):
        faults = {
            "exit": "#!/bin/sh\nprintf 'partial'; exit 3\n",
            "crash": "#!/bin/sh\nkill -SEGV $$\n",
            "garbage": "#!/bin/sh\nprintf 'garbage\\n'\n",
            "empty": "#!/bin/sh\nexit 0\n",
            "partial": (f"#!/bin/sh\nprintf '{fx.PROTOCOL} response op=run "
                        f"test=1 d=32 l=96'\n"),
        }
        for label, body in faults.items():
            path = self.root / label
            path.write_text(body)
            path.chmod(0o755)
            with self.subTest(label=label):
                artifacts = self.root / (label + "-artifacts")
                failure = self.failure(
                    {"executor", "protocol", "io", "mismatch"},
                    self.run_tool, executables=[path], artifacts=artifacts)
                process_record = failure.report["processes"][-1]
                self.assertTrue(process_record["completed"])
                self.assertEqual(process_record["status"], "exited")
                self.assertIsInstance(process_record["returncode"], int)
                self.assertEqual(
                    bytes.fromhex(process_record["stdout_bytes"]).decode(
                        "utf-8", errors="replace"), process_record["stdout"])
                self.assertEqual(
                    bytes.fromhex(process_record["stderr_bytes"]).decode(
                        "utf-8", errors="replace"), process_record["stderr"])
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
                artifacts = self.root / (name + "-artifacts")
                failure = self.failure({code}, self.run_tool,
                                       executables=[path], artifacts=artifacts)
                process_record = failure.report["processes"][-1]
                self.assertEqual(process_record["status"], "exited")
                self.assertEqual(process_record["returncode"], status)
                self.assertEqual(process_record["stdout_bytes"],
                                 stdout.hex())
                self.assertEqual(process_record["stderr_bytes"],
                                 stderr.hex())
                self.assertEqual(process_record["failure"], reason)
                self.assert_raw_artifacts(artifacts, process_record)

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
        self.assertEqual(completed["available_bytes"]["stdout_bytes"],
                         len(b"early"))

        nonexec = self.root / "not-executable"
        nonexec.write_text("not an executable\n")
        nonexec.chmod(0o644)
        launch = fx.process([nonexec], payload=b"", timeout=5)
        self.assertIsNone(launch["returncode"])
        self.assertTrue(launch["error"])
        self.assertIn("Error", launch["error"])
        self.assertEqual(launch["stdin_sha256"], _sha(b""))
        self.assertEqual(launch["stdout_sha256"], _sha(b""))
        artifacts = self.root / "launch-artifacts"
        failure = self.failure({"executor", "io"}, self.run_tool,
                               executables=[nonexec], artifacts=artifacts)
        process_record = failure.report["processes"][-1]
        self.assertEqual(process_record["status"], "launch")
        self.assertIsNone(process_record["returncode"])
        self.assertEqual(process_record["failure"], "launch")
        self.assert_raw_artifacts(artifacts, process_record)

        bad = fx.process([sys.executable, "-c",
                          "import os;os.write(1,b'\\xff');"
                          "os.write(2,b'\\xfe')"],
                         payload=None, timeout=5)
        self.assertEqual(bad["stdout"], b"\xff")
        self.assertEqual(bad["stderr"], b"\xfe")
        self.assertEqual(bad["stdout_sha256"], _sha(b"\xff"))
        self.assertEqual(bad["stderr_sha256"], _sha(b"\xfe"))

        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[], steps=fx.STEPS,
            stage="worktree", shape=list(fx.SHAPE), test_shape=True,
            asan_exes=[], executor_env=ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "argument")
        self.assertEqual(counted["profile"]["oracle_steps"], 0)
        failure = self.failure({"io", "argument"}, self.run_tool,
                               executables=[self.root / "missing-executor"])
        self.assertEqual(failure.report.get("processes", []), [])

    def test_new_artifacts_directory_persists_raw_request_streams_and_code(self):
        artifacts = self.root / "new-artifacts"
        report = self.run_tool(executables=EXES, artifacts=artifacts)
        self.assertTrue(report["pass"])
        self.assertEqual(Path(report["artifacts"]["directory"]), artifacts)
        self.assertGreater(len(report["artifacts"]["files"]), 0)
        requests = sorted(artifacts.glob("exec*-trace*.request.txt"))
        stdout = sorted(artifacts.glob("exec*-trace*.stdout.bin"))
        stderr = sorted(artifacts.glob("exec*-trace*.stderr.bin"))
        records = sorted(artifacts.glob("exec*-trace*.process.json"))
        self.assertEqual(len(requests), len(EXES) * 2)
        self.assertEqual(len(stdout), len(EXES) * 2)
        self.assertEqual(len(stderr), len(EXES) * 2)
        self.assertEqual(len(records), len(EXES) * 2)
        first = requests[0].read_text()
        self.assertTrue(first.startswith(fx.PROTOCOL + " head op=run "))
        self.assertEqual(first.count("\nfile "), 4)
        self.assertEqual(first.count("\ninput "), fx.STEPS)
        raw = json.loads(records[0].read_text())
        self.assertIn("returncode", raw)
        self.assertEqual(raw["returncode"], 0)
        self.assertIn("request_sha256", raw)
        self.assertEqual(raw["request_sha256"],
                         _sha(requests[0].read_bytes()))
        self.assertTrue(stdout[0].read_bytes().startswith(
            (fx.PROTOCOL + " response ").encode()))
        self.assertEqual(stderr[0].read_bytes(), b"")
        for process in report["processes"]:
            self.assertEqual(process["request_bytes"],
                             len(process["request_utf8"].encode()))
            self.assertEqual(process["request_sha256"],
                             _sha(process["request_utf8"].encode()))

        existing = self.root / "existing-artifacts"
        existing.mkdir()
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, artifacts=str(existing), executor_env=ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "argument")
        self.assertEqual(counted["profile"]["oracle_steps"], 0)
        inside = self.checkpoint / "inside-artifacts"
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, artifacts=str(inside), executor_env=ENVS)
        self.assertFalse(counted["accepted"])
        self.assertIn(counted["code"], {"argument", "io"})
        self.assertFalse(inside.exists())

    def test_asan_preload_is_scoped_to_the_exact_marked_child(self):
        self.assertNotIn("LD_PRELOAD", os.environ)
        report = self.shared_report()
        asan = {str(path) for path in ASAN_EXES}
        for record in report["executors"]:
            for mode in record["modes"]:
                environment = mode["process"].get("environment", {})
                if record["path"] in asan:
                    self.assertTrue(record["asan"])
                    self.assertEqual(environment.get("LD_PRELOAD"),
                                     str(ASAN_PRELOAD))
                    self.assertIn("ASAN_OPTIONS", environment)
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
                test_shape=True, asan_exes=[],
                asan_preload=str(preload), executor_env=ENVS)
            self.assertFalse(counted["accepted"])
            self.assertEqual(counted["code"], "argument")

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
        self.assertEqual(summary["tests"][0]["status"], "pass")
        self.assertGreater(summary["tests"][0]["duration"], 0)
        self.assertIn("tool", summary["sources"])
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

    def test_no_skip_no_tool_import_at_module_scope_and_fixture_direction(self):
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
                    self.assertNotEqual(alias.name, "tools.ckpt_ratio1_kv")
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "tools.ckpt_ratio1_kv")
        fixture_tree = ast.parse(
            (SCRIPT.parent / "ckpt_ratio1_kv_fixture.py").read_text())
        names = set()
        for node in ast.walk(fixture_tree):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names.update(f"{module}.{alias.name}" for alias in node.names)
        self.assertNotIn("tools.ckpt_ratio1_kv", names)
        self.assertIn("ref.ratio1_kv", names)


def gather(arguments):
    loader = unittest.TestLoader()
    tests = list(loader.loadTestsFromTestCase(Ratio1KvCheckpointTests))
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
    global EXES, ASAN_EXES, ASAN_PRELOAD, ENVS, ARTIFACTS
    parser = argparse.ArgumentParser(
        description="P0057 layer.20 ratio-1 KV checkpoint parity")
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
