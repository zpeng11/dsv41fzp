#!/usr/bin/env python3
"""P0056 layer.20 -> layer.24 Reindex checkpoint binding and handoff parity.

The synthetic checkpoint is written by ``ckpt_reindex_fixture`` from local
config, shard headers and raw bytes.  It contains exactly the ten layer.20
source tensors and the six layer.24 consumer tensors; decoy snapshots are
separate negative fixtures.

Expectations are one new composition of the accepted upper references: the
actual source ratio-1 row, the actual source ``fp8_linear(wq_a)`` +
``rms_norm(q_norm)`` query, the actual ordinary ``candidate_indexer`` pool, the
consumer layer's own ``fp8_linear(wq_a)`` + ``rms_norm(q_norm)`` query, and the
actual pooled ``reindex_indexer``.  The tool's oracle, response parser or
expected report is never used to build an expectation.

Run after ``df_reindex_indexer_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_reindex_indexer.py --exe <executor>
    python3 tests/tools/test_ckpt_reindex_indexer.py \\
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

import ckpt_reindex_fixture as fx  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_reindex_indexer.py"
EXEC_SOURCE = ROOT / "tests" / "attn" / "reindex_indexer_ckpt_exec.cpp"
PROGRAM = "reindex_indexer_ckpt_exec"
MARKER = "P0056_REINDEX_INDEXER_CKPT_CASES"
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

sys.dont_write_bytecode = True
sys.path.insert(0, @ROOT@)
request = json.load(sys.stdin)
action = request["action"]

from pathlib import Path

TOOL_NAME = "tools.ckpt_reindex_indexer"
TOOL_PATH = Path(@ROOT@) / "tools/ckpt_reindex_indexer.py"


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


def profiled(tool, function):
    """Count actual reference entry calls without replacing identities."""
    targets = {
        tool.previous.ref_ratio1._ratio1_index_k.__code__: "ratio1",
        tool.ref_fp8_linear.fp8_linear.__code__: "fp8",
        tool.ref_mhc.rms_norm.__code__: "rms",
        tool.ref_candidate._candidate_indexer.__code__: "candidate",
        tool.ref_reindex._reindex_indexer.__code__: "reindex",
        tool.run.__code__: "run",
        tool.oracle_steps.__code__: "oracle",
    }
    counts = {"ratio1": 0, "fp8": 0, "rms": 0, "candidate": 0,
              "reindex": 0, "run": 0, "oracle": 0}

    def profiler(frame, event, _argument):
        if event == "call":
            name = targets.get(frame.f_code)
            if name is not None:
                counts[name] += 1

    previous = sys.getprofile()
    sys.setprofile(profiler)
    try:
        value = function()
    except BaseException as error:
        return None, counts, error
    finally:
        sys.setprofile(previous)
    return value, counts, None


def run_kwargs(request, shape):
    kwargs = {
        "steps": request["steps"], "stage": request["stage"],
        "shape": shape, "test_shape": request.get("test_shape", False),
        "input_tokens": {
            "source": [tuple(row) for row in request["source"]],
            "consumer": [tuple(row) for row in request["consumer"]],
        },
    }
    if request.get("executor_env"):
        kwargs["executor_env"] = request["executor_env"]
    if request.get("artifacts"):
        kwargs["artifacts"] = Path(request["artifacts"])
    return kwargs


try:
    if action == "preloaded_ref":
        import ref.reindex_indexer  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_source_ref":
        import ref.candidate_indexer  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_self":
        sys.modules[TOOL_NAME] = type(sys)(TOOL_NAME)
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
        elif action == "layout":
            result = {"layout": tool.expected_layout(shape)}
        elif action == "load_bindings_short_read":
            import os
            expected_name = request["tensor"]
            root, revision, descriptors = tool._selected_snapshot(
                request["checkpoint"], request.get("reference"), shape)
            target = descriptors[expected_name]
            real_pread = os.pread
            seen = []

            def short_pread(fd, count, offset):
                data = real_pread(fd, count, offset)
                if (count == target.length and offset == target.offset
                        and Path(os.readlink(f"/proc/self/fd/{fd}")).resolve()
                        == Path(target.path).resolve()):
                    seen.append(1)
                    return data[:-1]
                return data

            os.pread = short_pread
            try:
                tool.load_bindings(
                    request["checkpoint"], request.get("reference"), shape)
            finally:
                os.pread = real_pread
            if not seen:
                raise RuntimeError("short-read injection was not reached")
            result = {"incorrectly_accepted": True}
        elif action == "load_bindings":
            binding = tool.load_bindings(
                request["checkpoint"], request.get("reference"), shape)
            result = {
                "root": str(binding.root), "revision": binding.revision,
                "shape": list(binding.shape),
                "tensors": {
                    name: {"name": tensor.name, "path": tensor.path,
                           "offset": tensor.offset, "length": tensor.length,
                           "dtype": tensor.dtype, "shape": list(tensor.shape),
                           "codes": list(tensor.codes),
                           "payload_sha256": tensor.payload_sha256,
                           "widened_sha256": tensor.widened_sha256,
                           "read": tensor.read}
                    for name, tensor in binding.tensors.items()}}
        elif action == "run":
            report, counts, error = profiled(
                tool, lambda: tool.run(
                    request["checkpoint"], request["executables"],
                    request.get("reference"), **run_kwargs(request, shape)))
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
            report, counts, error = profiled(
                tool, lambda: tool.run(
                    request["checkpoint"], request["executables"],
                    request.get("reference"), **run_kwargs(request, shape)))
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
            injected = {"done": False}
            target_name = request["callable"]
            targets = {
                "ratio1": (tool.previous.ref_ratio1, "_ratio1_index_k"),
                "fp8": (tool.ref_fp8_linear, "fp8_linear"),
                "rms": (tool.ref_mhc, "rms_norm"),
                "candidate": (tool.ref_candidate, "_candidate_indexer"),
                "reindex": (tool.ref_reindex, "_reindex_indexer"),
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
                elif request["fault"] == "code":
                    original_callable.__code__ = _code_drift.__code__
                else:
                    return
                injected["done"] = True

            kwargs = run_kwargs(request, shape)
            kwargs["progress"] = progress
            report, counts, error = profiled(
                tool, lambda: tool.run(
                    request["checkpoint"], request["executables"],
                    request.get("reference"), **kwargs))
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
                tool, lambda: tool.run(
                    request["checkpoint"], request["executables"],
                    request.get("reference"), **run_kwargs(request, shape)))
            if error is not None:
                raise error
            result = {"report": report, "profile": counts}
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

            kwargs = run_kwargs(request, shape)
            kwargs["progress"] = progress
            report, counts, error = profiled(
                tool, lambda: tool.run(
                    request["checkpoint"], request["executables"],
                    request.get("reference"), **kwargs))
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
    return fx._sha(data)


def _bits_sha(values, width):
    return hashlib.sha256(b"".join(
        int(value).to_bytes(width, "little") for value in values)).hexdigest()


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


class ReindexCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="p0056-ckpt-reindex-")
        cls.root = Path(cls.temp.name)
        cls.checkpoint, cls.reference, cls.truth = fx.build_checkpoint(
            cls.root / "valid")
        cls.source = fx.tokens_for(fx.STEPS, fx.SHAPE, 0)
        cls.consumer = fx.tokens_for(fx.STEPS, fx.SHAPE, 1000)
        cls.expected = fx.reference_composition(
            cls.source, cls.consumer, cls.truth, fx.SHAPE)
        cls.report = None
        cls.profile = None
        cls.report_error = None

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def tool_call(self, action, **payload):
        return tool_call(action, **payload)

    def tokens_pair(self, steps, shape):
        return (fx.tokens_for(steps, shape, 0),
                fx.tokens_for(steps, shape, 1000))

    def run_tool(self, checkpoint=None, reference=None, executables=None,
                 steps=fx.STEPS, stage="worktree", shape=fx.SHAPE,
                 test_shape=True, source=None, consumer=None,
                 executor_env=None, artifacts=None):
        source, consumer = (self.tokens_pair(steps, shape)
                            if source is None or consumer is None
                            else (source, consumer))
        return self.tool_call(
            "run", checkpoint=str(self.checkpoint if checkpoint is None
                                  else checkpoint),
            reference=str(self.reference if reference is None else reference),
            executables=([str(EXES[0])] if executables is None
                         else [str(item) for item in executables]),
            steps=steps, stage=stage, shape=list(shape),
            test_shape=test_shape, source=[list(row) for row in source],
            consumer=[list(row) for row in consumer],
            executor_env=(ENVS if executor_env is None else executor_env),
            artifacts=(None if artifacts is None else str(artifacts)))["report"]

    def shared_report(self):
        cls = type(self)
        if cls.report_error is not None:
            raise AssertionError(cls.report_error)
        if cls.report is None:
            try:
                result = self.tool_call(
                    "run", checkpoint=str(cls.checkpoint),
                    reference=str(cls.reference),
                    executables=[str(item) for item in EXES],
                    steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
                    test_shape=True,
                    source=[list(row) for row in cls.source],
                    consumer=[list(row) for row in cls.consumer],
                    executor_env=ENVS,
                    artifacts=str(cls.root / "tool-artifacts"))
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
        self.assertEqual(len(parsed["steps"]), len(expected))
        names = list(fx.FORMAL_FIELDS) + (list(fx.TRACE_FIELDS) if trace else [])
        for actual, want in zip(parsed["steps"], expected):
            for name in ("position", "row_position", "visible_rows",
                         "block_count", "c_position", "c_visible_rows"):
                self.assertEqual(actual[name], want[name], name)
            for name in names:
                self.assertEqual(actual[name], want[name], name)

    def assert_rejected(self, completed):
        self.assertEqual(completed["returncode"], 2, completed["stderr"])
        self.assertEqual(completed["stdout"], b"")
        text = completed["stderr"].decode("utf-8", errors="replace")
        self.assertTrue(text.startswith(PROGRAM + ": "), text)
        self.assertEqual(len(text.splitlines()), 1, text)
        for diagnostic in ("AddressSanitizer", "UndefinedBehaviorSanitizer",
                           "LeakSanitizer", "runtime error:"):
            self.assertNotIn(diagnostic, text)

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
    def test_binding_exact_sixteen_tensors_and_raw_offsets(self):
        result = self.tool_call(
            "load_bindings", checkpoint=str(self.checkpoint),
            reference=str(self.reference), shape=list(fx.SHAPE))
        tensors = result["tensors"]
        self.assertEqual(set(tensors), set(fx.TENSOR_ORDER))
        self.assertEqual(len(tensors), 16)
        self.assertEqual(set(tensors), set(fx.SOURCE_ORDER)
                         | set(fx.CONSUMER_ORDER))
        self.assertEqual(len(set(tensors) & set(fx.SOURCE_ORDER)), 10)
        self.assertEqual(len(set(tensors) & set(fx.CONSUMER_ORDER)), 6)
        joined = " ".join(tensors).lower()
        self.assertNotIn("wgate", joined)
        self.assertNotIn("layers.24.attn.compressor", joined)
        self.assertNotIn("layers.24.attn.indexer.wk", joined)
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
            if fx.STORAGE[name] == "BF16":
                self.assertEqual(record["widened_sha256"],
                                 _sha(fx.widened(self.truth[name]["payload"])))
            else:
                self.assertIsNone(record["widened_sha256"])
        self.assertEqual(self.truth[fx.WKV]["length"], 64 * 32 * 2)
        self.assertEqual(self.truth[fx.WQB]["length"], 128 * 32)
        self.assertEqual(self.truth[fx.CWQB]["length"], 128 * 32)
        # Independent payload identity only; no numeric inequality is claimed.
        self.assertNotEqual(self.truth[fx.WQA]["payload"],
                            self.truth[fx.CWQA]["payload"])
        self.assertNotEqual(self.truth[fx.WQB]["payload"],
                            self.truth[fx.CWQB]["payload"])
        self.assertNotEqual(self.truth[fx.WPROJ]["payload"],
                            self.truth[fx.CWPROJ]["payload"])

    def test_binding_layout_matches_independent_bytes(self):
        for shape in (fx.SHAPE, fx.ALT_SHAPE):
            independent = fx.layout(shape)
            declared = self.tool_call(
                "layout", shape=list(shape))["layout"]
            self.assertEqual(set(declared), set(fx.TENSOR_ORDER))
            for name in fx.TENSOR_ORDER:
                storage, dims = independent[name]
                nbytes = fx._product(dims) * (2 if storage == "BF16" else 1)
                self.assertEqual(tuple(declared[name][1]), dims, name)
                self.assertEqual(declared[name][2], storage, name)
                self.assertEqual(declared[name][3], nbytes, name)
        model = self.tool_call("layout",
                               shape=list(fx.MODEL_SHAPE))["layout"]
        self.assertEqual(set(model), set(fx.TENSOR_ORDER))
        self.assertEqual(tuple(model[fx.WKV][1]), (512, 5120))
        self.assertEqual(tuple(model[fx.WQB][1]), (4096, 1280))
        self.assertEqual(tuple(model[fx.CWQB][1]), (4096, 1280))
        self.assertEqual(tuple(model[fx.CWQA][1]), (1280, 5120))

    def test_binding_wrong_names_layers_dtype_shape_length_rejected(self):
        def rename_source(entries):
            entries["layers.5.attn.indexer.wq_b.weight"] = entries.pop(fx.WQB)
            return entries

        def rename_consumer(entries):
            entries["layers.23.attn.wq_a.weight"] = entries.pop(fx.CWQA)
            return entries

        def drop_consumer(entries):
            entries.pop(fx.CWPROJ)
            return entries

        def retype(entries):
            entries[fx.WKV]["dtype"] = "F32"
            entries[fx.WKV]["payload"] = bytes(len(entries[fx.WKV]["payload"]) * 2)
            return entries

        def reshape(entries):
            entries[fx.CWQB]["shape"] = (32, 128)
            return entries

        def short_header(entries):
            entries[fx.CWQB]["short_header"] = True
            return entries

        def beyond(entries):
            length = len(entries[fx.CWQA]["payload"])
            entries[fx.CWQA]["header_offsets"] = (1 << 20, (1 << 20) + length)
            return entries

        cases = (
            ("source-layer", dict(mutate=rename_source), {"missing"}, fx.WQB),
            ("consumer-layer", dict(mutate=rename_consumer), {"matrix"}, fx.CWQA),
            ("consumer-missing", dict(mutate=drop_consumer), {"matrix"}, fx.CWPROJ),
            ("dtype", dict(mutate=retype), {"dtype"}, fx.WKV),
            ("shape", dict(mutate=reshape), {"matrix"}, fx.CWQB),
            ("length", dict(mutate=short_header), {"size_mismatch"}, fx.CWQB),
            ("beyond", dict(mutate=beyond), {"offset_gap"}, None),
            ("alias", dict(alias_offsets=True), {"offset_gap"}, None),
            ("truncated", dict(truncate_role=fx.CWQB),
             {"incomplete_buffer"}, None))
        for label, options, codes, tensor in cases:
            with self.subTest(label=label):
                checkpoint, reference, _ = fx.build_checkpoint(
                    self.root / ("bad-" + label), **options)
                failure = self.failure(
                    codes, self.tool_call, "load_bindings",
                    checkpoint=str(checkpoint), reference=str(reference),
                    shape=list(fx.SHAPE))
                if tensor is not None:
                    self.assertIn(tensor, failure.detail)

        payload_cases = (
            (fx.CWQA, bytes([0x7F])), (fx.CWQA, bytes([0xFF])),
            (fx.CWQB, bytes([0x7F])), (fx.CWQB, bytes([0xFF])),
            (fx.CWQA_SCALE, bytes([0xFF])),
            (fx.CWQB_SCALE, bytes([0xFF])),
            (fx.CQNORM, bytes.fromhex("807f")),
            (fx.CWPROJ, bytes.fromhex("c07f")))
        for number, (tensor, bad) in enumerate(payload_cases):
            def corrupt(entries, tensor=tensor, bad=bad):
                payload = entries[tensor]["payload"]
                entries[tensor]["payload"] = bad + payload[len(bad):]
                return entries

            with self.subTest(payload=tensor, code=bad.hex()):
                checkpoint, reference, _ = fx.build_checkpoint(
                    self.root / f"payload-{number}", mutate=corrupt)
                failure = self.failure(
                    {"payload"}, self.tool_call, "load_bindings",
                    checkpoint=str(checkpoint), reference=str(reference),
                    shape=list(fx.SHAPE))
                self.assertIn(tensor, failure.detail)

        failure = self.failure(
            {"short_read"}, self.tool_call, "load_bindings_short_read",
            checkpoint=str(self.checkpoint), reference=str(self.reference),
            shape=list(fx.SHAPE), tensor=fx.CWQB)
        self.assertIn(fx.CWQB, failure.detail)

        def missing_shard(weight_map):
            weight_map[fx.CWQB] = "missing.safetensors"

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "missing-shard", index_mutate=missing_shard)
        self.failure({"io", "structure"}, self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(fx.SHAPE))

        def escape(weight_map):
            weight_map[fx.CWQA] = "../evil.safetensors"

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "escape", index_mutate=escape)
        self.failure({"index_path", "index_json", "matrix", "io"},
                     self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(fx.SHAPE))

    def test_binding_decoys_are_ignored_and_missing_consumer_rejected(self):
        extras = (
            ("layers.2.attn.indexer.wq_b.weight", "F8_E4M3", (128, 32), 7),
            ("layers.20.attn.compressor.wgate.weight", "BF16", (64, 32), 11),
            ("layers.24.attn.compressor.wkv.weight", "BF16", (64, 32), 13),
            ("layers.24.attn.indexer.k_norm.weight", "BF16", (64,), 17),
        )
        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "decoys", extras=extras)
        result = self.tool_call(
            "load_bindings", checkpoint=str(checkpoint),
            reference=str(reference), shape=list(fx.SHAPE))
        self.assertEqual(set(result["tensors"]), set(fx.TENSOR_ORDER))
        self.assertEqual(len(result["tensors"]), 16)
        for name in fx.TENSOR_ORDER:
            self.assertEqual(result["tensors"][name]["offset"],
                             truth[name]["offset"])
            self.assertEqual(result["tensors"][name]["payload_sha256"],
                             _sha(truth[name]["payload"]))
        for name, _, _, _ in extras:
            self.assertNotIn(name, result["tensors"])

        def rename_consumer(entries):
            entries["layers.25.attn.indexer.weights_proj.weight"] = \
                entries.pop(fx.CWPROJ)
            return entries

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "wrong-consumer", mutate=rename_consumer)
        self.failure({"missing", "matrix", "binding", "descriptor"},
                     self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(fx.SHAPE))

    # --------------------------------------------------------- composition
    def test_composition_main_success_all_executors_ordinary_and_trace(self):
        report = self.shared_report()
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], "P0056")
        self.assertEqual(report["requested_stage"], "worktree")
        self.assertTrue(report["test_shape"])
        self.assertEqual(report["steps"], fx.STEPS)
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")
        self.assertFalse(report["formal_clean"])
        self.assertEqual(report["environment_contract"], "ENV-A")
        self.assertEqual(report["source_layer"], fx.SOURCE_LAYER)
        self.assertEqual(report["consumer_layer"], fx.CONSUMER_LAYER)
        self.assertEqual(report["layers"],
                         {"source": fx.SOURCE_LAYER,
                          "consumer": fx.CONSUMER_LAYER})
        self.assertEqual(report["tensor_count"], 16)
        self.assertEqual(len(report["executors"]), len(EXES))
        self.assertEqual(len(report["processes"]), len(EXES) * 2)
        for record in report["executors"]:
            self.assertTrue(record["pass"])
            self.assertEqual(len(record["modes"]), 2)
            self.assertEqual({mode["trace"] for mode in record["modes"]},
                             {0, 1})
            for mode in record["modes"]:
                self.assertTrue(mode["pass"])
                self.assertGreater(mode["comparisons"], 0)
                completed = mode["process"]
                self.assertEqual(completed["returncode"], 0)
                self.assertEqual(completed["stderr"], "")
                self.assertTrue(completed["completed"])
                self.assertEqual(completed["status"], "exited")
                self.assertEqual(bytes.fromhex(completed["stdout_bytes"]),
                                 completed["stdout"].encode())
                self.assertEqual(bytes.fromhex(completed["stderr_bytes"]), b"")
        self.assertEqual(len(report["binding"]), 16)
        self.assertEqual(set(report["binding"]), set(fx.SHORT_ORDER))
        self.assertEqual(report["binding_layers"],
                         {"source": list(fx.SOURCE_ORDER),
                          "consumer": list(fx.CONSUMER_ORDER)})
        window = report["evidence_window"]
        self.assertTrue(window["stable"])
        self.assertEqual(window["initial"], window["start"])
        self.assertEqual(window["start"], window["end"])
        self.assertEqual(report["oracle"]["steps"], fx.STEPS)
        self.assertEqual(len(report["oracle"]["records"]), fx.STEPS)
        artifacts = Path(report["artifacts"]["directory"])
        self.assertTrue(artifacts.is_dir())
        self.assertGreater(len(report["artifacts"]["files"]), 0)
        request_text = "".join(
            path.read_text(errors="replace")
            for path in artifacts.glob("exec*-trace*.request.txt"))
        self.assertNotIn("wgate", request_text)
        self.assertNotIn("layers.24.attn.compressor", request_text)

    def test_composition_direct_executor_matches_shared_expectation(self):
        report = self.shared_report()
        for record in report["executors"]:
            for mode in record["modes"]:
                trace = mode["trace"]
                with self.subTest(trace=trace, executable=record["path"]):
                    parsed = fx.parse_response(
                        mode["process"]["stdout"], self.truth, fx.STEPS,
                        trace, fx.SHAPE, True)
                    self.assert_chain(parsed, self.expected, trace)
                    self.assertEqual(parsed["steps"][-1]["c_visible_rows"],
                                     fx.STEPS)
                    self.assertEqual(parsed["steps"][-1]["block_count"], 1)
                    self.assertEqual(parsed["steps"][-1]["c_selected"],
                                     self.expected[-1]["c_selected"])

    def test_composition_source_pool_transfer_and_call_counts(self):
        report = self.shared_report()
        self.assertEqual(self.profile,
                         {"ratio1": fx.STEPS, "fp8": 4 * fx.STEPS,
                          "rms": 4 * fx.STEPS, "candidate": fx.STEPS,
                          "reindex": fx.STEPS, "run": 1, "oracle": 1})
        self.assertEqual(report["oracle"]["chain_calls"], {
            "ratio1_trace": fx.STEPS, "fp8_linear": fx.STEPS,
            "rms_norm": fx.STEPS, "candidate_trace": fx.STEPS,
            "consumer_fp8_linear": fx.STEPS,
            "consumer_rms_norm": fx.STEPS, "reindex_trace": fx.STEPS,
        })
        transfer = report["oracle"]["transfer"]
        self.assertIn("same-step formal source CandidatePool", transfer["handoff"])
        self.assertIn("unchanged", transfer["history"])
        self.assertIn("unchanged", transfer["pool"])
        self.assertIn("expansion", transfer["slots"])
        for position, (record, want) in enumerate(
                zip(report["oracle"]["records"], self.expected)):
            self.assertEqual(record["position"], position)
            self.assertEqual(record["source"]["row"]["position"], position)
            self.assertEqual(record["source"]["qr_bf16"],
                             [f"{value:04x}" for value in want["qr_bf16"]])
            self.assertEqual(record["source"]["history"]["packed"],
                             [f"{value:02x}"
                              for value in want["history_packed"]])
            self.assertEqual(record["source"]["history"]["scales"],
                             [f"{value:02x}"
                              for value in want["history_scales"]])
            self.assertEqual(record["source"]["selected"],
                             [f"{value:08x}" for value in want["selected"]])
            self.assertEqual(record["source"]["pool"]["blocks"],
                             [f"{value:08x}" for value in want["blocks"]])
            self.assertEqual(record["consumer"]["c_qr_bf16"],
                             [f"{value:04x}" for value in want["c_qr_bf16"]])
            self.assertEqual(record["consumer"]["c_selected"],
                             [f"{value:08x}" for value in want["c_selected"]])
            self.assertTrue(record["shared_pool"]
                            ["consumer_pool_slots_identical"])
            self.assertEqual(record["shared_pool"]["consumer_pool_slots_sha256"],
                             _bits_sha(want["c_pool_slots"], 4))

    def test_composition_nine_steps_cross_block_and_all_selected_trace(self):
        source, consumer = self.tokens_pair(fx.MULTI_STEPS, fx.SHAPE)
        expected = fx.reference_composition(
            source, consumer, self.truth, fx.SHAPE)
        self.assertEqual(expected[-1]["visible_rows"], 9)
        self.assertEqual(expected[-1]["block_count"], 2)
        self.assertEqual(expected[-1]["blocks"], (0, 1))
        self.assertEqual(expected[-1]["c_pool_slots"], tuple(range(9)))
        self.assertEqual(expected[-1]["c_selected"], tuple(range(9)))
        report = self.run_tool(
            executables=EXES, steps=fx.MULTI_STEPS,
            source=source, consumer=consumer,
            artifacts=self.root / "multi-artifacts")
        self.assertTrue(report["pass"])
        self.assertEqual(report["oracle"]["steps"], fx.MULTI_STEPS)
        self.assertEqual(len(report["oracle"]["records"]), fx.MULTI_STEPS)
        self.assertEqual(report["oracle"]["chain_calls"]["ratio1_trace"],
                         fx.MULTI_STEPS)
        for record in report["executors"]:
            for mode in record["modes"]:
                parsed = fx.parse_response(
                    mode["process"]["stdout"], self.truth, fx.MULTI_STEPS,
                    mode["trace"], fx.SHAPE, True)
                self.assert_chain(parsed, expected, mode["trace"])
        # With N < 512 the selection is every pool slot; compare the full trace,
        # including consumer q and pool scores, not only the selected tuple.
        last = report["oracle"]["records"][-1]
        self.assertEqual(last["consumer"]["c_selected"],
                         [f"{value:08x}" for value in expected[-1]["c_selected"]])
        self.assertEqual(last["consumer"]["trace"]["c_pool_score_bf16"],
                         [f"{value:04x}"
                          for value in expected[-1]["c_pool_score_bf16"]])
        self.assertEqual(last["consumer"]["trace"]["c_pool_slots"],
                         [f"{value:08x}"
                          for value in expected[-1]["c_pool_slots"]])

    def test_composition_alternate_shape_96_carries_lengths(self):
        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "alt", shape=fx.ALT_SHAPE)
        source, consumer = self.tokens_pair(fx.STEPS, fx.ALT_SHAPE)
        expected = fx.reference_composition(
            source, consumer, truth, fx.ALT_SHAPE)
        report = self.run_tool(
            checkpoint=checkpoint, reference=reference,
            shape=fx.ALT_SHAPE, source=source, consumer=consumer)
        self.assertTrue(report["pass"])
        for record in report["executors"]:
            for mode in record["modes"]:
                parsed = fx.parse_response(
                    mode["process"]["stdout"], truth, fx.STEPS,
                    mode["trace"], fx.ALT_SHAPE, True)
                self.assert_chain(parsed, expected, mode["trace"])
        last = report["oracle"]["records"][-1]
        self.assertEqual(len(last["source"]["row"]["index_packed"]),
                         fx.ALT_SHAPE[2] // 2)
        self.assertEqual(len(last["source"]["row"]["index_scales"]),
                         fx.ALT_SHAPE[2] // 32)
        self.assertEqual(len(last["source"]["history"]["packed"]),
                         fx.STEPS * (fx.ALT_SHAPE[2] // 2))
        self.assertEqual(len(last["consumer"]["trace"]["c_q_packed"]),
                         fx.ALT_SHAPE[4] * fx.ALT_SHAPE[2] // 2)

    def test_composition_consumer_inputs_and_qr_are_independent(self):
        report = self.shared_report()
        inputs = report["inputs"]
        self.assertEqual(set(inputs), {"source", "consumer"})
        for role, tokens in (("source", self.source),
                             ("consumer", self.consumer)):
            entry = inputs[role]
            self.assertEqual(entry["role"], role)
            self.assertEqual(entry["steps"], fx.STEPS)
            self.assertEqual(entry["elements"], fx.STEPS * fx.SHAPE[0])
            self.assertEqual(entry["codes"],
                             [[f"{code:04x}" for code in row]
                              for row in tokens])
            flat = tuple(code for row in tokens for code in row)
            self.assertEqual(entry["sha256"], _bits_sha(flat, 2))
            self.assertEqual(entry["per_step_sha256"],
                             [_bits_sha(row, 2) for row in tokens])
        self.assertNotEqual(inputs["source"]["sha256"],
                            inputs["consumer"]["sha256"])
        self.assertTrue(report["input_recipe"]["actual"]["distinct"])
        # The consumer qr is the consumer's own projection; no source qr is
        # reused and no intermediate-layer hidden forward is claimed.
        for position, want in enumerate(self.expected):
            record = report["oracle"]["records"][position]
            self.assertEqual(record["consumer"]["c_qr_bf16"],
                             [f"{value:04x}"
                              for value in want["c_qr_bf16"]])
            self.assertEqual(record["source"]["qr_bf16"],
                             [f"{value:04x}" for value in want["qr_bf16"]])

    def test_composition_formal_ordinary_source_pool_and_subset(self):
        report = self.shared_report()
        self.assertIn("formal source CandidatePool",
                      report["oracle"]["transfer"]["handoff"])
        self.assertEqual(report["oracle"]["chain_calls"]["candidate_trace"],
                         fx.STEPS)
        self.assertEqual(report["oracle"]["chain_calls"]["reindex_trace"],
                         fx.STEPS)
        for record, want in zip(report["oracle"]["records"], self.expected):
            self.assertTrue(set(want["c_selected"]).issubset(
                set(want["c_pool_slots"])))
            self.assertEqual(record["source"]["selected"],
                             [f"{value:08x}" for value in want["selected"]])
            self.assertEqual(record["source"]["pool"]["blocks"],
                             [f"{value:08x}" for value in want["blocks"]])
            self.assertEqual(record["consumer"]["c_selected"],
                             [f"{value:08x}" for value in want["c_selected"]])

    # ------------------------------------------------------------ contract
    def test_contract_binding_and_source_identity_drift(self):
        failure = self.failure({"identity", "descriptor", "binding"},
                               self.tool_call, "binding_drift",
                               checkpoint=str(self.checkpoint),
                               reference=str(self.reference),
                               executables=[str(EXES[0])],
                               steps=fx.STEPS, stage="worktree",
                               shape=list(fx.SHAPE), test_shape=True,
                               source=[list(row) for row in self.source],
                               consumer=[list(row) for row in self.consumer],
                               executor_env=ENVS)
        self.assertIsNotNone(failure.report)
        self.assertNotIn("oracle", failure.report)
        self.assertEqual(failure.report.get("processes", []), [])
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, binding_drift=True,
            source=[list(row) for row in self.source],
            consumer=[list(row) for row in self.consumer],
            executor_env=ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "identity")
        self.assertIsNotNone(counted["report"])
        for name in ("ratio1", "fp8", "rms", "candidate", "reindex"):
            self.assertEqual(counted["profile"][name], 0)
        self.assertNotIn("oracle", counted["report"])
        self.failure({"identity"}, self.tool_call, "source_drift")
        self.failure({"identity"}, self.tool_call, "module_drift")

    def test_contract_reference_callable_rebind_and_code_drift(self):
        for callable_name in ("ratio1", "fp8", "rms", "candidate", "reindex",
                              "oracle"):
            for fault in ("rebind", "code"):
                with self.subTest(callable=callable_name, fault=fault):
                    counted = self.tool_call(
                        "run_counted_fault",
                        checkpoint=str(self.checkpoint),
                        reference=str(self.reference),
                        executables=[str(EXES[0])], steps=fx.STEPS,
                        stage="worktree", shape=list(fx.SHAPE),
                        test_shape=True, phase="identity_initial", fault=fault,
                        callable=callable_name,
                        source=[list(row) for row in self.source],
                        consumer=[list(row) for row in self.consumer],
                        executor_env=ENVS)
                    self.assertTrue(counted["injected"])
                    self.assertFalse(counted["accepted"])
                    self.assertEqual(counted["code"], "identity")
                    for name in ("ratio1", "fp8", "rms", "candidate",
                                 "reindex"):
                        self.assertEqual(counted["profile"][name], 0)
                    self.assertNotIn("oracle", counted["report"])

    def test_contract_formal_test_shape_and_dirty_gates(self):
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="formal", shape=list(fx.SHAPE),
            test_shape=True, source=[list(row) for row in self.source],
            consumer=[list(row) for row in self.consumer],
            executor_env=ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "argument")
        self.assertIsNotNone(counted["report"])
        for name in ("ratio1", "fp8", "rms", "candidate", "reindex"):
            self.assertEqual(counted["profile"][name], 0)

        checkpoint, reference, _ = fx.build_checkpoint(
            self.root / "formal-header", shape=fx.MODEL_SHAPE, sparse=True)
        probe_file = ROOT / "tests/tools/_p0056_dirty_probe.py"
        created = False
        try:
            status = subprocess.run(
                ["git", "-C", str(ROOT), "status", "--porcelain"],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(status.returncode, 0, status.stderr)
            if not status.stdout.strip():
                try:
                    with probe_file.open("x") as stream:
                        stream.write("P0056 temporary dirty probe\n")
                    created = True
                except FileExistsError:
                    self.fail(f"dirty probe already exists: {probe_file}")
            source, consumer = self.tokens_pair(fx.STEPS, fx.MODEL_SHAPE)
            counted = self.tool_call(
                "run_counted", checkpoint=str(checkpoint),
                reference=str(reference), executables=[str(EXES[0])],
                steps=fx.STEPS, stage="formal", shape=list(fx.MODEL_SHAPE),
                test_shape=False,
                source=[list(row) for row in source],
                consumer=[list(row) for row in consumer],
                executor_env=ENVS)
            self.assertFalse(counted["accepted"])
            self.assertEqual(counted["code"], "dirty")
            self.assertEqual(counted["report"]["failure"]["code"], "dirty")
            self.assertEqual(counted["report"]["failure"]["stage"],
                             "identity_initial")
        finally:
            if created and probe_file.exists():
                probe_file.unlink()
        self.assertEqual(self.shared_report()["evidence_class"],
                         "synthetic_nonformal")

    def test_contract_payload_and_executor_drift(self):
        checkpoint, reference, truth = fx.build_checkpoint(
            self.root / "payload-drift")
        failure = self.failure(
            {"identity", "executor"}, self.tool_call, "run_fault",
            checkpoint=str(checkpoint), reference=str(reference),
            executables=[str(EXES[0])], steps=fx.STEPS, stage="worktree",
            shape=list(fx.SHAPE), test_shape=True, phase="oracle_done",
            fault="payload", path=str(truth[fx.CWQB]["shard"]),
            offset=truth[fx.CWQB]["offset"],
            source=[list(row) for row in self.source],
            consumer=[list(row) for row in self.consumer],
            executor_env=ENVS)
        self.assertTrue(failure.report)
        self.assertFalse(failure.report.get("pass", True))
        drifting = self.fake_forward(
            "drifting",
            after="with open(__file__, 'a') as handle:\n"
                  "    handle.write('\\n# drift\\n')")
        failure = self.failure({"identity"}, self.run_tool,
                               executables=[drifting])
        self.assertTrue(failure.report["processes"])
        self.assertEqual(failure.report["processes"][-1]["returncode"], 0)

    def test_contract_protocol_tamper_rejects(self):
        transforms = {
            "c-selected-order": (
                "for i, line in enumerate(lines):\n"
                "    if ' c_selected=' in line:\n"
                "        key = ' c_selected='\n"
                "        start = line.index(key) + len(key)\n"
                "        end = line.index(' ;', start) if ' ;' in line[start:] "
                "else len(line)\n"
                "        value = line[start:end]\n"
                "        if len(value) >= 16 and value[:8] != value[8:16]:\n"
                "            lines[i] = line[:start] + value[8:16] + value[:8] "
                "+ value[16:] + line[end:]\n"
                "            break"),
            "c-selected-length": (
                "for i, line in enumerate(lines):\n"
                "    if ' c_selected=' in line:\n"
                "        key = ' c_selected='\n"
                "        start = line.index(key) + len(key)\n"
                "        end = line.index(' ;', start) if ' ;' in line[start:] "
                "else len(line)\n"
                "        lines[i] = line[:start] + line[start:end][:-8] "
                "+ line[end:]\n"
                "        break"),
            "c-qr-hex": (
                "for i, line in enumerate(lines):\n"
                "    if ' c_qr_bf16=' in line:\n"
                "        key = ' c_qr_bf16='\n"
                "        start = line.index(key) + len(key)\n"
                "        lines[i] = line[:start] + 'G' + line[start + 1:]\n"
                "        break"),
            "source-selected-length": (
                "for i, line in enumerate(lines):\n"
                "    if ' selected=' in line:\n"
                "        key = ' selected='\n"
                "        start = line.index(key) + len(key)\n"
                "        end = line.index(' ;', start) if ' ;' in line[start:] "
                "else len(line)\n"
                "        lines[i] = line[:start] + line[start:end][:-8] "
                "+ line[end:]\n"
                "        break"),
            "blocks-duplicate": (
                "for i, line in enumerate(lines):\n"
                "    if ' blocks=' in line:\n"
                "        key = ' blocks='\n"
                "        start = line.index(key) + len(key)\n"
                "        end = line.find(' ;', start)\n"
                "        end = len(line) if end < 0 else end\n"
                "        value = line[start:end]\n"
                "        if len(value) >= 16:\n"
                "            lines[i] = line[:start] + value[:8] + value[:8] "
                "+ line[end:]\n"
                "            break"),
            "c-position": (
                "for i, line in enumerate(lines):\n"
                "    if ' c_position=' in line:\n"
                "        lines[i] = line.replace(' c_position=', "
                "' c_position=9', 1)\n"
                "        break"),
            "c-visible": (
                "for i, line in enumerate(lines):\n"
                "    if ' c_visible_rows=' in line:\n"
                "        lines[i] = line.replace(' c_visible_rows=', "
                "' c_visible_rows=9', 1)\n"
                "        break"),
            "formal-missing-c-qr": (
                "for i, line in enumerate(lines):\n"
                "    if ' c_qr_bf16=' in line:\n"
                "        import re\n"
                "        lines[i] = re.sub(r' ; c_qr_bf16=[0-9a-f]*', '', line, 1)\n"
                "        break"),
            "field-duplicate": (
                "for i, line in enumerate(lines):\n"
                "    if ' c_selected=' in line:\n"
                "        lines[i] = line + ' ; c_selected=00000000'\n"
                "        break"),
            "header-consumer": (
                "lines[0] = lines[0].replace(' consumer=24', ' consumer=23', 1)"),
            "tensor-order": "lines[1], lines[2] = lines[2], lines[1]",
            "test-mismatch": (
                "lines[0] = lines[0].replace(' test=1 ', ' test=0 ', 1)"),
            "trace-mismatch": (
                "lines[0] = lines[0].replace(' trace=0', ' trace=1', 1)"),
            "trailing-blank": "lines = lines + ['']",
        }
        for label, transform in transforms.items():
            path = self.fake_forward(label, transform=transform)
            with self.subTest(label=label):
                failure = self.failure({"protocol", "mismatch"},
                                       self.run_tool, executables=[path],
                                       steps=fx.MULTI_STEPS)
                self.assertTrue(failure.report["processes"])
                self.assertEqual(
                    failure.report["processes"][-1]["returncode"], 0)
        path = self.fake_forward("no-final-lf", terminator="")
        failure = self.failure({"protocol", "mismatch"},
                               self.run_tool, executables=[path],
                               steps=fx.MULTI_STEPS)
        self.assertEqual(failure.report["processes"][-1]["returncode"], 0)

    def test_contract_executor_rejects_arguments_and_descriptors(self):
        request = fx.build_request(
            self.checkpoint, self.truth, self.source, self.consumer,
            fx.STEPS, 1, True)
        valid = self.invoke(request)
        self.assertEqual(valid["returncode"], 0, valid["stderr"])
        self.assertEqual(valid["stderr"], b"")
        self.assertTrue(valid["stdout"].startswith(
            (fx.PROTOCOL + " response ").encode()))
        self.assert_rejected(self.invoke(request, argv=["--bogus"]))
        lines = request.splitlines()

        def edit_header(name, value):
            pattern = re.compile(rf"(?<!\S){re.escape(name)}=\S+")
            changed, count = pattern.subn(f"{name}={value}", lines[0], count=1)
            self.assertEqual(count, 1)
            return changed

        def edit_descriptor(key, position, value):
            body = list(lines)
            for index, line in enumerate(body):
                parts = line.split()
                if len(parts) == 6 and parts[0] == key:
                    parts[position] = str(value)
                    body[index] = " ".join(parts)
                    return body
            self.fail(f"no descriptor line for {key}")

        def drop_line(prefix):
            return [line for line in lines if not line.startswith(prefix)]

        variants = {
            "wide-d": [edit_header("d", 4294967296)] + lines[1:],
            "wide-l": [edit_header("l", 4294967296)] + lines[1:],
            "wide-i": [edit_header("i", 4294967296)] + lines[1:],
            "wide-r": [edit_header("r", 4294967296)] + lines[1:],
            "wide-h": [edit_header("h", 4294967296)] + lines[1:],
            "zero-steps": [edit_header("steps", 0)] + lines[1:],
            "wide-steps": [edit_header("steps", 64)] + lines[1:],
            "wrong-source-layer": [edit_header("source", 21)] + lines[1:],
            "wrong-consumer-layer": [edit_header("consumer", 25)] + lines[1:],
            "bad-trace": [edit_header("trace", 2)] + lines[1:],
            "unknown-head": [lines[0] + " extra=1"] + lines[1:],
            "dtype": edit_descriptor("c_wqb_weight", 1, "bf16"),
            "wide-offset": edit_descriptor("c_wqb_weight", 4, 1 << 64),
            "short-length": edit_descriptor("c_wqa_weight", 5, -1),
            "outside-offset": edit_descriptor("c_wqa_weight", 4, 1 << 20),
            "wrong-name": edit_descriptor(
                "c_wqb_weight", 2, "layers.3.attn.indexer.wq_b.weight"),
            "wrong-index": edit_descriptor("c_wqb_weight", 3, 9),
            "missing-consumer-descriptor": drop_line("c_wproj "),
            "missing-input": drop_line("input consumer 2 "),
            "swapped-input": [
                line.replace("input source 0 ", "input consumer 0 ", 1)
                if line.startswith("input source 0 ") else line
                for line in lines],
        }
        duplicate = list(lines)
        duplicate.insert(33 + 2, lines[33 + 2])
        variants["duplicate-input"] = duplicate
        noncontiguous = [line.replace("input source 2 ", "input source 9 ", 1)
                         if line.startswith("input source 2 ") else line
                         for line in lines]
        variants["noncontiguous-input"] = noncontiguous
        extra = list(lines)
        extra.insert(17 + 16, "extra bf16 layers.24.attn.extra.weight 0 0 2")
        variants["extra-descriptor"] = extra
        diagnostics = {
            "wide-d": "test=1 fixes", "wide-l": "test=1 fixes",
            "wide-i": "test=1 fixes", "wide-r": "test=1 fixes",
            "wide-h": "test=1 fixes", "zero-steps": "steps must be",
            "wide-steps": "steps must be",
            "wrong-source-layer": "source must be the fixed layer.20",
            "wrong-consumer-layer": "consumer must be the fixed layer.24",
            "bad-trace": "trace must be exactly 0 or 1",
            "unknown-head": "head must specify exactly",
            "dtype": "c_wqb_weight dtype breaks",
            "wide-offset": "offset", "short-length": "malformed length",
            "outside-offset": "descriptor leaves its file",
            "wrong-name": "c_wqb_weight tensor name breaks",
            "wrong-index": "c_wqb_weight file index breaks",
            "missing-consumer-descriptor": "input lines must follow",
            "missing-input": "input lines must alternate",
            "swapped-input": "input lines must alternate",
            "duplicate-input": "input lines must alternate",
            "noncontiguous-input": "input lines must alternate",
            "extra-descriptor": "unknown request line",
        }
        self.assertEqual(set(diagnostics), set(variants))
        for label, body in variants.items():
            with self.subTest(label=label):
                completed = self.invoke("\n".join(body) + "\n")
                self.assert_rejected(completed)
                self.assertIn(diagnostics[label], completed["stderr"].decode())

    def test_contract_executor_faults_preserve_raw_streams(self):
        faults = {
            "exit": "#!/bin/sh\nprintf 'partial'; exit 3\n",
            "crash": "#!/bin/sh\nkill -SEGV $$\n",
            "garbage": "#!/bin/sh\nprintf 'garbage\\n'\n",
            "empty": "#!/bin/sh\nexit 0\n",
            "partial": (f"#!/bin/sh\nprintf '{fx.PROTOCOL} response op=run "
                        f"source=20 consumer=24'\n"),
        }
        for label, body in faults.items():
            path = self.root / label
            path.write_text(body)
            path.chmod(0o755)
            with self.subTest(label=label):
                failure = self.failure(
                    {"executor", "protocol", "io", "mismatch"},
                    self.run_tool, executables=[path])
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
                self.assertEqual(process_record["stdout_bytes"], stdout.hex())
                self.assertEqual(process_record["stderr_bytes"], stderr.hex())
                self.assertEqual(_sha(bytes.fromhex(
                    process_record["stdout_bytes"])), _sha(stdout))
                self.assertEqual(_sha(bytes.fromhex(
                    process_record["stderr_bytes"])), _sha(stderr))
                self.assertEqual(process_record["failure"], reason)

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
        failure = self.failure({"executor", "io"}, self.run_tool,
                               executables=[nonexec])
        self.assertEqual(failure.report["processes"][-1]["status"], "launch")
        self.assertIsNone(failure.report["processes"][-1]["returncode"])

        self.failure({"io", "argument"}, self.run_tool, executables=[])
        failure = self.failure({"io", "argument"}, self.run_tool,
                               executables=[self.root / "missing-executor"])
        self.assertEqual(failure.report.get("processes", []), [])

        existing = self.root / "existing-artifacts"
        existing.mkdir()
        result = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, artifacts=str(existing),
            source=[list(row) for row in self.source],
            consumer=[list(row) for row in self.consumer],
            executor_env=ENVS)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["code"], "argument")
        inside = self.checkpoint / "inside-artifacts"
        result = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=fx.STEPS, stage="worktree", shape=list(fx.SHAPE),
            test_shape=True, artifacts=str(inside),
            source=[list(row) for row in self.source],
            consumer=[list(row) for row in self.consumer],
            executor_env=ENVS)
        self.assertFalse(result["accepted"])
        self.assertIn(result["code"], {"argument", "io"})
        self.assertFalse(inside.exists())

    # ------------------------------------------------------------- harness
    def test_harness_fresh_source_only_and_preload_rejected(self):
        result = self.tool_call("import_only")
        self.assertIn("tools.ckpt_reindex_indexer", result["modules"])
        for module in ("ref.reindex_indexer", "ref.candidate_indexer",
                       "ref.ratio1_index_k", "ref.fp8_linear"):
            self.assertIn(module, result["modules"])
        failure = self.failure({None, "identity"}, self.tool_call,
                               "preloaded_ref")
        self.assertIn("ref.reindex_indexer", failure.detail)
        failure = self.failure({None, "identity"}, self.tool_call,
                               "preloaded_source_ref")
        self.assertTrue(failure.detail)
        failure = self.failure({None}, self.tool_call, "preloaded_self")
        self.assertIn("loaded before", failure.detail)
        failure = self.failure({"identity"}, self.tool_call,
                               "self_loader_drift")
        self.assertIn("identity", failure.detail.lower())
        modules = self.tool_call("module_identities")["modules"]
        for identity in modules.values():
            self.assertEqual(identity.get("loader"), "source-only")
            self.assertFalse(identity.get("preloaded_before_import", True))

    def test_harness_suite_case_summary_and_unmatched(self):
        suite = gather(argparse.Namespace(case=["test_composition_main"]))
        self.assertIsNotNone(suite)
        self.assertGreater(suite.countTestCases(), 0)
        suite = gather(argparse.Namespace(
            case=["test_composition_main", "__definitely_absent__"]))
        self.assertIsNone(suite)

        class FakeTest:
            def __init__(self, identity):
                self.identity = identity

            def id(self):
                return self.identity

        passed = types.SimpleNamespace(
            failures=[], errors=[], skipped=[], subtest_status={},
            records=[("test_a", 0.25)])
        summary = fx.summarize(MARKER, passed, SCRIPT, TOOL, EXEC_SOURCE, [])
        self.assertEqual(summary["marker"], MARKER)
        self.assertEqual(summary["cases"], 1)
        self.assertEqual(summary["passed"], 1)
        self.assertTrue(summary["success"])
        self.assertEqual(summary["tests"][0]["status"], "pass")
        self.assertIn("tool", summary["sources"])
        fake = types.SimpleNamespace(
            failures=[(FakeTest("test_b"), "")],
            errors=[(FakeTest("test_c"), "")],
            skipped=[(FakeTest("test_d"), "")],
            subtest_status={"test_e": "fail"},
            records=[("test_b", 0.1), ("test_c", 0.1), ("test_d", 0.1),
                     ("test_e", 0.1)])
        summary = fx.summarize(MARKER, fake, SCRIPT, TOOL, EXEC_SOURCE, [])
        self.assertFalse(summary["success"])
        self.assertEqual(summary["failures"], 1)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["skipped"], 1)
        statuses = {item["id"]: item["status"] for item in summary["tests"]}
        self.assertEqual(statuses["test_b"], "fail")
        self.assertEqual(statuses["test_c"], "error")
        self.assertEqual(statuses["test_d"], "skip")
        self.assertEqual(statuses["test_e"], "fail")

        # The CLI itself must return non-zero for an unmatched filter.
        completed = fx.process(
            [sys.executable, str(SCRIPT), "--exe", str(EXES[0]),
             "--case", "__absent__"], payload=None, timeout=120)
        self.assertEqual(completed["returncode"], 2)
        self.assertIn(f"{MARKER} 0".encode(), completed["stdout"])

    def test_harness_no_skip_no_tool_import_and_asan_scope(self):
        tree = ast.parse(SCRIPT.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "skip":
                raise AssertionError("test file must not skip")
            if isinstance(node, ast.Name) and node.id == "skipTest":
                raise AssertionError("test file must not skip")
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(
                        alias.name, "tools.ckpt_reindex_indexer")
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(
                    node.module, "tools.ckpt_reindex_indexer")

        self.assertNotIn("LD_PRELOAD", os.environ)
        report = self.shared_report()
        asan = {str(path) for path in ASAN_EXES}
        for record in report["executors"]:
            for mode in record["modes"]:
                environment = mode["process"].get("environment", {})
                if record["path"] in asan:
                    self.assertEqual(environment.get("LD_PRELOAD"),
                                     str(ASAN_PRELOAD))
                    self.assertIn("ASAN_OPTIONS", environment)
                else:
                    self.assertNotIn("LD_PRELOAD", environment)


ALL_TESTS = (ReindexCheckpointTests,)
SUITES = {
    "all": None,
    "binding": ("test_binding_",),
    "composition": ("test_composition_",),
    "contract": ("test_contract_",),
    "harness": ("test_harness_",),
}


def gather(arguments):
    loader = unittest.TestLoader()
    tests = list(loader.loadTestsFromTestCase(ReindexCheckpointTests))
    suite_name = getattr(arguments, "suite", "all")
    prefixes = SUITES.get(suite_name, None)
    if prefixes is not None:
        tests = [test for test in tests
                 if test.id().split(".")[-1].startswith(prefixes)]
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
        description="P0056 layer.20 -> layer.24 Reindex checkpoint parity")
    parser.add_argument("--exe", action="append", required=True, type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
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
        summary = fx.summarize(MARKER, result, SCRIPT, TOOL, EXEC_SOURCE,
                               EXES, ARTIFACTS)
        print(f"{SUMMARY_MARKER} " + json.dumps(summary), flush=True)
        print(json.dumps(summary), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
