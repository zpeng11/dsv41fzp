#!/usr/bin/env python3
"""P0054 layer.2 Full -> layer.3 Reuse checkpoint binding and handoff gates.

The synthetic checkpoint carries the twenty-one fixed ``layers.2.attn`` tensors
plus the thirteen ``layers.3.attn`` projection, norm and sink tensors in real
safetensors shards.  Raw offsets, dtype, shape, payload bytes and both wo_a
conversions are checked from independently built fixture bytes, never from the
tool's own ``expected_layout``.

One fresh reference composition is shared by ordinary, trace and every supplied
executor.  The test instruments the publish/reuse seam to prove that layer.3
consumes the exact object published by layer.2 and its committed main prefix,
uses its own controlled input sequence and continues its own local window.
``compare_steps`` permits NaN-class differences only for the two hidden outputs.

Only this file and ``reuse_compressed_attention_ckpt_fixture.py`` are new.

Run after ``df_reuse_compressed_attention_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_reuse_compressed_attention.py --exe <exe>
    python3 tests/tools/test_ckpt_reuse_compressed_attention.py \
        --exe <debug> --exe <release> --exe <asan> \
        --asan-exe <asan> --asan-preload <libasan.so> --artifacts <newdir>
"""

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import reuse_compressed_attention_ckpt_fixture as fixture  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_reuse_compressed_attention.py"
SCRIPT = Path(__file__).resolve()
PLAN = "P0054"
SHAPE = fixture.SHAPE
ALT_SHAPE = fixture.ALT_SHAPE
MODEL_SHAPE = fixture.MODEL_SHAPE
LAYER2, LAYER3 = fixture.LAYER2, fixture.LAYER3
TENSOR_ORDER = fixture.TENSOR_ORDER
LAYER3_ORDER = fixture.LAYER3_ORDER
EXES, ENVS, ARTIFACTS = [], {}, None
SERIAL = 0
STEPS = 5
WINDOW = 128
PROTOCOL_FALLBACK = "p0054-reuse-compressed-attention-ckpt-v1"
MARKER = "P0054_REUSE_COMPRESSED_ATTENTION_CKPT_CASES"
META_FIELDS = ("position", "next", "completed", "rows",
               "sel_position", "sel_visible")
HIDDEN_FLOAT_FIELDS = ("hidden_bf16", "reuse_hidden_bf16")
NONHIDDEN_FLOAT_FIELDS = (
    "current_kv_bf16", "swa_bf16", "reuse_swa_bf16",
    "reuse_next_swa_bf16", "reuse_current_kv_bf16",
    "reuse_rotated_q_bf16", "reuse_candidates_bf16",
    "reuse_attention_bf16", "reuse_inverse_bf16", "full_latent",
)

DRIVER = r'''
import copy
import dataclasses
import hashlib
import importlib
import inspect
import json
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, @ROOT@)
request = json.load(sys.stdin)
action = request["action"]
shape = tuple(request.get("shape", (32, 32, 2, 64, 2, 32, 2, 64)))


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
    return value


def forbidden(*_args, **_kwargs):
    raise AssertionError("accepted legacy entry was used")


try:
    if action == "preload":
        import ref.reuse_compressed_attention  # noqa: F401
        from tools import ckpt_reuse_compressed_attention as loaded  # noqa: F401
        result = {"incorrectly_accepted": True}
    elif action == "preload_helper":
        module_name = request["module"]
        sys.modules[module_name] = types.ModuleType(module_name)
        from tools import ckpt_reuse_compressed_attention as loaded  # noqa: F401
        result = {"incorrectly_accepted": True}
    elif action == "fresh_load":
        from tools import ckpt_reuse_compressed_attention as t
        result = {"loaded": True, "has_binding": hasattr(t, "_binding"),
                  "has_protocol": hasattr(t, "_protocol")}
    else:
        from tools import ckpt_reuse_compressed_attention as t

        binding_module = getattr(t, "_binding", t)
        protocol_module = getattr(t, "_protocol", t)
        base_module = (getattr(t, "base", None)
                       or getattr(binding_module, "base", None))
        error_type = getattr(t, "ConsumptionError",
                             getattr(protocol_module, "ConsumptionError", None))

        def resolve(*names):
            for name in names:
                for module in (t, binding_module, protocol_module):
                    value = getattr(module, name, None)
                    if value is not None:
                        return value
            raise AttributeError("tool exposes none of " + ", ".join(names))

        def parse_response(text, steps, trace):
            function = protocol_module.parse_response
            names = list(inspect.signature(function).parameters)
            keyword = {}
            if "binding" in names:
                keyword["binding"] = None
            if "test_shape" in names:
                keyword["test_shape"] = True
            keyword["steps"] = steps
            keyword["trace"] = trace
            if "shape" in names:
                keyword["shape"] = shape
            if "model_shape" in names:
                keyword["model_shape"] = shape
            return function(text, **keyword)

        if action == "layout":
            if hasattr(t, "_initial_state_report"):
                state = t._initial_state_report(shape)
            else:
                state = resolve("initial_state")(shape)
            source = t.previous.expected_layout(shape)
            merged = dict(source)
            merged.update(binding_module.layer3_layout(shape))
            result = {"layout": merged,
                      "modules": resolve("_modules")(),
                      "initial_state": encode(state)}
        elif action == "binding":
            binding = resolve("load_bindings")(request["checkpoint"],
                                               request["reference"], shape)
            result = {"binding": resolve("_binding_report", "binding_report")(
                binding)}
        elif action == "module_drift":
            module = getattr(t, "previous")
            module.__spec__ = None
            resolve("_modules")()
        elif action == "helper_drift":
            module = sys.modules[request["module"]]
            kind = request["kind"]
            if kind == "object":
                sys.modules[request["module"]] = None
            elif kind == "loader":
                module.__spec__.loader = None
            elif kind == "origin":
                module.__spec__.origin = "/tmp/wrong-helper.py"
            else:
                module.__file__ = "/tmp/wrong-helper.py"
            resolve("_modules")()
        elif action == "protocol":
            results = []
            for text, trace, steps in request["responses"]:
                try:
                    parse_response(text, steps, trace)
                except Exception as error:  # noqa: BLE001
                    results.append(getattr(error, "code", type(error).__name__))
                else:
                    results.append("accepted")
            result = {"results": results}
        elif action == "compare_tamper":
            parsed = parse_response(request["response"], request["steps"], 1)
            changed = copy.deepcopy(parsed)
            value = changed[request["step"]][request["field"]][0]
            if request["field_kind"] == "nan":
                replacement = (0x3F80 if (value & 0x7FFF) > 0x7F80
                               else 0x7FC1)
            else:
                replacement = value ^ 1
            changed[request["step"]][request["field"]] = (
                replacement, *changed[request["step"]][request["field"]][1:])
            resolve("compare_steps")(changed, parsed, 1, shape)
            result = {"accepted": True, "field": request["field"]}
        elif action == "compare_field":
            position = int(request.get("position", 1))
            base = {name: tuple(values)
                    for name, values in request["values"].items()}
            base.update(position=position, next=position + 1,
                        completed=position % 2, rows=(position + 1) // 2,
                        sel_position=position,
                        sel_visible=(position + 1) // 2)
            expected, actual = copy.deepcopy(base), copy.deepcopy(base)
            expected[request["field"]] = tuple(request["expected"])
            actual[request["field"]] = tuple(request["actual"])
            try:
                resolve("compare_steps")([actual], [expected], 1, shape)
            except Exception as error:  # noqa: BLE001
                result = {"accepted": False,
                          "code": getattr(error, "code", None),
                          "detail": str(error)}
            else:
                result = {"accepted": True, "field": request["field"]}
        elif action == "execute":
            execute = getattr(t, "previous")._execute_cli
            execute(request["exe"], [], "negative-executor")
        elif action == "dirty_gate":
            base_module._check_clean(request["require_clean"],
                                     {"git": {"dirty": request["dirty"]}},
                                     "probe")
            result = {"accepted": True}
        elif action == "report_target":
            result = {"target": str(base_module._validate_report_target(
                request["checkpoint"], request["target"]))}
        elif action == "run":
            calls = {"oracle": 0, "publish": 0, "reuse": 0}
            captured = {"published": [], "reused": [], "oracle_records": [],
                        "publish_state_ids": [], "reuse_output_ids": [],
                        "phases": []}

            def find_module(*names):
                for name in names:
                    value = getattr(t, name, None)
                    if value is not None and hasattr(value, "_evaluate"):
                        return value
                reference = getattr(t, "_reference", None) or \
                    getattr(t, "reference", None)
                if reference is not None:
                    for name in names:
                        value = getattr(reference, name, None)
                        if value is not None and hasattr(value, "_evaluate"):
                            return value
                return None

            publish_module = find_module("ref_publish", "publish_impl")
            reuse_module = find_module("ref_reuse", "reuse_impl")
            if publish_module is None or reuse_module is None:
                raise AssertionError("tool exposes no reference seam modules")
            publish_evaluate = publish_module._evaluate
            reuse_evaluate = reuse_module._evaluate

            def publish_wrapper(*args, **kwargs):
                calls["publish"] += 1
                position = args[1] if len(args) > 1 else kwargs.get("position")
                state = args[2] if len(args) > 2 else kwargs.get("state")
                captured["publish_state_ids"].append(id(state))
                output = publish_evaluate(*args, **kwargs)
                published = output.output if hasattr(output, "output") and \
                    not hasattr(output, "selection") else output
                selection = published.selection
                next_state = published.output.state
                visible = selection.visible_rows
                captured["published"].append({
                    "position": position,
                    "selection_id": id(selection),
                    "selection_position": selection.position,
                    "visible": visible,
                    "selected": tuple(selection.selected),
                    "main_prefix": tuple(next_state.main_packed[
                        :visible * shape[3] // 2]),
                    "scale_prefix": tuple(next_state.main_scales[
                        :visible * shape[3] // 16]),
                    "next_state_id": id(next_state),
                    "input": tuple(args[0]),
                    "hidden": tuple(published.output.hidden_bf16),
                })
                return output

            local_rows = ()

            def reuse_wrapper(*args, **kwargs):
                global local_rows
                calls["reuse"] += 1
                position = args[1] if len(args) > 1 else kwargs.get("position")
                history = args[2] if len(args) > 2 else kwargs.get("history")
                selection = args[3] if len(args) > 3 else kwargs.get("selection")
                source = captured["published"][-1]
                limit = (128 - 1) * shape[3]
                captured["reused"].append({
                    "position": position,
                    "selection_is_published":
                        id(selection) == source["selection_id"],
                    "selection_position": selection.position,
                    "visible": selection.visible_rows,
                    "selected": tuple(selection.selected),
                    "main_prefix_ok":
                        tuple(history.main_packed) == source["main_prefix"],
                    "scale_prefix_ok":
                        tuple(history.main_scales) == source["scale_prefix"],
                    "window_ok": tuple(history.swa_bf16) == tuple(
                        local_rows[-limit:] if limit else ()),
                    "input_equals_source_hidden":
                        tuple(args[0]) == source["hidden"],
                    "input": tuple(args[0]),
                })
                output = reuse_evaluate(*args, **kwargs)
                result = getattr(output, "output", output)
                captured["reuse_output_ids"].append(id(result))
                current = tuple(result.current_kv_bf16)
                local_rows = (local_rows + current)[-limit:]
                return output

            publish_module._evaluate = publish_wrapper
            reuse_module._evaluate = reuse_wrapper
            captured["guards"] = []
            runtime_module = getattr(t, "ref_runtime", None)
            if runtime_module is not None:
                for field in ("_evaluate", "compressed_attention_step",
                              "trace_compressed_attention_step"):
                    if hasattr(runtime_module, field):
                        setattr(runtime_module, field, forbidden)
                        captured["guards"].append("runtime." + field)
            full_module = getattr(getattr(t, "previous", None),
                                  "ref_compressed_attention", None)
            if full_module is None:
                raise AssertionError("previous exposes no old Full module")
            for field in ("compressed_attention", "trace_compressed_attention",
                          "_evaluate"):
                if not hasattr(full_module, field):
                    raise AssertionError("old Full seam is missing: " + field)
                setattr(full_module, field, forbidden)
                captured["guards"].append("full." + field)
            captured["preserved"] = [field for field in
                                     ("_select_slots", "_prepare")
                                     if hasattr(full_module, field)]

            steps_name = None
            for name in ("oracle_steps", "reference_steps"):
                if hasattr(t, name):
                    steps_name = name
                    break
            if steps_name is None:
                raise AssertionError("tool does not expose oracle/reference steps")
            steps_function = getattr(t, steps_name)

            def counted_steps(*args, **kwargs):
                calls["oracle"] += 1
                records = steps_function(*args, **kwargs)
                captured["oracle_records"] = records
                return records

            setattr(t, steps_name, counted_steps)

            sequence_records = []
            write_sequence = resolve("write_sequence")

            def capture_sequence(*args, **kwargs):
                record = write_sequence(*args, **kwargs)
                sequence_records.append(record)
                return record

            t.write_sequence = capture_sequence
            binding_module.write_sequence = capture_sequence

            def record_paths(value):
                if isinstance(value, dict):
                    for item in value.values():
                        yield from record_paths(item)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        yield from record_paths(item)
                elif isinstance(value, str) and value.endswith(".bin"):
                    yield Path(value)

            fault = request.get("fault")
            injected = {"done": False}
            captured["fault_injected"] = None

            def progress(phase, detail=None, **kwargs):
                captured["phases"].append(phase)
                if (not fault or injected["done"]
                        or phase not in ("conversion_done", "convert_done")):
                    return
                if fault == "identity":
                    getattr(t, "previous").__spec__ = None
                elif fault == "payload":
                    path = Path(request["mutate_path"])
                    with path.open("r+b") as stream:
                        stream.seek(int(request["mutate_offset"]))
                        value = stream.read(1)
                        stream.seek(int(request["mutate_offset"]))
                        stream.write(bytes([value[0] ^ 1]))
                elif fault in ("sequence", "artifact"):
                    for path in record_paths(sequence_records):
                        data = bytearray(path.read_bytes())
                        data[-1] ^= 1
                        path.write_bytes(data)
                elif fault in ("sequence_short", "short_read"):
                    for path in record_paths(sequence_records):
                        path.write_bytes(path.read_bytes()[:-1])
                elif fault == "converted":
                    roots = {path.parent for path in record_paths(sequence_records)}
                    if not roots:
                        raise AssertionError("no working directory found")
                    changed = False
                    for root in roots:
                        for path in sorted(root.glob("*.bf16")):
                            data = bytearray(path.read_bytes())
                            data[-1] ^= 1
                            path.write_bytes(data)
                            changed = True
                    if not changed:
                        raise AssertionError("no converted payload found")
                elif fault == "source":
                    Path(request["extra_source"]).write_text(
                        "changed source identity\n")
                elif fault == "binary":
                    with open(request["exes"][0], "ab") as stream:
                        stream.write(b"identity-drift")
                else:
                    return
                injected["done"] = True
                captured["fault_injected"] = fault

            keywords = {}
            if "tokens" in request:
                keywords["input_tokens"] = tuple(
                    tuple(tuple(token) for token in sequence)
                    for sequence in request["tokens"])
            try:
                report = t.run(request["checkpoint"], request["exes"],
                               request["reference"], steps=request.get("steps", 5),
                               stage=request.get("stage", "worktree"),
                               shape=shape,
                               test_shape=request.get("test_shape", True),
                               executor_env=request.get("envs"),
                               executor_sources=request.get("executor_sources"),
                               progress=progress, **keywords)
            except Exception as error:  # noqa: BLE001
                error.test_captured = captured
                error.test_calls = calls
                raise
            result = {"report": report, "captured": captured, "calls": calls}
        else:
            raise AssertionError("unknown action " + action)
    print(json.dumps({"ok": True, "result": encode(result)}))
except Exception as error:  # noqa: BLE001
    print(json.dumps({"ok": False, "error_type": type(error).__name__,
                      "code": getattr(error, "code", None),
                      "detail": str(error),
                      "captured": encode(getattr(error, "test_captured", None)),
                      "calls": encode(getattr(error, "test_calls", None)),
                      "report": encode(getattr(error, "report", None))}))
    sys.exit(2)
'''.replace("@ROOT@", repr(str(ROOT)))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def process(argv, *, payload=None, cwd="/tmp"):
    global SERIAL
    SERIAL += 1
    started = time.time_ns()
    raw = None if payload is None else json.dumps(payload).encode()
    timed_out = False
    try:
        completed = subprocess.run(
            [str(item) for item in argv], input=raw, capture_output=True,
            cwd=cwd, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
            timeout=600)
    except subprocess.TimeoutExpired as error:
        timed_out = True
        completed = subprocess.CompletedProcess(
            argv, -1, error.stdout or b"", error.stderr or b"")
    if ARTIFACTS is not None:
        prefix = ARTIFACTS / f"{SERIAL:04d}"
        prefix.with_suffix(".stdout").write_bytes(completed.stdout)
        prefix.with_suffix(".stderr").write_bytes(completed.stderr)
        if raw is not None:
            prefix.with_suffix(".request").write_bytes(raw)
        prefix.with_suffix(".json").write_text(json.dumps({
            "argv": [str(item) for item in argv], "cwd": str(cwd),
            "start_ns": started, "end_ns": time.time_ns(),
            "returncode": completed.returncode, "timed_out": timed_out,
            "stdout_sha256": sha(completed.stdout),
            "stderr_sha256": sha(completed.stderr),
            "request_sha256": None if raw is None else sha(raw),
            "environment": {"PYTHONDONTWRITEBYTECODE": "1"}}, indent=2) + "\n")
    if timed_out:
        raise TimeoutError("synthetic subprocess exceeded 600 seconds")
    return completed


def probe(action, **request):
    return process([sys.executable, "-c", DRIVER],
                   payload={"action": action, **request})


def process_text(record):
    if isinstance(record.get("stdout"), str):
        return record["stdout"]
    return bytes.fromhex(record.get("stdout_hex", "")).decode()


def process_stderr(record):
    if isinstance(record.get("stderr"), str):
        return record["stderr"]
    return bytes.fromhex(record.get("stderr_hex", "")).decode()


def _field(value, count):
    if isinstance(value, (list, tuple)):
        return tuple(int(item, 16) if isinstance(item, str) else int(item)
                     for item in value)
    tokens = str(value).split()
    if len(tokens) == count:
        return tuple(int(token, 16) for token in tokens)
    text = "".join(tokens)
    if not count or len(text) % count:
        raise AssertionError("field is not a whole number of values")
    width = len(text) // count
    return tuple(int(text[index:index + width], 16)
                 for index in range(0, len(text), width))


def _exit_code(result):
    return 0 if result.wasSuccessful() and not result.skipped else 1


class ReuseCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="p0054-reuse-checkpoint-")
        cls.root = Path(cls.temp.name)
        cls.checkpoint, cls.reference, cls.truth = fixture.build_checkpoint(
            cls.root / "valid")
        cls.valid = None
        cls.shared_process = None
        cls.shared_failure = None

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def request(self, action, **kwargs):
        payload = {"action": action, "checkpoint": str(self.checkpoint),
                   "reference": str(self.reference), "shape": list(SHAPE)}
        payload.update(kwargs)
        return probe(**payload)

    def success(self, completed):
        self.assertEqual(completed.returncode, 0,
                         completed.stderr.decode() + completed.stdout.decode())
        self.assertEqual(completed.stderr, b"")
        result = json.loads(completed.stdout)
        self.assertTrue(result["ok"], result)
        return result["result"]

    def failure(self, completed, codes=None):
        self.assertNotEqual(completed.returncode, 0, completed.stdout.decode())
        value = json.loads(completed.stdout)
        self.assertFalse(value["ok"])
        if codes is not None:
            self.assertIn(value["code"], codes, value)
        return value

    def shared(self):
        cls = type(self)
        if cls.shared_failure is not None:
            raise AssertionError(cls.shared_failure)
        if cls.valid is None:
            tokens = fixture.sequence_pair(STEPS)
            completed = self.request(
                "run", exes=EXES, envs=ENVS, steps=STEPS,
                stage="worktree", test_shape=True, tokens=tokens)
            cls.shared_process = completed
            try:
                value = json.loads(completed.stdout)
            except (TypeError, ValueError):
                value = None
            if completed.returncode != 0 or not value or not value.get("ok"):
                cls.shared_failure = value or {
                    "returncode": completed.returncode,
                    "stdout": completed.stdout.decode(errors="replace"),
                    "stderr": completed.stderr.decode(errors="replace"),
                }
                raise AssertionError(cls.shared_failure)
            try:
                cls.valid = self.success(completed)
            except AssertionError as error:
                cls.shared_failure = {
                    "returncode": completed.returncode,
                    "stdout": completed.stdout.decode(errors="replace"),
                    "stderr": completed.stderr.decode(errors="replace"),
                    "assertion": str(error),
                }
                raise
        return cls.valid

    def sequence_shared(self):
        """The explicit two-sequence case uses the same cached composition."""
        return self.shared()

    # ------------------------------------------------------------- binding
    def test_exact_layer2_and_layer3_binding_raw_offsets(self):
        report = self.shared()["report"]
        records = fixture.binding_records(report)
        self.assertEqual(set(records), set(TENSOR_ORDER))
        self.assertEqual(len(records), 34)
        self.assertEqual(len(report["binding_layers"]["layer2"]), 21)
        self.assertEqual(len(report["binding_layers"]["layer3"]), 13)
        for name in TENSOR_ORDER:
            entry = self.truth[name]
            record = records[name]
            path, offset, length, dtype, shape = fixture.raw_offsets(
                self.checkpoint, name)
            self.assertEqual(record["name"], name)
            self.assertEqual(record["layer"],
                             3 if name.startswith("layers.3.") else 2, name)
            self.assertEqual(record["path"], path, name)
            self.assertEqual(record["offset"], offset, name)
            self.assertEqual(record["length"], length, name)
            self.assertEqual(record["dtype"], dtype, name)
            self.assertEqual(tuple(record["shape"]), shape, name)
            self.assertEqual(record["payload"]["sha256"],
                             sha(entry["payload"]), name)
            self.assertEqual(record["reads"][0]["sha256"],
                             sha(entry["payload"]), name)
            if dtype == "BF16":
                self.assertEqual(record["widening"]["fp32_sha256"],
                                 fixture.widened_sha(entry["payload"]), name)
                self.assertTrue(record["widening"]["pass"], name)
                self.assertEqual(offset % 2, 0, name)
        for name in LAYER3_ORDER:
            self.assertNotIn(".compressor.", name)
            self.assertNotIn(".indexer.", name)
            self.assertTrue(name.startswith("layers.3.attn."))
            self.assertIn(name, records)
        for name, _, _, _ in fixture.layer3_decoys(SHAPE):
            if name not in LAYER3_ORDER:
                self.assertNotIn(name, records)

    def test_layout_is_independent_and_declares_exact_bytes(self):
        independent = fixture.layout(SHAPE)
        declared = self.success(self.request("layout", shape=list(SHAPE)))["layout"]
        self.assertEqual(set(declared), set(TENSOR_ORDER))
        self.assertEqual(len(declared), 34)
        for name in TENSOR_ORDER:
            runtime, shape, storage, nbytes = independent[name]
            got = declared[name]
            self.assertEqual(tuple(got[1]), shape, name)
            self.assertEqual(got[2], storage, name)
            self.assertEqual(got[3], nbytes, name)
            self.assertEqual(len(self.truth[name]["payload"]), nbytes, name)
        for shape8 in (ALT_SHAPE, MODEL_SHAPE):
            local = fixture.layout(shape8)
            declared = self.success(
                self.request("layout", shape=list(shape8)))["layout"]
            for name in TENSOR_ORDER:
                self.assertEqual(tuple(declared[name][1]), local[name][1], name)
                self.assertEqual(declared[name][2], local[name][2], name)
                self.assertEqual(declared[name][3], local[name][3], name)
        self.assertEqual(fixture.layout(MODEL_SHAPE)[
            fixture.NAMES[LAYER3]["wo_a.weight"]][3], 8192 * 4096)

    def test_both_wo_a_conversions_cover_the_full_payload(self):
        report = self.shared()["report"]
        conversions = fixture.conversion_records(report)
        self.assertEqual(set(conversions), {LAYER2, LAYER3})
        artifacts = []
        for layer in (LAYER2, LAYER3):
            record = conversions[layer]
            expected = fixture.convert_wo_a_bytes(self.truth, layer, SHAPE)
            weight = fixture.NAMES[layer]["wo_a.weight"]
            scale = fixture.NAMES[layer]["wo_a.scale"]
            raw = record.get("raw", {}).get("woa", record.get("raw", {}))
            self.assertEqual(raw["weight"]["name"], weight, layer)
            self.assertEqual(raw["scale"]["name"], scale, layer)
            for side, name in (("weight", weight), ("scale", scale)):
                path, offset, length, _, _ = fixture.raw_offsets(
                    self.checkpoint, name)
                self.assertEqual(raw[side]["path"], path)
                self.assertEqual(raw[side]["offset"], offset)
                self.assertEqual(raw[side]["length"], length)
                self.assertEqual(raw[side]["payload_sha256"],
                                 sha(self.truth[name]["payload"]))
            self.assertEqual(record["converted"]["sha256"], sha(expected))
            self.assertEqual(record["converted"]["bytes"], len(expected))
            self.assertEqual(record["converted"]["widened_sha256"],
                             fixture.widened_sha(expected))
            verification = record["verification"]
            self.assertEqual(verification["layer"], layer)
            self.assertEqual(verification["elements"], len(expected) // 2)
            self.assertTrue(verification["pass"])
            self.assertEqual(verification["sha256"], sha(expected))
            artifacts.append(record["converted"]["sha256"])
        self.assertNotEqual(artifacts[0], artifacts[1],
                            "both layers must convert their own raw wo_a")

    def test_missing_dtype_shape_offset_truncation_and_layer3_decoys(self):
        wqa3 = fixture.NAMES[LAYER3]["wq_a.weight"]
        wkv3 = fixture.NAMES[LAYER3]["wkv.weight"]
        woa3 = fixture.NAMES[LAYER3]["wo_a.scale"]
        qnorm3 = fixture.NAMES[LAYER3]["q_norm.weight"]
        wqb3 = fixture.NAMES[LAYER3]["wq_b.weight"]

        def drop_layer3(entries):
            entries.pop(fixture.NAMES[LAYER3]["wkv.scale"])
            return entries

        def dtype_qnorm(entries):
            entries[qnorm3]["dtype"] = "F16"
            return entries

        def transpose_wqb(entries):
            rows, columns = entries[wqb3]["shape"]
            entries[wqb3]["shape"] = (columns, rows)
            return entries

        def offset_layer3(entries):
            entries[wqa3]["header_offsets"] = (1, 3)
            return entries

        def layer3_as_compressor(entries):
            entries["layers.3.attn.compressor.wkv.weight"] = entries.pop(wkv3)
            return entries

        def layer3_wrong_suffix(entries):
            entries[fixture.NAMES[LAYER3]["wq_b.weight"] + ".bak"] = \
                entries.pop(fixture.NAMES[LAYER3]["wq_b.weight"])
            return entries

        cases = (
            ("missing-layer3", dict(layer3_mutate=drop_layer3), None),
            ("offset-layer3", dict(layer3_mutate=offset_layer3), None),
            ("wrong-suffix", dict(layer3_mutate=layer3_wrong_suffix), None),
            ("truncated-layer3", dict(), woa3),
        )
        for label, options, truncate in cases:
            with self.subTest(label=label):
                checkpoint, reference, _ = fixture.build_checkpoint(
                    self.root / ("bad-" + label), truncate_name=truncate,
                    **options)
                self.failure(probe("binding", checkpoint=str(checkpoint),
                                   reference=str(reference),
                                   shape=list(SHAPE)))
        for label, mutate, name in (
                ("dtype-qnorm", dtype_qnorm, qnorm3),
                ("shape-wqb-transpose", transpose_wqb, wqb3)):
            with self.subTest(label=label):
                checkpoint, reference, _ = fixture.build_checkpoint(
                    self.root / ("bad-" + label), layer3_mutate=mutate)
                value = self.failure(probe(
                    "binding", checkpoint=str(checkpoint),
                    reference=str(reference), shape=list(SHAPE)),
                    ("matrix",))
                self.assertIn(name, value["detail"])
        checkpoint, reference, _ = fixture.build_checkpoint(
            self.root / "layer3-as-compressor",
            layer3_mutate=layer3_as_compressor)
        self.failure(probe("binding", checkpoint=str(checkpoint),
                           reference=str(reference), shape=list(SHAPE)))

        def wrong_shard(weight_map):
            weight_map[fixture.NAMES[LAYER3]["wq_b.weight"]] = \
                "missing.safetensors"

        checkpoint, reference, _ = fixture.build_checkpoint(
            self.root / "layer3-wrong-shard", index_mutate=wrong_shard)
        self.failure(probe("binding", checkpoint=str(checkpoint),
                           reference=str(reference), shape=list(SHAPE)))

    def test_source_only_modules_and_initial_state(self):
        result = self.success(self.request("layout"))
        modules = result["modules"]
        for name in ("tools.ckpt_compressed_attention",
                     "tools._reuse_ckpt_binding",
                     "tools._reuse_ckpt_protocol",
                     "ref.reuse_compressed_attention",
                     "ref.compressed_attention_publish"):
            self.assertIn(name, modules)
            self.assertEqual(modules[name]["loader"], "source-only", name)
        for name, record in modules.items():
            self.assertEqual(record["loader"], "source-only", name)
        state = result["initial_state"]
        self.assertIsNotNone(state)
        text = json.dumps(state)
        self.assertIn('"next_position": 0', text)
        self.assertIn('"layer3"', text)
        self.assertIn('"swa_bf16"', text)
        for token in ("layers.3", "compressor", "indexer"):
            self.assertNotIn(token, text)
        self.success(self.request("fresh_load"))
        self.failure(self.request("preload"))
        self.failure(self.request("module_drift"), ("identity",))
        for module in ("tools.ckpt_compressed_attention",
                       "tools._reuse_ckpt_binding",
                       "tools._reuse_ckpt_protocol"):
            with self.subTest(module=module, kind="preload"):
                value = self.failure(self.request("preload_helper",
                                                  module=module), (None,))
                self.assertIn(module, value["detail"])
                self.assertIn("loaded before this tool", value["detail"])
        for module in ("tools.ckpt_compressed_attention",
                       "tools.ckpt_compressed_kv",
                       "tools._reuse_ckpt_binding",
                       "tools._reuse_ckpt_protocol"):
            with self.subTest(module=module, kind="drift"):
                for kind in ("object", "loader", "origin", "file"):
                    self.failure(self.request("helper_drift", module=module,
                                              kind=kind), ("identity",))

    # ------------------------------------------------------------- handoff
    def test_one_shared_reference_for_all_executors_and_modes(self):
        value = self.shared()
        report, captured = value["report"], value["captured"]
        self.assertEqual(value["calls"], {
            "oracle": 1, "publish": STEPS, "reuse": STEPS})
        for hook in ("runtime._evaluate", "full.compressed_attention",
                     "full.trace_compressed_attention", "full._evaluate"):
            self.assertIn(hook, captured["guards"])
        self.assertEqual(set(captured["preserved"]),
                         {"_select_slots", "_prepare"})
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], PLAN)
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")
        self.assertFalse(report["formal_clean"])
        self.assertTrue(report["evidence_window"]["stable"])
        self.assertEqual(report["oracle"]["publish_calls"], STEPS)
        self.assertEqual(report["oracle"]["reuse_calls"], STEPS)
        self.assertEqual(len(report["executors"]), len(EXES))
        sources = {record["relative"] for record in
                   report["evidence_window"]["start"]["sources"]}
        for name in ("tools/ckpt_reuse_compressed_attention.py",
                     "tools/_reuse_ckpt_binding.py",
                     "tools/_reuse_ckpt_protocol.py",
                     "ref/reuse_compressed_attention.py",
                     "ref/compressed_attention_publish.py"):
            self.assertIn(name, sources)
        self.assertGreater(report["comparisons"]["total"], 0)
        records = captured["oracle_records"]
        self.assertEqual(len(records), STEPS)
        for position, record in enumerate(records):
            self.assertEqual(record["position"], position)
            self.assertEqual(record["next"], position + 1)
            self.assertEqual(record["completed"], bool(position % 2))
            self.assertEqual(record["rows"], (position + 1) // 2)
        for exe in report["executors"]:
            self.assertTrue(exe["pass"])
            self.assertEqual([mode["trace"] for mode in exe["modes"]], [0, 1])
            for mode in exe["modes"]:
                self.assertTrue(mode["pass"])
                process_record = mode["process"]
                self.assertEqual(process_record["returncode"], 0)
                self.assertEqual(process_stderr(process_record), "")
                self.assertTrue(process_text(process_record).strip())

    def test_published_selection_and_main_prefix_are_actually_consumed(self):
        captured = self.shared()["captured"]
        self.assertEqual(len(captured["published"]), STEPS)
        self.assertEqual(len(captured["reused"]), STEPS)
        for position, (published, reused) in enumerate(
                zip(captured["published"], captured["reused"])):
            self.assertEqual(published["position"], position)
            self.assertEqual(reused["position"], position)
            self.assertEqual(published["selection_position"], position)
            self.assertEqual(published["visible"], (position + 1) // 2)
            selected = published["selected"]
            self.assertEqual(tuple(selected), tuple(sorted(selected)))
            for slot in selected:
                self.assertTrue(0 <= slot < published["visible"])
            self.assertTrue(reused["selection_is_published"], position)
            self.assertEqual(reused["selected"], selected)
            self.assertTrue(reused["main_prefix_ok"], position)
            self.assertTrue(reused["scale_prefix_ok"], position)
        for left, right in zip(captured["published"],
                               captured["published"][1:]):
            self.assertEqual(right["main_prefix"][:len(left["main_prefix"])],
                             left["main_prefix"])
        for left, right in zip(captured["publish_state_ids"][:-1],
                               captured["publish_state_ids"][1:]):
            self.assertNotEqual(left, right)

    def test_two_independent_sequences_and_own_window_continuation(self):
        value = self.sequence_shared()
        captured, report = value["captured"], value["report"]
        self.assertEqual(value["calls"], {
            "oracle": 1, "publish": STEPS, "reuse": STEPS})
        self.assertEqual(len(report["executors"]), len(EXES))
        for exe in report["executors"]:
            self.assertTrue(exe["pass"])
            self.assertEqual([mode["trace"] for mode in exe["modes"]], [0, 1])
            for mode in exe["modes"]:
                self.assertTrue(mode["pass"])
        for published, reused in zip(captured["published"],
                                     captured["reused"]):
            self.assertNotEqual(tuple(published["input"]),
                                tuple(reused["input"]),
                                "layer.3 must not reuse the layer.2 input")
            self.assertNotEqual(published["input"][0], reused["input"][0],
                                "role code must differ at every step")
            self.assertFalse(reused["input_equals_source_hidden"],
                             "layer.3 must not consume the source hidden")
            self.assertTrue(reused["window_ok"])
        first = captured["published"][0]["input"]
        second = captured["reused"][0]["input"]
        self.assertNotEqual(tuple(first), tuple(second))
        for index, (left, right) in enumerate(zip(
                captured["reused"], captured["reused"][1:])):
            self.assertNotEqual(tuple(left["input"]), tuple(right["input"]),
                                index)
        self.assertEqual(len(set(captured["reuse_output_ids"])), STEPS)

    # ------------------------------------------------------------- gates
    def test_formal_clean_and_synthetic_shape_gates(self):
        for kwargs in ({"stage": "formal", "test_shape": True},
                       {"stage": "formal", "test_shape": False},
                       {"stage": "worktree", "test_shape": False}):
            with self.subTest(kwargs=kwargs):
                value = self.failure(self.request(
                    "run", exes=EXES[:1], envs=ENVS, steps=STEPS, **kwargs),
                    ("argument",))
                phases = (value.get("captured") or {}).get("phases", [])
                self.assertFalse(
                    [phase for phase in phases
                     if "convert" in phase or "oracle" in phase
                     or "exec" in phase], phases)
                self.assertEqual((value.get("calls") or {}).get("oracle"), 0)
                self.assertFalse((value.get("report") or {}).get("pass", False))
        self.success(self.request("dirty_gate", require_clean=False,
                                  dirty=True))
        self.success(self.request("dirty_gate", require_clean=True,
                                  dirty=False))
        self.failure(self.request("dirty_gate", require_clean=True,
                                  dirty=True), ("dirty",))

    def _pre_oracle_failure(self, value, fault):
        self.assertEqual(value.get("error_type"), "EvidenceError", value)
        self.assertEqual(value.get("code"), "identity", value)
        report = value.get("report") or {}
        failure = report.get("failure") or {}
        self.assertEqual(failure.get("code"), "identity", value)
        stage = failure.get("stage", "")
        self.assertTrue(stage.startswith("conversion"), stage)
        self.assertTrue(failure.get("detail"), value.get("detail"))
        self.assertEqual((value.get("captured") or {}).get("fault_injected"),
                         fault)
        calls = value.get("calls") or {}
        self.assertEqual(calls.get("oracle"), 0, calls)
        self.assertEqual(calls.get("publish"), 0, calls)
        self.assertEqual(calls.get("reuse"), 0, calls)
        self.assertFalse(report.get("pass", True))

    def test_identity_payload_sequence_converted_source_binary_drift(self):
        import shutil
        perturbations = ("identity", "payload", "sequence", "sequence_short",
                         "converted", "artifact")
        target = fixture.NAMES[LAYER3]["wq_a.scale"]
        for index, fault in enumerate(perturbations):
            with self.subTest(fault=fault):
                checkpoint, reference, truth = fixture.build_checkpoint(
                    self.root / f"drift-{index}-{fault}")
                path = Path(truth[target]["shard"])
                original = path.read_bytes()
                try:
                    value = self.failure(probe(
                        "run", checkpoint=str(checkpoint),
                        reference=str(reference), shape=list(SHAPE),
                        exes=EXES[:1], envs=ENVS, steps=STEPS,
                        stage="worktree", test_shape=True, fault=fault,
                        mutate_path=str(path),
                        mutate_offset=truth[target]["offset"]))
                finally:
                    path.write_bytes(original)
                self._pre_oracle_failure(value, fault)
        for index, fault in enumerate(("source", "binary")):
            with self.subTest(fault=fault):
                checkpoint, reference, _ = fixture.build_checkpoint(
                    self.root / f"drift-source-{index}-{fault}")
                extra = self.root / (fault + "-source.cpp")
                extra.write_text("initial source identity\n")
                executable = self.root / (fault + "-executor")
                shutil.copy2(EXES[0], executable)
                environment = ({str(executable): ENVS[EXES[0]]}
                               if EXES[0] in ENVS else {})
                value = self.failure(probe(
                    "run", checkpoint=str(checkpoint),
                    reference=str(reference), shape=list(SHAPE),
                    exes=[str(executable)], envs=environment, steps=STEPS,
                    stage="worktree", test_shape=True, fault=fault,
                    extra_source=str(extra),
                    executor_sources=[str(extra)]))
                self._pre_oracle_failure(value, fault)

    def test_executor_failure_keeps_raw_bytes_and_is_nonzero(self):
        stub = self.root / "bad-executor"
        stub.write_text('#!/bin/sh\nprintf "raw-out"\n'
                        'printf "raw-err" >&2\nexit 7\n')
        stub.chmod(0o700)
        value = self.failure(self.request("execute", exe=str(stub)),
                             ("executor",))
        record = value["report"]["process"]
        self.assertEqual(record["returncode"], 7)
        self.assertEqual(bytes.fromhex(record["stdout_hex"]), b"raw-out")
        self.assertEqual(bytes.fromhex(record["stderr_hex"]), b"raw-err")

    # ------------------------------------------------------------- protocol
    def _trace_response(self):
        report = self.shared()["report"]
        for mode in report["executors"][0]["modes"]:
            if mode["trace"] == 1:
                return process_text(mode["process"])
        raise AssertionError("shared report has no trace response")

    def test_protocol_header_wire_field_and_trailing_checks(self):
        trace = self._trace_response()
        protocol = trace.split(" ", 1)[0] or PROTOCOL_FALLBACK
        ordinary = None
        for mode in self.shared()["report"]["executors"][0]["modes"]:
            if mode["trace"] == 0:
                ordinary = process_text(mode["process"])
        steps = trace.splitlines()[1:]
        self.assertEqual(len(steps), STEPS)
        for position, line in enumerate(steps):
            self.assertIn("reuse_swa_bf16=", line)
            self.assertIn("reuse_next_swa_bf16=", line)
            self.assertIn("reuse_hidden_bf16=", line)
            self.assertIn("reuse_current_kv_bf16=", line)
            for field in ("reuse_rotated_q_bf16", "reuse_candidates_bf16",
                          "reuse_indices", "reuse_attention_bf16",
                          "reuse_inverse_bf16"):
                self.assertIn(field + "=", line)
            self.assertEqual("full_latent=" in line, bool(position % 2),
                             position)
        cases = [
            (trace.replace(protocol, "p0054-wrong-protocol"), 1),
            (trace.replace(" ; ", " ; wrong=", 1), 1),
            (trace + "extra\n", 1),
            (ordinary, 1),
            (trace.rsplit(" ; ", 1)[0], 1),
        ]
        if "tail=1" in trace:
            cases.append((trace.replace("tail=1", "tail=0"), 1))
        if "pending_kv=" in trace:
            cases.append((trace.replace("pending_kv=", "pending_kv=1", 1), 1))
        responses = [[text, test_trace, STEPS] for text, test_trace in cases]
        result = self.success(self.request("protocol", responses=responses))
        self.assertNotIn("accepted", result["results"], result)
        self.assertTrue(all(code != 0 for code in result["results"]))

    def test_nan_class_only_for_the_two_hidden_fields(self):
        captured = self.shared()["captured"]
        record = captured["oracle_records"][1]
        values = {name: list(value) for name, value in record.items()
                  if name not in META_FIELDS}
        for name in (*HIDDEN_FLOAT_FIELDS, *NONHIDDEN_FLOAT_FIELDS):
            self.assertIn(name, values)
        for name in NONHIDDEN_FLOAT_FIELDS:
            for value in values[name]:
                self.assertNotEqual(value & 0x7F80, 0x7F80,
                                    (name, hex(value)))

        def compare(field, expected, actual):
            return self.success(self.request(
                "compare_field", position=1, values=values,
                field=field, expected=expected, actual=actual))

        for field in HIDDEN_FLOAT_FIELDS:
            result = compare(field, [0x7FC1], [0x7FC2])
            self.assertTrue(result["accepted"], (field, result))
        rejected = (
            ([0x7FC1], [0x3F80]),  # NaN vs finite
            ([0x3F80], [0x7FC1]),  # finite vs NaN
            ([0x7FC1], [0x7F80]),  # NaN vs +Inf
            ([0x7FC1], [0x8000]),  # NaN vs negative zero
        )
        for field in HIDDEN_FLOAT_FIELDS:
            for expected, actual in rejected:
                result = compare(field, expected, actual)
                self.assertFalse(result["accepted"], (field, result))
                self.assertEqual(result["code"], "mismatch", result)
                self.assertIn(field, result["detail"])
        for field in NONHIDDEN_FLOAT_FIELDS:
            result = compare(field, [0x7FC1], [0x7FC2])
            self.assertFalse(result["accepted"], (field, result))
            self.assertEqual(result["code"], "mismatch", result)
            result = compare(field, [0x7F80], [0x3F80])
            self.assertFalse(result["accepted"], (field, result))
            self.assertEqual(result["code"], "mismatch", result)

        trace = self._trace_response()
        value = self.failure(self.request(
            "compare_tamper", response=trace, steps=STEPS, step=1,
            field=HIDDEN_FLOAT_FIELDS[0], field_kind="nan"), ("mismatch",))
        self.assertIn(HIDDEN_FLOAT_FIELDS[0], value["detail"])
        value = self.failure(self.request(
            "compare_tamper", response=trace, steps=STEPS, step=1,
            field=NONHIDDEN_FLOAT_FIELDS[0],
            field_kind="strict"), ("mismatch",))
        self.assertIn(NONHIDDEN_FLOAT_FIELDS[0], value["detail"])

    # ------------------------------------------------------------- outputs
    def test_report_target_exclusive_and_outside_checkpoint(self):
        existing = self.root / "existing.json"
        existing.write_bytes(b"keep")
        for target in (existing, self.checkpoint / "new-report.json"):
            self.failure(self.request("report_target", target=str(target)),
                         ("argument", "io"))
        for target in (existing, self.checkpoint / "cli-report.json"):
            completed = process([
                sys.executable, TOOL, self.checkpoint, "--exe", EXES[0],
                "--reference", self.reference, "--stage", "worktree",
                "--json", target])
            self.assertEqual(completed.returncode, 2)
            message = completed.stderr.decode()
            self.assertTrue("report target already exists" in message or
                            "report target is inside checkpoint" in message,
                            message)
        self.assertFalse((self.checkpoint / "cli-report.json").exists())
        self.assertEqual(existing.read_bytes(), b"keep")

    def test_no_match_filters_are_nonzero(self):
        for filters in (["--case", "NOT_A_TEST"],
                        ["--case", "test_exact_layer2_and_layer3_binding_raw_offsets",
                         "--case", "NOT_A_TEST"]):
            completed = process([sys.executable, SCRIPT, "--exe", EXES[0],
                                 *filters])
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn(b"No tests match",
                          completed.stdout + completed.stderr)

    def test_cli_requires_existing_executor(self):
        completed = process([sys.executable, SCRIPT])
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn(b"--exe", completed.stderr)
        completed = process([sys.executable, SCRIPT, "--exe",
                             str(self.root / "missing-executor")])
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn(b"all executors must exist", completed.stderr)
        report = self.root / "unused-report.json"
        cases = (
            ([sys.executable, TOOL, str(self.checkpoint),
              "--json", str(report)], b"--exe"),
            ([sys.executable, TOOL, "--exe", str(EXES[0]),
              "--json", str(report)], b"checkpoint"),
            ([sys.executable, TOOL, str(self.checkpoint),
              "--exe", str(EXES[0])], b"--json"),
        )
        for argv, message in cases:
            with self.subTest(argv=argv):
                completed = process(argv)
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn(message, completed.stderr)
                self.assertFalse(report.exists())

    def test_asan_requires_exact_executor_and_preload_pair(self):
        base = [sys.executable, SCRIPT, "--exe", EXES[0]]
        for extra in (["--asan-exe", EXES[0]],
                      ["--asan-exe", str(self.root / "missing-asan")],
                      ["--asan-exe", EXES[0], "--asan-preload",
                       str(self.root / "missing-lib")]):
            with self.subTest(extra=extra):
                completed = process(base + extra)
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn(b"asan", completed.stderr.lower())
        accepted = process(base + [
            "--exe", EXES[0], "--asan-exe", EXES[0],
            "--asan-preload", "/bin/true", "--case", "NOT_A_TEST"])
        self.assertNotEqual(accepted.returncode, 0)
        self.assertIn(b"No tests match", accepted.stdout + accepted.stderr)
        self.assertNotIn(b"asan", accepted.stderr.lower())

    def test_artifacts_directory_captures_raw_subprocess_bytes(self):
        global ARTIFACTS, SERIAL
        with tempfile.TemporaryDirectory(prefix="p0054-artifacts-") as name:
            directory = Path(name) / "artifacts"
            directory.mkdir(parents=True)
            previous = ARTIFACTS
            previous_serial = SERIAL
            ARTIFACTS, SERIAL = directory, 0
            try:
                completed = process([
                    sys.executable, "-c",
                    "import sys;sys.stdout.write('out');"
                    "sys.stderr.write('err')"])
                serial = SERIAL
            finally:
                ARTIFACTS, SERIAL = previous, previous_serial
            self.assertEqual(completed.stdout, b"out")
            self.assertEqual(completed.stderr, b"err")
            prefix = directory / f"{serial:04d}"
            files = sorted(directory.iterdir())
            names = {item.name for item in files}
            self.assertEqual(
                names, {f"{serial:04d}.stdout", f"{serial:04d}.stderr",
                        f"{serial:04d}.json"})
            self.assertEqual(Path(str(prefix) + ".stdout").read_bytes(), b"out")
            self.assertEqual(Path(str(prefix) + ".stderr").read_bytes(), b"err")
            record = json.loads(Path(str(prefix) + ".json").read_text())
            self.assertEqual(record["returncode"], 0)
            self.assertEqual(record["stdout_sha256"], sha(b"out"))
            self.assertEqual(record["stderr_sha256"], sha(b"err"))

    def test_error_and_skip_controls_are_nonzero(self):
        passed = types.SimpleNamespace(wasSuccessful=lambda: True, skipped=[])
        self.assertEqual(_exit_code(passed), 0)
        skipped = types.SimpleNamespace(wasSuccessful=lambda: True,
                                        skipped=[object()])
        self.assertEqual(_exit_code(skipped), 1)
        failed = types.SimpleNamespace(wasSuccessful=lambda: False, skipped=[])
        self.assertEqual(_exit_code(failed), 1)

    def test_import_does_not_load_reference_or_tool(self):
        code = (
            "import sys;"
            f"sys.path.insert(0,{str(HERE)!r});"
            f"sys.path.insert(0,{str(ROOT)!r});"
            "import test_ckpt_reuse_compressed_attention as m;"
            "print(int('ref' in sys.modules),"
            "int('tools.ckpt_reuse_compressed_attention' in sys.modules),"
            "int('tools.ckpt_compressed_attention' in sys.modules))")
        completed = process([sys.executable, "-c", code])
        self.assertEqual(completed.returncode, 0, completed.stderr.decode())
        self.assertEqual(completed.stdout.strip(), b"0 0 0")

    def test_test_source_has_no_skip_and_no_tool_import_at_module_scope(self):
        tree = ast.parse(SCRIPT.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "skip":
                raise AssertionError("test file must not skip")
            if isinstance(node, ast.Name) and node.id == "skipTest":
                raise AssertionError("test file must not skip")
        imports = [node for node in tree.body if isinstance(node, ast.Import)]
        for node in imports:
            for alias in node.names:
                self.assertNotEqual(alias.name, "ref")
                self.assertNotEqual(alias.name, "tools.ckpt_reuse_compressed_attention")
        helper = ast.parse((HERE / "reuse_compressed_attention_ckpt_fixture.py")
                           .read_text())
        module_imports = [node for node in helper.body if isinstance(node, ast.Import)]
        for node in module_imports:
            for alias in node.names:
                self.assertNotEqual(alias.name, "ref")


SUITES = {
    "all": None,
    "binding": (
        "test_exact_layer2_and_layer3_binding_raw_offsets",
        "test_layout_is_independent_and_declares_exact_bytes",
        "test_both_wo_a_conversions_cover_the_full_payload",
        "test_missing_dtype_shape_offset_truncation_and_layer3_decoys",
        "test_source_only_modules_and_initial_state",
    ),
    "contract": (
        "test_protocol_header_wire_field_and_trailing_checks",
        "test_nan_class_only_for_the_two_hidden_fields",
        "test_formal_clean_and_synthetic_shape_gates",
        "test_report_target_exclusive_and_outside_checkpoint",
        "test_executor_failure_keeps_raw_bytes_and_is_nonzero",
    ),
    "composition": (
        "test_one_shared_reference_for_all_executors_and_modes",
        "test_published_selection_and_main_prefix_are_actually_consumed",
        "test_two_independent_sequences_and_own_window_continuation",
        "test_identity_payload_sequence_converted_source_binary_drift",
    ),
    "harness": (
        "test_no_match_filters_are_nonzero",
        "test_cli_requires_existing_executor",
        "test_asan_requires_exact_executor_and_preload_pair",
        "test_artifacts_directory_captures_raw_subprocess_bytes",
        "test_error_and_skip_controls_are_nonzero",
        "test_import_does_not_load_reference_or_tool",
        "test_test_source_has_no_skip_and_no_tool_import_at_module_scope",
    ),
}


def _iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _iter_tests(item)
        else:
            yield item


def gather(args):
    loader = unittest.TestLoader()
    tests = list(loader.loadTestsFromTestCase(ReuseCheckpointTests))
    allowed = SUITES[args.suite]
    if allowed is not None:
        tests = [test for test in tests
                 if any(name in test.id() for name in allowed)]
    wanted = list(args.case)
    if wanted:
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
        tests = selected
        if not all(matched):
            for index, hit in enumerate(matched):
                if not hit:
                    print("No tests match " + wanted[index])
            return None
    return unittest.TestSuite(tests)


def main():
    global EXES, ENVS, ARTIFACTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", action="append", required=True, type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    EXES = [str(path.resolve()) for path in args.exe]
    if any(not Path(path).is_file() for path in EXES):
        parser.error("all executors must exist")
    sanitized = [str(path.resolve()) for path in args.asan_exe]
    if sanitized and (not args.asan_preload or not args.asan_preload.is_file()):
        parser.error("--asan-exe requires existing --asan-preload")
    if any(path not in EXES for path in sanitized):
        parser.error("--asan-exe must identify a supplied --exe")
    ENVS = {path: {"LD_PRELOAD": str(args.asan_preload.resolve()),
                   "ASAN_OPTIONS":
                       "detect_leaks=1:halt_on_error=1:exitcode=86",
                   "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
            for path in sanitized}
    if args.artifacts:
        ARTIFACTS = args.artifacts.resolve()
        ARTIFACTS.mkdir(parents=True, exist_ok=False)
    suite = gather(args)
    count = 0 if suite is None else suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if suite is None or count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    code = _exit_code(result)
    if args.json:
        summary = {"cases": result.testsRun,
                   "failures": len(result.failures),
                   "errors": len(result.errors),
                   "skipped": len(result.skipped),
                   "suite": args.suite,
                   "executors": len(EXES),
                   "success": code == 0}
        print(f"{MARKER}_SUMMARY " + json.dumps(summary), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
