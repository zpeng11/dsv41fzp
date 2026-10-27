#!/usr/bin/env python3
"""P0049 synthetic layer.2 Compressor checkpoint binding and state-chain parity.

Run after ``df_compressor_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_compressor.py --exe <executor>
    python3 tests/tools/test_ckpt_compressor.py --exe <a> --exe <b>
    python3 tests/tools/test_ckpt_compressor.py --exe <a> \\
        --asan-exe <a> --asan-preload <libasan.so>

The fixture is built here from a minimal ``model.safetensors.index.json`` and
ordinary safetensors shards: the three fixed ``layers.2.attn.compressor`` BF16
tensors plus same-shaped decoys from other layers.  Offsets, raw payloads,
exact BF16->FP32 widening, expected states and trace seams are computed in this
file; the tool's payload readers are never used to prove the fixture.

The tool is imported only in a fresh subprocess with its own interpreter, so a
parent-process ``ref.compressor`` import cannot trip its preload-freshness gate.
The agreed API is used as landed: ``load_bindings``, ``build_request``,
``parse_response`` and ``run(steps=5, stage="worktree", shape=(4, 3),
test_shape=True)``.  The executor is driven with its multi-step wire protocol,
one process for all five tokens, so each step's actual returned state feeds the
next step inside the executor.  Every step is compared with
``ref/compressor.py`` at the same reduced ``(D, L) = (4, 3)`` shape.

Wrong dtype/shape/offset, short reads, missing tensors, wrong layers, shard
escapes, malformed protocols, crashing or mismatching executables, unknown
arguments and wide numbers all fail; no case skips.  The ASan preload is scoped
to selected child processes only.

Exit: 0 pass, 1 test failure, 2 argument/no-match.  Skips are failures.
"""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

# The parent process may import the reference freely.  The tool must not be
# imported here: it verifies that its own numeric dependencies were not
# preloaded, and a same-process test import would be rejected by that gate.
from ref import compressor as ref_compressor  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_compressor.py"
PREFIX = "layers.2.attn.compressor"
WKV = PREFIX + ".wkv.weight"
WGATE = PREFIX + ".wgate.weight"
NORM = PREFIX + ".norm.weight"
ORDER = (WKV, WGATE, NORM)
D, L = 4, 3
SHAPE = (D, L)
STEPS = 5
MARKER = "P0049_COMPRESSOR_CKPT_CASES"
VERSION = "compressor-ckpt-v1"

DRIVER = r'''
import json
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, @ROOT@)
request = json.load(sys.stdin)
action = request["action"]
try:
    from tools import ckpt_compressor as tool

    checkpoint = request.get("checkpoint")
    reference = request.get("reference")
    shape = tuple(request.get("shape", ()))

    def bindings():
        return tool.load_bindings(checkpoint, reference, shape=shape)

    if action == "execute":
        process = tool._execute(request["executable"], "", "fault control")
        result = {"ok": True, "process": process}
    elif action == "module_identities":
        result = {"ok": True, "modules": tool._live_module_identities()}
    elif action == "module_loader_tamper":
        tool.ref_compressor.__loader__ = object()
        tool._live_module_identities()
        result = {"ok": True}
    elif action == "load_bindings":
        bindings()
        result = {"ok": True}
    elif action == "build_request":
        built = tool.build_request(
            bindings(), request["tokens"], request["steps"],
            trace=request.get("trace", False),
            test_shape=request.get("test_shape", False))
        if isinstance(built, tuple):
            built = built[0]
        if isinstance(built, bytes):
            built = built.decode()
        result = {"ok": True, "request": str(built)}
    elif action == "parse_response":
        tool.parse_response(request["text"], bindings(), request["steps"],
                            trace=request.get("trace", False),
                            test_shape=request.get("test_shape", False))
        result = {"ok": True}
    elif action == "run":
        extra = {}
        if request.get("executor_env"):
            extra["executor_env"] = request["executor_env"]
        report = tool.run(
            checkpoint, request["executables"], reference,
            steps=request["steps"], stage=request["stage"], shape=shape,
            test_shape=request["test_shape"], **extra)
        result = {"ok": True, "report": report}
    else:
        result = {"ok": False, "type": "UnknownAction", "code": "argument",
                  "detail": action}
except BaseException as exc:
    result = {"ok": False, "type": type(exc).__name__,
              "code": getattr(exc, "code", None), "detail": str(exc),
              "report": getattr(exc, "report", None)}
json.dump(result, sys.stdout)
'''.replace("@ROOT@", repr(str(ROOT)))

# Finite BF16 bit patterns, including both zero signs, used deterministically.
VALID_BF16 = (
    0x3F80, 0xBF80, 0x3F33, 0xBF33, 0x3E99, 0xBE99,
    0x3F00, 0xBF00, 0x3D80, 0xBD80, 0x3FC0, 0xBFC0,
    0x0000, 0x8000, 0x4000, 0xC000,
)

# The tool's reproducible finite low-amplitude token recipe.  Reimplemented
# here so expected values do not depend on importing the tool in this process.
def _input_tokens(steps, shape):
    dim, _ = shape
    return tuple(
        tuple(
            (int((index + position) % 5 == 0) << 15)
            | ((118 + ((index * 5 + position * 3) % 7)) << 7)
            | ((37 * index + 11 * position + 13) % 128)
            for index in range(dim))
        for position in range(steps))


TOKENS = _input_tokens(STEPS, SHAPE)

# Same-shaped decoys.  Selecting any of these instead of layer.2 must fail.
DECOYS = (
    ("layers.1.attn.compressor.wkv.weight", (L, D), 17),
    ("layers.1.attn.compressor.wgate.weight", (L, D), 23),
    ("layers.1.attn.compressor.norm.weight", (L,), 29),
    ("layers.3.attn.compressor.wkv.weight", (L, D), 31),
    ("layers.3.attn.compressor.wgate.weight", (L, D), 37),
    ("layers.3.attn.compressor.norm.weight", (L,), 41),
    ("layers.20.attn.compressor.wkv.weight", (L, D), 43),
    ("layers.2.attn.compressor.wkv.scale", (L, D), 47),
    ("layers.2.attn.compressor.gate.bias", (L,), 53),
)
SELECTED = ((WKV, (L, D), 101), (WGATE, (L, D), 211), (NORM, (L,), 307))

# Minimal config mirror.  The fixture deliberately contains only the three
# selected tensors plus decoys; the tool selects names, not the full table.
CONFIG = {
    "vocab_size": 16, "dim": D, "head_dim": L, "n_layers": 4,
    "n_mtp_layers": 0, "n_heads": 2, "n_routed_experts": 2,
    "n_shared_experts": 1, "n_activated_experts": 1, "moe_inter_dim": 8,
    "q_lora_rank": 8, "rope_head_dim": 2, "o_groups": 2, "o_lora_rank": 8,
    "kv_source_layers": [2], "index_source_layers": [2],
    "compress_ratios": [0, 2, 2, 2], "hc_mult": 1,
}

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
EXECUTOR_ENV = {}
EXE = None


class ToolFailure(Exception):
    """A fresh tool subprocess reported a coded failure."""

    def __init__(self, result):
        self.code = result.get("code")
        self.kind = result.get("type")
        self.detail = result.get("detail", "")
        self.report = result.get("report")
        super().__init__(f"{self.kind}({self.code}): {self.detail}")


def _finite_bf16(bits):
    return (bits & 0x7F80) != 0x7F80


def _payload(shape, seed):
    count = math.prod(shape)
    return b"".join(
        VALID_BF16[(seed + 5 * index + index // 7) % len(VALID_BF16)].to_bytes(2, "little")
        for index in range(count)
    )


def _values(payload):
    return tuple(int.from_bytes(payload[index:index + 2], "little")
                 for index in range(0, len(payload), 2))


def _widened(payload):
    return b"".join((value << 16).to_bytes(4, "little") for value in _values(payload))


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _bits_sha(values, width):
    return hashlib.sha256(b"".join(int(value).to_bytes(width, "little")
                                   for value in values)).hexdigest()


def build_checkpoint(root, mutate=None, truncate_role=None, index_mutate=None):
    """Write an independent minimal checkpoint and return (ckpt, ref, truth)."""
    root = Path(root)
    reference = root / "reference"
    checkpoint = root / "ckpt"
    for base in (reference, checkpoint):
        (base / "inference").mkdir(parents=True, exist_ok=True)
        (base / "config.json").write_text(json.dumps({"tiny": True}))
        (base / "inference" / "config.json").write_text(json.dumps(CONFIG))

    entries = {name: {"dtype": "BF16", "shape": shape, "payload": _payload(shape, seed)}
               for name, shape, seed in DECOYS}
    entries.update({name: {"dtype": "BF16", "shape": shape, "payload": _payload(shape, seed)}
                    for name, shape, seed in SELECTED})
    if mutate is not None:
        entries = mutate(entries)
        if entries is None:
            raise AssertionError("fixture mutation must return entries")

    # Decoys are laid out first so the selected tensors never start at offset 0.
    ordered = [name for name in entries if name not in ORDER]
    ordered += [name for name in entries if name in ORDER]
    shards = [ordered[index::3] for index in range(3)]
    truth = {}
    for file_index, names in enumerate(shards):
        if not names:
            continue
        path = checkpoint / f"model-{file_index + 1:05d}-of-00003.safetensors"
        header, blocks, begin = {}, [], 0
        for name in names:
            entry = entries[name]
            data = entry["payload"]
            offsets = tuple(entry.get("header_offsets", (begin, begin + len(data))))
            header[name] = {"dtype": entry["dtype"], "shape": list(entry["shape"]),
                            "data_offsets": list(offsets)}
            blocks.append(data)
            begin += len(data)
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * ((-len(raw)) % 8)  # safetensors aligns the JSON header to 8.
        path.write_bytes(len(raw).to_bytes(8, "little") + raw + b"".join(blocks))
        data_start = 8 + len(raw)
        begin = 0
        for name in names:
            data = entries[name]["payload"]
            truth[name] = {"name": name, "shard": path, "file": file_index,
                           "offset": data_start + begin, "length": len(data),
                           "dtype": entries[name]["dtype"],
                           "shape": tuple(entries[name]["shape"]), "payload": data}
            begin += len(data)

    weight_map = {name: truth[name]["shard"].name for name in entries if name in truth}
    if index_mutate is not None:
        index_mutate(weight_map)
    total = sum(len(entry["payload"]) for entry in entries.values())
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}))

    if truncate_role is not None:
        path = truth[truncate_role]["shard"]
        raw = path.read_bytes()
        header_length = int.from_bytes(raw[:8], "little")
        path.write_bytes(raw[:8 + header_length])
    return checkpoint, reference, truth


def _hex_values(text, width, context):
    if not isinstance(text, str) or not text or len(text) % width:
        raise AssertionError(f"{context}: malformed hex payload")
    if re.fullmatch(r"[0-9a-f]+", text) is None:
        raise AssertionError(f"{context}: non-lowercase hex payload")
    return tuple(int(text[index:index + width], 16)
                 for index in range(0, len(text), width))


def parse_executor_response(text, steps, trace):
    """Independently parse the agreed multi-step executor response."""
    lines = text.splitlines()
    if len(lines) != 4 + steps:
        raise AssertionError(f"response line count {len(lines)} != {4 + steps}: {text!r}")
    header = re.fullmatch(
        rf"{VERSION} request layer=2 test=1 d={D} l={L} steps={steps} "
        rf"trace={int(bool(trace))}", lines[0])
    if header is None:
        raise AssertionError(f"bad response header: {lines[0]!r}")
    echoes = {}
    for line in lines[1:4]:
        match = re.fullmatch(
            rf"{VERSION} tensor key=(wkv|wgate|norm) name=(\S+) dtype=bf16 "
            rf"file=(\d+) offset=(\d+) length=(\d+)", line)
        if match is None:
            raise AssertionError(f"bad descriptor echo: {line!r}")
        key = match.group(1)
        if key in echoes:
            raise AssertionError(f"duplicate descriptor echo: {key}")
        echoes[key] = {"name": match.group(2), "file": int(match.group(3)),
                       "offset": int(match.group(4)), "length": int(match.group(5))}
    parsed = []
    for position, line in enumerate(lines[4:]):
        match = re.fullmatch(
            rf"{VERSION} step=(\d+) next=(\d+) completed=([01])(.*)", line)
        if match is None:
            raise AssertionError(f"bad step line: {line!r}")
        if int(match.group(1)) != position:
            raise AssertionError(f"non-contiguous step index: {line!r}")
        segments = [segment.strip() for segment in match.group(4).split(";")]
        segments = [segment for segment in segments if segment]
        fields = {}
        for segment in segments:
            key, equal, value = segment.partition("=")
            if not equal or not key or not value:
                raise AssertionError(f"malformed step segment: {segment!r}")
            if key in fields:
                raise AssertionError(f"duplicate step field: {key}")
            fields[key] = value
        completed = int(match.group(3))
        expected = ["pending_kv", "pending_score"]
        if completed:
            expected.append("latent")
        if trace:
            expected += ["trace_kv", "trace_score"]
            if completed:
                expected += ["trace_pooled", "trace_norminput"]
        if list(fields) != expected:
            raise AssertionError(f"step fields {list(fields)} != {expected}")
        values = {
            "position": position,
            "next": int(match.group(2)),
            "completed": completed,
            "pending_kv": _hex_values(fields["pending_kv"], 8, "pending_kv"),
            "pending_score": _hex_values(fields["pending_score"], 8, "pending_score"),
            "latent": (_hex_values(fields["latent"], 4, "latent")
                       if completed else None),
        }
        if trace:
            values["trace_kv"] = _hex_values(fields["trace_kv"], 8, "trace_kv")
            values["trace_score"] = _hex_values(fields["trace_score"], 8, "trace_score")
            values["trace_pooled"] = (_hex_values(fields["trace_pooled"], 8, "trace_pooled")
                                      if completed else None)
            values["trace_norminput"] = (_hex_values(fields["trace_norminput"], 4,
                                                     "trace_norminput")
                                         if completed else None)
        for key in ("pending_kv", "pending_score", "latent", "trace_kv",
                    "trace_score", "trace_pooled", "trace_norminput"):
            if values.get(key) is not None and len(values[key]) != L:
                raise AssertionError(f"{key}: {len(values[key])} values != L={L}")
        parsed.append(values)
    return {"echoes": echoes, "steps": parsed}


class CompressorCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkpoint, self.reference, self.truth = build_checkpoint(
            self.root / "base")

    # ------------------------------------------------------------------ helpers
    def tool_call(self, action, **payload):
        payload["action"] = action
        process = subprocess.run(
            [sys.executable, "-c", DRIVER], input=json.dumps(payload),
            text=True, capture_output=True, timeout=3600,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(process.returncode, 0, process.stderr)
        result = json.loads(process.stdout)
        if not result.get("ok"):
            raise ToolFailure(result)
        return result

    def run_tool(self, checkpoint=None, reference=None, executables=None,
                 stage="worktree", test_shape=True, executor_env=None, **kwargs):
        return self.tool_call(
            "run",
            checkpoint=str(self.checkpoint if checkpoint is None else checkpoint),
            reference=str(self.reference if reference is None else reference),
            executables=[str(EXE)] if executables is None else [str(item) for item in executables],
            steps=STEPS, stage=stage, shape=list(SHAPE), test_shape=test_shape,
            executor_env=EXECUTOR_ENV if executor_env is None else executor_env,
            **kwargs)["report"]

    def load(self, checkpoint=None, reference=None):
        return self.tool_call(
            "load_bindings",
            checkpoint=str(self.checkpoint if checkpoint is None else checkpoint),
            reference=str(self.reference if reference is None else reference),
            shape=list(SHAPE))

    def request_for(self, tokens, trace):
        return self.tool_call(
            "build_request", checkpoint=str(self.checkpoint),
            reference=str(self.reference), shape=list(SHAPE),
            tokens=[list(token) for token in tokens], steps=len(tokens),
            trace=bool(trace), test_shape=True)["request"]

    def assert_failure(self, codes, function, *args, **kwargs):
        with self.assertRaises(ToolFailure) as caught:
            function(*args, **kwargs)
        failure = caught.exception
        self.assertIn(failure.code, codes, str(failure))
        self.assertNotIn("skip", failure.detail.lower())
        return failure

    def invoke(self, request, executable=None, argv=None):
        executable = str(EXE if executable is None else executable)
        command = [executable] + ([] if argv is None else list(argv))
        env = dict(os.environ)
        env.update(EXECUTOR_ENV.get(str(Path(executable).absolute()), {}))
        return subprocess.run(command, input=request, text=True, capture_output=True,
                              timeout=120, env=env)

    def execute_chain(self, trace, tokens=None):
        tokens = TOKENS if tokens is None else tokens
        process = self.invoke(self.request_for(tokens, trace))
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stderr, "")
        return parse_executor_response(process.stdout, len(tokens), trace)

    def reference_steps(self, tokens=None):
        tokens = TOKENS if tokens is None else tokens
        params = ref_compressor.CompressorParams(
            _values(self.truth[WKV]["payload"]),
            _values(self.truth[WGATE]["payload"]),
            _values(self.truth[NORM]["payload"]))
        state = ref_compressor.CompressorState(0, (0,) * L, (0,) * L)
        steps = []
        for position, token in enumerate(tokens):
            traced = ref_compressor._compressor_step(
                token, position, state, params, dim=D, head_dim=L, observe=True)
            state = traced.output.state
            steps.append({
                "next": state.next_position,
                "completed": int(position % 2 == 1),
                "pending_kv": state.pending_kv_bits,
                "pending_score": state.pending_score_bits,
                "latent": traced.output.latent_bf16,
                "trace_kv": traced.kv_projected_bits,
                "trace_score": traced.score_projected_bits,
                "trace_pooled": traced.pooled_bits,
                "trace_norminput": traced.norm_input_bf16,
            })
        return steps

    def assert_chain(self, result, trace, tokens=None):
        expected = self.reference_steps(tokens)
        self.assertEqual(len(result["steps"]), STEPS)
        for position, (actual, want) in enumerate(zip(result["steps"], expected)):
            with self.subTest(step=position, trace=trace):
                self.assertEqual(actual["position"], position)
                self.assertEqual(actual["next"], want["next"])
                self.assertEqual(actual["completed"], want["completed"])
                self.assertEqual(actual["pending_kv"], want["pending_kv"])
                self.assertEqual(actual["pending_score"], want["pending_score"])
                self.assertEqual(actual["latent"], want["latent"])
                if trace:
                    self.assertEqual(actual["trace_kv"], want["trace_kv"])
                    self.assertEqual(actual["trace_score"], want["trace_score"])
                    self.assertEqual(actual["trace_pooled"], want["trace_pooled"])
                    self.assertEqual(actual["trace_norminput"], want["trace_norminput"])
                if want["completed"]:
                    self.assertEqual(actual["pending_kv"], (0,) * L)
                    self.assertEqual(actual["pending_score"], (0,) * L)

    def fake_forward(self, name, transform="", after=""):
        """Forward stdin to the real executor, optionally mutate the response."""
        path = self.root / name
        source = (
            f"#!{sys.executable}\n"
            "import os, subprocess, sys\n"
            "data = sys.stdin.read()\n"
            f"process = subprocess.run([{str(Path(EXE).absolute())!r}], input=data, "
            f"text=True, capture_output=True, env={{**os.environ, "
            f"**{EXECUTOR_ENV.get(str(Path(EXE).absolute()), {})!r}}})\n"
            "if process.returncode or process.stderr:\n"
            "    sys.stderr.write(process.stderr)\n"
            "    sys.exit(process.returncode or 1)\n"
            "text = process.stdout\n"
            "lines = text.splitlines()\n"
            + (transform + "\n" if transform else "")
            + "sys.stdout.write('\\n'.join(lines) + '\\n')\n"
            + (after + "\n" if after else "")
        )
        path.write_text(source)
        path.chmod(0o755)
        return path

    def assert_rejected(self, process):
        self.assertEqual(process.returncode, 2, process.stderr)
        self.assertEqual(process.stdout, "")
        self.assertTrue(process.stderr.startswith("compressor_ckpt_exec: "),
                        process.stderr)
        self.assertEqual(len(process.stderr.splitlines()), 1, process.stderr)
        for diagnostic in ("AddressSanitizer", "UndefinedBehaviorSanitizer",
                           "LeakSanitizer", "runtime error:"):
            self.assertNotIn(diagnostic, process.stderr)

    # ------------------------------------------------------- binding / fixture
    def test_imported_tool_preserves_dependency_loader_checks(self):
        modules = self.tool_call("module_identities")["modules"]
        self.assertNotIn("tools.ckpt_compressor", modules)
        self.assertIn("ref.compressor", modules)
        for identity in modules.values():
            self.assertEqual(identity["loader"], "source-only")
            self.assertFalse(identity["preloaded_before_import"])
        self.assert_failure({"identity"}, self.tool_call, "module_loader_tamper")

    def test_fixture_binds_exactly_three_layer2_tensors(self):
        report = self.run_tool()
        self.assertTrue(report["pass"])
        records = report["binding"]
        self.assertEqual(set(records), {"wkv", "wgate", "norm"})
        for short, name in (("wkv", WKV), ("wgate", WGATE), ("norm", NORM)):
            entry = self.truth[name]
            record = records[short]
            self.assertEqual(record["name"], name)
            self.assertEqual(record["offset"], entry["offset"], name)
            self.assertEqual(record["length"], entry["length"], name)
            self.assertEqual(record["dtype"], "BF16", name)
            self.assertEqual(tuple(record["shape"]), entry["shape"], name)
            self.assertEqual(record["elements"], entry["length"] // 2, name)
            self.assertEqual(entry["offset"] % 2, 0, name)
            header_length = int.from_bytes(entry["shard"].read_bytes()[:8], "little")
            self.assertEqual(header_length % 8, 0, name)
        selected = {record["name"] for record in records.values()}
        for name, _, _ in DECOYS:
            self.assertNotIn(name, selected)

    def test_raw_payloads_and_exact_widening_are_independently_bound(self):
        report = self.run_tool()
        records = report["binding"]
        for short, name in (("wkv", WKV), ("wgate", WGATE), ("norm", NORM)):
            entry = self.truth[name]
            payload = entry["payload"]
            record = records[short]
            self.assertEqual(record["offset"], entry["offset"], name)
            self.assertEqual(record["length"], entry["length"], name)
            self.assertEqual(record["payload"]["sha256"], _sha256(payload), name)
            self.assertEqual(record["widening"]["fp32_sha256"],
                             _sha256(_widened(payload)), name)
            self.assertTrue(record["widening"]["pass"], name)
            self.assertEqual(record["elements"], len(payload) // 2, name)
            read = record["reads"][0]
            self.assertEqual(read["tensor"], name)
            self.assertEqual(read["offset"], entry["offset"])
            self.assertEqual(read["length"], entry["length"])
            self.assertEqual(read["sha256"], _sha256(payload))
            self.assertTrue(all(_finite_bf16(value) for value in _values(payload)), name)
        self.assertEqual(self.truth[NORM]["length"], L * 2)
        self.assertEqual(self.truth[WKV]["length"], L * D * 2)

    def test_decoy_wrong_layer_and_wrong_suffix_are_never_selected(self):
        def rename(entries):
            entries["layers.5.attn.compressor.wkv.weight"] = entries.pop(WKV)
            return entries
        checkpoint, reference, _ = build_checkpoint(self.root / "renamed", mutate=rename)
        self.assert_failure({"missing", "matrix", "binding", "tensor"},
                            self.load, checkpoint, reference)
        def drop_norm(entries):
            entries.pop(NORM)
            return entries
        checkpoint, reference, _ = build_checkpoint(self.root / "drop-norm",
                                                    mutate=drop_norm)
        self.assert_failure({"missing", "matrix", "binding", "tensor"},
                            self.load, checkpoint, reference)

    def test_wrong_dtype_shape_and_length_fail_closed(self):
        def retype(entries):
            entries[WKV]["dtype"] = "F32"
            return entries
        def reshape(entries):
            entries[WGATE]["shape"] = (D, L)
            return entries
        def norm_2d(entries):
            entries[NORM]["shape"] = (L, 1)
            return entries
        def short_header(entries):
            entries[WKV]["header_offsets"] = (
                0, len(entries[WKV]["payload"]) - 1)
            return entries
        for label, mutate in (("dtype", retype), ("shape", reshape),
                              ("norm-shape", norm_2d), ("length", short_header)):
            with self.subTest(label=label):
                checkpoint, reference, _ = build_checkpoint(
                    self.root / ("bad-" + label), mutate=mutate)
                self.assert_failure(
                    {"matrix", "shape", "descriptor", "binding", "length",
                     "row_layout", "structure", "size_mismatch"},
                    self.load, checkpoint, reference)

    def test_offset_overflow_short_read_and_shard_escape_fail_closed(self):
        def beyond(entries):
            length = len(entries[WKV]["payload"])
            entries[WKV]["header_offsets"] = (1 << 20, (1 << 20) + length)
            return entries
        checkpoint, reference, _ = build_checkpoint(self.root / "beyond", mutate=beyond)
        self.assert_failure(
            {"descriptor", "identity", "short_read", "row_layout", "offset",
             "offset_gap"},
            self.load, checkpoint, reference)

        checkpoint, reference, _ = build_checkpoint(self.root / "truncated",
                                                    truncate_role=WKV)
        self.assert_failure({"short_read", "io", "descriptor", "incomplete_buffer"},
                            self.load, checkpoint, reference)

        def missing_shard(weight_map):
            weight_map[WKV] = "missing.safetensors"
        checkpoint, reference, _ = build_checkpoint(self.root / "missing-shard",
                                                    index_mutate=missing_shard)
        self.assert_failure({"index_path", "descriptor", "identity", "io"},
                            self.load, checkpoint, reference)

        def escape(weight_map):
            weight_map[WKV] = "../evil.safetensors"
        checkpoint, reference, _ = build_checkpoint(self.root / "escape",
                                                    index_mutate=escape)
        self.assert_failure({"index_path", "descriptor", "identity"},
                            self.load, checkpoint, reference)

    # ---------------------------------------------------------- executor wire
    def test_executor_ordinary_real_state_chain_matches_reference(self):
        result = self.execute_chain(trace=False)
        self.assert_chain(result, trace=False)
        for role, name in (("wkv", WKV), ("wgate", WGATE), ("norm", NORM)):
            echo = result["echoes"][role]
            entry = self.truth[name]
            self.assertEqual(echo["name"], name)
            self.assertEqual(echo["file"], entry["file"])
            self.assertEqual(echo["offset"], entry["offset"])
            self.assertEqual(echo["length"], entry["length"])

    def test_executor_trace_real_state_chain_matches_reference(self):
        result = self.execute_chain(trace=True)
        self.assert_chain(result, trace=True)
        for position, step in enumerate(result["steps"]):
            if position % 2 == 0:
                self.assertIsNone(step["latent"])
                self.assertIsNone(step["trace_pooled"])
                self.assertIsNone(step["trace_norminput"])

    def test_parse_response_requires_descriptor_echo(self):
        process = self.invoke(self.request_for(TOKENS, True))
        self.assertEqual(process.returncode, 0, process.stderr)
        response = process.stdout
        self.tool_call("parse_response", checkpoint=str(self.checkpoint),
                       reference=str(self.reference), shape=list(SHAPE),
                       text=response, steps=STEPS, trace=True, test_shape=True)
        lines = response.splitlines()
        for index, line in enumerate(lines):
            if line.startswith(f"{VERSION} tensor key=wkv "):
                fields = line.split()
                for position, field in enumerate(fields):
                    if field.startswith("offset="):
                        fields[position] = "offset=" + str(int(field.split("=", 1)[1]) + 2)
                lines[index] = " ".join(fields)
                break
        else:
            self.fail("no wkv descriptor echo in the executor response")
        self.assert_failure({"protocol", "descriptor", "mismatch", "binding"},
                            self.tool_call, "parse_response",
                            checkpoint=str(self.checkpoint),
                            reference=str(self.reference), shape=list(SHAPE),
                            text="\n".join(lines), steps=STEPS, trace=True,
                            test_shape=True)

    def test_executor_rejects_unknown_arguments_and_wide_numbers(self):
        request = self.request_for(TOKENS, True)
        lines = request.splitlines()
        with self.subTest(label="extra-argv"):
            process = self.invoke(request, argv=["--bogus"])
            self.assertNotEqual(
                process.returncode, 0,
                f"unknown argv was accepted: stdout={process.stdout!r}")
        variants = {}
        variants["wide-d"] = ("\n".join([lines[0].replace("d=4", "d=4294967296", 1)]
                                       + lines[1:]) + "\n", None)
        variants["zero-steps"] = ("\n".join([lines[0].replace("steps=5", "steps=0")
                                             ] + lines[1:]) + "\n", None)
        variants["wide-steps"] = ("\n".join([lines[0].replace("steps=5", "steps=65")
                                             ] + lines[1:]) + "\n", None)
        variants["full-test"] = ("\n".join([lines[0].replace("test=1", "test=0")
                                            ] + lines[1:]) + "\n", None)
        variants["wrong-layer"] = ("\n".join([lines[0].replace("layer=2", "layer=3")
                                              ] + lines[1:]) + "\n", None)
        variants["unknown-head"] = ("\n".join([lines[0] + " extra=1"] + lines[1:]) + "\n",
                                    None)
        for label, change in (("dtype", ("f32", 1)), ("wide-offset", (1 << 64, 4)),
                              ("short-length", (-1, 5)),
                              ("outside-offset", (1 << 20, 4))):
            edited = list(lines)
            for index, line in enumerate(edited):
                if line.startswith("wkv bf16 "):
                    fields = line.split()
                    if label == "dtype":
                        fields[1] = change[0]
                    else:
                        delta, position = change
                        fields[position] = str(int(fields[position]) + delta)
                    edited[index] = " ".join(fields)
                    break
            variants[label] = ("\n".join(edited) + "\n", None)
        missing_input = [line for line in lines if not line.startswith("input 3 ")]
        variants["missing-input"] = ("\n".join(missing_input) + "\n", None)
        noncontiguous = [line.replace("input 2 ", "input 9 ", 1)
                         if line.startswith("input 2 ") else line for line in lines]
        variants["noncontiguous-input"] = ("\n".join(noncontiguous) + "\n", None)
        # Unreviewed D+2 wrap: a UINT64_MAX dimension with one short input line
        # must be a clean nonzero rejection, not a crash or wrap-around read.
        wrapped = lines[0].replace("d=4", "d=18446744073709551615", 1)
        variants["d-plus2-wrap"] = (
            wrapped + "\ninput 0 " + " ".join(f"{value:04x}" for value in TOKENS[0])
            + "\n", None)
        for label, (text, argv) in variants.items():
            with self.subTest(label=label):
                self.assert_rejected(self.invoke(text, argv=argv))

    def test_executor_short_and_outside_intervals_are_not_silently_read(self):
        request = self.request_for(TOKENS, False)
        lines = request.splitlines()
        for label, mutate in (
                ("short", lambda fields: fields.__setitem__(5, str(int(fields[5]) - 1))),
                ("outside", lambda fields: fields.__setitem__(4, str(1 << 20)))):
            edited = list(lines)
            for index, line in enumerate(edited):
                if line.startswith("wgate bf16 "):
                    fields = line.split()
                    mutate(fields)
                    edited[index] = " ".join(fields)
                    break
            with self.subTest(label=label):
                self.assert_rejected(self.invoke("\n".join(edited) + "\n"))

    # --------------------------------------------------------- tool run faults
    def test_fake_executor_nonzero_crash_garbage_and_empty_never_skip(self):
        faults = {
            "exit": "#!/bin/sh\nprintf 'partial'; exit 3\n",
            "crash": "#!/bin/sh\nkill -SEGV $$\n",
            "garbage": "#!/bin/sh\nprintf 'garbage\\n'\n",
            "empty": "#!/bin/sh\nexit 0\n",
        }
        for label, body in faults.items():
            path = self.root / label
            path.write_text(body)
            path.chmod(0o755)
            with self.subTest(label=label):
                self.assert_failure({"executor", "protocol", "io", "mismatch"},
                                    self.run_tool, executables=[path])

    def test_fake_executor_malformed_and_wrong_fields_fail(self):
        transforms = {
            "missing-field": "lines[4] = lines[4].replace(' ; pending_score=', ' ', 1)",
            "extra-field": "lines[4] = lines[4] + ' ; extra=00'",
            "duplicate-field": "lines[4] = lines[4] + ' ; pending_kv=00000000'",
            "bad-hex": "lines[4] = lines[4].replace('pending_kv=', 'pending_kv=G', 1)",
            "short-line": "lines[4] = lines[4][:-1]",
            "two-headers": "lines.insert(1, lines[0])",
        }
        for label, transform in transforms.items():
            path = self.fake_forward(label, transform=transform)
            with self.subTest(label=label):
                self.assert_failure({"protocol", "mismatch", "executor"},
                                    self.run_tool, executables=[path])

    def test_fake_executor_different_state_latent_or_flags_is_mismatch(self):
        transforms = {
            "state": (
                "for i, line in enumerate(lines):\n"
                "    if line.startswith('compressor-ckpt-v1 step=') and 'pending_kv=' in line:\n"
                "        head, rest = line.split('pending_kv=', 1)\n"
                "        value, sep, tail = rest.partition(' ; ')\n"
                "        value = ('1' if value[0] != '1' else '2') + value[1:]\n"
                "        lines[i] = head + 'pending_kv=' + value + sep + tail\n"
                "        break"),
            "latent": (
                "for i, line in enumerate(lines):\n"
                "    if 'latent=' in line:\n"
                "        head, rest = line.split('latent=', 1)\n"
                "        value, sep, tail = rest.partition(' ; ')\n"
                "        value = ('1' if value[0] != '1' else '2') + value[1:]\n"
                "        lines[i] = head + 'latent=' + value + sep + tail\n"
                "        break"),
            "next": (
                "head, rest = lines[4].split(' next=', 1)\n"
                "value, sep, tail = rest.partition(' completed=')\n"
                "lines[4] = head + ' next=9' + sep + tail"),
            "completed": "lines[4] = lines[4].replace('completed=0', 'completed=1', 1)",
        }
        for label, transform in transforms.items():
            path = self.fake_forward(label, transform=transform)
            expected = {"completed": {"mismatch", "protocol"}}.get(
                label, {"mismatch"})
            with self.subTest(label=label):
                self.assert_failure(expected, self.run_tool, executables=[path])

    def test_successful_response_with_stderr_is_rejected(self):
        path = self.fake_forward(
            "stderr-success",
            after="sys.stderr.write('runtime error: signed integer overflow\\n')")
        failure = self.assert_failure({"executor"}, self.run_tool, executables=[path])
        process = failure.report["processes"][-1]
        self.assertEqual(process["returncode"], 0)
        self.assertTrue(process["completed"])
        self.assertEqual(process["failure"], "stderr")
        self.assertIn("runtime error:", process["stderr"])
        parsed = parse_executor_response(process["stdout"], STEPS, False)
        self.assert_chain(parsed, trace=False)

    def test_non_utf8_faults_preserve_raw_output_and_exit(self):
        for name, stdout, stderr, status, code, reason in (
            ("bad-exit", bytes.fromhex("ff"), bytes.fromhex("fe"), 7, "executor", "exit"),
            ("bad-stdout", bytes.fromhex("ff"), b"", 0, "protocol", "encoding"),
            ("bad-stderr", b"", bytes.fromhex("fe"), 0, "executor", "stderr"),
        ):
            with self.subTest(case=name):
                path = self.root / name
                path.write_text(
                    f"#!{sys.executable}\nimport os\n"
                    f"os.write(1, {stdout!r})\nos.write(2, {stderr!r})\n"
                    f"raise SystemExit({status})\n")
                path.chmod(0o755)
                failure = self.assert_failure(
                    {code}, self.tool_call, "execute", executable=str(path))
                process = failure.report["process"]
                self.assertEqual(process["status"], "exited")
                self.assertTrue(process["completed"])
                self.assertEqual(process["returncode"], status)
                self.assertEqual(process["stdout_bytes"], stdout.hex())
                self.assertEqual(process["stderr_bytes"], stderr.hex())
                self.assertEqual(process["failure"], reason)

    def test_rejection_assertion_does_not_accept_faults(self):
        for status, stdout, stderr in (
            (0, "", ""), (-11, "", ""),
            (2, "", "compressor_ckpt_exec: AddressSanitizer fault\\n"),
            (2, "", "compressor_ckpt_exec: invalid\\nruntime error: fault\\n"),
        ):
            with self.subTest(status=status, stderr=stderr):
                with self.assertRaises(AssertionError):
                    self.assert_rejected(subprocess.CompletedProcess(
                        [], status, stdout, stderr))

    def test_executor_identity_drift_is_detected(self):
        path = self.fake_forward(
            "drifting",
            after="with open(__file__, 'a') as handle:\n"
                  "    handle.write('\\n# drift\\n')")
        self.assert_failure({"identity"}, self.run_tool, executables=[path])

    def test_report_captures_snapshot_case_steps_and_window(self):
        report = self.run_tool()
        self.assertEqual(report["plan"], "P0049")
        self.assertTrue(report["pass"])
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")
        self.assertTrue(report["test_shape"])
        self.assertEqual(report["requested_stage"], "worktree")
        self.assertEqual(report["shape"], {"dim": D, "head_dim": L})
        self.assertEqual(report["initial_state"], {
            "next_position": 0,
            "pending_kv": ["00000000"] * L,
            "pending_score": ["00000000"] * L})
        self.assertEqual(len(report["inputs"]), STEPS)
        for position, token in enumerate(TOKENS):
            self.assertEqual(
                report["inputs"][position]["sha256"],
                _sha256(b"".join(value.to_bytes(2, "little") for value in token)))

        expected = self.reference_steps(TOKENS)
        oracle = report["oracle"]
        self.assertEqual(oracle["calls"], STEPS)
        self.assertEqual(oracle["ordinary_calls"], 0)
        self.assertEqual(len(oracle["steps"]), STEPS)
        for position, (step, want) in enumerate(zip(oracle["steps"], expected)):
            with self.subTest(oracle=position):
                self.assertEqual(step["position"], position)
                self.assertEqual(step["next"], want["next"])
                self.assertEqual(step["completed"], bool(want["completed"]))
                self.assertEqual(tuple(int(value, 16) for value in step["pending_kv"]),
                                 want["pending_kv"])
                self.assertEqual(tuple(int(value, 16) for value in step["pending_score"]),
                                 want["pending_score"])
                self.assertEqual(tuple(int(value, 16) for value in step["kv"]),
                                 want["trace_kv"])
                self.assertEqual(tuple(int(value, 16) for value in step["score"]),
                                 want["trace_score"])
                if want["completed"]:
                    self.assertEqual(tuple(int(value, 16) for value in step["latent"]),
                                     want["latent"])
                    self.assertEqual(tuple(int(value, 16) for value in step["pooled"]),
                                     want["trace_pooled"])
                    self.assertEqual(tuple(int(value, 16) for value in step["norminput"]),
                                     want["trace_norminput"])
                else:
                    self.assertIsNone(step["latent"])
                    self.assertIsNone(step["pooled"])
                    self.assertIsNone(step["norminput"])

        self.assertEqual(len(report["executors"]), 1)
        executable = report["executors"][0]
        self.assertTrue(executable["pass"])
        self.assertEqual(len(executable["modes"]), 2)
        for mode in executable["modes"]:
            self.assertTrue(mode["pass"])
            trace = mode["trace"]
            self.assertIn(trace, (0, 1))
            process = mode["process"]
            self.assertEqual(process["returncode"], 0)
            self.assertEqual(process["stderr"], "")
            fields = mode["fields"]
            self.assertEqual(set(fields), {str(position) for position in range(STEPS)})
            for position, want in enumerate(expected):
                stage = fields[str(position)]
                checks = [("pending_kv", want["pending_kv"], 4),
                          ("pending_score", want["pending_score"], 4)]
                if want["completed"]:
                    checks.append(("latent", want["latent"], 2))
                if trace:
                    checks += [("trace_kv", want["trace_kv"], 4),
                               ("trace_score", want["trace_score"], 4)]
                    if want["completed"]:
                        checks += [("trace_pooled", want["trace_pooled"], 4),
                                   ("trace_norminput", want["trace_norminput"], 2)]
                self.assertEqual(set(stage), {name for name, _, _ in checks})
                for name, values, width in checks:
                    digest = _bits_sha(values, width)
                    self.assertEqual(stage[name]["expected_sha256"], digest,
                                     f"{position}.{name}")
                    self.assertEqual(stage[name]["actual_sha256"], digest,
                                     f"{position}.{name}")
                    self.assertTrue(stage[name]["pass"])

        window = report["evidence_window"]
        self.assertTrue(window["stable"])
        self.assertEqual(window["initial"], window["start"])
        self.assertEqual(window["start"], window["end"])

    def test_all_supplied_executors_share_one_oracle(self):
        report = self.tool_call(
            "run", checkpoint=str(self.checkpoint), reference=str(self.reference),
            executables=[str(item) for item in EXES], steps=STEPS,
            stage="worktree", shape=list(SHAPE), test_shape=True,
            executor_env=EXECUTOR_ENV)["report"]
        self.assertTrue(report["pass"])
        self.assertEqual(len(report["executors"]), len(EXES))
        self.assertEqual(report["oracle"]["calls"], STEPS)
        self.assertEqual(report["oracle"]["ordinary_calls"], 0)
        for executable in report["executors"]:
            self.assertTrue(executable["pass"])
            self.assertEqual(len(executable["modes"]), 2)
            for mode in executable["modes"]:
                self.assertTrue(mode["pass"])

    def test_formal_and_synthetic_are_not_faked(self):
        self.assert_failure({"argument", "dirty"}, self.run_tool,
                            stage="formal", test_shape=True)
        self.assert_failure({"argument", "dirty", "shape"}, self.run_tool,
                            stage="formal", test_shape=False)

    def test_missing_executor_and_empty_list_fail_closed(self):
        self.assert_failure({"argument"}, self.run_tool, executables=[])
        self.assert_failure({"io", "argument"}, self.run_tool,
                            executables=[self.root / "missing-executor"])

    def test_asan_preload_is_scoped_to_the_selected_child(self):
        marker = self.root / "asan-marker"
        path = self.root / "asan"
        path.write_text(f"#!/bin/sh\nprintf '%s' \"$LD_PRELOAD\" > \"{marker}\"\nexit 3\n")
        path.chmod(0o755)
        self.assert_failure(
            {"executor", "protocol", "io"}, self.run_tool, executables=[path],
            executor_env={str(path.absolute()): {"LD_PRELOAD": "/tmp/libasan.so"}})
        self.assertEqual(marker.read_text(), "/tmp/libasan.so")
        self.assertNotIn("LD_PRELOAD", os.environ)

    def test_public_cli_has_no_test_control_switches(self):
        process = subprocess.run([sys.executable, str(TOOL), "--help"],
                                 capture_output=True, text=True, timeout=120)
        self.assertEqual(process.returncode, 0, process.stderr)
        for forbidden in ("--test-shape", "--allow-dirty", "--control"):
            self.assertNotIn(forbidden, process.stdout)


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def gather(arguments):
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(CompressorCheckpointTests)
    if not arguments.case:
        return suite
    wanted = [text.replace("-", "_") for text in arguments.case]
    selected = unittest.TestSuite()
    matched = [False] * len(wanted)
    for test in iter_tests(suite):
        hits = [index for index, text in enumerate(wanted)
                if text in test.id().replace("-", "_")]
        if hits:
            selected.addTest(test)
            for index in hits:
                matched[index] = True
    if not all(matched):
        return unittest.TestSuite()
    return selected


def run_suite(suite):
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD, EXECUTOR_ENV, EXE
    parser = argparse.ArgumentParser(
        description="P0049 layer.2 Compressor checkpoint binding and parity")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--suite", choices=("all",), default="all")
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args(argv)
    EXES = [path.absolute() for path in arguments.exe]
    ASAN_EXES = {path.resolve() for path in arguments.asan_exe}
    ASAN_PRELOAD = arguments.asan_preload
    if bool(ASAN_EXES) != (ASAN_PRELOAD is not None):
        parser.error("--asan-exe and --asan-preload must be used together")
    if ASAN_PRELOAD is not None:
        if not ASAN_PRELOAD.is_file():
            parser.error("--asan-preload must name an existing library")
        if not ASAN_EXES <= {path.resolve() for path in EXES}:
            parser.error("every --asan-exe must also be passed as --exe")
    if not EXES:
        parser.error("--exe is required")
    for path in EXES:
        if not path.is_file():
            print(f"missing executor: {path}", file=sys.stderr)
            return 1
    EXECUTOR_ENV = {str(path.absolute()): {"LD_PRELOAD": str(ASAN_PRELOAD)}
                    for path in EXES if path.resolve() in ASAN_EXES}
    EXE = str(EXES[0].absolute())
    suite = gather(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    return run_suite(suite)


if __name__ == "__main__":
    sys.exit(main())
