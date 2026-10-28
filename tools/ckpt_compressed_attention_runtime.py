#!/usr/bin/env python3
"""P0053 layer.2 stateful compressed-attention checkpoint integration.

One new runtime reference consumes an artificial BF16 sequence from canonical
empty state. Its returned state directly enters the following step. Ordinary,
trace and all executors share that reference; only hidden permits NaN-class
comparison. Worktree evidence is not formal clean evidence.
"""

import argparse
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if "ref.compressed_attention_runtime" in sys.modules:
    raise RuntimeError("runtime reference was loaded before this tool")

_HELPERS = {}


def _load_helper(name, relative):
    if name in sys.modules:
        raise RuntimeError(f"required helper was loaded before this tool: {name}")
    path = ROOT / relative
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()

    class SourceLoader(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"helper source changed before execution: {name}")
            module.__file__ = str(path)
            exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)

    loader = SourceLoader()
    spec = importlib.machinery.ModuleSpec(name, loader, origin=str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        loader.exec_module(module)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"helper source changed during execution: {name}")
    except BaseException:
        sys.modules.pop(name, None)
        raise
    _HELPERS[name] = (module, loader, spec, path, digest)
    return module


if "tools.ckpt_compressed_attention" in sys.modules:
    raise RuntimeError("compressed-attention helper was loaded before this tool")
_indexer = _load_helper("tools.ckpt_full_indexer", "tools/ckpt_full_indexer.py")
previous = _load_helper("tools.ckpt_compressed_attention", "tools/ckpt_compressed_attention.py")
ckv, base, inv = previous.ckv, previous.base, previous.inv
ConsumptionError, EvidenceError = previous.ConsumptionError, previous.EvidenceError
sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    from ref import compressed_attention_runtime as ref_runtime  # noqa: E402
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)

PLAN = "P0053"
PROGRAM = "compressed_attention_runtime_ckpt_exec"
PROTOCOL = "p0053-compressed-attention-runtime-ckpt-v1"
MAGIC = b"P53SEQ01"
LAYER = 2
DEFAULT_STEPS, MIN_STEPS, MAX_STEPS = 5, 5, 63
MODEL_SHAPE = previous.MODEL_SHAPE
SMALL_SHAPES = previous.SMALL_SHAPES
WINDOW, TOPK, RATIO = previous.WINDOW, previous.TOPK, previous.RATIO
TENSOR_ORDER, SHORT, STORAGE = previous.TENSOR_ORDER, previous.SHORT, previous.STORAGE
WOA, WOA_SCALE = previous.WOA, previous.WOA_SCALE
CONVERTED_WO_A = previous.CONVERTED_WO_A
TRACE_FIELDS = ("latent", "selected")
STATE_FIELDS = ("pending_kv", "pending_score", "main_packed", "main_scales",
                "index_packed", "index_scales", "swa_bf16")
FORMAL_FIELDS = (*STATE_FIELDS, "hidden_bf16", "current_kv_bf16")
_WIDTH = {"pending_kv": 4, "pending_score": 4, "main_packed": 1,
          "main_scales": 1, "index_packed": 1, "index_scales": 1,
          "swa_bf16": 2, "hidden_bf16": 2, "current_kv_bf16": 2,
          "latent": 2, "selected": 4}
_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_EXECUTOR_PATH = ROOT / "tests/attn/compressed_attention_runtime_ckpt_exec.cpp"
_MODULE_INITIAL = ckv._module_identities()
_MODULE_OBJECTS = {
    name: (sys.modules[name], sys.modules[name].__loader__, sys.modules[name].__spec__)
    for name in _MODULE_INITIAL
}
_MODULE_OBJECTS[previous.__name__] = (previous, previous.__loader__, previous.__spec__)

_shape = previous._shape
expected_layout = previous.expected_layout
_selected_snapshot = previous._selected_snapshot
load_bindings = previous.load_bindings
input_tokens = previous.input_tokens
verify_conversion = previous.verify_conversion
_load_converted = previous._load_converted
write_descriptor = previous.write_descriptor
_execute_cli = previous._execute_cli
_parse_conversion = previous._parse_conversion
_artifact_guard = previous._artifact_guard
_verify_artifacts = previous._verify_artifacts
_payload_digests = previous._payload_digests
_verify_payloads = previous._verify_payloads
_binding_report = previous._binding_report
_boundary = previous._boundary
_file_sha256 = previous._file_sha256
_bits_sha = previous._bits_sha
_hex_values = previous._hex_values
_decimal = previous._decimal
_decode_field = previous._decode_field


def initial_state(shape=MODEL_SHAPE):
    head_dim = _shape(shape)[3]
    return ref_runtime.CompressedAttentionRuntimeState(
        0, (0,) * head_dim, (0,) * head_dim, (), (), (), (), ())


def _source_records(executor_sources=None):
    sources = previous._source_records(executor_sources or [_EXECUTOR_PATH])
    if _file_sha256(_SELF_PATH) != _SELF_SHA256:
        raise ConsumptionError("identity", "runtime tool changed after import")
    sources.append({"relative": "tools/ckpt_compressed_attention_runtime.py",
                    "path": str(_SELF_PATH), "sha256": _SELF_SHA256,
                    "loaded_sha256": _SELF_SHA256})
    return sources


def _modules():
    helper_records = dict(_HELPERS)
    helper_records[_indexer._CKV_NAME] = (
        ckv, _indexer._CKV_LOADER, _indexer._CKV_SPEC,
        _indexer._CKV_PATH, _indexer._CKV_SHA256)
    for name, (module, loader, spec, path, digest) in helper_records.items():
        if (sys.modules.get(name) is not module or module.__loader__ is not loader
                or module.__spec__ is not spec or spec.loader is not loader
                or Path(spec.origin) != path or Path(module.__file__) != path
                or _file_sha256(path) != digest):
            raise ConsumptionError("identity", f"helper module identity changed: {name}")
    for name, (module, loader, spec) in _MODULE_OBJECTS.items():
        if (sys.modules.get(name) is not module or module.__loader__ is not loader
                or module.__spec__ is not spec):
            raise ConsumptionError("identity", f"loaded module changed: {name}")
    try:
        current = ckv._module_identities()
    except RuntimeError as error:
        raise ConsumptionError("identity", str(error)) from None
    if current != _MODULE_INITIAL:
        raise ConsumptionError("identity", "loaded runtime source closure changed")
    return {**current, **{name: {"origin": str(path), "source_sha256": digest,
                                "preloaded_before_import": False,
                                "source": path.relative_to(ROOT).as_posix(),
                                "loader": "source-only"}
                          for name, (_, _, _, path, digest) in helper_records.items()}}


def _identity(checkpoint, descriptors, executables, reference, executor_sources=None):
    return {"git": base._git_identity(checkpoint),
            "sources": _source_records(executor_sources), "modules": _modules(),
            "binaries": [base._file_identity(path) for path in executables],
            "checkpoint": base._checkpoint_metadata(checkpoint, descriptors, reference)}


def _replace_head(text):
    head, rest = text.split("\n", 1)
    if head.count(previous.PROTOCOL) != 1:
        raise ConsumptionError("protocol", "binding descriptor head changed")
    return head.replace(previous.PROTOCOL, PROTOCOL) + "\n" + rest


def conversion_descriptor(binding, output, shape=MODEL_SHAPE):
    return _replace_head(previous.conversion_descriptor(binding, output, shape))


def descriptor_text(binding, steps, trace, converted, shape, sequence):
    return _replace_head(previous.descriptor_text(
        binding, steps, trace, converted, shape, sequence))


def sequence_payload(tokens, shape=MODEL_SHAPE):
    dim = _shape(shape)[0]
    if any(len(token) != dim for token in tokens):
        raise ConsumptionError("input", "token width differs from D")
    body = b"".join(int(code).to_bytes(2, "little")
                    for token in tokens for code in token)
    return MAGIC + struct.pack("<II", len(tokens), 0) + body


def write_sequence(path, tokens, shape=MODEL_SHAPE):
    payload = sequence_payload(tokens, shape)
    target = Path(path).absolute()
    with target.open("xb") as output:
        output.write(payload)
    return {"path": str(target), "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(), "steps": len(tokens)}


def _field_counts(shape, position):
    dim, _, _, head_dim, _, _, _, index_dim = _shape(shape)
    rows = (position + 1) // RATIO
    return {"pending_kv": head_dim, "pending_score": head_dim,
            "main_packed": rows * head_dim // 2,
            "main_scales": rows * head_dim // 16,
            "index_packed": rows * index_dim // 2,
            "index_scales": rows * index_dim // 32,
            "swa_bf16": min(position + 1, WINDOW - 1) * head_dim,
            "hidden_bf16": dim, "current_kv_bf16": head_dim,
            "latent": head_dim, "selected": min(TOPK, rows)}


def _names(position, trace):
    names = list(FORMAL_FIELDS)
    if trace:
        if position % RATIO:
            names.append("latent")
        names.append("selected")
    return names


def oracle_steps(tokens, binding, steps, converted, shape=MODEL_SHAPE, progress=None):
    shape = _shape(shape)
    if len(tokens) != steps or any(len(token) != shape[0] for token in tokens):
        raise ConsumptionError("input", "token shape differs from requested sequence")
    params = ref_runtime.CompressedAttentionRuntimeParams(
        previous._compressor_params(binding), previous._compressed_params(binding),
        previous._attention_params(binding, converted, shape))
    state = initial_state(shape)
    records = []
    for position, token in enumerate(tokens):
        started = time.monotonic()
        try:
            trace = ref_runtime._evaluate(
                token, position, state, params, shape=shape, observe=True)
            output = trace.output
            state = output.state
            if (state.next_position != position + 1
                    or (trace.latent_bf16 is not None) != bool(position % RATIO)):
                raise ConsumptionError("oracle", "runtime progress/completion mismatch")
            record = {"position": position, "next": state.next_position,
                      "completed": bool(position % RATIO),
                      "rows": (position + 1) // RATIO,
                      "pending_kv": tuple(state.pending_kv_bits),
                      "pending_score": tuple(state.pending_score_bits),
                      "main_packed": tuple(state.main_packed),
                      "main_scales": tuple(state.main_scales),
                      "index_packed": tuple(state.index_packed),
                      "index_scales": tuple(state.index_scales),
                      "swa_bf16": tuple(state.swa_bf16),
                      "hidden_bf16": tuple(output.hidden_bf16),
                      "current_kv_bf16": tuple(output.current_kv_bf16),
                      "selected": tuple(trace.selected)}
            if trace.latent_bf16 is not None:
                record["latent"] = tuple(trace.latent_bf16)
            counts = _field_counts(shape, position)
            for name in _names(position, True):
                if len(record[name]) != counts[name]:
                    raise ConsumptionError("oracle", f"step {position}.{name}: length mismatch")
            records.append(record)
            if progress is not None:
                progress("oracle_step", position=position, completed=int(record["completed"]),
                         rows=record["rows"], seconds=round(time.monotonic() - started, 3))
        except ConsumptionError:
            raise
        except (TypeError, ValueError, ArithmeticError) as error:
            raise ConsumptionError("oracle", f"position {position}: {error}") from None
    return records


def parse_response(text, binding, steps, trace, test_shape=False, shape=MODEL_SHAPE):
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    if binding is not None and shape == MODEL_SHAPE:
        shape = tuple(binding.shape)
    shape = _shape(shape)
    lines = text.splitlines()
    if len(lines) != steps + 1:
        raise ConsumptionError("protocol", "response line count mismatch")
    header = lines[0].split(" ")
    if len(header) != 14 or header[:2] != [PROTOCOL, "response"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = base._pairs(header[2:], {
        "op", "layer", "d", "r", "a", "l", "g", "o", "h", "i", "steps", "trace"})
    if fields["op"] != "run":
        raise ConsumptionError("protocol", "response op mismatch")
    for name, wanted in zip(("layer", "d", "r", "a", "l", "g", "o", "h", "i", "steps", "trace"),
                            (LAYER, *shape, steps, int(trace))):
        if _decimal(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"response {name} mismatch")
    results = []
    for position, line in enumerate(lines[1:]):
        parts = line.split(" ; ")
        words = parts[0].split(" ")
        if (len(words) != 3 or words[:2] != [PROTOCOL, "step"]
                or _decimal(words[2], "position") != position):
            raise ConsumptionError("protocol", f"step {position}: malformed position")
        names = _names(position, trace)
        meta = base._pairs(parts[1:], {"next", "completed", "rows", *names})
        record = {"position": position}
        for name, wanted in (("next", position + 1), ("completed", position % RATIO),
                             ("rows", (position + 1) // RATIO)):
            record[name] = _decimal(meta[name], name)
            if record[name] != wanted:
                raise ConsumptionError("protocol", f"step {position}.{name}: progression mismatch")
        counts = _field_counts(shape, position)
        for name in names:
            record[name] = _decode_field(meta[name], name, counts[name], _WIDTH[name])
        results.append(record)
    return results


def compare_steps(parsed, expected, trace, shape=MODEL_SHAPE):
    if len(parsed) != len(expected):
        raise ConsumptionError("protocol", "comparison step count mismatch")
    total, reports = 0, {}
    for got, want in zip(parsed, expected):
        for name in ("position", "next", "completed", "rows"):
            if got[name] != want[name]:
                raise ConsumptionError("mismatch", f"step {want['position']}.{name}: differs")
        fields = {}
        for name in _names(want["position"], trace):
            compare = previous._compare_nan_class if name == "hidden_bf16" else base._compare_values
            fields[name] = compare(name, want[name], got[name], _WIDTH[name])
        total += sum(value["elements"] for value in fields.values())
        reports[str(want["position"])] = fields
    return total, reports


def _step_report(record):
    return {**{name: record[name] for name in ("position", "next", "completed", "rows")},
            **{name: _hex_values(record[name], _WIDTH[name])
               for name in _names(record["position"], True)}}


def cost_estimate(shape=MODEL_SHAPE, steps=DEFAULT_STEPS):
    result = previous.cost_estimate(shape, steps)
    dim, _, _, head_dim, *_ = _shape(shape)
    result["runtime_compressor_macs"] = 2 * dim * head_dim * steps
    result["note"] = "static operation estimate only; not a timing or performance claim"
    return result


def _convert(executable, binding, workdir, environment, shape, progress=None):
    output = Path(workdir) / CONVERTED_WO_A
    descriptor_path = Path(workdir) / "convert-woa.descriptor"
    text = conversion_descriptor(binding, output, shape)
    descriptor = write_descriptor(descriptor_path, text)
    _artifact_guard(descriptor, "convert descriptor")
    if progress is not None:
        progress("conversion", executor=str(executable))
    process = _execute_cli(
        executable, ["convert-woa", "--descriptor", str(descriptor_path)],
        "convert-woa", environment=environment, identity=descriptor)
    try:
        _artifact_guard(descriptor, "convert descriptor after")
        if not output.is_file():
            raise ConsumptionError(
                "conversion", "executor did not create the converted payload")
        declared = _parse_conversion(process["stdout"])
        if declared != output.stat().st_size:
            raise ConsumptionError(
                "conversion", "declared and actual byte lengths differ")
        verification = verify_conversion(binding, output, shape)
        return _load_converted(output, binding, process, verification, shape)
    except EvidenceError:
        raise
    except ConsumptionError as error:
        raise EvidenceError(error.code, error.detail,
                            {"process": process}) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        raise EvidenceError(wrapped.code, wrapped.detail,
                            {"process": process}) from None


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE, *,
        steps=DEFAULT_STEPS, stage="formal", shape=MODEL_SHAPE, test_shape=False,
        executor_env=None, executor_sources=None, progress=None):
    shape = _shape(shape)
    if stage not in ("formal", "worktree"):
        raise ConsumptionError("argument", "stage must be formal or worktree")
    if test_shape and shape not in SMALL_SHAPES:
        raise ConsumptionError("argument", "synthetic shape is outside the executor set")
    if test_shape and stage == "formal":
        raise ConsumptionError("argument", "synthetic shape cannot be formal evidence")
    if not test_shape and shape != MODEL_SHAPE:
        raise ConsumptionError("argument", "non-test evidence fixes the model shape")
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS or steps % 2 != 1):
        raise ConsumptionError(
            "argument", f"steps must be odd in [{MIN_STEPS}, {MAX_STEPS}]")
    require_clean = stage == "formal"

    def note(phase, **detail):
        if progress is not None:
            progress(phase, detail)

    report = {"plan": PLAN, "pass": False, "requested_stage": stage,
              "test_shape": bool(test_shape), "steps": steps,
              "evidence_class": "none", "processes": [], "executors": [],
              "environment_contract": "ENV-A",
              "environment": {"platform": platform.platform(),
                              "machine": platform.machine(),
                              "python": platform.python_version(),
                              "byteorder": sys.byteorder}}
    current_stage = "arguments"
    try:
        if isinstance(executables, (str, os.PathLike)):
            executables = [executables]
        executables = [Path(path).absolute() for path in executables]
        if not executables or any(not path.is_file() for path in executables):
            raise ConsumptionError("io", "at least one existing executor is required")
        envs = {str(Path(path).absolute()): dict(value)
                for path, value in (executor_env or {}).items()}
        tokens = input_tokens(steps, shape)
        for position, token in enumerate(tokens):
            base._widen_bf16(token, f"input[{position}]")
        note("arguments", shape=list(shape), steps=steps, executors=len(executables))

        current_stage = "identity_initial"
        root, revision, descriptors = _selected_snapshot(checkpoint, reference, shape)
        initial = _identity(root, descriptors, executables, reference, executor_sources)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        base._check_clean(require_clean, initial, "initial")
        note("identity_initial", dirty=initial["git"]["dirty"])

        current_stage = "binding"
        binding = load_bindings(checkpoint, reference, shape)
        if binding.root != root or binding.revision != revision:
            raise ConsumptionError("identity", "binding snapshot changed")
        descriptors = {name: ckv.TensorDescriptor(
            tensor.name, tensor.path, tensor.offset, tensor.length,
            tensor.dtype, tensor.shape) for name, tensor in binding.tensors.items()}
        report.update(checkpoint=str(binding.root), revision=binding.revision,
                      layer=LAYER,
                      shape={"dim": shape[0], "q_rank": shape[1], "heads": shape[2],
                             "head_dim": shape[3], "groups": shape[4],
                             "o_rank": shape[5], "index_heads": shape[6],
                             "index_head_dim": shape[7]})
        report["binding"] = _binding_report(binding)
        report["input_recipe"] = {
            "source": "ckpt_compressor.input_tokens accepted deterministic BF16 recipe",
            "semantics": "artificial finite BF16 token activations; x is shared by "
                         "Compressor and attention at each step",
        }
        report["inputs"] = [
            {"position": position, "elements": shape[0],
             "codes": [f"{code:04x}" for code in token],
             "sha256": _bits_sha(token, 2)}
            for position, token in enumerate(tokens)]
        report["state_capacity"] = {"pending_elements": shape[3],
                                    "compressed_rows": steps // RATIO,
                                    "swa_rows": min(steps, WINDOW - 1)}
        report["initial_state"] = {"next_position": 0,
                                   "pending_kv": ["00000000"] * shape[3],
                                   "pending_score": ["00000000"] * shape[3],
                                   "main_packed": [], "main_scales": [],
                                   "index_packed": [], "index_scales": [], "swa_bf16": []}
        digests = _payload_digests(binding)

        current_stage = "identity_start"
        start = _identity(root, descriptors, executables, reference, executor_sources)
        if start != initial:
            raise ConsumptionError("identity", "binding identity changed")
        base._check_clean(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        workdir = Path(tempfile.mkdtemp(prefix="p0053-compressed-attention-runtime-"))
        try:
            workdir.resolve().relative_to(root.resolve())
        except ValueError:
            pass
        else:
            raise ConsumptionError("argument", "working directory is inside checkpoint")
        report["working_directory"] = str(workdir)
        report["working_artifacts"] = {
            "directory": str(workdir),
            "retention": "runtime-only temporary files; not repository evidence",
            "identities_survive_cleanup": True,
            "note": "descriptor, sequence and converted payload may be removed "
                    "after the run; path/bytes/sha256 records in this report stay "
                    "authoritative, and no checkpoint weight is copied into the report",
        }
        sequence = write_sequence(workdir / "sequence.bin", tokens, shape)
        report["sequence"] = sequence
        _verify_artifacts(sequence)

        current_stage = "conversion_before"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_before")
        _verify_artifacts(sequence)
        current_stage = "conversion"
        converted = _convert(executables[0], binding, workdir,
                             envs.get(str(executables[0])), shape, note)
        report["conversion"] = {
            "executor": str(executables[0]),
            "raw": {
                "weight": {"name": WOA, "path": binding.tensors[WOA].path,
                           "offset": binding.tensors[WOA].offset,
                           "length": binding.tensors[WOA].length,
                           "payload_sha256": binding.tensors[WOA].payload_sha256},
                "scale": {"name": WOA_SCALE,
                          "path": binding.tensors[WOA_SCALE].path,
                          "offset": binding.tensors[WOA_SCALE].offset,
                          "length": binding.tensors[WOA_SCALE].length,
                          "payload_sha256": binding.tensors[WOA_SCALE].payload_sha256},
            },
            "converted": {"path": converted.path, "bytes": converted.size,
                          "sha256": converted.sha256,
                          "widened_sha256": converted.widened_sha256},
            "verification": converted.verification,
            "process": converted.process,
        }
        report["processes"].append(converted.process)
        current_stage = "conversion_after"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_after")
        _verify_artifacts(sequence, converted)
        _verify_payloads(binding, digests)
        note("conversion_done", bytes=converted.size)

        current_stage = "oracle_before"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_before")
        _verify_artifacts(sequence, converted)
        current_stage = "oracle"
        expected = oracle_steps(tokens, binding, steps, converted, shape, note)
        report["oracle"] = {
            "source": "ref/compressed_attention_runtime.py::_evaluate(observe=True)",
            "steps": steps, "runtime_calls": steps,
            "state_threading": "previous returned output.state is the next call input",
            "reuse": "one fresh per-step composition shared by ordinary/trace and "
                     "every executor",
            "cost": cost_estimate(shape, steps),
            "records": [_step_report(record) for record in expected],
        }
        current_stage = "oracle_after"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_after")
        _verify_artifacts(sequence, converted)
        _verify_payloads(binding, digests)
        note("oracle_done", steps=steps)

        total = 0
        descriptors_text = {}
        for trace in (0, 1):
            text = descriptor_text(binding, steps, trace, converted, shape, sequence)
            target = workdir / f"run-trace{trace}.descriptor"
            descriptors_text[trace] = write_descriptor(target, text)
        _verify_artifacts(sequence, converted, descriptors_text)
        for executable in executables:
            record = {"path": str(executable), "sha256": _file_sha256(executable),
                      "modes": [], "pass": False}
            report["executors"].append(record)
            for trace in (0, 1):
                descriptor = descriptors_text[trace]
                current_stage = f"executor_before:{executable}:trace={trace}"
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference, executor_sources),
                    current_stage)
                _verify_artifacts(sequence, converted, descriptors_text)
                _verify_payloads(binding, digests)
                current_stage = f"execute:{executable}:trace={trace}"
                process = _execute_cli(
                    executable,
                    ["run", "--descriptor", descriptor["path"],
                     "--sequence", sequence["path"], "--trace", str(trace)],
                    current_stage, environment=envs.get(str(executable)),
                    identity={"descriptor": descriptor, "sequence": sequence})
                report["processes"].append(process)
                mode = {"trace": trace, "process": process, "pass": False}
                record["modes"].append(mode)
                current_stage = f"compare:{executable}:trace={trace}"
                parsed = parse_response(process["stdout"], binding, steps, trace,
                                        test_shape, shape)
                comparisons, fields = compare_steps(parsed, expected, trace, shape)
                total += comparisons
                mode.update({"comparisons": comparisons, "fields": fields, "pass": True})
                current_stage = f"executor_after:{executable}:trace={trace}"
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference, executor_sources),
                    current_stage)
                _verify_artifacts(sequence, converted, descriptors_text)
                _verify_payloads(binding, digests)
                note("executor", path=str(executable), trace=trace,
                     comparisons=comparisons)
            record["pass"] = True

        current_stage = "identity_end"
        _verify_artifacts(sequence, converted, descriptors_text)
        end = _identity(root, descriptors, executables, reference, executor_sources)
        base._check_clean(require_clean, end, "end")
        if start != end:
            raise ConsumptionError("identity", "identity drift at end")
        report["evidence_window"].update(end=end, stable=True)
        report["working_artifacts"]["removed_after_run"] = True
        shutil.rmtree(workdir, ignore_errors=True)
        report.update({"pass": True, **start["git"], "payload_digests": digests,
                       "comparisons": {"total": total},
                       "evidence_class": base._evidence_class(stage, test_shape)})
        note("done", comparisons=total, evidence_class=report["evidence_class"])
        return report
    except ConsumptionError as error:
        raise EvidenceError(error.code, error.detail,
                            base._failure_report(report, error, current_stage)) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        raise EvidenceError(wrapped.code, wrapped.detail,
                            base._failure_report(report, wrapped, current_stage)) from None


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0053 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], required=True, type=Path)
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help="odd sequence length in [5, 63]")
    parser.add_argument("--stage", choices=("formal", "worktree"), default="formal",
                        help="worktree is explicitly non-formal")
    parser.add_argument("--executor-source", action="append", default=[], type=Path,
                        help="executor C++ source for the identity window")
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = base._validate_report_target(args.checkpoint, args.json_path)
        report = run(args.checkpoint, args.exe, args.reference, steps=args.steps,
                     stage=args.stage, executor_sources=args.executor_source or None,
                     progress=_progress)
        report["command"] = [sys.executable, *sys.argv]
        base._write_report(target, report)
    except ConsumptionError as error:
        report = (error.report
                  if isinstance(error, EvidenceError) and error.report else {
                      "plan": PLAN, "pass": False, "evidence_class": "none",
                      "failure": {"code": error.code, "detail": error.detail,
                                  "stage": "main"}})
        report["evidence_class"] = "none"
        report["command"] = [sys.executable, *sys.argv]
        if target is not None:
            try:
                base._write_report(target, report)
            except OSError as failure:
                print(f"RESULT FAIL {error}; report: {failure}", file=sys.stderr)
                return 2
        print(f"RESULT FAIL {error}", file=sys.stderr)
        return 2 if error.code in ("argument", "io", "dirty", "identity") else 1
    except OSError as error:
        failure = {"plan": PLAN, "pass": False, "evidence_class": "none",
                   "failure": {"code": "io", "detail": str(error), "stage": "main"},
                   "command": [sys.executable, *sys.argv]}
        if target is not None:
            try:
                base._write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {error}", file=sys.stderr)
        return 2
    print(f"P0053 checkpoint {report['revision']}: {len(TENSOR_ORDER)} tensors; "
          f"{len(report['executors'])} executor(s); steps={report['steps']}; "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
