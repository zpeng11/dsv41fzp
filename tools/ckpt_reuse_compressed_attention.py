#!/usr/bin/env python3
"""P0054 layer.2 Full-publish -> layer.3 Reuse checkpoint handoff.

One fresh composition per step publishes the source layer's same-step selection
and committed compressed rows, then consumes them from an independent layer.3
input sequence while continuing only the consumer's own local KV.  The same
composition is shared by ordinary/trace and every executor; two offline wo_a
conversions are independently verified.  Worktree evidence is not formal clean
evidence.
"""

import argparse
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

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
            exec(compile(source, str(path), "exec", dont_inherit=True),
                 module.__dict__)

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


for _name in ("tools.ckpt_compressed_attention",
              "tools.ckpt_compressed_attention_runtime",
              "tools.ckpt_full_indexer",
              "tools.ckpt_compressed_kv"):
    if _name in sys.modules:
        raise RuntimeError(f"required helper module was loaded before this tool: {_name}")

for _name in ("ref.compressed_attention_publish", "ref.reuse_compressed_attention",
              "ref.compressed_attention_runtime",
              "ref._reuse_compressed_attention_core",
              "ref.compressed_attention_selection"):
    if _name in sys.modules:
        raise RuntimeError(f"required reference module was loaded before this tool: {_name}")

_indexer = _load_helper(
    "tools.ckpt_full_indexer", "tools/ckpt_full_indexer.py")
previous = _load_helper(
    "tools.ckpt_compressed_attention", "tools/ckpt_compressed_attention.py")
ckv, base, inv = previous.ckv, previous.base, previous.inv
ConsumptionError = previous.ConsumptionError
EvidenceError = previous.EvidenceError

sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    from ref import compressed_attention_publish as ref_publish  # noqa: E402
    from ref import compressed_attention_runtime as ref_runtime  # noqa: E402
    from ref import reuse_compressed_attention as ref_reuse  # noqa: E402
    from ref.compressed_attention_selection import (  # noqa: E402
        CompressedAttentionSelection,
    )
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)

_binding = _load_helper(
    "tools._reuse_ckpt_binding", "tools/_reuse_ckpt_binding.py")
_protocol = _load_helper(
    "tools._reuse_ckpt_protocol", "tools/_reuse_ckpt_protocol.py")

PLAN = "P0054"
PROTOCOL = _binding.PROTOCOL
PROGRAM = _binding.PROGRAM
MAGIC = _binding.MAGIC
LAYER = _binding.SOURCE_LAYER
REUSE_LAYER = _binding.REUSE_LAYER
DEFAULT_STEPS = _binding.DEFAULT_STEPS
MIN_STEPS, MAX_STEPS = _binding.MIN_STEPS, _binding.MAX_STEPS
MODEL_SHAPE = _binding.MODEL_SHAPE
SMALL_SHAPES = _binding.SMALL_SHAPES
WINDOW, TOPK, RATIO = _binding.WINDOW, _binding.TOPK, _binding.RATIO
TENSOR_ORDER = previous.TENSOR_ORDER
L3_TENSOR_ORDER = _binding.L3_TENSOR_ORDER
ALL_TENSOR_ORDER = _binding.ALL_TENSOR_ORDER
DEFAULT_STAGE = "worktree"

_shape = _binding.shape
write_sequence = _binding.write_sequence
sequence_payload = _binding.sequence_payload
conversion_descriptor = _binding.conversion_descriptor
descriptor_text = _protocol.descriptor_text
_execute_cli = previous._execute_cli

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_EXECUTOR_PATH = ROOT / "tests/attn/reuse_compressed_attention_ckpt_exec.cpp"
_MODULE_INITIAL = ckv._module_identities()
_MODULE_OBJECTS = {
    name: (sys.modules[name], sys.modules[name].__loader__,
           sys.modules[name].__spec__)
    for name in _MODULE_INITIAL
}
_MODULE_OBJECTS[previous.__name__] = (
    previous, previous.__loader__, previous.__spec__)


def initial_state(model_shape=MODEL_SHAPE):
    """The canonical empty layer.2 runtime state."""
    head_dim = _binding.shape(model_shape)[3]
    return ref_runtime.CompressedAttentionRuntimeState(
        0, (0,) * head_dim, (0,) * head_dim, (), (), (), (), ())


def initial_history():
    """The empty layer.3 local SWA history."""
    return ()


def _publish_step(token, position, state, params, model_shape):
    try:
        if tuple(model_shape) == tuple(MODEL_SHAPE):
            return ref_publish.trace_compressed_attention_step_publish(
                token, position, state, params)
        return ref_publish._evaluate(
            token, position, state, params, shape=model_shape, observe=True)
    except ConsumptionError:
        raise
    except (TypeError, ValueError, ArithmeticError) as error:
        raise ConsumptionError(
            "oracle", f"Full publish position {position}: {error}") from None


def _reuse_step(token, position, history, selection, params, model_shape):
    try:
        if tuple(model_shape) == tuple(MODEL_SHAPE):
            return ref_reuse.trace_reuse_compressed_attention(
                token, position, history, selection, params)
        return ref_reuse._evaluate(
            token, position, history, selection, params,
            shape=model_shape[:6], observe=True)
    except ConsumptionError:
        raise
    except (TypeError, ValueError, ArithmeticError) as error:
        raise ConsumptionError(
            "oracle", f"Reuse position {position}: {error}") from None


def _selected(selection, position, rows):
    if not isinstance(selection, CompressedAttentionSelection):
        raise ConsumptionError("oracle", "publish did not return the selection descriptor")
    if selection.position != position:
        raise ConsumptionError("oracle", "selection position differs from the step")
    if selection.visible_rows != rows:
        raise ConsumptionError("oracle", "selection visible rows differ from the step")
    selected = tuple(selection.selected)
    expected = min(TOPK, rows)
    if len(selected) != expected:
        raise ConsumptionError("oracle", "selection slot count mismatch")
    previous_slot = -1
    for slot in selected:
        if not isinstance(slot, int) or isinstance(slot, bool):
            raise ConsumptionError("oracle", "selection slot is not an integer")
        if not 0 <= slot < rows:
            raise ConsumptionError("oracle", "selection slot is outside the visible rows")
        if slot <= previous_slot:
            raise ConsumptionError("oracle", "selection slots are not strictly ascending")
        previous_slot = slot
    return selected


def oracle_steps(tokens, binding, steps, converted, model_shape=MODEL_SHAPE,
                 progress=None):
    """One fresh publish+reuse composition per step, shared by all consumers.

    ``tokens`` and ``converted`` are ``(source, reuse)`` pairs.  The source
    layer's returned state enters the next source step, and the consumer's own
    returned current KV maintains its local history; Full hidden never enters
    the consumer.
    """
    model_shape = _binding.shape(model_shape)
    if not isinstance(tokens, (tuple, list)) or len(tokens) != 2:
        raise ConsumptionError("argument", "oracle tokens must be a (source, reuse) pair")
    if not isinstance(converted, (tuple, list)) or len(converted) != 2:
        raise ConsumptionError("argument", "oracle conversions must be a (source, reuse) pair")
    source_tokens, reuse_tokens = tokens
    converted_source, converted_reuse = converted
    dim, _, heads, head_dim, _, _, _, _ = model_shape
    if len(source_tokens) != steps or len(reuse_tokens) != steps:
        raise ConsumptionError("input", "sequence length differs from steps")
    if any(len(token) != dim for token in (*source_tokens, *reuse_tokens)):
        raise ConsumptionError("input", "token width differs from D")

    runtime_params = _binding.layer2_runtime_params(
        binding, converted_source, model_shape)
    reuse_params = _binding.layer3_params(
        binding, converted_reuse, model_shape)
    state = initial_state(model_shape)
    history_swa = initial_history()
    limit = (WINDOW - 1) * head_dim
    records = []
    for position, (source, reuse) in enumerate(zip(source_tokens, reuse_tokens)):
        started = time.monotonic()
        try:
            published_trace = _publish_step(
                source, position, state, runtime_params, model_shape)
            published = published_trace.output
            full = published.output
            state = full.state
            selection = published.selection
            latent = published_trace.latent_bf16
            completed = bool(position % RATIO)
            rows = (position + 1) // RATIO
            if state.next_position != position + 1:
                raise ConsumptionError("oracle", "Full state did not advance once")
            if (latent is not None) != completed:
                raise ConsumptionError("oracle", "Full latent completion differs from parity")
            selected = _selected(selection, position, rows)

            history = ref_reuse.ReuseCompressedAttentionHistory(
                history_swa, tuple(state.main_packed), tuple(state.main_scales))
            reuse_trace = _reuse_step(
                reuse, position, history, selection, reuse_params, model_shape)
            reuse_output = reuse_trace.output
            next_swa = (history_swa + tuple(reuse_output.current_kv_bf16))[-limit:]

            record = {
                "position": position, "next": state.next_position,
                "completed": completed, "rows": rows,
                "sel_position": selection.position,
                "sel_visible": selection.visible_rows,
                "pending_kv": tuple(state.pending_kv_bits),
                "pending_score": tuple(state.pending_score_bits),
                "main_packed": tuple(state.main_packed),
                "main_scales": tuple(state.main_scales),
                "index_packed": tuple(state.index_packed),
                "index_scales": tuple(state.index_scales),
                "swa_bf16": tuple(state.swa_bf16),
                "hidden_bf16": tuple(full.hidden_bf16),
                "current_kv_bf16": tuple(full.current_kv_bf16),
                "selected": selected,
                "reuse_swa_bf16": tuple(history_swa),
                "reuse_next_swa_bf16": tuple(next_swa),
                "reuse_hidden_bf16": tuple(reuse_output.hidden_bf16),
                "reuse_current_kv_bf16": tuple(reuse_output.current_kv_bf16),
                "reuse_rotated_q_bf16": tuple(reuse_trace.rotated_q_bf16),
                "reuse_candidates_bf16": tuple(reuse_trace.candidates_bf16),
                "reuse_indices": tuple(
                    int(value) & 0xFFFFFFFF for value in reuse_trace.indices),
                "reuse_attention_bf16": tuple(reuse_trace.attention_bf16),
                "reuse_inverse_bf16": tuple(reuse_trace.inverse_bf16),
            }
            if latent is not None:
                record["full_latent"] = tuple(latent)
            counts = _protocol.field_counts(model_shape, position)
            for name in _protocol.names(position, True):
                if len(record[name]) != counts[name]:
                    raise ConsumptionError(
                        "oracle", f"step {position}.{name}: length mismatch")
            records.append(record)
            history_swa = next_swa
            if progress is not None:
                progress("oracle_step", position=position,
                         completed=int(completed), rows=rows,
                         selected=len(selected),
                         seconds=round(time.monotonic() - started, 3))
        except ConsumptionError:
            raise
        except (TypeError, ValueError, ArithmeticError) as error:
            raise ConsumptionError(
                "oracle", f"position {position}: {error}") from None
    return records


reference_steps = oracle_steps


def _source_records(executor_sources=None):
    if executor_sources is None:
        extra_headers = sorted(
            ROOT.glob("tests/attn/reuse_compressed_attention_ckpt_*.h"))
        executor_sources = [_EXECUTOR_PATH, *extra_headers]
    sources = previous._source_records(executor_sources)
    seen = {record["path"] for record in sources}
    records = [
        ("tools/ckpt_reuse_compressed_attention.py", _SELF_PATH, _SELF_SHA256),
    ]
    for name, (_, _, _, path, digest) in _HELPERS.items():
        if name == previous.__name__:
            continue
        records.append((path.relative_to(ROOT).as_posix(), path, digest))
    for relative, path, loaded in records:
        if not path.is_file():
            raise ConsumptionError(
                "io", f"required source file is missing: {relative}")
        sha256 = previous._file_sha256(path)
        if sha256 != loaded:
            raise ConsumptionError(
                "identity", f"source changed after import: {relative}")
        if str(path) not in seen:
            sources.append({"relative": relative, "path": str(path),
                            "sha256": sha256, "loaded_sha256": loaded})
            seen.add(str(path))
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
                or previous._file_sha256(path) != digest):
            raise ConsumptionError(
                "identity", f"helper module identity changed: {name}")
    for name, (module, loader, spec) in _MODULE_OBJECTS.items():
        if (sys.modules.get(name) is not module or module.__loader__ is not loader
                or module.__spec__ is not spec):
            raise ConsumptionError(
                "identity", f"loaded module changed: {name}")
    try:
        current = ckv._module_identities()
    except RuntimeError as error:
        raise ConsumptionError("identity", str(error)) from None
    if current != _MODULE_INITIAL:
        raise ConsumptionError("identity", "loaded reference source closure changed")
    return {**current, **{
        name: {"origin": str(path), "source_sha256": digest,
               "preloaded_before_import": False,
               "source": path.relative_to(ROOT).as_posix(),
               "loader": "source-only"}
        for name, (_, _, _, path, digest) in helper_records.items()}}


def _identity(checkpoint, descriptors, executables, reference,
              executor_sources=None):
    return {"git": base._git_identity(checkpoint),
            "sources": _source_records(executor_sources),
            "modules": _modules(),
            "binaries": [base._file_identity(path) for path in executables],
            "checkpoint": base._checkpoint_metadata(
                checkpoint, descriptors, reference)}


def _hash_process(record):
    for name in ("stdout", "stderr"):
        raw = record.get(name + "_hex", "")
        data = bytes.fromhex(raw) if raw else b""
        record[name + "_length"] = len(data)
        record[name + "_sha256"] = hashlib.sha256(data).hexdigest()
    return record


def _record_executor_env(record, environment):
    record["executor_env"] = (
        {str(key): str(value) for key, value in environment.items()}
        if environment is not None else {})
    return record


def _exec(executable, arguments, context, *, environment=None, identity=None):
    try:
        process = previous._execute_cli(
            executable, arguments, context, environment=environment,
            identity=identity)
    except EvidenceError as error:
        if error.report and "process" in error.report:
            _record_executor_env(error.report["process"], environment)
            _hash_process(error.report["process"])
        raise
    _record_executor_env(process, environment)
    return _hash_process(process)


def _check_parent_environment():
    present = [name for name in base._ENV_WHITELIST if os.environ.get(name)]
    if present:
        raise ConsumptionError(
            "environment",
            "parent Python must not carry sanitizer environment "
            f"({', '.join(present)}); pass it only through executor_env")


def _write_sequence_report(path, role, tokens, model_shape):
    record = write_sequence(path, tokens, model_shape)
    record.update({
        "role": role, "elements": len(tokens) * model_shape[0],
        "per_step_sha256": [previous._bits_sha(token, 2) for token in tokens],
    })
    return record


def _verify_artifacts(*named):
    for name, record in named:
        previous._artifact_guard(record, name)


def _boundary(report, start, current, point):
    previous._boundary(report, start, current, point)


def _conversion_entry(binding, layer, converted, executable):
    weight_name, scale_name = _binding.woa_names(layer)
    weight = binding.tensors[weight_name]
    scale = binding.tensors[scale_name]
    return {
        "executor": str(executable),
        "raw": {
            "weight": {"name": weight_name, "path": weight.path,
                       "offset": weight.offset, "length": weight.length,
                       "payload_sha256": weight.payload_sha256},
            "scale": {"name": scale_name, "path": scale.path,
                      "offset": scale.offset, "length": scale.length,
                      "payload_sha256": scale.payload_sha256},
        },
        "converted": {"path": converted.path, "bytes": converted.size,
                      "sha256": converted.sha256,
                      "widened_sha256": converted.widened_sha256},
        "verification": converted.verification,
        "process": converted.process,
    }


def _initial_state_report(model_shape):
    head_dim = model_shape[3]
    return {
        "layer2": {"next_position": 0,
                   "pending_kv": ["00000000"] * head_dim,
                   "pending_score": ["00000000"] * head_dim,
                   "main_packed": [], "main_scales": [],
                   "index_packed": [], "index_scales": [], "swa_bf16": []},
        "layer3": {"swa_bf16": [], "main_packed": [], "main_scales": [],
                   "selection": None},
    }


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE, *,
        steps=DEFAULT_STEPS, stage=DEFAULT_STAGE, shape=MODEL_SHAPE,
        test_shape=False, input_tokens=None, executor_env=None,
        executor_sources=None, progress=None):
    """Run the fixed layer.2 -> layer.3 handoff; only formal+clean is formal."""
    model_shape = _binding.shape(shape)
    if stage not in ("formal", "worktree"):
        raise ConsumptionError("argument", "stage must be formal or worktree")
    if test_shape and model_shape not in SMALL_SHAPES:
        raise ConsumptionError(
            "argument", "synthetic shape is outside the executor set")
    if test_shape and stage == "formal":
        raise ConsumptionError(
            "argument", "synthetic shape cannot be formal evidence")
    if not test_shape and model_shape != MODEL_SHAPE:
        raise ConsumptionError(
            "argument", "non-test evidence fixes the model shape")
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS or steps % 2 != 1):
        raise ConsumptionError(
            "argument", f"steps must be odd in [{MIN_STEPS}, {MAX_STEPS}]")
    require_clean = stage == "formal"
    _check_parent_environment()
    tokens = _binding.normalize_tokens(input_tokens, steps, model_shape)

    def note(phase, **detail):
        if progress is not None:
            progress(phase, detail)

    report = {"plan": PLAN, "pass": False, "requested_stage": stage,
              "test_shape": bool(test_shape), "steps": steps,
              "layers": {"source": LAYER, "reuse": REUSE_LAYER},
              "tensor_count": len(ALL_TENSOR_ORDER),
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
            raise ConsumptionError(
                "io", "all executors must exist and at least one is required")
        envs = {}
        for path, value in (executor_env or {}).items():
            key = str(Path(path).absolute())
            if key in envs:
                raise ConsumptionError(
                    "argument", f"duplicate executor environment: {key}")
            if not isinstance(value, dict):
                raise ConsumptionError(
                    "argument", f"executor environment must be a mapping: {key}")
            envs[key] = {str(name): str(item) for name, item in value.items()}
        note("arguments", shape=list(model_shape), steps=steps,
             executors=len(executables), tensors=len(ALL_TENSOR_ORDER))

        current_stage = "identity_initial"
        root, revision, descriptors = _binding.selected_snapshot(
            checkpoint, reference, model_shape)
        initial = _identity(
            root, descriptors, executables, reference, executor_sources)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        base._check_clean(require_clean, initial, "initial")
        note("identity_initial", dirty=initial["git"]["dirty"])

        current_stage = "binding"
        binding = _binding.load_bindings(checkpoint, reference, model_shape)
        if binding.root != root or binding.revision != revision:
            raise ConsumptionError("identity", "binding snapshot changed")
        descriptors = {
            name: ckv.TensorDescriptor(
                tensor.name, tensor.path, tensor.offset, tensor.length,
                tensor.dtype, tensor.shape)
            for name, tensor in binding.tensors.items()}
        report.update(checkpoint=str(binding.root), revision=binding.revision,
                      layer=LAYER, reuse_layer=REUSE_LAYER,
                      shape={"dim": model_shape[0], "q_rank": model_shape[1],
                             "heads": model_shape[2],
                             "head_dim": model_shape[3],
                             "groups": model_shape[4],
                             "o_rank": model_shape[5],
                             "index_heads": model_shape[6],
                             "index_head_dim": model_shape[7]})
        report["binding"] = _binding.binding_report(binding)
        report["binding_layers"] = {
            "layer2": list(TENSOR_ORDER), "layer3": list(L3_TENSOR_ORDER)}
        generated = input_tokens is None
        report["input_recipe"] = {
            "mode": "generated" if generated else "caller",
            "generated": generated,
            "caller_supplied": not generated,
            "source": ("accepted ckpt_compressor.input_tokens deterministic BF16 recipe"
                       if generated else "caller-supplied source sequence"),
            "reuse": ("independent deterministic finite BF16 recipe for the consumer"
                      if generated else "caller-supplied reuse sequence"),
            "semantics": "two artificial finite BF16 input sequences; actual equality "
                         "is reported from bytes and is not assumed",
            "sharing": "one reference composition per step is shared by ordinary/trace "
                       "and every executor",
        }
        report["state_capacity"] = {
            "layer2": {"pending_elements": model_shape[3],
                       "compressed_rows": steps // RATIO,
                       "swa_rows": min(steps, WINDOW - 1),
                       "selection_rows": min(TOPK, steps // RATIO)},
            "layer3": {"history_rows": min(steps, WINDOW - 1),
                       "main_rows": steps // RATIO,
                       "selected_slots": min(TOPK, steps // RATIO)},
        }
        report["initial_state"] = _initial_state_report(model_shape)
        digests = _binding.payload_digests(binding)

        current_stage = "identity_start"
        start = _identity(
            root, descriptors, executables, reference, executor_sources)
        if start != initial:
            raise ConsumptionError("identity", "binding identity changed")
        base._check_clean(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        workdir = Path(tempfile.mkdtemp(prefix="p0054-reuse-compressed-attention-"))
        try:
            workdir.resolve().relative_to(root.resolve())
        except ValueError:
            pass
        else:
            raise ConsumptionError(
                "argument", "working directory is inside checkpoint")
        report["working_directory"] = str(workdir)
        report["working_artifacts"] = {
            "directory": str(workdir),
            "retention": "runtime-only temporary files; not repository evidence",
            "identities_survive_cleanup": True,
            "note": "descriptors, sequences and both converted payloads may be "
                    "removed after the run; path/bytes/sha256 records in this "
                    "report stay authoritative, and no checkpoint weight is "
                    "copied into the report",
        }
        source_sequence = _write_sequence_report(
            workdir / "source-sequence.bin", "source", tokens[0], model_shape)
        reuse_sequence = _write_sequence_report(
            workdir / "reuse-sequence.bin", "reuse", tokens[1], model_shape)
        report["sequence"] = source_sequence
        report["sequences"] = {"source": source_sequence,
                               "reuse": reuse_sequence}
        report["input_recipe"]["actual"] = {
            "source_sha256": source_sequence["sha256"],
            "reuse_sha256": reuse_sequence["sha256"],
            "equal": source_sequence["sha256"] == reuse_sequence["sha256"],
            "distinct": source_sequence["sha256"] != reuse_sequence["sha256"],
        }
        report["inputs"] = {
            "source": source_sequence, "reuse": reuse_sequence,
            "recipe": report["input_recipe"]}
        _verify_artifacts(("source sequence", source_sequence),
                          ("reuse sequence", reuse_sequence))

        converted_source = converted_reuse = None
        conversions = {}
        for layer in (LAYER, REUSE_LAYER):
            current_stage = f"conversion_before:layer{layer}"
            _boundary(report, start, _identity(
                root, descriptors, executables, reference, executor_sources),
                current_stage)
            _verify_artifacts(("source sequence", source_sequence),
                              ("reuse sequence", reuse_sequence))
            current_stage = f"conversion:layer{layer}"
            converted = _binding.convert_layer(
                executables[0], binding, layer, workdir,
                envs.get(str(executables[0])), model_shape,
                execute=_exec, progress=note)
            conversions[layer] = _conversion_entry(
                binding, layer, converted, executables[0])
            report["processes"].append(converted.process)
            if layer == LAYER:
                converted_source = converted
            else:
                converted_reuse = converted
            current_stage = f"conversion_after:layer{layer}"
            _boundary(report, start, _identity(
                root, descriptors, executables, reference, executor_sources),
                current_stage)
            _verify_artifacts(
                ("source sequence", source_sequence),
                ("reuse sequence", reuse_sequence),
                (f"layer.{layer} converted wo_a",
                 {"path": converted.path, "bytes": converted.size,
                  "sha256": converted.sha256}))
            _binding.verify_payloads(binding, digests)
            note("conversion_done", layer=layer, bytes=converted.size)
        report["conversion"] = {
            "layer2": conversions[LAYER], "layer3": conversions[REUSE_LAYER]}

        current_stage = "conversion_guard_before_oracle"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            current_stage)
        _verify_artifacts(
            ("source sequence", source_sequence),
            ("reuse sequence", reuse_sequence),
            ("layer.2 converted wo_a",
             {"path": converted_source.path, "bytes": converted_source.size,
              "sha256": converted_source.sha256}),
            ("layer.3 converted wo_a",
             {"path": converted_reuse.path, "bytes": converted_reuse.size,
              "sha256": converted_reuse.sha256}))
        current_stage = "oracle"
        expected = oracle_steps(
            tokens, binding, steps, (converted_source, converted_reuse),
            model_shape, note)
        public_entry = tuple(model_shape) == tuple(MODEL_SHAPE)
        report["oracle"] = {
            "source": (
                "ref/compressed_attention_publish.py::"
                "trace_compressed_attention_step_publish + "
                "ref/reuse_compressed_attention.py::"
                "trace_reuse_compressed_attention"
                if public_entry else
                "ref/compressed_attention_publish.py::_evaluate(observe=True) + "
                "ref/reuse_compressed_attention.py::_evaluate(observe=True)"),
            "entry": "public_trace" if public_entry else "private_observe",
            "steps": steps,
            "publish_calls": steps, "reuse_calls": steps,
            "sharing": "one fresh per-step publish+reuse composition shared by "
                       "ordinary/trace and every executor",
            "state_threading": "layer.2: each published state enters the next source "
                               "step; layer.3: only its own returned current KV "
                               "maintains the local history",
            "handoff": "the same-step formal selection and the updated committed "
                       "main-row prefix are the actual consumer materials; Full "
                       "hidden never enters the consumer",
            "cost": _protocol.cost_estimate(model_shape, steps),
            "records": [_protocol.step_report(record) for record in expected],
        }
        current_stage = "oracle_after"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            current_stage)
        _verify_artifacts(
            ("source sequence", source_sequence),
            ("reuse sequence", reuse_sequence),
            ("layer.2 converted wo_a",
             {"path": converted_source.path, "bytes": converted_source.size,
              "sha256": converted_source.sha256}),
            ("layer.3 converted wo_a",
             {"path": converted_reuse.path, "bytes": converted_reuse.size,
              "sha256": converted_reuse.sha256}))
        _binding.verify_payloads(binding, digests)
        note("oracle_done", steps=steps)

        descriptor_records = {}
        for trace in (0, 1):
            text = _protocol.descriptor_text(
                binding, steps, trace, converted_source, converted_reuse,
                model_shape, source_sequence, reuse_sequence)
            target = workdir / f"run-trace{trace}.descriptor"
            descriptor_records[trace] = previous.write_descriptor(target, text)
        report["descriptors"] = {
            str(trace): record for trace, record in descriptor_records.items()}
        _verify_artifacts(("source sequence", source_sequence),
                          ("reuse sequence", reuse_sequence))

        total = 0
        for executable in executables:
            record = {"path": str(executable),
                      "sha256": previous._file_sha256(executable),
                      "modes": [], "pass": False}
            report["executors"].append(record)
            for trace in (0, 1):
                descriptor = descriptor_records[trace]
                current_stage = f"executor_before:{executable}:trace={trace}"
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference,
                    executor_sources), current_stage)
                _verify_artifacts(
                    ("source sequence", source_sequence),
                    ("reuse sequence", reuse_sequence),
                    ("layer.2 converted wo_a",
                     {"path": converted_source.path,
                      "bytes": converted_source.size,
                      "sha256": converted_source.sha256}),
                    ("layer.3 converted wo_a",
                     {"path": converted_reuse.path,
                      "bytes": converted_reuse.size,
                      "sha256": converted_reuse.sha256}),
                    (f"run descriptor trace={trace}", descriptor))
                _binding.verify_payloads(binding, digests)
                current_stage = f"execute:{executable}:trace={trace}"
                process = _exec(
                    executable,
                    ["run", "--descriptor", descriptor["path"],
                     "--sequence-source", source_sequence["path"],
                     "--sequence-reuse", reuse_sequence["path"],
                     "--trace", str(trace)],
                    current_stage, environment=envs.get(str(executable)),
                    identity={"descriptor": descriptor,
                              "source_sequence": source_sequence,
                              "reuse_sequence": reuse_sequence})
                report["processes"].append(process)
                mode = {"trace": trace, "process": process, "pass": False}
                record["modes"].append(mode)
                current_stage = f"compare:{executable}:trace={trace}"
                parsed = _protocol.parse_response(
                    process["stdout"], steps, trace, test_shape, model_shape)
                comparisons, fields = _protocol.compare_steps(
                    parsed, expected, trace, model_shape)
                total += comparisons
                mode.update({"comparisons": comparisons,
                             "fields": fields, "pass": True})
                current_stage = f"executor_after:{executable}:trace={trace}"
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference,
                    executor_sources), current_stage)
                _verify_artifacts(
                    ("source sequence", source_sequence),
                    ("reuse sequence", reuse_sequence),
                    ("layer.2 converted wo_a",
                     {"path": converted_source.path,
                      "bytes": converted_source.size,
                      "sha256": converted_source.sha256}),
                    ("layer.3 converted wo_a",
                     {"path": converted_reuse.path,
                      "bytes": converted_reuse.size,
                      "sha256": converted_reuse.sha256}),
                    (f"run descriptor trace={trace}", descriptor))
                _binding.verify_payloads(binding, digests)
                note("executor", path=str(executable), trace=trace,
                     comparisons=comparisons)
            record["pass"] = True

        current_stage = "identity_end"
        _verify_artifacts(
            ("source sequence", source_sequence),
            ("reuse sequence", reuse_sequence),
            *((f"run descriptor trace={trace}", record)
              for trace, record in descriptor_records.items()))
        end = _identity(
            root, descriptors, executables, reference, executor_sources)
        base._check_clean(require_clean, end, "end")
        if start != end:
            raise ConsumptionError("identity", "identity drift at end")
        report["evidence_window"].update(end=end, stable=True)
        report["working_artifacts"]["removed_after_run"] = True
        shutil.rmtree(workdir, ignore_errors=True)
        git = start["git"]
        report.update({
            "pass": True, **git,
            "payload_digests": digests,
            "comparisons": {"total": total},
            "evidence_class": base._evidence_class(stage, test_shape),
            "formal_clean": bool(stage == "formal" and not git["dirty"]
                                 and report["evidence_window"]["stable"]),
        })
        note("done", comparisons=total,
             evidence_class=report["evidence_class"])
        return report
    except ConsumptionError as error:
        raise EvidenceError(
            error.code, error.detail,
            base._failure_report(report, error, current_stage)) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        raise EvidenceError(
            wrapped.code, wrapped.detail,
            base._failure_report(report, wrapped, current_stage)) from None


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0054 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], required=True,
                        type=Path)
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help="odd sequence length in [5, 63]")
    parser.add_argument("--stage", choices=("worktree", "formal"),
                        default=DEFAULT_STAGE,
                        help="formal requires a clean checkout")
    parser.add_argument("--executor-source", action="append", default=[],
                        type=Path,
                        help="executor C++ source for the identity window")
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = base._validate_report_target(args.checkpoint, args.json_path)
        report = run(args.checkpoint, args.exe, args.reference,
                     steps=args.steps, stage=args.stage,
                     executor_sources=args.executor_source or None,
                     progress=_progress)
        report["command"] = [sys.executable, *sys.argv]
        base._write_report(target, report)
    except ConsumptionError as error:
        report = (error.report
                  if isinstance(error, EvidenceError) and error.report else {
                      "plan": PLAN, "pass": False, "evidence_class": "none",
                      "formal_clean": False,
                      "failure": {"code": error.code, "detail": error.detail,
                                  "stage": "main"}})
        report["evidence_class"] = "none"
        report["formal_clean"] = False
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
                   "formal_clean": False,
                   "failure": {"code": "io", "detail": str(error),
                               "stage": "main"},
                   "command": [sys.executable, *sys.argv]}
        if target is not None:
            try:
                base._write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {error}", file=sys.stderr)
        return 2
    print(f"P0054 checkpoint {report['revision']}: "
          f"{report['tensor_count']} tensors "
          f"(layer2 {len(TENSOR_ORDER)} + layer3 {len(L3_TENSOR_ORDER)}); "
          f"{len(report['executors'])} executor(s); steps={report['steps']}; "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
