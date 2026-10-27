#!/usr/bin/env python3
"""P0050 layer.2 Compressor-to-compressed-rows checkpoint verification.

One fresh reference sequence is reused by ordinary/trace and every executor.
The accepted Compressor tool supplies bounded reads, source-only imports and
identity primitives, not an old numeric report or its verification pipeline.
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
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_EXTRA_PATHS = (Path(__file__).resolve(), ROOT / "tests/attn/compressed_kv_ckpt_exec.cpp")
_EXTRA_INITIAL = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in _EXTRA_PATHS}

_BASE_NAME = "tools.ckpt_compressor"
_BASE_PATH = ROOT / "tools/ckpt_compressor.py"
_BASE_SOURCE = _BASE_PATH.read_bytes()
_BASE_SHA256 = hashlib.sha256(_BASE_SOURCE).hexdigest()
if _BASE_NAME in sys.modules:
    raise RuntimeError(f"required loader was loaded before this tool: {_BASE_NAME}")


class _BaseSourceLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if hashlib.sha256(_BASE_PATH.read_bytes()).hexdigest() != _BASE_SHA256:
            raise RuntimeError("Compressor loader source changed before execution")
        module.__file__ = str(_BASE_PATH)
        exec(compile(_BASE_SOURCE, str(_BASE_PATH), "exec", dont_inherit=True), module.__dict__)


_BASE_LOADER = _BaseSourceLoader()
_BASE_SPEC = importlib.machinery.ModuleSpec(_BASE_NAME, _BASE_LOADER, origin=str(_BASE_PATH))
base = importlib.util.module_from_spec(_BASE_SPEC)
sys.modules[_BASE_NAME] = base
try:
    _BASE_LOADER.exec_module(base)
    if base._DISK_BEFORE_IMPORT[_BASE_PATH] != _BASE_SHA256:
        raise RuntimeError("Compressor loader source changed during bootstrap")
except BaseException:
    sys.modules.pop(_BASE_NAME, None)
    raise

sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    from ref import compressed_kv as ref_compressed_kv  # noqa: E402
    from ref import dequant as ref_dequant  # noqa: E402
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)

ConsumptionError = base.ConsumptionError
EvidenceError = base.EvidenceError
inv = base.inv
bounded = base.bounded
TensorDescriptor = base.TensorDescriptor
TensorBinding = base.TensorBinding
Binding = base.Binding
PLAN = "P0050"
LAYER = 2
MODEL_SHAPE = (5120, 512, 128)
WKV, WGATE, NORM = base.TENSOR_ORDER
WK = "layers.2.attn.indexer.wk.weight"
KNORM = "layers.2.attn.indexer.k_norm.weight"
TENSOR_ORDER = (WKV, WGATE, NORM, WK, KNORM)
SHORT = dict(base.SHORT, **{WK: "wk", KNORM: "knorm"})
PROTOCOL = "compressed-kv-ckpt-v1"
DEFAULT_STEPS = 5
MIN_STEPS, MAX_STEPS = 5, 63
_FIELD_WIDTH = {"pending_kv": 4, "pending_score": 4, "latent": 2,
                "main_packed": 1, "main_scales": 1, "index_packed": 1,
                "index_scales": 1, "index_projected_bf16": 2,
                "index_normalized_bf16": 2, "index_rotated_bf16": 2,
                "main_rotated_bf16": 2}
_SEAMS = ("index_projected_bf16", "index_normalized_bf16", "index_rotated_bf16", "main_rotated_bf16")
_ROWS = ("main_packed", "main_scales", "index_packed", "index_scales")


def _module_identities():
    if (sys.modules.get(_BASE_NAME) is not base or base.__loader__ is not _BASE_LOADER
            or base.__spec__ is not _BASE_SPEC or _BASE_SPEC.loader is not _BASE_LOADER
            or Path(_BASE_SPEC.origin) != _BASE_PATH or Path(base.__file__) != _BASE_PATH):
        raise RuntimeError("Compressor loader module identity changed")
    return {**base._module_identities(), _BASE_NAME: {
        "origin": str(_BASE_PATH), "source_sha256": _BASE_SHA256,
        "preloaded_before_import": False, "source": "tools/ckpt_compressor.py",
        "loader": "source-only"}}


_MODULE_INITIAL = _module_identities()
_MODULE_OBJECTS = {name: (sys.modules[name], sys.modules[name].__loader__, sys.modules[name].__spec__)
                   for name in _MODULE_INITIAL}


def _shape(shape):
    try:
        dimensions = tuple(shape)
    except TypeError as error:
        raise ConsumptionError("argument", "shape must contain D, L, I") from error
    if len(dimensions) != 3:
        raise ConsumptionError("argument", "shape must contain D, L, I")
    if any(not isinstance(v, int) or isinstance(v, bool) for v in dimensions):
        raise ConsumptionError("argument", "shape dimensions must be integers")
    dim, head, index = dimensions
    if dim <= 0 or head < 64 or head % 16 or index < 64 or index % 32 or index > 1 << 24:
        raise ConsumptionError("argument", "shape exceeds component domains")
    return dim, head, index


def expected_layout(shape=MODEL_SHAPE):
    dim, head, index = _shape(shape)
    return {**base.expected_layout((dim, head)),
            WK: ("bfloat16", (index, head), "BF16", index * head * 2),
            KNORM: ("bfloat16", (index,), "BF16", index * 2)}


def _selected_snapshot(checkpoint, reference, shape):
    dim, head, _ = _shape(shape)
    root, revision, descriptors = base._selected_snapshot(checkpoint, reference, (dim, head))
    try:
        with (root / inv.INDEX_NAME).open(encoding="utf-8") as source:
            index = json.load(source, object_pairs_hook=inv._reject_duplicates,
                              parse_constant=inv._reject_constant)
        for name in (WK, KNORM):
            shard_name = index["weight_map"].get(name)
            if shard_name is None:
                raise ConsumptionError("matrix", f"missing {name}")
            shard = inv.read_header(root / bounded._basename(shard_name))
            entries = [entry for entry in shard.entries if entry.name == name]
            if len(entries) != 1:
                raise ConsumptionError("matrix", f"missing unique {name}")
            entry = entries[0]
            runtime, wanted_shape, storage, wanted_bytes = expected_layout(shape)[name]
            expected = inv.Expected(name, wanted_shape, (storage,), runtime, "P0050 fixed layer.2 binding", None)
            bounded._checked(inv.compare({name: expected}, {name: (shard, entry)})[0])
            if entry.dtype != storage or tuple(entry.shape) != wanted_shape or entry.end-entry.begin != wanted_bytes:
                raise ConsumptionError("matrix", f"{name}: dtype, shape or byte length mismatch")
            descriptors[name] = TensorDescriptor(name, str(Path(shard.path).absolute()),
                shard.data_start+entry.begin, wanted_bytes, entry.dtype, tuple(entry.shape))
    except ConsumptionError:
        raise
    except inv.CheckError as error:
        raise ConsumptionError(error.code, error.detail) from None
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ConsumptionError("structure", str(error)) from None
    return root, revision, descriptors


def load_bindings(checkpoint, reference=inv.DEFAULT_REFERENCE, shape=MODEL_SHAPE):
    shape = _shape(shape)
    root, revision, descriptors = _selected_snapshot(checkpoint, reference, shape)
    tensors = {}
    for name in TENSOR_ORDER:
        descriptor = descriptors[name]
        data, read = base._read_interval(descriptor)
        codes = base._codes_from_bytes(data, name)
        if len(codes) != base._product(descriptor.shape):
            raise ConsumptionError("row_layout", f"{name}: element count mismatch")
        _, widened = base._widen_bf16(codes, name)
        tensors[name] = TensorBinding(descriptor.name, descriptor.path, descriptor.offset,
            descriptor.length, descriptor.dtype, descriptor.shape, codes,
            hashlib.sha256(data).hexdigest(), widened, read)
    return Binding(root, revision, shape, tensors)


def input_tokens(steps, shape=MODEL_SHAPE):
    dim, head, _ = _shape(shape)
    return base.input_tokens(steps, (dim, head))


def initial_state(shape=MODEL_SHAPE):
    _, head, _ = _shape(shape)
    return 0, (0,) * head, (0,) * head


def _field_counts(shape):
    _, head, index = _shape(shape)
    return {"pending_kv": head, "pending_score": head, "latent": head,
            "main_packed": head//2, "main_scales": head//16,
            "index_packed": index//2, "index_scales": index//32,
            "index_projected_bf16": index, "index_normalized_bf16": index,
            "index_rotated_bf16": index, "main_rotated_bf16": head}


def _reconstruct(step, shape):
    _, head, index = _shape(shape)
    results = {}
    for prefix, length, group, decoder in (
            ("main", head, 16, ref_dequant.dequantize_main_kv),
            ("index", index, 32, ref_dequant.dequantize_index_k)):
        results[prefix+"_reconstructed_bf16"] = decoder(
            ref_dequant.Tensor(step[prefix+"_packed"], (length//2,)),
            ref_dequant.Tensor(step[prefix+"_scales"], (length//group,)), output="bf16").data
    return results


def oracle_steps(tokens, binding, steps, shape=MODEL_SHAPE):
    dim, head, index = _shape(shape)
    if len(tokens) != steps or any(len(token) != dim for token in tokens):
        raise ConsumptionError("input", "token shape differs from requested sequence")
    compressor_params = base.ref_compressor.CompressorParams(
        binding.tensors[WKV].codes, binding.tensors[WGATE].codes, binding.tensors[NORM].codes)
    params = ref_compressed_kv.CompressedKvParams(binding.tensors[WK].codes, binding.tensors[KNORM].codes)
    state = base.ref_compressor.CompressorState(*initial_state(shape))
    results = []
    for position, token in enumerate(tokens):
        try:
            if tuple(shape) == MODEL_SHAPE:
                step = base.ref_compressor.compressor_step(token, position, state, compressor_params)
            else:
                step = base.ref_compressor._compressor_step(token, position, state, compressor_params,
                    dim=dim, head_dim=head)
            state = step.state
            completed = step.latent_bf16 is not None
            if state.next_position != position+1 or completed != bool(position%2):
                raise ConsumptionError("oracle", "Compressor completion/state mismatch")
            record = {"position": position, "next": state.next_position, "completed": completed,
                      "pending_kv": tuple(state.pending_kv_bits), "pending_score": tuple(state.pending_score_bits)}
            if completed:
                if tuple(shape) == MODEL_SHAPE:
                    trace = ref_compressed_kv.trace_compressed_kv(step.latent_bf16, position, params)
                else:
                    trace = ref_compressed_kv._compressed_kv(step.latent_bf16, position, params,
                        head_dim=head, index_head_dim=index, observe=True)
                output = trace.output
                record.update(latent=tuple(step.latent_bf16), start=output.location.group_start_position,
                              slot=output.location.cache_slot)
                record.update({name: tuple(getattr(output, name)) for name in _ROWS})
                record.update({name: tuple(getattr(trace, name)) for name in _SEAMS})
                record.update(_reconstruct(record, shape))
            results.append(record)
        except (TypeError, ValueError, ArithmeticError) as error:
            raise ConsumptionError("oracle", f"position {position}: {error}") from None
    return results


def build_request(binding, tokens, steps, trace, test_shape=False):
    dim, head, index = _shape(binding.shape)
    if trace not in (0, 1) or len(tokens) != steps or not 1 <= steps <= MAX_STEPS:
        raise ConsumptionError("argument", "invalid request steps/trace")
    lines = [f"head op=run test={int(bool(test_shape))} d={dim} l={head} i={index} steps={steps} trace={int(trace)} layer=2"]
    for number, name in enumerate(TENSOR_ORDER):
        lines.append(f"file {number} {os.fsencode(binding.tensors[name].path).hex()}")
    for number, name in enumerate(TENSOR_ORDER):
        tensor = binding.tensors[name]
        lines.append(f"{SHORT[name]} bf16 {name} {number} {tensor.offset} {tensor.length}")
    for position, token in enumerate(tokens):
        if len(token) != dim:
            raise ConsumptionError("input", "token width differs from D")
        lines.append(f"input {position} " + " ".join(f"{code:04x}" for code in token))
    return "\n".join(lines)+"\n"


def _decimal(text, name):
    if re.fullmatch(r"[0-9]+", text) is None:
        raise ConsumptionError("protocol", f"{name} is not unsigned decimal")
    return int(text)


def parse_response(text, binding, steps, trace, test_shape=False):
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    dim, head, index = _shape(binding.shape)
    lines = text.splitlines()
    if len(lines) != 6+steps:
        raise ConsumptionError("protocol", "response line count mismatch")
    header = lines[0].split(" ")
    if len(header) != 9 or header[:2] != [PROTOCOL, "request"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = base._pairs(header[2:], {"layer", "test", "d", "l", "i", "steps", "trace"})
    for name, wanted in (("layer",2),("test",int(bool(test_shape))),("d",dim),("l",head),
                         ("i",index),("steps",steps),("trace",int(trace))):
        if _decimal(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"header {name} mismatch")
    for number, name in enumerate(TENSOR_ORDER):
        parts = lines[number+1].split(" ")
        if len(parts) != 8 or parts[:2] != [PROTOCOL,"tensor"]:
            raise ConsumptionError("protocol", "tensor echo malformed")
        echo = base._pairs(parts[2:], {"key","name","dtype","file","offset","length"})
        tensor = binding.tensors[name]
        if (echo["key"] != SHORT[name] or echo["name"] != name or echo["dtype"] != "bf16"
                or _decimal(echo["file"],"file") != number
                or _decimal(echo["offset"],"offset") != tensor.offset
                or _decimal(echo["length"],"length") != tensor.length):
            raise ConsumptionError("protocol", f"{name}: tensor echo differs")
    counts = _field_counts(binding.shape)
    results = []
    for position, line in enumerate(lines[6:]):
        parts = line.split(" ; ")
        words = parts[0].split(" ")
        completed = bool(position%2)
        expected_meta = {"step","next","completed"} | ({"start","slot"} if completed else set())
        if not words or words[0] != PROTOCOL:
            raise ConsumptionError("protocol", "step version mismatch")
        meta = base._pairs(words[1:],expected_meta)
        record = {"position":_decimal(meta["step"],"step"), "next":_decimal(meta["next"],"next"),
                  "completed":bool(_decimal(meta["completed"],"completed"))}
        if (record["position"] != position or record["next"] != position+1
                or _decimal(meta["completed"],"completed") != int(completed)):
            raise ConsumptionError("protocol", "step progression/completion mismatch")
        required = {"pending_kv","pending_score"}
        if completed:
            record.update(start=_decimal(meta["start"],"start"),slot=_decimal(meta["slot"],"slot"))
            required |= {"latent",*_ROWS}
            if trace:
                required.update(_SEAMS)
        values = base._pairs(parts[1:], required)
        for name,value in values.items():
            record[name] = base._decode(value, name, counts[name], _FIELD_WIDTH[name])
        results.append(record)
    return results


def compare_steps(parsed, expected, trace):
    if len(parsed) != len(expected):
        raise ConsumptionError("protocol", "comparison step count mismatch")
    total, reports = 0, {}
    for got, want in zip(parsed,expected):
        for name in ("position","next","completed"):
            if got[name] != want[name]:
                raise ConsumptionError("mismatch", f"step {want['position']}: {name} differs")
        stage = {}
        names = ["pending_kv","pending_score"]
        if want["completed"]:
            if got["start"] != want["start"] or got["slot"] != want["slot"]:
                raise ConsumptionError("mismatch", "group start/slot differs")
            names += ["latent",*_ROWS]
            if trace:
                names += list(_SEAMS)
        for name in names:
            stage[name] = base._compare_values(name,want[name],got[name],_FIELD_WIDTH[name])
        if want["completed"]:
            rebuilt = _reconstruct(got,(1,len(got["latent"]),len(got["index_packed"])*2))
            for name,values in rebuilt.items():
                stage[name] = base._compare_values(name,want[name],values,2)
        total += sum(item["elements"] for item in stage.values())
        reports[str(want["position"])] = stage
    return total,reports


def _modules():
    for name,(module,loader,spec) in _MODULE_OBJECTS.items():
        if (sys.modules.get(name) is not module or module.__loader__ is not loader or module.__spec__ is not spec):
            raise ConsumptionError("identity", f"loaded module changed: {name}")
    try:
        current = _module_identities()
    except RuntimeError as error:
        raise ConsumptionError("identity",str(error)) from None
    if current != _MODULE_INITIAL:
        raise ConsumptionError("identity", "loaded module identity changed")
    return current


def _identity(checkpoint,descriptors,executables,reference):
    sources = base._source_records()
    for path,digest in _EXTRA_INITIAL.items():
        if base._file_sha256(path) != digest:
            raise ConsumptionError("identity",f"extra source changed: {path}")
        sources.append({"relative":path.relative_to(ROOT).as_posix(),"path":str(path),
                        "sha256":digest,"loaded_sha256":digest})
    return {"git":base._git_identity(checkpoint),"sources":sources,"modules":_modules(),
            "binaries":[base._file_identity(path) for path in executables],
            "checkpoint":base._checkpoint_metadata(checkpoint,descriptors,reference)}


def _verify_payloads(binding,digests):
    for name in TENSOR_ORDER:
        _,read = base._read_interval(binding.tensors[name],f"{name} identity")
        if read["sha256"] != digests[name]:
            raise ConsumptionError("identity",f"payload changed: {name}")


def run(checkpoint,executables,reference=inv.DEFAULT_REFERENCE,*,steps=DEFAULT_STEPS,
        stage="formal",shape=MODEL_SHAPE,test_shape=False,executor_env=None,progress=None):
    shape = _shape(shape)
    if stage not in ("formal","worktree") or (stage == "formal" and (shape != MODEL_SHAPE or test_shape)):
        raise ConsumptionError("argument","invalid evidence stage or formal shape")
    if test_shape and (shape[0]>8 or shape[1] not in (64,96,128) or shape[2] not in (64,96,128)):
        raise ConsumptionError("argument","synthetic shape exceeds executor bound")
    if not test_shape and shape != MODEL_SHAPE:
        raise ConsumptionError("argument","non-test evidence fixes the model shape")
    if not isinstance(steps,int) or isinstance(steps,bool) or not MIN_STEPS<=steps<=MAX_STEPS or steps%2!=1:
        raise ConsumptionError("argument","steps must be odd in [5,63]")
    require_clean = stage == "formal"
    def note(phase,**detail):
        if progress is not None:
            progress(phase,detail)
    report = {"plan":PLAN,"pass":False,"requested_stage":stage,"test_shape":bool(test_shape),
              "steps":steps,"evidence_class":"none","processes":[],"executors":[],
              "environment_contract":"ENV-A","environment":{"platform":platform.platform(),
                  "machine":platform.machine(),"python":platform.python_version(),"byteorder":sys.byteorder}}
    current_stage = "arguments"
    try:
        if isinstance(executables,(str,os.PathLike)):
            executables=[executables]
        executables=[Path(path).absolute() for path in executables]
        if not executables or any(not path.is_file() for path in executables):
            raise ConsumptionError("io","at least one existing executor is required")
        envs={str(Path(path).absolute()):dict(value) for path,value in (executor_env or {}).items()}
        tokens=input_tokens(steps,shape)
        current_stage="identity_initial"
        root,revision,descriptors=_selected_snapshot(checkpoint,reference,shape)
        initial=_identity(root,descriptors,executables,reference)
        report["initial_git"]=initial["git"]
        report["evidence_window"]={"stable":False,"initial":initial}
        base._check_clean(require_clean,initial,"initial")
        current_stage="binding"
        binding=load_bindings(checkpoint,reference,shape)
        if binding.root != root or binding.revision != revision:
            raise ConsumptionError("identity","binding snapshot changed")
        descriptors={name:TensorDescriptor(tensor.name,tensor.path,tensor.offset,tensor.length,
            tensor.dtype,tensor.shape) for name,tensor in binding.tensors.items()}
        report.update(checkpoint=str(binding.root),revision=binding.revision,layer=2,
                      shape={"dim":shape[0],"head_dim":shape[1],"index_head_dim":shape[2]})
        report["binding"]={SHORT[name]:{"name":name,"path":binding.tensors[name].path,
            "offset":binding.tensors[name].offset,"length":binding.tensors[name].length,
            "dtype":binding.tensors[name].dtype,"shape":list(binding.tensors[name].shape),
            "elements":len(binding.tensors[name].codes),
            "payload":{"sha256":binding.tensors[name].payload_sha256,"storage":"BF16"},
            "widening":{"fp32_sha256":binding.tensors[name].widened_sha256,"pass":True,
                         "element_rule":"BF16 code << 16, verified exact round trip"},
            "reads":[binding.tensors[name].read]} for name in TENSOR_ORDER}
        report["input_recipe"]={"source":"ckpt_compressor.input_tokens accepted deterministic BF16 recipe",
                                "semantics":"artificial finite BF16 token activations"}
        report["inputs"]=[{"position":p,"elements":shape[0],"codes":[f"{v:04x}" for v in row],
            "sha256":base._bits_sha(row,2)} for p,row in enumerate(tokens)]
        report["initial_state"]={"next_position":0,"pending_kv":["00000000"]*shape[1],
                                 "pending_score":["00000000"]*shape[1]}
        digests={name:binding.tensors[name].payload_sha256 for name in TENSOR_ORDER}
        current_stage="identity_start"
        start=_identity(root,descriptors,executables,reference)
        if initial!=start:
            raise ConsumptionError("identity","binding identity changed")
        report["evidence_window"]["start"]=start
        current_stage="oracle"
        base._boundary(report,start,_identity(root,descriptors,executables,reference),"oracle_before")
        expected=oracle_steps(tokens,binding,steps,shape)
        report["oracle"]={"source":"ref/compressor.py + ref/compressed_kv.py; actual returned state/latent",
            "calls":steps,"compressor_calls":steps,"compressed_calls":steps//2,
            "ordinary_calls":steps,"trace_calls":steps//2,
            "reuse":"one new sequence shared by all executors and both modes",
            "steps":[{k:([f"{v:0{_FIELD_WIDTH.get(k,2)*2}x}" for v in value] if isinstance(value,tuple) else value)
                       for k,value in record.items()} for record in expected]}
        base._boundary(report,start,_identity(root,descriptors,executables,reference),"oracle_after")
        _verify_payloads(binding,digests)
        note("oracle_done",steps=steps,compressed_calls=steps//2)
        total=0
        for executable in executables:
            record={"path":str(executable),"sha256":base._file_sha256(executable),"modes":[],"pass":False}
            report["executors"].append(record)
            for trace in (0,1):
                current_stage=f"executor_before:{executable}:trace={trace}"
                base._boundary(report,start,_identity(root,descriptors,executables,reference),current_stage)
                _verify_payloads(binding,digests)
                request=build_request(binding,tokens,steps,trace,test_shape)
                current_stage=f"execute:{executable}:trace={trace}"
                process=base._execute(executable,request,current_stage,envs.get(str(executable)))
                report["processes"].append(process)
                mode={"trace":trace,"process":process,"pass":False}
                record["modes"].append(mode)
                current_stage=f"compare:{executable}:trace={trace}"
                parsed=parse_response(process["stdout"],binding,steps,trace,test_shape)
                comparisons,fields=compare_steps(parsed,expected,trace)
                total+=comparisons
                mode.update({"comparisons":comparisons,"fields":fields,"pass":True})
                current_stage=f"executor_after:{executable}:trace={trace}"
                base._boundary(report,start,_identity(root,descriptors,executables,reference),current_stage)
                _verify_payloads(binding,digests)
                note("executor",path=str(executable),trace=trace,comparisons=comparisons)
            record["pass"]=True
        current_stage="identity_end"
        end=_identity(root,descriptors,executables,reference)
        base._check_clean(require_clean,end,"end")
        if start!=end:
            raise ConsumptionError("identity","identity drift at end")
        report["evidence_window"].update(end=end,stable=True)
        report.update({"pass":True,**start["git"],"payload_digests":digests,
            "comparisons":{"total":total},"evidence_class":base._evidence_class(stage,test_shape)})
        note("done",comparisons=total,evidence_class=report["evidence_class"])
        return report
    except ConsumptionError as error:
        raise EvidenceError(error.code,error.detail,base._failure_report(report,error,current_stage)) from None
    except (OSError,ValueError,TypeError) as error:
        wrapped=ConsumptionError("io",str(error))
        raise EvidenceError(wrapped.code,wrapped.detail,base._failure_report(report,wrapped,current_stage)) from None


def _progress(phase,detail):
    print(f"P0050 phase={phase} "+" ".join(f"{k}={v}" for k,v in detail.items()),file=sys.stderr,flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--exe",action="append",required=True,type=Path)
    parser.add_argument("--reference",default=inv.DEFAULT_REFERENCE,type=Path)
    parser.add_argument("--steps",default=DEFAULT_STEPS,type=int)
    parser.add_argument("--stage",choices=("formal","worktree"),default="formal")
    parser.add_argument("--json",dest="json_path",required=True,type=Path)
    args=parser.parse_args(argv)
    target=None
    try:
        target=base._validate_report_target(args.checkpoint,args.json_path)
        report=run(args.checkpoint,args.exe,args.reference,steps=args.steps,stage=args.stage,progress=_progress)
        report["command"]=[sys.executable,*sys.argv]
        base._write_report(target,report)
    except ConsumptionError as error:
        report=error.report if isinstance(error,EvidenceError) and error.report else {
            "plan":PLAN,"pass":False,"evidence_class":"none",
            "failure":{"code":error.code,"detail":error.detail,"stage":"main"}}
        report["command"]=[sys.executable,*sys.argv]
        if target is not None:
            try:
                base._write_report(target,report)
            except OSError as failure:
                print(f"RESULT FAIL {error}; report: {failure}",file=sys.stderr)
                return 2
        print(f"RESULT FAIL {error}",file=sys.stderr)
        return 2 if error.code in ("argument","io","dirty","identity") else 1
    except OSError as error:
        print(f"RESULT FAIL {error}",file=sys.stderr)
        return 2
    print(f"P0050 checkpoint {report['revision']}: five tensors; "
          f"{len(report['executors'])} executors; {report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


if __name__=="__main__":
    sys.exit(main())
