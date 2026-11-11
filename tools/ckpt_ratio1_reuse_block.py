import argparse, hashlib, json, struct, subprocess, sys, tempfile, pathlib, os
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import ckpt_ratio1_reuse_attention_sublayer as reuse_tool
import ref.ratio1_reuse_block as ref_block
import ref.expert as _ref_expert

_ORIGINAL_ENCODED_SEQUENCE = _ref_expert._encoded_sequence
def _byte_backed_encoded_sequence(values, width):
    if isinstance(values, (bytes, bytearray)) and width == 8:
        return bytes(values)
    return _ORIGINAL_ENCODED_SEQUENCE(values, width)
_ref_expert._encoded_sequence = _byte_backed_encoded_sequence
import ref.ratio1_reuse_attention as ref_reuse
import ref.ratio1_reuse_attention_runtime as ref_reuse_runtime
import ref.ratio1_attention_runtime as ref_runtime
import ref.ratio1_attention_sublayer as ref_attention_sublayer
from ref import mhc as ref_mhc
from ref import router as ref_router
from ref import expert as ref_expert
from ref import moe as ref_moe
from ref import shared_expert as ref_shared
from ref import swa_block as ref_swa_block

PLAN = "P0067"
PROGRAM = "ratio1_reuse_block_ckpt_exec"
MODEL_SHAPE = reuse_tool.MODEL_SHAPE
VERSION = "p0067-ratio1-reuse-block-ckpt-v1"
DTYPE_TOKEN = {**reuse_tool.DTYPE_TOKEN, "I8": "i8"}
FFN_SHAPE = (2304, 384)
H = reuse_tool.H
D = MODEL_SHAPE[0]
HEAD_DIM = MODEL_SHAPE[3]
MIX = reuse_tool.MIX
LAYER = 21
FFN_PREFIX = f"layers.{LAYER}.ffn"
GATE_PREFIX = f"{FFN_PREFIX}.gate"
EXPERTS_PREFIX = f"{FFN_PREFIX}.experts"
SHARED_PREFIX = f"{FFN_PREFIX}.shared_experts"
HC_PREFIX = f"layers.{LAYER}.hc_ffn"
FFN_NORM = f"layers.{LAYER}.ffn_norm.weight"
GATE_WEIGHT = f"{GATE_PREFIX}.weight"
GATE_BIAS = f"{GATE_PREFIX}.bias"
GATE_BIAS_VL = f"{GATE_PREFIX}.bias_vl"
HC_FFN_FN = f"{HC_PREFIX}_fn"
HC_FFN_BASE = f"{HC_PREFIX}_base"
HC_FFN_SCALE = f"{HC_PREFIX}_scale"
MATRICES = ("w1", "w2", "w3")


def _sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _git_state():
    sha = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                         capture_output=True, text=True)
    status = subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain'],
                            capture_output=True, text=True)
    if sha.returncode != 0 or status.returncode != 0:
        raise RuntimeError('git identity is unavailable')
    return {'git_sha': sha.stdout.strip(),
            'dirty': bool(status.stdout.strip()),
            'status_sha256': hashlib.sha256(status.stdout.encode()).hexdigest()}


def _identity(checkpoint, executable, source_evidence):
    return {
        'git': _git_state(),
        'executor_sha256': _sha(executable),
        'tool_sha256': _sha(pathlib.Path(__file__)),
        'reference_sha256': _sha(ROOT / 'ref/ratio1_reuse_block.py'),
        'checkpoint_index_sha256': _sha(
            pathlib.Path(checkpoint) / reuse_tool.inv.INDEX_NAME),
        'source_evidence_sha256': _sha(source_evidence),
    }


def ffn_order(count, with_bias_vl):
    names = [GATE_WEIGHT, GATE_BIAS]
    if with_bias_vl:
        names.append(GATE_BIAS_VL)
    names += [HC_FFN_FN, HC_FFN_BASE, HC_FFN_SCALE, FFN_NORM]
    for m in MATRICES:
        for p in ("weight", "scale"):
            names.append(f"{SHARED_PREFIX}.{m}.{p}")
    for e in range(count):
        for m in MATRICES:
            for p in ("weight", "scale"):
                names.append(f"{EXPERTS_PREFIX}.{e}.{m}.{p}")
    return names

def ffn_run_key(name, count):
    # Map layer.21 names to the block exec's row keys.
    if name == GATE_WEIGHT: return "gate_weight"
    if name == GATE_BIAS: return "gate_bias"
    if name == GATE_BIAS_VL: return "gate_bias_vl"
    if name == HC_FFN_FN: return "hc_ffn_fn"
    if name == HC_FFN_BASE: return "hc_ffn_base"
    if name == HC_FFN_SCALE: return "hc_ffn_scale"
    if name == FFN_NORM: return "ffn_norm"
    if name.startswith(SHARED_PREFIX + "."):
        rest = name[len(SHARED_PREFIX)+1:]
        m, p = rest.split(".")
        return f"shared_{m}_{p}"
    if name.startswith(EXPERTS_PREFIX + "."):
        rest = name[len(EXPERTS_PREFIX)+1:]
        e, m, p = rest.split(".")
        return f"expert_{e}_{m}_{p}"
    raise ValueError(name)

def ffn_layout(dim, intermediate, count, with_bias_vl):
    layout = {
        GATE_WEIGHT: ("BF16", (count, dim)),
        GATE_BIAS: ("F32", (count,)),
        HC_FFN_FN: ("F32", (MIX, H*dim)),
        HC_FFN_BASE: ("F32", (MIX,)),
        HC_FFN_SCALE: ("F32", (3,)),
        FFN_NORM: ("BF16", (dim,)),
    }
    if with_bias_vl:
        layout[GATE_BIAS_VL] = ("F32", (count,))
    for m in MATRICES:
        rows, cols = (dim, intermediate) if m == "w2" else (intermediate, dim)
        layout[f"{SHARED_PREFIX}.{m}.weight"] = ("F8_E4M3", (rows, cols))
        layout[f"{SHARED_PREFIX}.{m}.scale"] = ("F8_E8M0", (rows//32, cols//32))
    for e in range(count):
        for m in MATRICES:
            rows, cols = (dim, intermediate) if m == "w2" else (intermediate, dim)
            layout[f"{EXPERTS_PREFIX}.{e}.{m}.weight"] = ("I8", (rows, cols//2))
            layout[f"{EXPERTS_PREFIX}.{e}.{m}.scale"] = ("F8_E8M0", (rows, cols//32))
    return layout

def load_ffn(checkpoint, shape, ffn_shape):
    root = pathlib.Path(checkpoint).absolute()
    index = json.loads((root / reuse_tool.inv.INDEX_NAME).read_text())
    weight_map = index["weight_map"]
    with_bias_vl = GATE_BIAS_VL in weight_map
    intermediate, count = ffn_shape
    dim = shape[0]
    layout = ffn_layout(dim, intermediate, count, with_bias_vl)
    names = ffn_order(count, with_bias_vl)
    headers = {}
    tensors = {}
    for name in names:
        shard_name = weight_map.get(name)
        if not isinstance(shard_name, str):
            raise RuntimeError(f"missing {name}")
        path = (root / shard_name).absolute()
        if path not in headers:
            shard = reuse_tool.inv.read_header(path)
            headers[path] = (shard.data_start, {e.name: e for e in shard.entries})
        data_start, entries = headers[path]
        entry = entries[name]
        dtype, tshape = entry.dtype, tuple(entry.shape)
        wanted_dtype, wanted_shape = layout[name]
        if dtype != wanted_dtype or tshape != wanted_shape:
            raise RuntimeError(f"{name}: dtype/shape {dtype} {tshape} != {wanted_dtype} {wanted_shape}")
        length = entry.end - entry.begin
        desc = reuse_tool.base.TensorDescriptor(name, str(path), data_start + entry.begin, length, dtype, tshape)
        data, read = reuse_tool.base._read_interval(desc)
        if desc.dtype in ("F8_E4M3", "F8_E8M0", "I8"):
            codes = data
        else:
            codes = reuse_tool.attention_tool._payload_codes(desc, data, name)
        if desc.dtype == "BF16":
            widened, widened_sha = reuse_tool.base._widen_bf16(codes, name)
            if name in (HC_FFN_FN, HC_FFN_BASE, HC_FFN_SCALE):
                codes = widened
        tensors[name] = reuse_tool.base.TensorBinding(name, desc.path, desc.offset, desc.length, desc.dtype, desc.shape, codes, hashlib.sha256(data).hexdigest(), None, read)
    return tensors, with_bias_vl

def head_line(op, shape, steps, trace, ffn_shape):
    d, r, a, l, g, o, h, i = shape
    fi, fe = ffn_shape
    return (f"head {VERSION} op={op} source=20 reuse=21 "
            f"d={d} r={r} a={a} l={l} g={g} o={o} h={h} i={i} "
            f"ffn_i={fi} ffn_e={fe} steps={steps} trace={trace}")

def convert(executable, binding, role, workdir, shape, ffn_shape):
    weight_name, scale_name, weight_key, scale_key = reuse_tool._ROLE_TENSORS[role]
    weight = binding.tensors[weight_name]
    scale = binding.tensors[scale_name]
    output = pathlib.Path(workdir) / f"converted-{role}.bf16"
    lines = [
        head_line(reuse_tool._ROLE_OPERATION[role], shape, 1, 0, ffn_shape),
        reuse_tool.attention_tool._row_line(weight_key, DTYPE_TOKEN[weight.dtype], weight.shape, weight.path, weight.offset, weight.length),
        reuse_tool.attention_tool._row_line(scale_key, DTYPE_TOKEN[scale.dtype], scale.shape, scale.path, scale.offset, scale.length),
        f"output {reuse_tool.attention_tool._path_hex(output)}",
    ]
    desc = pathlib.Path(workdir) / f"convert-{role}.descriptor"
    desc.write_text("\n".join(lines) + "\n")
    proc = subprocess.run([str(executable), reuse_tool._ROLE_OPERATION[role], "--descriptor", str(desc)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"conversion {role} failed: {proc.stderr}")
    verification = reuse_tool.verify_conversion(
        binding, output, role, shape)
    return output, verification

def parse_response(text):
    lines = text.strip().splitlines()
    if not lines: raise RuntimeError("empty response")
    header = lines[0]
    records = []
    for line in lines[1:]:
        parts = line.split(" ; ")
        rec = {}
        for part in parts[1:]:
            if "=" not in part: continue
            k, v = part.split("=", 1)
            rec[k.strip()] = v.strip()
        records.append(rec)
    return header, records

def decode(field, width):
    if not field: return ()
    return tuple(int(tok, 16) for tok in field.split())


def make_ffn_expert(tensors, expert_id, intermediate, dim):
    matrices = []
    for m in MATRICES:
        rows, cols = (dim, intermediate) if m == "w2" else (intermediate, dim)
        name = f"{EXPERTS_PREFIX}.{expert_id}.{m}"
        weight = tensors[name + ".weight"].codes
        scale = tensors[name + ".scale"].codes
        matrices.append(ref_expert.FP4Matrix(rows, cols, weight, scale))
    return ref_moe.FP4Expert(*matrices)

def make_ffn_shared(tensors, matrix, intermediate, dim):
    rows, cols = (dim, intermediate) if matrix == "w2" else (intermediate, dim)
    name = f"{SHARED_PREFIX}.{matrix}"
    weight = tensors[name + ".weight"].codes
    scale = tensors[name + ".scale"].codes
    return ref_shared.FP8Matrix(rows, cols, weight, scale)

def make_ffn_params(tensors, shape, ffn_shape, with_bias_vl):
    intermediate, count = ffn_shape
    dim = shape[0]
    hc = ref_mhc.HcParams(dim, tuple(tensors[HC_FFN_FN].codes),
                          tuple(tensors[HC_FFN_SCALE].codes),
                          tuple(tensors[HC_FFN_BASE].codes))
    norm = tuple(tensors[FFN_NORM].codes)
    gate = ref_router.GateMatrix(count, dim, tuple(tensors[GATE_WEIGHT].codes))
    bias = tuple(tensors[GATE_BIAS].codes)
    bias_vl = tuple(tensors[GATE_BIAS_VL].codes) if with_bias_vl else None
    experts = tuple(make_ffn_expert(tensors, e, intermediate, dim) for e in range(count))
    shared = tuple(make_ffn_shared(tensors, m, intermediate, dim) for m in MATRICES)
    return ref_swa_block.SwaBlockFfnParams(hc, norm, gate, bias, experts,
                                           shared[0], shared[1], shared[2],
                                           False, bias_vl)


def decode_source_record(record):
    out = dict(record)
    for key in ("main_packed", "main_scales", "index_packed", "index_scales"):
        out[key] = bytes(int(value, 16) for value in record[key])
    for key in ("swa_bf16", "hidden_bf16", "current_kv_bf16",
                "selected", "candidate_blocks"):
        out[key] = tuple(int(value, 16) for value in record[key])
    return out


def encode_expected(records):
    return [{key: list(value) if isinstance(value, tuple) else value
             for key, value in record.items()} for record in records]

def decode_expected(records):
    return [{key: tuple(value) if isinstance(value, list) else value
             for key, value in record.items()} for record in records]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--reference', default=str(ROOT / 'third_party/reference'))
    ap.add_argument('--executable', required=True)
    ap.add_argument('--source-evidence', required=True)
    ap.add_argument('--steps', type=int, default=1)
    ap.add_argument('--stage', choices=('worktree', 'formal'), default='worktree')
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--report', default=None)
    ap.add_argument('--budget-seconds', type=float, default=None,
                    help='external process-group deadline recorded in the report')
    args = ap.parse_args()
    start_identity = _identity(args.checkpoint, args.executable,
                               args.source_evidence)
    if args.stage == 'formal' and start_identity['git']['dirty']:
        raise RuntimeError('formal stage requires a clean committed candidate')
    work = pathlib.Path(args.workdir); work.mkdir(parents=True, exist_ok=True)
    shape = tuple(MODEL_SHAPE)
    binding = reuse_tool.load_bindings(args.checkpoint, args.reference)
    ffn_tensors, with_bias_vl = load_ffn(args.checkpoint, shape, FFN_SHAPE)
    converted_source, verification_source = convert(
        args.executable, binding, 'source', work, shape, FFN_SHAPE)
    converted_reuse, verification_reuse = convert(
        args.executable, binding, 'reuse', work, shape, FFN_SHAPE)
    source_raw = converted_source.read_bytes()
    reuse_raw = converted_reuse.read_bytes()
    source_conv = tuple(int.from_bytes(source_raw[i:i+2], 'little') for i in range(0, len(source_raw), 2))
    reuse_conv = tuple(int.from_bytes(reuse_raw[i:i+2], 'little') for i in range(0, len(reuse_raw), 2))
    records = reuse_tool.input_rows(args.steps, shape)
    source_report = json.loads(pathlib.Path(args.source_evidence).read_text())
    source_records = [decode_source_record(record) for record in source_report['oracle']['records'][:args.steps]]
    class Converted:
        pass
    converted_reuse_codes = Converted()
    converted_reuse_codes.codes = reuse_conv
    hc, norm = reuse_tool._hc_params(binding, shape)
    attention_params = ref_block.Ratio1ReuseAttentionSublayerParams(
        hc, norm, reuse_tool._reuse_attention_params(binding, converted_reuse_codes, shape))
    ffn_params = make_ffn_params(ffn_tensors, shape, FFN_SHAPE, with_bias_vl)
    params = ref_block.Ratio1ReuseBlockParams(attention_params, ffn_params)
    expected_path = work / 'expected.json'
    reference_source = 'cached' if expected_path.exists() else 'computed'
    if expected_path.exists():
        expected = decode_expected(json.loads(expected_path.read_text()))
    else:
        reuse_state = ref_reuse_runtime.Ratio1ReuseAttentionRuntimeState(0, ())
        expected = []
        for position, (row, source_record) in enumerate(zip(records, source_records)):
            source = reuse_tool._inherited_source_output(source_record)
            shared = ref_reuse_runtime.Ratio1ReuseAttentionSharedHistory(source.state.main_packed, source.state.main_scales)
            selection = ref_reuse.make_ratio1_reuse_selection(source.attention)
            out = ref_block.ratio1_reuse_block_step(row['residual_bf16'], row['incoming_pre_bits'], position, reuse_state, shared, selection, params)
            reuse_state = out.state
            expected.append({
                'position': position,
                'next': source.state.next_position,
                'pool_position': source.attention.selection.pool.position,
                'pool_visible': source.attention.selection.pool.visible_rows,
                'r_next': out.state.next_position,
                'r_selection_position': selection.position,
                'r_selection_visible': selection.visible_rows,
                'main_packed': tuple(source.state.main_packed),
                'main_scales': tuple(source.state.main_scales),
                'index_packed': tuple(source.state.index_packed),
                'index_scales': tuple(source.state.index_scales),
                'swa_bf16': tuple(source.state.swa_bf16),
                'hidden_bf16': tuple(source.attention.hidden_bf16),
                'current_kv_bf16': tuple(source.attention.current_kv_bf16),
                'selected': tuple(source.attention.selection.selected),
                'candidate_blocks': tuple(source.attention.selection.pool.blocks),
                'r_swa_bf16': tuple(out.state.swa_bf16),
                'r_residual_bf16': tuple(out.residual_bf16),
                'r_next_pre_bits': tuple(out.next_pre_bits),
                'r_current_kv_bf16': tuple(out.current_kv_bf16),
            })
        expected_path.write_text(json.dumps(encode_expected(expected)))

    # Build descriptor rows: attention 37 then FFN.
    lines = [head_line('run-block', shape, args.steps, 0, FFN_SHAPE)]
    for name in reuse_tool.TENSOR_ORDER:
        t = binding.tensors[name]
        lines.append(reuse_tool.attention_tool._row_line(reuse_tool.SHORT[name], DTYPE_TOKEN[t.dtype], t.shape, t.path, t.offset, t.length))
    for name in ffn_order(FFN_SHAPE[1], with_bias_vl):
        t = ffn_tensors[name]
        lines.append(reuse_tool.attention_tool._row_line(ffn_run_key(name, FFN_SHAPE[1]), DTYPE_TOKEN[t.dtype], t.shape, t.path, t.offset, t.length))
    descriptor = work / 'block.descriptor'
    descriptor.write_text("\n".join(lines) + "\n")
    # Inputs
    body = bytearray()
    for row in records:
        for code in row['source_bf16']: body += int(code).to_bytes(2, 'little')
        for code in row['residual_bf16']: body += int(code).to_bytes(2, 'little')
        for code in row['incoming_pre_bits']: body += int(code).to_bytes(4, 'little')
    inputs = work / 'inputs.bin'
    inputs.write_bytes(b'P67SEQ01' + struct.pack('<II', args.steps, 0) + bytes(body))
    proc = subprocess.run([str(args.executable), 'run-block', '--descriptor', str(descriptor), '--inputs', str(inputs), '--converted-source-wo-a', str(converted_source), '--converted-reuse-wo-a', str(converted_reuse), '--trace', '0'], capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr)
        return 2
    header, actual = parse_response(proc.stdout)
    if len(actual) != args.steps:
        raise RuntimeError('step count mismatch')
    widths = {'main_packed':2,'main_scales':2,'index_packed':2,'index_scales':2,'swa_bf16':4,'hidden_bf16':4,'current_kv_bf16':4,'selected':8,'candidate_blocks':8,'r_swa_bf16':4,'r_residual_bf16':4,'r_next_pre_bits':8,'r_current_kv_bf16':4}
    failures = []
    for position, (want, got) in enumerate(zip(expected, actual)):
        for key, width in widths.items():
            values = decode(got.get(key, ''), width)
            if tuple(values) != tuple(want[key]):
                failures.append(f"step {position} {key}")
        for key in ('next','pool_position','pool_visible','r_next','r_selection_position','r_selection_visible'):
            if int(got[key]) != int(want[key]):
                failures.append(f"step {position} {key}")
    print('header', header)
    print('failures', failures[:10], 'count', len(failures))
    end_identity = _identity(args.checkpoint, args.executable,
                             args.source_evidence)
    if end_identity != start_identity:
        raise RuntimeError('identity changed during the run')
    formal_clean = bool(
        args.stage == 'formal' and not start_identity['git']['dirty']
        and not end_identity['git']['dirty'] and not failures)
    report = {
        'plan': PLAN,
        'program': PROGRAM,
        'pass': not failures,
        'formal_clean': formal_clean,
        'stage': args.stage,
        'dirty': start_identity['git']['dirty'],
        'git_sha': start_identity['git']['git_sha'],
        'version': (ROOT / 'VERSION').read_text().strip(),
        'budget_seconds': args.budget_seconds,
        'reference_source': reference_source,
        'header': header,
        'steps': args.steps,
        'failures': failures,
        'comparisons': sum(len(widths) + 6 for _ in expected),
        'checkpoint': str(args.checkpoint),
        'executor': str(args.executable),
        'source_evidence': str(args.source_evidence),
        'conversions': {'source': verification_source,
                        'reuse': verification_reuse},
        'identity_start': start_identity,
        'identity_end': end_identity,
        'expected_sha256': hashlib.sha256((work / 'expected.json').read_bytes()).hexdigest(),
        'descriptor_sha256': hashlib.sha256(descriptor.read_bytes()).hexdigest(),
        'inputs_sha256': hashlib.sha256(inputs.read_bytes()).hexdigest(),
        'executor_sha256': hashlib.sha256(pathlib.Path(args.executable).read_bytes()).hexdigest(),
    }
    report_path = pathlib.Path(args.report) if args.report else (work / 'report.json')
    report_path.write_text(json.dumps(report, indent=2))
    return 0 if not failures else 1

if __name__ == '__main__':
    raise SystemExit(main())
