#!/usr/bin/env python3
"""P0066 compile three bounded copies of the actual sublayer TU and compare bits."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ratio1_reuse_attention_sublayer_scalar_numeric as numeric


def save(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--case', action='append', default=[])
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    source = root/'src/attn/ratio1_reuse_attention_sublayer.cpp'
    original = source.read_text()
    mutations = {
        'wrong-pre': ('df::core::hc_pre(residual, incoming_pre,',
                      'df::core::hc_pre(residual, mixes.pre_bits,'),
        'bypass-norm': ('  require_finite_bf16(normalized,',
                        '  std::copy_n(collapsed.begin(), shape.d, normalized.begin());\n  require_finite_bf16(normalized,'),
        'wrong-window': ('  std::copy_n(work.attention.current_kv_bf16.begin(), shape.head_dim,',
                         '  state.swa_bf16[0] ^= 1u;\n  std::copy_n(work.attention.current_kv_bf16.begin(), shape.head_dim,'),
    }
    if args.case:
        if any(name not in mutations for name in args.case):
            return 2
        mutations = {k:v for k,v in mutations.items() if k in args.case}
    entries = json.loads((args.build/'compile_commands.json').read_text())
    entry = next(e for e in entries if Path(e['file']).resolve() == source.resolve())
    command = shlex.split(entry['command'])
    if '-fsanitize=address,undefined' in command:
        raise ValueError('source variants use the Release build')
    link = subprocess.check_output(['ninja','-C',str(args.build),'-t','commands',
                                   'df_ratio1_reuse_attention_sublayer_exec']).decode().splitlines()[-1]
    link_command = shlex.split(link)
    if link_command[0] == ':':
        link_command = link_command[2:]
    if '&&' in link_command:
        link_command = link_command[:link_command.index('&&')]
    shape = numeric.fixture.SHAPE_SINGLE
    material = numeric.fixture.fixture(3, shape=shape)
    wanted = numeric.expected(material, shape)
    payload = numeric.request(material, shape, True)
    baseline = subprocess.run([str(args.exe.resolve())], input=payload, capture_output=True)
    if baseline.returncode or baseline.stderr:
        raise RuntimeError('baseline failed')
    numeric.compare(baseline.stdout, wanted, True)
    save(args.artifacts/'baseline.request', payload)
    save(args.artifacts/'baseline.stdout', baseline.stdout)
    save(args.artifacts/'baseline.stderr', baseline.stderr)
    results = []
    env = dict(os.environ)
    for key in ('LD_PRELOAD','ASAN_OPTIONS','UBSAN_OPTIONS','LSAN_OPTIONS'):
        env.pop(key, None)
    for name, (before, after) in mutations.items():
        if original.count(before) != 1:
            raise RuntimeError(f'{name}: mutation anchor is not unique')
        tu = args.artifacts/f'{name}.cpp'
        obj = args.artifacts/f'{name}.o'
        executable = args.artifacts/f'{name}.exe'
        save(tu, original.replace(before, after).encode())
        compile_command = list(command)
        compile_command[compile_command.index('-o') + 1] = str(obj)
        compile_command[compile_command.index('-c') + 1] = str(tu)
        compile_command += ['-I', str(source.parent)]
        built = subprocess.run(compile_command, cwd=entry['directory'], capture_output=True, env=env)
        save(args.artifacts/f'{name}.compile.stdout', built.stdout)
        save(args.artifacts/f'{name}.compile.stderr', built.stderr)
        if built.returncode:
            raise RuntimeError(f'{name}: variant compilation failed')
        current_link = list(link_command)
        current_link[current_link.index('-o') + 1] = str(executable)
        current_link.insert(current_link.index('-o'), str(obj))
        linked = subprocess.run(current_link, cwd=args.build, capture_output=True, env=env)
        save(args.artifacts/f'{name}.link.stdout', linked.stdout)
        save(args.artifacts/f'{name}.link.stderr', linked.stderr)
        if linked.returncode:
            raise RuntimeError(f'{name}: variant link failed')
        done = subprocess.run([str(executable)], input=payload, capture_output=True, env=env)
        save(args.artifacts/f'{name}.stdout', done.stdout)
        save(args.artifacts/f'{name}.stderr', done.stderr)
        if done.returncode or done.stderr:
            raise RuntimeError(f'{name}: variant did not complete')
        left, right = baseline.stdout.splitlines(), done.stdout.splitlines()
        if len(left) != len(right) or left[0] != right[0]:
            raise RuntimeError(f'{name}: malformed variant response')
        fields = [i for i in range(1, 5) if left[i] != right[i]]
        if not fields:
            raise RuntimeError(f'{name}: no formal payload difference')
        results.append({'name': name, 'pass': True, 'formal_fields': fields,
                        'returncode': done.returncode,
                        'source_sha256': hashlib.sha256(tu.read_bytes()).hexdigest()})
    report = {'plan':'P0066','pass':True,'results':results,
              'limits':['Private small-shape p3 variants, not real checkpoint or performance evidence.']}
    save(args.report, (json.dumps(report,indent=2,sort_keys=True)+'\n').encode())
    print(json.dumps(report,sort_keys=True))


if __name__ == '__main__':
    raise SystemExit(main())
