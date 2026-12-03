#!/usr/bin/env python3
"""P0087 exclusive dispatch microbenchmark and 1/3/8/16/29/58 physical-core curve."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def capture(args):
    return subprocess.check_output(args, text=True).strip()

def version_string(base, dirty):
    return base + ('+dirty' if dirty else '')

def validate_raw(data, expected_bytes, reference):
    if len(data) != expected_bytes:
        raise ValueError('microbenchmark raw output has incorrect length')
    if reference is not None and data != reference:
        raise ValueError('microbenchmark raw output differs from scalar reference')

def verify_fingerprints(fingerprints):
    for path, expected in fingerprints.items():
        if digest(Path(path)) != expected:
            raise ValueError(f'microbenchmark input fingerprint changed: {path}')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'scratch/p0087-micro-20261203')
    args = parser.parse_args()
    locks = []
    for name in ('/tmp/dsv41fzp-benchmark.lock', '/tmp/dsv41fzp-cpu-work.lock'):
        lock = open(name, 'a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    output = args.output.resolve()
    output.mkdir(exist_ok=False)
    binary = output / 'dispatch-bench'
    command = ['/usr/bin/c++', '-std=c++20', '-O3', '-DNDEBUG', '-fno-fast-math',
               '-ffp-contract=off', '-pthread', '-I', str(ROOT / 'src/quant'),
               str(ROOT / 'bench/p0087_dispatch_bench.cpp'),
               str(ROOT / 'build/cpu-release/src/platform/libdf_platform.a'), '-o', str(binary)]
    subprocess.run(command, check=True)
    sources = [ROOT / 'bench/p0087_dispatch_bench.cpp', Path(__file__).resolve(),
               ROOT / 'src/quant/row_parallel.h', ROOT / 'build/cpu-release/src/platform/libdf_platform.a', binary]
    fingerprints = {str(p): digest(p) for p in sources}
    dirty = bool(capture(['git', '-C', str(ROOT), 'status', '--porcelain']))
    manifest = {'plan': 'P0087', 'version': version_string((ROOT / 'VERSION').read_text().strip(), dirty),
                'git_sha': capture(['git', '-C', str(ROOT), 'rev-parse', 'HEAD']),
                'dirty': dirty,
                'lscpu': capture(['lscpu']), 'compiler': capture(['/usr/bin/c++', '--version']),
                'compile_command': command, 'sources_sha256': fingerprints,
                'locks': [x.name for x in locks], 'runs': [],
                'workloads': 'deterministic integer row callbacks; dispatch and compute-heavy synthetic rows, not model kernels',
                'warmup': 'one untimed call per fresh process; 21 timed calls',
                'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    for label, rows, inner in (('dispatch', 4096, 1), ('compute', 4096, 4096)):
        reference = None
        for workers in (1, 3, 8, 16, 29, 58):
            cpus = ','.join(str(i * 2) for i in range(workers))
            for pool in (False, True):
                tag = f'{label}-w{workers}-pool{int(pool)}'
                raw = output / f'{tag}.bin'
                env = {k: v for k, v in os.environ.items() if not k.startswith('DF_')}
                env.update(DF_EXPERT_ROW_PARALLEL='1', DF_EXPERT_ROW_WORKERS=str(workers),
                           DF_CPU_THREADPOOL=str(int(pool)), DF_CPU_THREADS=str(workers),
                           DF_CPU_AFFINITY='physical', DF_EXPERT_PRODUCT_LOOKUP='1', DF_MODEL_PROFILE='0')
                cmd = ['taskset', '-c', cpus, str(binary), str(rows), str(inner), str(raw)]
                result = subprocess.run(cmd, env=env, text=True, capture_output=True, check=True)
                (output / f'{tag}.json').write_text(result.stdout)
                (output / f'{tag}.stderr').write_text(result.stderr)
                data = raw.read_bytes()
                validate_raw(data, rows * 8, reference)
                if reference is None:
                    reference = data
                manifest['runs'].append({'workload': label, 'workers': workers, 'pool': pool,
                    'command': cmd, 'environment': {k: v for k, v in env.items() if k.startswith('DF_')},
                    'raw_sha256': digest(raw), 'raw_bytes': len(data), **json.loads(result.stdout)})
    verify_fingerprints(fingerprints)
    manifest.update(status='completed', raw_outputs_equal=True, fingerprints_unchanged=True,
                    finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('P0087 microbenchmark completed:', output)

if __name__ == '__main__':
    main()
