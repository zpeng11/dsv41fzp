#!/usr/bin/env python3
"""P0066 share each direct upper-reference result across production executors."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ratio1_reuse_attention_sublayer_scalar_numeric as numeric

MARKER = 'P0066_RATIO1_REUSE_ATTENTION_SUBLAYER_SCALAR_CASES'


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('--exe', action='append', type=Path, required=True)
    parser.add_argument('--asan-exe', action='append', type=Path, default=[])
    parser.add_argument('--asan-preload', type=Path)
    parser.add_argument('--suite', choices=('all', 'parity'), default='all')
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--artifacts', type=Path)
    args = parser.parse_args()
    shapes = ((32, 32, 1, 64, 1, 32), (32, 32, 2, 96, 2, 32))
    cases = [(f'parity_{index}_p{p}', shape, p)
             for index, shape in enumerate(shapes) for p in (0, 3, 127, 128, 512)]
    cases.append(('chain_p0_3', shapes[0], -1))
    if args.case:
        missing = [part for part in args.case if not any(part in c[0] for c in cases)]
        if missing:
            print(f'{MARKER} 0')
            print('unmatched case filters', file=sys.stderr)
            return 2
        cases = [c for c in cases if any(part in c[0] for part in args.case)]
    if not cases:
        return 2
    executors = [p.resolve(strict=True) for p in args.exe]
    if len(set(executors)) != len(executors):
        parser.error('duplicate executor')
    asan = {p.resolve(strict=True) for p in args.asan_exe}
    if not asan <= set(executors) or (asan and args.asan_preload is None):
        parser.error('ASan profile must name a selected executor and preload')
    if args.artifacts:
        args.artifacts.mkdir(mode=0o700, parents=True, exist_ok=False)
    sources = [Path(__file__).resolve(), Path(numeric.__file__).resolve(),
               Path(numeric.upper.__file__).resolve()]
    identities = {str(p): sha(p) for p in sources + executors}
    results = []
    serial = 0
    for name, shape, position in cases:
        started = time.monotonic()
        try:
            chain = position == -1
            if chain:
                steps = []
                state = numeric.fixture.empty_state(shape)
                for p in range(4):
                    material = list(numeric.fixture.fixture(p, shape=shape))
                    material[3] = state
                    material = tuple(material)
                    wanted = numeric.expected(material, shape)
                    steps.append((material, wanted))
                    state = wanted.output.state
            else:
                material = numeric.fixture.fixture(position, shape=shape)
                wanted = numeric.expected(material, shape)
                steps = [(material, wanted)]
            comparisons = 0
            for executable in executors:
                for observe in (False, True):
                    carried = numeric.fixture.empty_state(shape)
                    for material, wanted in steps:
                        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
                        for key in ('LD_PRELOAD', 'ASAN_OPTIONS', 'UBSAN_OPTIONS', 'LSAN_OPTIONS'):
                            env.pop(key, None)
                        if executable in asan:
                            env.update(LD_PRELOAD=str(args.asan_preload.resolve()),
                                       ASAN_OPTIONS='detect_leaks=1:halt_on_error=1:exitcode=86',
                                       UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
                        active_material = material
                        if chain:
                            active_material = list(material)
                            active_material[3] = carried
                            active_material = tuple(active_material)
                        payload = numeric.request(active_material, shape, observe)
                        done = subprocess.run([str(executable)], input=payload,
                                              capture_output=True, env=env)
                        if args.artifacts:
                            prefix = args.artifacts / f'call-{serial:04d}'
                            save(prefix.with_suffix('.request'), payload)
                            save(prefix.with_suffix('.stdout'), done.stdout)
                            save(prefix.with_suffix('.stderr'), done.stderr)
                            save(prefix.with_suffix('.json'), (json.dumps({
                                'plan': 'P0066', 'command': [str(executable)],
                                'returncode': done.returncode, 'environment': env,
                                'case': name, 'trace': observe,
                            }, sort_keys=True) + '\n').encode())
                        serial += 1
                        if done.returncode or done.stderr:
                            raise AssertionError(f'executor rc={done.returncode}: {done.stderr.decode(errors="replace")}')
                        comparisons += numeric.compare(done.stdout, wanted, observe)
                        if chain:
                            tokens = tuple(map(int, done.stdout.decode().splitlines()[1].split()))
                            carried = numeric.fixture.STATE_TYPE(
                                wanted.output.state.next_position, tokens[1:])
            results.append({'id': name, 'status': 'pass', 'comparisons': comparisons,
                            'duration': time.monotonic() - started})
        except Exception as error:
            results.append({'id': name, 'status': 'fail',
                            'error': f'{type(error).__name__}: {error}',
                            'duration': time.monotonic() - started})
    stable = identities == {str(p): sha(p) for p in sources + executors}
    passed = sum(r['status'] == 'pass' for r in results)
    summary = {'plan': 'P0066', 'cases': len(cases), 'passed': passed,
               'failures': len(cases) - passed, 'errors': 0, 'skipped': 0,
               'success': passed == len(cases) and stable, 'identity_stable': stable,
               'tests': results, 'calls': serial}
    print(f'{MARKER} {len(cases)}')
    print(f'{MARKER}_SUMMARY ' + json.dumps(summary, sort_keys=True))
    return 0 if summary['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
