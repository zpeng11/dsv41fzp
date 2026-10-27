"""P0049 production-source faults checked against the accepted Compressor oracle."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True


def load_driver():
    path = ROOT / 'tests/attn/test_compressor_scalar.py'
    spec = importlib.util.spec_from_file_location('p0049_scalar_sensitivity_driver', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def mutations():
    return (
        ('projection-bf16', 'output[channel] = accumulator;',
         'output[channel] = widen(df::quant::detail::bf16_rne(accumulator));', 'mixed-group'),
        ('multiply-bf16',
         'const std::uint32_t result = df::quant::detail::multiply_finite(left, right);',
         'const std::uint32_t result = static_cast<std::uint32_t>(\n'
         '      df::quant::detail::bf16_rne(\n'
         '          df::quant::detail::multiply_finite(left, right))) << 16;', 'mixed-group'),
        ('probability-bf16',
         'divide_checked(exp_pending, denominator, "Compressor probability");',
         'widen(df::quant::detail::bf16_rne(\n'
         '          divide_checked(exp_pending, denominator, "Compressor probability")));', 'mixed-group'),
        ('single-slot-denominator',
         'denominator = add_checked(denominator, exp_current,\n'
         '                            "Compressor softmax denominator");',
         'denominator = add_checked(denominator, 0u,\n'
         '                            "Compressor softmax denominator");', 'mixed-group'),
        ('pending-kv-current',
         'pool_channel(state_snapshot.pending_kv_bits[channel],',
         'pool_channel(kv[channel],', 'mixed-group'),
        ('pool-channel-shift',
         'pool_channel(state_snapshot.pending_kv_bits[channel],',
         'pool_channel(state_snapshot.pending_kv_bits[(channel + 1) % length],', 'mixed-group'),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--case', action='append', default=[])
    args = parser.parse_args()
    selected = [m for m in mutations() if not args.case or m[0] in args.case]
    if not selected or set(args.case) - {m[0] for m in selected}:
        parser.error('no matching P0049 source mutations')
    driver = load_driver()
    source_path = ROOT / 'src/attn/compressor.cpp'
    source = source_path.read_text()
    commands = json.loads((args.build / 'compile_commands.json').read_text())
    entry = next(e for e in commands if Path(e['file']).resolve() == source_path)
    flags = entry.get('arguments')
    if flags is None:
        import shlex
        flags = shlex.split(entry['command'])
    filtered = []
    index = 1
    while index < len(flags):
        value = flags[index]
        if value == '-o':
            index += 2
        elif value == '-c':
            index += 2
        else:
            filtered.append(value)
            index += 1
    libraries = [args.build / 'src' / name / f'libdf_{name}.a'
                 for name in ('attn', 'core', 'quant')]
    report = {
        'plan': 'P0049', 'source': str(source_path),
        'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
        'baseline': str(args.exe),
        'baseline_sha256': hashlib.sha256(args.exe.read_bytes()).hexdigest(),
        'libraries': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in libraries},
        'mutations': [], 'status': 'running',
    }
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    try:
        with tempfile.TemporaryDirectory(prefix='p0049-compressor-mutants-') as directory:
            work = Path(directory)
            # The include search retains the original source's relative private headers.
            for name, old, new, fixture in selected:
                if source.count(old) != 1:
                    raise AssertionError(f'{name}: expected one unique mutation site')
                case = driver.FIXTURES[fixture]
                driver.check(case, driver.execute(args.exe, case))
                altered = work / f'{name}.cpp'
                altered.write_text(source.replace(old, new))
                executable = work / name
                command = [flags[0], *filtered,
                    '-I' + str(ROOT / 'include'), '-I' + str(ROOT / 'src/attn'),
                    str(altered), str(ROOT / 'tests/attn/compressor_exec.cpp'),
                    *map(str, libraries), '-o', str(executable)]
                start = time.time_ns()
                process = subprocess.run(command, cwd=entry['directory'], env=environment,
                                         capture_output=True, text=True, timeout=180)
                evidence = {'name': name, 'argv': command, 'started_ns': start,
                    'finished_ns': time.time_ns(), 'compile_returncode': process.returncode,
                    'stdout': process.stdout, 'stderr': process.stderr}
                report['mutations'].append(evidence)
                if process.returncode or process.stderr:
                    raise AssertionError(f'{name}: compile failed or warned: {process.stderr}')
                response = driver.execute(executable, case)
                if 'error' in response:
                    raise AssertionError(f'{name}: rejection is not numeric detection: {response}')
                differences = driver.numeric_mismatches(case, response)
                if not differences:
                    raise AssertionError(f'{name}: completed mutant was not detected')
                evidence['detection'] = 'completed-numeric-mismatch'
                evidence['differing_fields'] = differences
                evidence['response'] = response
                driver.check(case, driver.execute(args.exe, case))
        report['status'] = 'passed'
        print(f'P0049 production source mutations: {len(selected)}/{len(selected)}, completed numeric mismatches only')
        return 0
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
