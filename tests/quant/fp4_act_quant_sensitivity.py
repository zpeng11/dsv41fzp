"""P0048: real production-source mutations, checked through the accepted scalar driver."""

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
    path = ROOT / 'tests/quant/test_fp4_act_quant_scalar.py'
    spec = importlib.util.spec_from_file_location('p0048_scalar_sensitivity_driver', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def mutations():
    return (
        ('floor_removed', 'constexpr std::uint32_t kMainFloor = 0x3C400000u;',
         'constexpr std::uint32_t kMainFloor = 0;', 'main_kv', [0x3C00] * 16),
        ('reciprocal_for_division', 'main_kv ? divide_finite(bounded, kSix)',
         'main_kv ? detail::multiply_finite(bounded, kSixth)', 'main_kv', [0x3C42] * 16),
        ('index_floor_exponent', '(scale_input >> 23) + ((scale_input & 0x7FFFFFu) != 0)',
         '(scale_input >> 23)', 'index_qk', [0x01C1] * 32),
        ('e4_tie_wrong', 'detail::encode_e4m3fn(scale_input)',
         '(scale_input == 0x43D80000u ? std::uint8_t{0x7D} : detail::encode_e4m3fn(scale_input))',
         'main_kv', [0x4522] * 16),
        ('e2_tie_wrong', 'const std::uint8_t code = encode_e2m1(clamped);',
         'const std::uint8_t code = clamped == 0x3E800000u ? std::uint8_t{1} : encode_e2m1(clamped);',
         'main_kv', [0x40C0, 0x3E80] + [0] * 14),
        ('zero_sign_erased', 'const std::uint8_t code = encode_e2m1(clamped);',
         'const std::uint8_t raw = encode_e2m1(clamped);\n'
         '      const std::uint8_t code = raw == 8 ? std::uint8_t{0} : raw;',
         'main_kv', [0x40C0, 0x8000] + [0] * 14),
        ('nibbles_reversed', 'static_cast<std::uint8_t>(low | (code << 4))',
         'static_cast<std::uint8_t>((low << 4) | code)',
         'main_kv', [0x40C0, 0] + [0] * 14),
        ('quotient_subnormal_flush',
         'const std::uint32_t clamped = (quotient & kSign) | std::min(quotient & kMagnitude, kSix);',
         'const std::uint32_t effective = (quotient & 0x7F800000u) == 0 ? quotient & kSign : quotient;\n'
         '      const std::uint32_t clamped = (effective & kSign) | std::min(effective & kMagnitude, kSix);',
         'index_qk', [0x40C0, 1] + [0] * 30),
        ('clamp_omitted', '(quotient & kSign) | std::min(quotient & kMagnitude, kSix)',
         'quotient', 'main_kv', [0x3C41] * 16),
        ('shared_group_scale', 'input[offset + i] & 0x7FFFu',
         'input[i] & 0x7FFFu',
         'main_kv', [0x40C0] * 16 + [0x3F80] * 16),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', required=True, type=Path)
    parser.add_argument('--library', required=True, type=Path)
    parser.add_argument('--cxx', default='g++')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--case', action='append', default=[])
    args = parser.parse_args()
    selected = [mutation for mutation in mutations()
                if not args.case or mutation[0] in args.case]
    if not selected or any(case not in {mutation[0] for mutation in selected} for case in args.case):
        parser.error('no matching P0048 production mutations')
    driver = load_driver()
    source_path = ROOT / 'src/quant/fp4_act_quant.cpp'
    source = source_path.read_text()
    report = dict(plan='P0048', source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  library=str(args.library), library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
                  baseline=str(args.exe), mutations=[], status='running')
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    try:
        with tempfile.TemporaryDirectory(prefix='p0048-quant-mutants-') as directory:
            work = Path(directory)
            for name, old, new, profile, values in selected:
                if source.count(old) != 1:
                    raise AssertionError(f'{name}: mutation site is not unique')
                case = driver.Case(name, profile, tuple(values), trace=True)
                driver.EXE = args.exe
                driver.check(case, driver.execute([case])[0])
                altered = work / (name + '.cpp')
                altered.write_text(source.replace(old, new))
                executable = work / name
                command = [args.cxx, '-std=c++20', '-O2', '-Wall', '-Wextra', '-Wpedantic',
                           '-fno-fast-math', '-ffp-contract=off',
                           '-I' + str(ROOT / 'include'), '-I' + str(ROOT / 'src/quant'),
                           str(altered), str(ROOT / 'tests/quant/fp4_act_quant_exec.cpp'),
                           str(args.library), '-o', str(executable)]
                start = time.time_ns()
                process = subprocess.run(command, cwd='/tmp', env=environment,
                                         capture_output=True, text=True, timeout=120)
                entry = dict(name=name, compile_command=command, compile_returncode=process.returncode,
                             stdout=process.stdout, stderr=process.stderr, start_ns=start,
                             end_ns=time.time_ns(), detection=None)
                report['mutations'].append(entry)
                if process.returncode or process.stderr:
                    raise AssertionError(f'{name}: mutation failed to compile cleanly: {process.stderr}')
                driver.EXE = executable
                response = driver.execute([case])[0]
                if response.get('error') is not None:
                    raise AssertionError(f'{name}: rejection cannot count as numeric detection')
                try:
                    driver.check(case, response)
                except driver.NumericMismatch as error:
                    entry['detection'] = 'numeric-fail'
                    entry['detail'] = str(error)
                else:
                    raise AssertionError(f'{name}: live mutation was not detected')
                driver.EXE = args.exe
                driver.check(case, driver.execute([case])[0])
        report['status'] = 'passed'
        print(f'P0048 production mutations: {len(selected)}/{len(selected)}, numeric-fail only')
        return 0
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
