#!/usr/bin/env python3
"""P0030 temporary C++ shared-expert mutations; only completed numeric errors count."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from act_quant_sensitivity import build
from test_codec_parity import HarnessError
from test_shared_expert_parity import SharedExpertCase, check_shared, execute, fixtures, nan

TARGET = Path('src/quant/shared_expert.cpp')
LINEAR = '''void linear(std::span<const std::uint8_t> codes, std::span<const std::uint8_t> scales,
            SharedExpertMatrix matrix, std::span<std::uint16_t> out) {
  const std::size_t scale_stride = matrix.k / kGroup;
  for (std::size_t row = 0; row < matrix.n; ++row) {
    fp8_grouped_dot(codes, matrix.w_codes.subspan(row * matrix.k, matrix.k), scales,
                    matrix.scale_b.subspan((row / kGroup) * scale_stride, scale_stride),
                    out.subspan(row, 1));
  }
}'''
TRUNCATED_LINEAR = '''void linear(std::span<const std::uint8_t> codes, std::span<const std::uint8_t> scales,
            SharedExpertMatrix matrix, std::span<std::uint16_t> out, bool truncate = false) {
  const std::size_t scale_stride = matrix.k / kGroup;
  for (std::size_t row = 0; row < matrix.n; ++row) {
    if (truncate) {
      std::uint32_t fp32_bits = 0;
      fp8_grouped_dot(codes, matrix.w_codes.subspan(row * matrix.k, matrix.k), scales,
                      matrix.scale_b.subspan((row / kGroup) * scale_stride, scale_stride),
                      std::span<std::uint32_t>(&fp32_bits, 1));
      out[row] = static_cast<std::uint16_t>(fp32_bits >> 16);
    } else {
      fp8_grouped_dot(codes, matrix.w_codes.subspan(row * matrix.k, matrix.k), scales,
                      matrix.scale_b.subspan((row / kGroup) * scale_stride, scale_stride),
                      out.subspan(row, 1));
    }
  }
}'''
PROJECTIONS = '''  linear(input_codes, input_scales, w1, gate);
  linear(input_codes, input_scales, w3, up);'''
SECOND_QUANT = '  act_quant(hidden, hidden_codes, hidden_scales);'
MUTATIONS = (
    ('wrong-scale-row', ((
        'matrix.scale_b.subspan((row / kGroup) * scale_stride, scale_stride)',
        'matrix.scale_b.subspan(0, scale_stride)'),)),
    ('swap-w1-w3', ((PROJECTIONS,
                    '  linear(input_codes, input_scales, w3, gate);\n'
                    '  linear(input_codes, input_scales, w1, up);'),)),
    ('truncate-projection-bf16', ((LINEAR, TRUNCATED_LINEAR), (PROJECTIONS,
                                '  linear(input_codes, input_scales, w1, gate, true);\n'
                                '  linear(input_codes, input_scales, w3, up, true);'))),
    ('omit-second-activation-quant', ((SECOND_QUANT,
                                    '  for (std::size_t i = 0; i < hidden_codes.size(); ++i) {\n'
                                    '    hidden_codes[i] = input_codes[i];\n'
                                    '  }\n'
                                    '  for (std::size_t i = 0; i < hidden_scales.size(); ++i) {\n'
                                    '    hidden_scales[i] = input_scales[i];\n'
                                    '  }'),)),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root, directories, files=()):
    result = {str(path.relative_to(root)): digest(path)
              for directory in directories for path in (root / directory).rglob('*') if path.is_file()}
    result.update({str(path): digest(root / path) for path in files})
    return result


def protected_source(source):
    """Exclude only private linear and numeric evaluate body; retain every preflight/public byte."""
    start = source.index('void linear(')
    stop = source.index('\nvoid evaluate(', start)
    numeric_start = source.index('  act_quant(input, input_codes, input_scales);', stop)
    numeric_stop = source.index('\n}\n', numeric_start)
    return source[:start] + source[stop:numeric_start] + source[numeric_stop:]


def mutate(source, slug, edits):
    changed = source
    for anchor, replacement in edits:
        if changed.count(anchor) != 1:
            raise RuntimeError(f'{slug}: absent or nonunique exact production anchor')
        changed = changed.replace(anchor, replacement)
    if changed == source or protected_source(changed) != protected_source(source):
        raise RuntimeError(f'{slug}: no change or protected preflight/public contract changed')
    return changed


def completed_numeric(executable, cases, args=()):
    """Reject exceptions, protocol, width and storage errors instead of counting them."""
    responses = execute(executable, cases, args)
    records = []
    outputs = []
    for case, response in zip(cases, responses):
        if response[0] != 'ok':
            raise RuntimeError(f'{case.name}: parameter rejection is not numeric evidence')
        message = check_shared(case, response)
        if message and (': expected 0x' not in message or ', got 0x' not in message):
            raise RuntimeError(f'non-numeric failure cannot count: {message}')
        changed = []
        output = []
        for label, (width, float_width), want, got in zip(
                case.labels, case.kinds, case.expect[1], response[1]):
            if type(got) is not int or not 0 <= got < 1 << width:
                raise RuntimeError(f'{case.name}.{label}: out-of-width result is not evidence')
            if label.startswith('output_bf16['):
                output.append(got)
            if want != got and not (float_width and nan(want, float_width) and nan(got, float_width)):
                changed.append({'stage': label, 'formal': want, 'mutant': got})
        outputs.append(output)
        records.append({'case': case.name, 'differences': changed})
    if len(outputs) != 2 or outputs[0] != outputs[1]:
        raise RuntimeError('same-case ordinary and trace did not complete with identical outputs')
    return records


def require_detected(records, slug):
    for record in records:
        if not record['differences'] or not any(
                value['stage'].startswith('output_bf16[') for value in record['differences']):
            raise RuntimeError(f'{slug}: completed ordinary/trace formal output did not differ')
    return records


def require_pristine(executable, cases):
    records = completed_numeric(executable, cases)
    if any(record['differences'] for record in records):
        raise RuntimeError('correct production baseline differs from parent/independent oracle')
    return records


def check_clone(directory, original, expected_source):
    current = snapshot(directory, ('src/quant', 'include'), ('quant_exec.cpp',))
    expected = dict(original)
    expected[str(TARGET)] = hashlib.sha256(expected_source.encode()).hexdigest()
    if current != expected:
        raise RuntimeError('temporary source change escaped the designated shared-expert target')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cxx', default=os.environ.get('CXX', 'c++'))
    args = parser.parse_args()
    if not (ROOT / TARGET).is_file():
        raise RuntimeError('P0030 production shared_expert.cpp is required; no skip is acceptance')
    guarded_dirs = ('src/quant', 'include', 'ref', 'tests/data', 'bench/prompts',
                    'third_party/reference')
    guarded_files = ('AGENTS.md', 'VERSION', 'tests/quant/quant_exec.cpp',
                     'tests/quant/test_shared_expert.py', 'tests/quant/test_shared_expert_parity.py',
                     'tests/quant/shared_expert_sensitivity.py',
                     'tests/quant/shared_expert_scalar_sensitivity.py',
                     'tests/quant/act_quant_sensitivity.py', 'tools/gen_silu_table.py')
    hashes = snapshot(ROOT, guarded_dirs, guarded_files)
    evidence = []
    try:
        values = fixtures.fixture(64, 64)
        if values[1].scale_b[:2] == values[1].scale_b[2:4]:
            raise RuntimeError('sensitivity fixture lacks distinct row-31/32 scale bands')
        cases = [SharedExpertCase('sensitivity.64x64', *values, traced=traced)
                 for traced in (False, True)]
        with tempfile.TemporaryDirectory(prefix='p0030-shared-scalar-sensitivity-') as temp:
            base = Path(temp) / 'pristine'
            (base / 'src').mkdir(parents=True)
            shutil.copytree(ROOT / 'src/quant', base / 'src/quant')
            shutil.copytree(ROOT / 'include', base / 'include')
            shutil.copy(ROOT / 'tests/quant/quant_exec.cpp', base / 'quant_exec.cpp')
            clone_hashes = snapshot(base, ('src/quant', 'include'), ('quant_exec.cpp',))
            source = (base / TARGET).read_text()
            if digest(base / TARGET) != hashes[str(TARGET)]:
                raise RuntimeError('copied baseline is not the guarded production source')
            for slug, edits in MUTATIONS:
                mutate(source, slug, edits)
            pristine = build(base, args.cxx)
            baseline = require_pristine(pristine, cases)
            check_clone(base, clone_hashes, source)
            for slug, edits in MUTATIONS:
                directory = Path(temp) / slug
                shutil.copytree(base, directory, ignore=shutil.ignore_patterns('quant_exec'))
                target = directory / TARGET
                changed = mutate(source, slug, edits)
                target.write_text(changed)
                check_clone(directory, clone_hashes, changed)
                executable = build(directory, args.cxx)
                records = require_detected(completed_numeric(executable, cases), slug)
                check_clone(directory, clone_hashes, changed)
                evidence.append({'variant': slug, 'target': str(TARGET),
                                 'baseline_sha256': hashlib.sha256(source.encode()).hexdigest(),
                                 'mutant_sha256': digest(target), 'cases': records})
                target.write_text(source)
                require_pristine(build(directory, args.cxx), cases)
                check_clone(directory, clone_hashes, source)
            for fault in ('crash', 'exit', 'garbage', 'drop', 'input-write'):
                try:
                    completed_numeric(pristine, cases, [f'--fault={fault}'])
                except HarnessError:
                    pass
                else:
                    raise RuntimeError(f'{fault}: executor fault escaped the nonnumeric gate')
            rejected = [SharedExpertCase('sensitivity.reject-control', *fixtures.fixture(),
                                         cap=31, rejected=True)]
            try:
                completed_numeric(pristine, rejected)
            except RuntimeError as error:
                if 'parameter rejection is not numeric evidence' not in str(error):
                    raise
            else:
                raise RuntimeError('parameter rejection was incorrectly admitted as numeric evidence')
            if require_pristine(pristine, cases) != baseline:
                raise RuntimeError('pristine final same-case retest changed')
            check_clone(base, clone_hashes, source)
    finally:
        if snapshot(ROOT, guarded_dirs, guarded_files) != hashes:
            raise RuntimeError('guarded worktree source/oracle/frozen files or membership changed')
    print('P0030_SHARED_EXPERT_SCALAR_SENSITIVITY ' +
          json.dumps(evidence, sort_keys=True, separators=(',', ':')), flush=True)
    print('P0030 4/4 production variants: completed ordinary/trace output mismatches; '
          'same-case baseline, restorations, final retest and protected hashes passed', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
