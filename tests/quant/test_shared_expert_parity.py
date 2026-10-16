#!/usr/bin/env python3
"""P0030 incremental production shared-expert parity; never collects older suites."""

import argparse
import itertools
import subprocess
import sys
import unittest
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ref import shared_expert as impl
from test_codec_parity import Case, HarnessError, parse_response, run_executor
from test_dequant_parity import ENVIRONMENTS, MXCSR_STATUS, mxcsr_probe
import test_shared_expert as fixtures

EXE = None
EXE_ARGS = []
SELECT = []
NAMES = ('input', 'w1packed', 'w1scale', 'w2packed', 'w2scale', 'w3packed',
         'w3scale', 'input_codes', 'input_scales', 'gate', 'up', 'hidden',
         'hidden_codes', 'hidden_scales', 'out', 'gate_bits', 'up_bits',
         'silu_bits', 'gated_bits', 'weighted_bits')
WIDTHS = (2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 2, 4, 4, 4, 4, 4)
LABELS = {7: 'input_codes', 8: 'input_scales', 9: 'gate_bf16', 10: 'up_bf16',
          11: 'hidden_bf16', 12: 'hidden_codes', 13: 'hidden_scales', 14: 'output_bf16',
          **dict(enumerate(fixtures.BRIDGE_FIELDS[:-1], 15))}


def nan(value, width):
    return ((value & 0x7FFF) > 0x7F80 if width == 16 else
            (value & 0x7FFFFFFF) > 0x7F800000)


@lru_cache(maxsize=64)
def oracle_stages(inputs, descriptors):
    """The validation-chain parent supplies expectations, independently cross-checked."""
    matrices = tuple(impl.FP8Matrix(*descriptor) for descriptor in descriptors)
    trace = impl.trace_shared_expert(inputs, *matrices)
    direct = impl.shared_expert(inputs, *matrices)
    independent = fixtures.expected_shared_expert(inputs, *matrices)
    test = unittest.TestCase()
    fixtures.check_trace(test, trace, independent, 'P0030 oracle/independent')
    fixtures.check_sequence(test, direct, independent['output_bf16'], 'P0030 ordinary')
    fixtures.check_sequence(test, direct, trace.output_bf16, 'P0030 ordinary/trace')
    if trace.bridge.weighted_bits != trace.bridge.gated_bits:
        raise HarnessError('unweighted oracle unexpectedly applied route multiplication')
    stages = {7: trace.input_codes, 8: trace.input_scales, 9: trace.gate_bf16,
              10: trace.up_bf16, 11: trace.bridge.bf16_bits, 12: trace.hidden_codes,
              13: trace.hidden_scales, 14: direct}
    stages.update({i: getattr(trace.bridge, field)
                   for i, field in enumerate(fixtures.BRIDGE_FIELDS[:-1], 15)})
    return stages


class SharedExpertCase(Case):
    """Exact expert wire layout, FP8 payloads, no route field and uint32 responses."""

    def __init__(self, name, inputs, w1, w2, w3, *, traced=False, cap=None,
                 work_shape=None, trace_shape=None, rejected=False, runtime_failure=False,
                 poison=False, poison_writes=False, overlap=None, in_offset=0, out_offset=0):
        self.input = list(inputs)
        self.matrices = (w1, w2, w3)
        self.traced = traced
        d, h = w1.k, w1.n
        self.result_cap = w2.n if cap is None else cap
        self.work_shape = list((d, d // 32, h, h, h, h, h // 32)
                               if work_shape is None else work_shape)
        self.trace_shape = None if trace_shape is None else list(trace_shape)
        self.runtime_failure = runtime_failure
        self.poison, self.poison_writes = poison, poison_writes
        self.overlap, self.in_offset, self.out_offset = overlap, in_offset, out_offset
        self.sections = [self.input, *[list(values) for matrix in self.matrices
                                      for values in (matrix.w_codes, matrix.scale_b)]]
        self.counts = [len(section) for section in self.sections] + self.work_shape + [self.result_cap]
        if traced:
            self.counts += [h] * 5 if trace_shape is None else list(trace_shape)
        self.order = [7, 8, 9, 10, *range(15, len(self.counts)), 11, 12, 13, 14]
        self.labels = []
        self.kinds = []
        active = {7: d, 8: d // 32, 9: h, 10: h, 11: h, 12: h, 13: h // 32,
                  14: w2.n, **dict.fromkeys(range(15, 20), h)}
        for index in self.order:
            for position in range(self.counts[index]):
                used = position < active[index]
                self.labels.append(f'{LABELS[index]}[{position}]' + ('' if used else '.tail'))
                kind = WIDTHS[index] * 8 if index in (9, 10, 11, 14, 15, 16, 17, 18, 19) and used else 0
                self.kinds.append((WIDTHS[index] * 8, kind))
        expected = ('err', 'invalid_argument') if rejected else ('ok', self.expected())
        super().__init__(name + ('.trace' if traced else '.ordinary'),
                         'shared_expert_trace' if traced else 'shared_expert_bf16',
                         (), [], len(self.labels), 4, expected)

    def expected(self):
        descriptors = tuple((m.n, m.k, tuple(m.w_codes), tuple(m.scale_b)) for m in self.matrices)
        sources = oracle_stages(tuple(self.input), descriptors)
        sizes = [count * WIDTHS[index] for index, count in enumerate(self.counts)]
        owners = [bytearray([0xA5]) * size for size in sizes]
        offsets = [0] * len(sizes)
        if self.overlap:
            pair = [NAMES.index(name) for name in self.overlap.split(',')]
            backing = bytearray([0xA5]) * max(sizes[i] + offset for i, offset in
                                              zip(pair, (self.in_offset, self.out_offset)))
            for index, offset in zip(pair, (self.in_offset, self.out_offset)):
                owners[index], offsets[index] = backing, offset
        for index, values in [*enumerate(self.sections),
                              *((i, sources[i]) for i in self.order)]:
            data = b''.join(value.to_bytes(WIDTHS[index], sys.byteorder) for value in values)
            start = offsets[index]
            owners[index][start:start + len(data)] = data
        result = []
        for index in self.order:
            start = offsets[index]
            data = owners[index][start:start + sizes[index]]
            result += [int.from_bytes(data[pos:pos + WIDTHS[index]], sys.byteorder)
                       for pos in range(0, len(data), WIDTHS[index])]
        return result

    def line(self):
        fields = [self.op, 'shape=' + ','.join(str(v) for m in self.matrices for v in (m.n, m.k)),
                  f'cap={self.result_cap}', 'work_shape=' + ','.join(map(str, self.work_shape))]
        if self.trace_shape is not None:
            fields.append('trace_shape=' + ','.join(map(str, self.trace_shape)))
        for flag in ('runtime_failure', 'poison', 'poison_writes'):
            if getattr(self, flag):
                fields.append(flag)
        if self.overlap:
            fields += ['overlap=' + self.overlap, f'in_offset={self.in_offset}',
                       f'out_offset={self.out_offset}']
        return ' '.join(fields) + ' : ' + ' ; '.join(
            ' '.join(f'{value:x}' for value in section) for section in self.sections)


def check_shared(case, response):
    """Compare each boundary, enforcing its width before permitting NaN classification."""
    if case.expect[0] == 'err':
        if response[:2] != case.expect:
            return f'{case.name}: expected invalid_argument, got {response[:2]}'
        if response[2]:
            return f'{case.name}: forbidden storage changed on rejection'
        return None
    if response[0] != 'ok':
        return f'{case.name}: expected ok, got {response[1]}'
    if len(response[1]) != len(case.expect[1]):
        return f'{case.name}: response length mismatch'
    for want, got, label, (width, float_width) in zip(
            case.expect[1], response[1], case.labels, case.kinds):
        if type(got) is not int or not 0 <= got < 1 << width:
            return f'{case.name}.{label}: value exceeds {width}-bit unsigned storage'
        if want != got and not (float_width and nan(want, float_width) and nan(got, float_width)):
            return f'{case.name}.{label}: expected {want:#x}, got {got:#x}'
    return None


def execute(exe, cases, args=()):
    return run_executor(exe, cases, args)


def failures(cases, args=()):
    return [message for case, response in zip(cases, execute(EXE, cases, args))
            if (message := check_shared(case, response))]


def both(name, args, **kwargs):
    for traced in (False, True):
        yield SharedExpertCase(name, *args, traced=traced, **kwargs)


def special_args(kind):
    const = fixtures.constant_matrix
    inputs = (0x3F80,) * 32
    first = const(64, 32, 0x38, 0x7F)
    final = fixtures.matrix(32, 64, 3)
    positive, negative = const(64, 32, 0x7E, 0xFE), const(64, 32, 0xFE, 0xFE)
    if kind == 'hidden-nonfinite':
        return inputs, negative, final, first
    if kind == 'final-inf':
        return inputs, first, const(32, 64, 0x7E, 0xFE), first
    if kind == 'final-nan':
        return inputs, first, fixtures.opposing_matrix(32, 64), first
    gate, up = {'gate-inf': (positive, first), 'up-inf': (first, positive),
                'up-negative-inf': (first, negative), 'both-inf': (positive, positive),
                'opposite-inf': (positive, negative)}[kind]
    return inputs, gate, final, up


def parity_cases():
    for d, h in ((32, 32), (32, 64), (64, 96), (96, 32), (64, 64)):
        yield from both(f'rectangular.{d}x{h}.actualquant.row31-32', fixtures.fixture(d, h),
                        cap=d + 3, work_shape=(d + 3, d // 32 + 2, h + 3, h + 2,
                                               h + 1, h + 4, h // 32 + 2))
    zero = fixtures.constant_matrix(32, 32, 0, 0x7F)
    yield from both('zeros.signed.subnormal', ((0, 0x8000, 1, 0x8001) * 8, zero, zero, zero))
    for kind in ('gate-inf', 'up-inf', 'up-negative-inf', 'both-inf', 'opposite-inf',
                 'final-inf', 'final-nan'):
        yield from both(kind, special_args(kind))


def contract_cases():
    base = fixtures.fixture(32, 64)
    inputs, w1, w2, w3 = base
    for traced in (False, True):
        def reject(name, args=base, **kwargs):
            return SharedExpertCase(name, *args, traced=traced, rejected=True, **kwargs)
        yield reject('metadata.short-out', cap=31, poison=True)
        for pos in range(7):
            work = [32, 1, 64, 64, 64, 64, 2]
            work[pos] -= 1
            yield reject(f'metadata.short-work.{pos}', work_shape=work, poison=True)
        for length in (0, 31, 33):
            yield reject(f'metadata.input-length.{length}', (inputs[:length] + (0,) * max(0, length - 32),
                                                          w1, w2, w3), poison=True)
        for pos in range(3):
            for field in ('n', 'k'):
                for value in (0, 31, 33, getattr(base[pos + 1], field) + 32):
                    changed = list(base)
                    changed[pos + 1] = replace(changed[pos + 1], **{field: value})
                    yield reject(f'metadata.matrix.{pos}.{field}.{value}', changed, poison=True)
            for field in ('w_codes', 'scale_b'):
                for delta in (-1, 1):
                    changed = list(base)
                    values = tuple(getattr(changed[pos + 1], field))
                    values = values[:-1] if delta < 0 else values + (0,)
                    changed[pos + 1] = replace(changed[pos + 1], **{field: values})
                    yield reject(f'metadata.length.{pos}.{field}.{delta}', changed, poison=True)
                for bad in ((0x7F, 0xFF) if field == 'w_codes' else (0xFF,)):
                    changed = list(base)
                    values = tuple(getattr(changed[pos + 1], field))[:-1] + (bad,)
                    changed[pos + 1] = replace(changed[pos + 1], **{field: values})
                    yield reject(f'contents.matrix.{pos}.{field}.late.{bad:x}', changed,
                                 poison_writes=True)
        for bad in (0x7F80, 0xFF80, 0x7FC1, 0xFFC1):
            yield reject(f'contents.input-last.{bad:x}', (inputs[:-1] + (bad,), w1, w2, w3),
                         poison_writes=True)
        if traced:
            for pos in range(5):
                for delta in (-1, 1):
                    shape = [64] * 5
                    shape[pos] += delta
                    yield reject(f'metadata.trace-shape.{pos}.{delta}', trace_shape=shape, poison=True)
        yield reject('runtime.hidden-nonfinite', special_args('hidden-nonfinite'),
                     runtime_failure=True, cap=35, work_shape=(35, 3, 67, 66, 65, 68, 4))
        writes = (7, 8, 9, 10, 11, 12, 13, 14, *range(15, 20)) if traced else tuple(range(7, 15))
        for first, second in itertools.combinations(writes, 2):
            if WIDTHS[first] == WIDTHS[second]:
                yield reject(f'alias.write.{NAMES[first]}.{NAMES[second]}',
                             overlap=f'{NAMES[first]},{NAMES[second]}', poison=True)
        for read in range(7):
            for write in writes:
                if WIDTHS[read] == WIDTHS[write]:
                    yield reject(f'alias.read-write.{NAMES[read]}.{NAMES[write]}',
                                 overlap=f'{NAMES[read]},{NAMES[write]}', poison=True)
        yield reject('alias.offset-gate-up', overlap='gate,up', out_offset=2)
        yield reject('alias.out-tail-scratch', overlap='out,gate', cap=100, out_offset=72)
        yield SharedExpertCase('alias.scratch-tail-neighbor', *base, traced=traced,
                               work_shape=(32, 1, 132, 64, 64, 64, 2),
                               overlap='gate,up', out_offset=136)
        yield SharedExpertCase('alias.out-scratch-neighbor', *base, traced=traced,
                               cap=36, overlap='out,gate', out_offset=72)
        yield SharedExpertCase('alias.out-tail-readonly', *base, traced=traced,
                               cap=68, overlap='out,input', out_offset=72)
        shared = (inputs, w1, w2, w1)
        for names in ('w1packed,w3packed', 'w1scale,w3scale'):
            yield SharedExpertCase('alias.readonly.' + names, *shared, traced=traced, overlap=names)


def probe_case(name, op, fields, expected):
    case = Case(name, op, (), [], len(expected[1]) if expected[0] == 'ok' else 0, 8, expected)
    case.line = lambda: op + ' ' + fields + ' :'
    return case


def count_cases():
    maximum = (1 << 64) - 1
    valid = (64, 32, 32, 64, 64, 32)
    for traced in (False, True):
        op = 'shared_expert_counts_trace' if traced else 'shared_expert_counts'
        def add(name, count, shape, cap, expected):
            return probe_case('counts.' + name + ('.trace' if traced else '.ordinary'), op,
                              f'input_count={count} shape=' + ','.join(map(str, shape)) + f' cap={cap}',
                              expected)
        yield add('valid', 32, valid, 35, ('ok', [1, 2, 2048, 2, 2048, 2, 2048, 2]))
        yield add('valid-nonsquare', 96, (32, 96, 96, 32, 32, 96), 96,
                  ('ok', [3, 1, 3072, 3, 3072, 3, 3072, 3]))
        for pos in range(6):
            for bad in (0, 31, valid[pos] + 32):
                shape = list(valid)
                shape[pos] = bad
                yield add(f'shape.{pos}.{bad}', 32, shape, 32, ('err', 'invalid_argument'))
        for count in (0, 31, 64):
            yield add(f'input.{count}', count, valid, 32, ('err', 'invalid_argument'))
        yield add('out-byte-overflow', 32, valid, maximum, ('err', 'invalid_argument'))
        for d, h in ((32, (maximum // 32 + 1)),
                     (maximum & ~31, 32), (32, (maximum // 4 + 1))):
            yield add(f'product-byte-overflow.{d}.{h}', d, (h, d, d, h, h, d), d,
                      ('err', 'invalid_argument'))


def storage_cases():
    vectors = (
        ('read-scratch-overlap', 'read,scratch', 0, 1, 64, 64, 96, 64, True),
        ('read-scratch-adjacent', 'read,scratch', 0, 64, 64, 64, 96, 64, False),
        ('scratch-out-tail', 'scratch,out', 72, 0, 64, 64, 160, 64, True),
        ('scratch-out-adjacent', 'scratch,out', 160, 0, 64, 64, 160, 64, False),
        ('read-out-prefix', 'read,out', 63, 0, 64, 64, 160, 64, True),
        ('read-out-tail', 'read,out', 64, 0, 64, 64, 160, 64, False),
        ('read-out-adjacent', 'read,out', 160, 0, 64, 64, 160, 64, False),
        ('mixed-out-trace-tail', 'scratch,out', 72, 0, 256, 256, 336, 64, True),
        ('mixed-out-trace-adjacent', 'scratch,out', 336, 0, 256, 256, 336, 64, False),
        ('short-out-prefix', 'read,scratch', 0, 64, 64, 64, 63, 64, True),
    )
    for name, pair, first, second, read, write, out, used, rejected in vectors:
        yield probe_case('storage.' + name, 'shared_expert_storage',
                         f'cap={out} work_shape={read},{write},{out},{used} overlap={pair} '
                         f'in_offset={first} out_offset={second}',
                         ('err', 'invalid_argument') if rejected else ('ok', []))


def selected(cases):
    result = [case for case in cases if not SELECT or any(token in case.name for token in SELECT)]
    if not result:
        raise AssertionError('empty selection is not acceptance')
    return result


def check_probe(case, response):
    if case.expect[0] == 'err':
        return None if response == (*case.expect, False) else f'{case.name}: bad rejection {response}'
    return None if response == case.expect else f'{case.name}: expected {case.expect}, got {response}'


class Parity(unittest.TestCase):
    def test_every_stage_parent_and_independent(self):
        self.assertEqual(failures(selected(parity_cases()), EXE_ARGS), [])

    def test_fixture_discriminates_shared_quant_and_unweighted_bridge(self):
        args = fixtures.fixture(64, 96)
        stages = oracle_stages(tuple(args[0]), tuple((m.n, m.k, tuple(m.w_codes), tuple(m.scale_b))
                                                   for m in args[1:]))
        self.assertNotEqual(stages[9][31], stages[9][32])
        self.assertNotEqual(stages[9], stages[10])
        self.assertNotEqual(stages[7], stages[12])
        self.assertEqual(stages[18], stages[19])


class Contract(unittest.TestCase):
    def test_metadata_contents_alias_runtime_counts_and_byte_storage(self):
        cases = selected([*contract_cases(), *count_cases(), *storage_cases()])
        messages = []
        for case, response in zip(cases, execute(EXE, cases, EXE_ARGS)):
            checker = check_shared if isinstance(case, SharedExpertCase) else check_probe
            message = checker(case, response)
            if message:
                messages.append(message)
        self.assertEqual(messages, [])


class Environment(unittest.TestCase):
    def test_complete_mxcsr_ordinary_trace_success_and_rejection(self):
        cases = [*both('environment.finite', fixtures.fixture()),
                 *both('environment.inf-recovery', special_args('both-inf')),
                 *both('environment.final-nan', special_args('final-nan')),
                 *both('environment.runtime', special_args('hidden-nonfinite'),
                       rejected=True, runtime_failure=True)]
        base = fixtures.fixture()
        cases += list(both('environment.metadata-reject', base, cap=31, rejected=True, poison=True))
        cases += list(both('environment.contents-reject',
                           (base[0][:-1] + (0x7FC1,), *base[1:]), rejected=True))
        cases = selected(cases)
        for environment, csr in ENVIRONMENTS.items():
            for status in ('clear', 'set'):
                with self.subTest(environment=environment, status=status):
                    probe = mxcsr_probe()
                    requests = [item for case in cases for item in (probe, case, probe)]
                    responses = execute(EXE, requests,
                                        [f'--mxcsr={environment}', f'--status={status}', *EXE_ARGS])
                    expected = csr | (MXCSR_STATUS if status == 'set' else 0)
                    for index, case in enumerate(cases):
                        before, response, after = responses[index * 3:index * 3 + 3]
                        self.assertEqual(before, ('ok', [expected]))
                        self.assertEqual(after, ('ok', [expected]))
                        self.assertIsNone(check_shared(case, response))


class Harness(unittest.TestCase):
    def sample(self):
        return list(both('harness.sample', fixtures.fixture()))

    def test_executor_faults_snapshots_and_runtime_boundary(self):
        cases = self.sample()
        self.assertEqual(failures(cases, EXE_ARGS), [])
        for fault in ('crash', 'exit', 'garbage', 'drop', 'input-write'):
            with self.subTest(fault=fault), self.assertRaises(HarnessError):
                failures(cases, [f'--fault={fault}'])
        with self.assertRaises(HarnessError):
            execute(EXE.with_name('p0030_missing_executor'), cases)
        self.assertEqual(len(failures(cases, ['--fault=mismatch'])), len(cases))
        for runtime in (False, True):
            rejected = list(both('harness.reject', special_args('hidden-nonfinite') if runtime else
                                 fixtures.fixture(), rejected=True,
                                 **({'runtime_failure': True} if runtime else {'cap': 31})))
            self.assertEqual(failures(rejected, EXE_ARGS), [])
            for response, case in zip(execute(EXE, rejected, ['--fault=reject-input-write']), rejected):
                self.assertEqual(response, ('err', 'invalid_argument', True))
                self.assertIsNotNone(check_shared(case, response))
            if runtime:
                with self.assertRaises(HarnessError):
                    execute(EXE, rejected, ['--fault=expert-early-reject'])

    def test_gap_snapshot_and_poison_controls(self):
        success = next(case for case in contract_cases()
                       if case.name == 'alias.scratch-tail-neighbor.ordinary')
        self.assertEqual(failures([success]), [])
        with self.assertRaises(HarnessError):
            failures([success], ['--fault=shared-gap-write'])
        runtime = SharedExpertCase('harness.runtime-gap', *special_args('hidden-nonfinite'),
                                  runtime_failure=True, rejected=True, overlap='gate,up',
                                  work_shape=(32, 1, 132, 64, 64, 64, 2), out_offset=136)
        self.assertEqual(execute(EXE, [runtime])[0], ('err', 'invalid_argument', False))
        self.assertEqual(execute(EXE, [runtime], ['--fault=shared-gap-write'])[0],
                         ('err', 'invalid_argument', True))
        asan = execute(EXE, [Case('asan', 'asan', (), [], 1, 4, ('ok', []))])[0][1][0]
        valid = SharedExpertCase('harness.poison-valid', *fixtures.fixture(), poison=True)
        if asan:
            with self.assertRaises(HarnessError):
                execute(EXE, [valid])
        else:
            self.assertEqual(failures([valid]), [])

    def test_each_stage_width_nan_classification_and_parser(self):
        case = self.sample()[1]
        response = execute(EXE, [case])[0]
        self.assertIsNone(check_shared(case, response))
        for label in set(label.split('[')[0] for label in case.labels):
            index = next(i for i, name in enumerate(case.labels) if name.startswith(label + '['))
            changed = response[1].copy()
            changed[index] ^= 1
            self.assertIsNotNone(check_shared(case, ('ok', changed)), label)
            changed[index] = 1 << case.kinds[index][0]
            self.assertIsNotNone(check_shared(case, ('ok', changed)), label)
        nan_case = SharedExpertCase('harness.nan', *special_args('final-nan'), traced=True)
        values = list(nan_case.expect[1])
        index = nan_case.labels.index('output_bf16[0]')
        for value, accepted in ((0xFFC1, True), (0x7F80, False), (0, False), (0x17FC1, False),
                                (-1, False), (True, False)):
            changed = values.copy()
            changed[index] = value
            self.assertEqual(check_shared(nan_case, ('ok', changed)) is None, accepted)
        for width, payload in ((16, 0xFFC1), (32, 0xFFC12345)):
            synthetic = self.sample()[1]
            index = next(i for i, pair in enumerate(synthetic.kinds) if pair[1] == width)
            expected = list(synthetic.expect[1])
            expected[index] = payload
            synthetic.expect = ('ok', expected)
            actual = expected.copy()
            actual[index] = 0x7FC1 if width == 16 else 0x7FC00001
            self.assertIsNone(check_shared(synthetic, ('ok', actual)))
            actual[index] |= 1 << width
            self.assertIsNotNone(check_shared(synthetic, ('ok', actual)))
        for line in ('ok ' + ' '.join(['00000000'] * (case.cap - 1)),
                     'ok ' + ' '.join(['0000'] * case.cap),
                     'ok ' + ' '.join(['100000000'] * case.cap)):
            with self.assertRaises(HarnessError):
                parse_response(case, line)

    def test_protocol_and_driver_fail_closed(self):
        case = self.sample()[0]
        valid = case.line()
        head, payload = valid.split(' : ')
        malformed = [head, valid + ' ;', valid.rsplit(' ; ', 1)[0],
                     valid.replace('work_shape=', 'work_shape=1,'),
                     valid.replace('shape=', 'shape=1,', 1),
                     valid.replace('cap=', 'cap=1 cap=', 1),
                     valid.replace('shared_expert_bf16', 'shared_expert_unknown'),
                     head + ' route=3f800000 : ' + payload,
                     head + ' trace_shape=32,32,32,32,32 : ' + payload,
                     head + ' in_offset=2 : ' + payload]
        sections = payload.split(' ; ')
        for section, token in ((0, '10000'), (1, '100'), (2, '100')):
            changed = sections.copy()
            changed[section] = token + ' ' + ' '.join(changed[section].split()[1:])
            malformed.append(head + ' : ' + ' ; '.join(changed))
        for text in malformed:
            self.assertNotEqual(text, valid)
            proc = subprocess.run([str(EXE)], input=text + '\n', capture_output=True,
                                  text=True, timeout=120)
            self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        commands = [['--suite', 'parity', '--case', 'nonexistent-p0030-case'],
                    ['--control', 'error'], ['--control', 'skip'],
                    ['--suite', 'parity', '--case', 'rectangular.32x32', '--exe-arg=--fault=mismatch'],
                    ['--suite', 'contract', '--exe-arg=--fault=crash'],
                    ['--suite', 'environment', '--exe-arg=--fault=exit']]
        for options in commands:
            proc = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                                   '--exe', str(EXE), *options], cwd='/tmp', capture_output=True,
                                  text=True, timeout=900)
            self.assertNotEqual(proc.returncode, 0, options)


SUITES = {'parity': Parity, 'contract': Contract, 'environment': Environment, 'harness': Harness}


def main():
    global EXE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--suite', choices=SUITES)
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--exe-arg', action='append', default=[])
    parser.add_argument('--control', choices=('skip', 'error'))
    args = parser.parse_args()
    EXE = args.exe.resolve()
    SELECT.extend(args.case)
    EXE_ARGS.extend(args.exe_arg)
    if args.control:
        class Control(unittest.TestCase):
            def runTest(self):
                if args.control == 'skip':
                    self.skipTest('P0030 skip control')
                raise RuntimeError('P0030 error control')
        suite = unittest.TestSuite([Control()])
    elif args.suite:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(SUITES[args.suite])
    else:
        parser.error('--suite is required unless --control is used')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and result.testsRun and not result.skipped else 1


if __name__ == '__main__':
    sys.exit(main())
