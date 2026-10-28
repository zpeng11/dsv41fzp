#!/usr/bin/env python3
"""P0053 synthetic checkpoint binding, runtime continuation and harness gates."""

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
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "runtime_checkpoint_fixture", ROOT / "tests/tools/test_ckpt_compressed_attention.py")
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
SHAPE = fixture.SHAPE
PROTOCOL = "p0053-compressed-attention-runtime-ckpt-v1"
TOOL = ROOT / "tools/ckpt_compressed_attention_runtime.py"
EXES, ENVS, ARTIFACTS = [], {}, None
SERIAL = 0

DRIVER = r'''
import dataclasses
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, @ROOT@)
r = json.load(sys.stdin)
try:
    if r['action'] == 'preload':
        import ref.compressed_attention_runtime
    if r['action'] == 'preload_helper':
        import importlib
        importlib.import_module(r['module'])
    from tools import ckpt_compressed_attention_runtime as t
    action = r['action']
    shape = tuple(r.get('shape', (32,32,2,64,2,32,2,64)))
    if action in ('preload','preload_helper'):
        result = {'incorrectly_accepted': True}
    elif action == 'layout':
        result = {'layout': t.expected_layout(shape), 'modules': t._modules(),
                  'initial_state': dataclasses.asdict(t.initial_state(shape))}
    elif action == 'binding':
        b = t.load_bindings(r['checkpoint'], r['reference'], shape)
        result = {'binding': t._binding_report(b)}
    elif action == 'module_drift':
        t.ref_runtime.__spec__ = None
        t._modules()
    elif action == 'helper_drift':
        module = sys.modules[r['module']]
        if r['kind'] == 'object':
            sys.modules[r['module']] = None
        elif r['kind'] == 'loader':
            module.__spec__.loader = None
        elif r['kind'] == 'origin':
            module.__spec__.origin = '/tmp/wrong-helper.py'
        else:
            module.__file__ = '/tmp/wrong-helper.py'
        t._modules()
    elif action == 'classify':
        fields = t._names(0, 1)
        expected = dict(position=0, next=1, completed=0, rows=0,
                        **{name: (0,) for name in fields})
        actual = dict(expected)
        expected['hidden_bf16'], actual['hidden_bf16'] = (0x7fc1,), (0x7fc2,)
        t.compare_steps([actual], [expected], 1, shape)
        result = {'hidden_nan': True}
        for name in ('current_kv_bf16', 'swa_bf16', 'pending_kv', 'pending_score'):
            left, right = dict(expected), dict(actual)
            pair = (0x7fc10000, 0x7fc20000) if name.startswith('pending_') else (0x7fc1, 0x7fc2)
            left[name], right[name] = (pair[0],), (pair[1],)
            try:
                t.compare_steps([right], [left], 1, shape)
            except t.ConsumptionError as e:
                result[name] = e.code
            else:
                raise AssertionError(name + ' accepted non-hidden NaN payload drift')
    elif action == 'protocol':
        results = []
        for text, trace in r['responses']:
            try:
                t.parse_response(text, None, 5, trace, True, shape)
            except t.ConsumptionError as e:
                results.append(e.code)
            else:
                results.append('accepted')
        result = {'results': results}
    elif action == 'compare_tamper':
        parsed = t.parse_response(r['response'], None, 5, 1, True, shape)
        import copy
        changed = copy.deepcopy(parsed)
        original = changed[3][r['field']][0]
        replacement = (0 if original else 0x3f80) if r['field'] == 'hidden_bf16' else original ^ 1
        changed[3][r['field']] = (replacement, *changed[3][r['field']][1:])
        t.compare_steps(changed, parsed, 1, shape)
    elif action == 'sequence_digest':
        import tempfile
        from types import SimpleNamespace
        binding = t.load_bindings(r['checkpoint'],r['reference'],shape)
        with tempfile.TemporaryDirectory(prefix='p0053-sequence-digest-') as directory:
            directory = Path(directory)
            sequence = t.write_sequence(directory/'sequence.bin',t.input_tokens(5,shape),shape)
            converted = directory/'woa.bf16'
            conversion = directory/'convert.descriptor'
            conversion.write_text(t.conversion_descriptor(binding,converted,shape))
            t._execute_cli(r['exe'],['convert-woa','--descriptor',str(conversion)],'convert',environment=r.get('environment'))
            text = t.descriptor_text(binding,5,0,SimpleNamespace(path=str(converted),size=converted.stat().st_size),shape,sequence)
            descriptor = directory/'run.descriptor'
            descriptor.write_text(text.replace(sequence['sha256'],sequence['sha256'].upper()))
            t._execute_cli(r['exe'],['run','--descriptor',str(descriptor),'--sequence',sequence['path'],'--trace','0'],
                           'uppercase-sequence-sha',environment=r.get('environment'))
            descriptor.write_text(text.replace(sequence['sha256'],'0'*64))
            t._execute_cli(r['exe'],['run','--descriptor',str(descriptor),'--sequence',sequence['path'],'--trace','0'],
                           'bad-sequence-sha',environment=r.get('environment'))
    elif action == 'execute':
        result = t._execute_cli(r['exe'], [], 'negative-executor')
    elif action == 'dirty_gate':
        t.base._check_clean(r['require_clean'], {'git': {'dirty': r['dirty']}}, 'probe')
        result = {'accepted': True}
    elif action == 'report_target':
        result = str(t.base._validate_report_target(r['checkpoint'], r['target']))
    elif action == 'run':
        calls = {'oracle': 0, 'runtime': 0}
        oracle = t.oracle_steps
        evaluate = t.ref_runtime._evaluate
        def counted_oracle(*args, **kwargs):
            calls['oracle'] += 1
            return oracle(*args, **kwargs)
        last_state = []
        def counted_runtime(*args, **kwargs):
            if last_state and args[2] is not last_state[0]:
                raise AssertionError('previous returned state not directly threaded')
            calls['runtime'] += 1
            result = evaluate(*args, **kwargs)
            last_state[:] = [result.output.state]
            return result
        t.oracle_steps = counted_oracle
        t.ref_runtime._evaluate = counted_runtime
        fault = r.get('fault')
        sequence_record = {}
        write_sequence = t.write_sequence
        def capture_sequence(*args, **kwargs):
            record = write_sequence(*args, **kwargs)
            sequence_record.update(record)
            return record
        t.write_sequence = capture_sequence
        if fault in ('identity', 'payload', 'artifact', 'source', 'binary'):
            def progress(phase, detail):
                if phase == 'conversion_done':
                    if fault == 'identity':
                        t.ref_runtime.__spec__ = None
                    elif fault == 'payload':
                        path, offset = r['mutate_path'], r['mutate_offset']
                        with open(path, 'r+b') as stream:
                            stream.seek(offset)
                            value = stream.read(1)
                            stream.seek(offset)
                            stream.write(bytes([value[0] ^ 1]))
                    elif fault == 'artifact':
                        p = Path(sequence_record['path'])
                        data = bytearray(p.read_bytes())
                        data[-1] ^= 1
                        p.write_bytes(data)
                    elif fault == 'source':
                        Path(r['extra_source']).write_text('changed source identity\n')
                    else:
                        with open(r['exes'][0], 'ab') as stream:
                            stream.write(b'identity-drift')
        else:
            progress = None
        report = t.run(r['checkpoint'], r['exes'], r['reference'], steps=r.get('steps',5),
                       stage=r.get('stage','worktree'), shape=shape,
                       test_shape=r.get('test_shape',True), executor_env=r.get('envs'),
                       executor_sources=r.get('executor_sources'), progress=progress)
        result = {'report': report, 'calls': calls}
    else:
        raise AssertionError('unknown action ' + action)
    print(json.dumps({'ok': True, 'result': result}))
except Exception as e:
    print(json.dumps({'ok': False, 'error_type': type(e).__name__,
                      'code': getattr(e,'code',None), 'detail': str(e),
                      'report': getattr(e,'report',None)}))
    sys.exit(2)
'''.replace('@ROOT@', repr(str(ROOT)))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def process(argv, *, payload=None, cwd='/tmp'):
    global SERIAL
    SERIAL += 1
    started = time.time_ns()
    raw = None if payload is None else json.dumps(payload).encode()
    timed_out = False
    try:
        p = subprocess.run([str(x) for x in argv], input=raw, capture_output=True,
                           cwd=cwd, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), timeout=600)
    except subprocess.TimeoutExpired as error:
        timed_out = True
        p = subprocess.CompletedProcess(argv, -1, error.stdout or b'', error.stderr or b'')
    if ARTIFACTS is not None:
        prefix = ARTIFACTS / f'{SERIAL:04d}'
        prefix.with_suffix('.stdout').write_bytes(p.stdout)
        prefix.with_suffix('.stderr').write_bytes(p.stderr)
        if raw is not None:
            prefix.with_suffix('.request').write_bytes(raw)
        prefix.with_suffix('.json').write_text(json.dumps({
            'argv': [str(x) for x in argv], 'cwd': str(cwd), 'start_ns': started,
            'end_ns': time.time_ns(), 'returncode': p.returncode, 'timed_out': timed_out,
            'stdout_sha256': sha(p.stdout), 'stderr_sha256': sha(p.stderr),
            'request_sha256': None if raw is None else sha(raw),
            'environment': {'PYTHONDONTWRITEBYTECODE': '1'}}, indent=2) + '\n')
    if timed_out:
        raise TimeoutError('synthetic subprocess exceeded 600 seconds')
    return p


def probe(action, **request):
    return process([sys.executable, '-c', DRIVER], payload={'action': action, **request})


class RuntimeCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='p0053-runtime-checkpoint-test-')
        cls.root = Path(cls.temp.name)
        cls.checkpoint, cls.reference, cls.truth = fixture.build_checkpoint(cls.root / 'valid')
        cls.valid = None

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def request(self, action, **kwargs):
        return probe(action, checkpoint=str(self.checkpoint), reference=str(self.reference),
                     shape=list(SHAPE), **kwargs)

    def success(self, p):
        self.assertEqual(p.returncode, 0, p.stderr.decode() + p.stdout.decode())
        self.assertEqual(p.stderr, b'')
        result = json.loads(p.stdout)
        self.assertTrue(result['ok'], result)
        return result['result']

    def failure(self, p, codes=None):
        self.assertNotEqual(p.returncode, 0, p.stdout.decode())
        value = json.loads(p.stdout)
        self.assertFalse(value['ok'])
        if codes is not None:
            self.assertIn(value['code'], codes, value)
        return value

    def shared(self):
        if type(self).valid is None:
            type(self).valid = self.success(self.request('run', exes=EXES, envs=ENVS))
        return type(self).valid

    def test_layout_modules_and_canonical_state(self):
        result = self.success(self.request('layout'))
        self.assertEqual(result['layout'], json.loads(json.dumps(fixture.layout(SHAPE))))
        self.assertIn('ref.compressed_attention_runtime', result['modules'])
        self.assertEqual(result['modules']['ref.compressed_attention_runtime']['loader'], 'source-only')
        state = result['initial_state']
        self.assertEqual(state['next_position'], 0)
        for name in ('pending_kv_bits', 'pending_score_bits'):
            self.assertEqual(state[name], [0] * SHAPE[3])
        for name in ('main_packed', 'main_scales', 'index_packed', 'index_scales', 'swa_bf16'):
            self.assertEqual(state[name], [])

    def test_exact_binding_bounds_and_decoys(self):
        binding = self.success(self.request('binding'))['binding']
        self.assertEqual(set(binding), set(fixture.SHORT_ORDER))
        for name in fixture.TENSOR_ORDER:
            got = binding[fixture.SHORT[name]]
            path, offset, length, dtype, shape = fixture.raw_offsets(self.checkpoint, name)
            self.assertEqual((got['path'], got['offset'], got['length'], got['dtype'], tuple(got['shape'])),
                             (path, offset, length, dtype, shape))
            self.assertEqual(got['payload']['sha256'], sha(self.truth[name]['payload']))
        self.assertNotIn('layers.0.attn.indexer.wq_b.scale', [x['name'] for x in binding.values()])

    def test_five_step_runtime_state_and_shared_reference(self):
        value = self.shared()
        report = value['report']
        self.assertEqual(value['calls'], {'oracle': 1, 'runtime': 5})
        self.assertTrue(report['pass'])
        self.assertEqual(report['plan'], 'P0053')
        self.assertEqual(report['evidence_class'], 'synthetic_nonformal')
        self.assertFalse(report.get('formal_clean', False))
        self.assertTrue(report['evidence_window']['stable'])
        self.assertEqual(len(report['executors']), len(EXES))
        records = report['oracle']['records']
        previous = None
        for p, row in enumerate(records):
            rows = (p + 1) // 2
            self.assertEqual((row['next'], row['rows'], row['completed']), (p + 1, rows, bool(p % 2)))
            self.assertEqual(len(row['main_packed']), rows * SHAPE[3] // 2)
            self.assertEqual(len(row['index_scales']), rows * SHAPE[7] // 32)
            self.assertEqual(len(row['swa_bf16']), (p + 1) * SHAPE[3])
            self.assertEqual(row['swa_bf16'][-SHAPE[3]:], row['current_kv_bf16'])
            self.assertEqual('latent' in row, bool(p % 2))
            if previous is not None:
                self.assertEqual(row['swa_bf16'][:-SHAPE[3]], previous['swa_bf16'])
                for field in ('main_packed', 'main_scales', 'index_packed', 'index_scales'):
                    self.assertEqual(row[field][:len(previous[field])], previous[field])
            previous = row
        for exe in report['executors']:
            self.assertTrue(exe['pass'])
            self.assertEqual([m['trace'] for m in exe['modes']], [0,1])
            for mode in exe['modes']:
                self.assertEqual(mode['process']['returncode'],0)
                self.assertEqual(mode['process']['stderr_hex'],'')

    def test_conversion_and_runtime_source_identity(self):
        report = self.shared()['report']
        conversion = report['conversion']
        expected = fixture.convert_wo_a_bytes(self.truth, SHAPE)
        self.assertEqual(conversion['converted']['sha256'], sha(expected))
        self.assertEqual(conversion['verification']['elements'], len(expected)//2)
        sources = {r['relative']: r for r in report['evidence_window']['start']['sources']}
        for name in ('tools/ckpt_compressed_attention_runtime.py',
                     'ref/compressed_attention_runtime.py',
                     'tests/attn/compressed_attention_runtime_ckpt_exec.cpp'):
            self.assertIn(name, sources)
            self.assertEqual(sources[name]['sha256'], sha((ROOT/name).read_bytes()))
        self.assertEqual(report['oracle']['runtime_calls'],5)
        self.assertIn('compressed_attention_runtime.py',report['oracle']['source'])
        self.assertEqual(len(report['processes']),1+2*len(EXES))

    def test_missing_dtype_shape_offset_and_truncation(self):
        def missing(entries):
            del entries[fixture.CNORM]
            return entries
        def dtype(entries):
            entries[fixture.WPROJ]['dtype']='F16'
            return entries
        def shape(entries):
            entries[fixture.KNORM]['shape']=(1,SHAPE[7])
            return entries
        def offset(entries):
            entries[fixture.WQA_W]['header_offsets']=(1,3)
            return entries
        for name, mutate, truncate in [('missing',missing,None),('dtype',dtype,None),
                                      ('shape',shape,None),('offset',offset,None),
                                      ('truncated',None,fixture.CWGATE)]:
            with self.subTest(name=name):
                ckpt,ref,_=fixture.build_checkpoint(self.root/name,mutate=mutate,truncate_name=truncate)
                self.failure(probe('binding',checkpoint=str(ckpt),reference=str(ref),shape=list(SHAPE)))

    def test_preloaded_reference_and_module_drift(self):
        self.failure(self.request('preload'))
        self.failure(self.request('module_drift'), ('identity',))

    def test_helper_source_only_bootstrap_and_identity(self):
        for module in ('tools.ckpt_compressed_attention','tools.ckpt_full_indexer','tools.ckpt_compressed_kv'):
            with self.subTest(module=module):
                self.failure(self.request('preload_helper',module=module))
                for kind in ('object','loader','origin','file'):
                    self.failure(self.request('helper_drift',module=module,kind=kind),('identity',))

    def test_hidden_only_nan_class(self):
        result=self.success(self.request('classify'))
        self.assertTrue(result['hidden_nan'])
        for name in ('current_kv_bf16','swa_bf16','pending_kv','pending_score'):
            self.assertEqual(result[name],'mismatch')

    def test_protocol_and_formal_state_tampering(self):
        modes=self.shared()['report']['executors'][0]['modes']
        ordinary,trace=[m['process']['stdout'] for m in modes]
        bad=[(trace.replace(PROTOCOL,'p0052-compressed-attention-ckpt-v1'),1),
             (trace.replace(' ; swa_bf16=',' ; wrong_window=',1),1),
             (trace+'extra\n',1),(ordinary,1),(trace,0),
             (trace.replace(' ; next=1',' ; next=2',1),1)]
        result=self.success(self.request('protocol',responses=bad))
        self.assertEqual(result['results'],['protocol']*len(bad))
        for field in ('pending_kv','main_packed','index_scales','swa_bf16','hidden_bf16','selected'):
            with self.subTest(field=field):
                self.failure(self.request('compare_tamper',response=trace,field=field),('mismatch',))

    def test_executor_validates_sequence_digest(self):
        value=self.failure(self.request('sequence_digest',exe=EXES[0],environment=ENVS.get(EXES[0])),('executor',))
        self.assertEqual(value['report']['process']['context'],'bad-sequence-sha')
        self.assertIn('sequence sha256 mismatch',value['report']['process']['stdout'])

    def test_executor_failure_keeps_raw_bytes(self):
        stub=self.root/'bad-executor'
        stub.write_text('#!/bin/sh\nprintf "raw-out"\nprintf "raw-err" >&2\nexit 7\n')
        stub.chmod(0o700)
        value=self.failure(self.request('execute',exe=str(stub)),('executor',))
        record=value['report']['process']
        self.assertEqual(record['returncode'],7)
        self.assertEqual(record['stdout_hex'],b'raw-out'.hex())
        self.assertEqual(record['stderr_hex'],b'raw-err'.hex())

    def test_worktree_formal_and_step_argument_gates(self):
        for kwargs in ({'stage':'formal'},{'steps':3},{'steps':65},{'steps':6}):
            with self.subTest(kwargs=kwargs):
                self.failure(self.request('run',exes=EXES[:1],**kwargs),('argument',))
        self.failure(self.request('run',exes=EXES[:1],stage='formal',test_shape=False),('argument',))

    def test_identity_and_payload_drift_after_conversion(self):
        for fault in ('identity','payload','artifact'):
            with self.subTest(fault=fault):
                ckpt,ref,truth=fixture.build_checkpoint(self.root/('drift-'+fault))
                value=self.failure(probe('run',checkpoint=str(ckpt),reference=str(ref),shape=list(SHAPE),
                    exes=EXES[:1],envs=ENVS,fault=fault,mutate_path=str(truth[fixture.CNORM]['shard']),
                    mutate_offset=truth[fixture.CNORM]['offset']),('identity',))
                self.assertFalse(value['report'].get('pass',False))

    def test_source_and_executor_identity_drift(self):
        import shutil
        for fault in ('source', 'binary'):
            with self.subTest(fault=fault):
                extra=self.root/(fault+'-source.cpp')
                extra.write_text('initial source identity\n')
                executable=self.root/(fault+'-executor')
                shutil.copy2(EXES[0],executable)
                envs={str(executable): ENVS[EXES[0]]} if EXES[0] in ENVS else {}
                value=self.failure(self.request('run',exes=[str(executable)],envs=envs,
                    fault=fault,extra_source=str(extra),executor_sources=[str(extra)]),('identity',))
                self.assertFalse(value['report'].get('pass',False))

    def test_dirty_gate_rejects_formal_only(self):
        self.success(self.request('dirty_gate',require_clean=False,dirty=True))
        self.success(self.request('dirty_gate',require_clean=True,dirty=False))
        self.failure(self.request('dirty_gate',require_clean=True,dirty=True),('dirty',))

    def test_report_target_exclusive_and_outside_snapshot(self):
        existing=self.root/'existing.json'
        existing.write_bytes(b'keep')
        for target in (existing,self.checkpoint/'new-report.json'):
            self.failure(self.request('report_target',target=str(target)),('argument','io'))
        for target in (existing,self.checkpoint/'cli-report.json'):
            p=process([sys.executable,TOOL,self.checkpoint,'--exe',EXES[0],
                       '--reference',self.reference,'--stage','worktree','--json',target])
            self.assertEqual(p.returncode,2)
            reason=b'report target already exists' if target==existing else b'report target is inside checkpoint'
            self.assertIn(reason,p.stderr)
        self.assertFalse((self.checkpoint/'cli-report.json').exists())
        self.assertEqual(existing.read_bytes(),b'keep')
        self.assertFalse((self.checkpoint/'new-report.json').exists())

    def test_no_match_filters_and_arbitrary_cwd(self):
        script=Path(__file__).resolve()
        for filters in (['--case','NOT_A_TEST'],['--case','test_layout_modules_and_canonical_state','--case','NOT_A_TEST']):
            p=process([sys.executable,script,'--exe',EXES[0],*filters])
            self.assertNotEqual(p.returncode,0)
            self.assertIn(b'No tests match',p.stdout+p.stderr)


def main():
    global EXES,ENVS,ARTIFACTS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe',action='append',required=True,type=Path)
    parser.add_argument('--asan-exe',action='append',default=[],type=Path)
    parser.add_argument('--asan-preload',type=Path)
    parser.add_argument('--artifacts',type=Path)
    parser.add_argument('--case',action='append',default=[])
    args=parser.parse_args()
    EXES=[str(p.resolve()) for p in args.exe]
    if any(not Path(p).is_file() for p in EXES):
        parser.error('all executors must exist')
    sanitized=[str(p.resolve()) for p in args.asan_exe]
    if sanitized and (not args.asan_preload or not args.asan_preload.is_file()):
        parser.error('--asan-exe requires existing --asan-preload')
    if any(p not in EXES for p in sanitized):
        parser.error('--asan-exe must identify a supplied --exe')
    ENVS={p:{'LD_PRELOAD':str(args.asan_preload.resolve()),
             'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1:exitcode=86',
             'UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'} for p in sanitized}
    if args.artifacts:
        ARTIFACTS=args.artifacts.resolve()
        ARTIFACTS.mkdir(parents=True,exist_ok=False)
    loader=unittest.TestLoader()
    all_tests=list(loader.loadTestsFromTestCase(RuntimeCheckpointTests))
    for name in args.case:
        if not any(name in test.id() for test in all_tests):
            parser.error('No tests match '+name)
    selected=[test for test in all_tests if not args.case or any(name in test.id() for name in args.case)]
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(selected))
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__=='__main__':
    raise SystemExit(main())
