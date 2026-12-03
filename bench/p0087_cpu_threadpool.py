#!/usr/bin/env python3
"""P0087 real four-step C++ off/on calibration, ABBA, and profile measurement."""
import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path('/mnt/pfs/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027')
TABLES = Path('/root/dsv41fzp/scratch/p0079-validation/engram_tables.bin')
TOKENIZER = ROOT / 'third_party/reference/tokenizer.json'
PYTHON = '/root/dsv41fzp/scratch/p0079-draft/table-env/bin/python'
RUNNER = ROOT / 'build/cpu-release/src/program/df_model_run'
LOCKS = ('/tmp/dsv41fzp-benchmark.lock', '/tmp/dsv41fzp-cpu-work.lock')
TOGGLES = ('DF_HEAD_PARALLEL', 'DF_ATTENTION_PARALLEL', 'DF_SHARED_EXPERT_PARALLEL', 'DF_ENGRAM_PARALLEL')


def capture(command):
    return subprocess.check_output(command, text=True).strip()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def expected_logits_bytes():
    model = (ROOT / 'docs/MODEL.md').read_text()
    vocabulary = int(re.search(r'词汇表\s+(\d+)', model).group(1))
    config = json.loads((CHECKPOINT / 'config.json').read_text())
    if vocabulary != config['text_config']['vocab_size']:
        raise ValueError('MODEL vocabulary disagrees with checkpoint config')
    return 4 * vocabulary * 4


def validate_logits(path, expected):
    if path.stat().st_size != expected:
        raise ValueError(f'incomplete logits: {path}: expected {expected} bytes')


def python_fingerprint():
    probe = '''import sys, json, pathlib, importlib.util, tokenizers
p = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(p / "tools"))
spec = importlib.util.spec_from_file_location("p0087_text_generate", p / "tools/text_generate.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
import text_codec
text_codec.load_tokenizer(p / "third_party/reference/tokenizer.json")
files = sorted({str(pathlib.Path(v.__file__).resolve()) for v in sys.modules.values()
                if getattr(v, "__file__", None) and pathlib.Path(v.__file__).is_file()})
print(json.dumps({"executable": sys.executable, "realpath": str(pathlib.Path(sys.executable).resolve()),
                  "version": sys.version, "tokenizers_version": tokenizers.__version__, "modules": files}))'''
    value = json.loads(capture([PYTHON, '-c', probe, str(ROOT)]))
    value['executable_sha256'] = digest(value['realpath'])
    value['modules_sha256'] = {name: digest(name) for name in value.pop('modules')}
    return value


def verify_fingerprints(before, after):
    if before != after:
        raise ValueError('measurement dependency fingerprints changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('calibrate', 'abba', 'profile'))
    parser.add_argument('--workers', type=int, choices=(3, 29, 58), default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    locks = []
    for name in LOCKS:
        handle = open(name, 'a')
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(handle)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    dirty = bool(capture(['git', '-C', str(ROOT), 'status', '--porcelain']))
    version = (ROOT / 'VERSION').read_text().strip() + ('+dirty' if dirty else '')
    sha = capture(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'])
    metadata = (ROOT / 'build/cpu-release/generated/df/version_info.h').read_text()
    assert f'#define DF_VERSION_STRING "{version}"' in metadata
    assert f'#define DF_GIT_SHA "{sha}"' in metadata
    names = capture(['git', '-C', str(ROOT), 'ls-files', '-co', '--exclude-standard']).splitlines()
    sources = {name: digest(ROOT / name) for name in sorted(set(names))
               if name.startswith(('src/', 'include/', 'cmake/')) or name in ('CMakeLists.txt', 'bench/p0087_cpu_threadpool.py')}
    sources.update({name: digest(ROOT / name) for name in (
        'tools/text_generate.py', 'tools/text_codec.py', 'docs/MODEL.md')})
    python_info = python_fingerprint()
    logits_bytes = expected_logits_bytes()
    whitelist = ('PATH', 'PYTHONPATH', 'PYTHONHOME', 'PYTHONNOUSERSITE',
                 'LD_PRELOAD', 'LD_LIBRARY_PATH', 'OMP_NUM_THREADS', 'OMP_PROC_BIND',
                 'OMP_PLACES', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'TOKENIZERS_PARALLELISM', 'RAYON_NUM_THREADS', 'LANG', 'LC_ALL')
    manifest = {
        'python': python_info, 'loading_environment': {k: os.environ[k] for k in whitelist if k in os.environ},
        'expected_logits_bytes': logits_bytes, 'logits_contract': 'docs/MODEL.md section 1; checkpoint config vocab_size; 4 steps of uint32 logits',
        'plan': 'P0087', 'mode': args.mode, 'workers': args.workers,
        'version': version, 'git_sha': sha, 'dirty': dirty,
        'git_status': capture(['git', '-C', str(ROOT), 'status', '--short']),
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'locks': list(LOCKS), 'lock_pid': os.getpid(),
        'lscpu': capture(['lscpu']), 'topology': capture(['lscpu', '-p=CPU,CORE,SOCKET,NODE']),
        'allowed_cpus': sorted(os.sched_getaffinity(0)),
        'compiler': capture(['/usr/bin/c++', '--version']),
        'runner': str(RUNNER), 'runner_sha256': digest(RUNNER),
        'sources_sha256': sources, 'checkpoint': str(CHECKPOINT),
        'checkpoint_config_sha256': digest(CHECKPOINT / 'config.json'),
        'checkpoint_index_sha256': digest(CHECKPOINT / 'model.safetensors.index.json'),
        'tables': str(TABLES), 'tables_sha256': digest(TABLES),
        'tokenizer': str(TOKENIZER), 'tokenizer_sha256': digest(TOKENIZER),
        'cache_policy': 'fresh process each run; no warmup or page-cache eviction',
        'input': {'text': 'Hello world', 'capacity': 4, 'generate': 3},
        'before_processes': capture(['ps', '-eo', 'pid,ppid,comm,pcpu,pmem']),
        'runs': [], 'status': 'running',
    }
    save(output / 'manifest.json', manifest)
    order = [('off1', False)] if args.mode == 'calibrate' else (
        [('profile', True)] if args.mode == 'profile' else
        [('off1', False), ('on1', True), ('on2', True), ('off2', False)])
    decoded = []
    for label, enabled in order:
        env = {k: v for k, v in os.environ.items() if not k.startswith('DF_')}
        env.update(DF_EXPERT_PRODUCT_LOOKUP='1', DF_EXPERT_ROW_PARALLEL='1',
                   DF_EXPERT_ROW_WORKERS='3', DF_PROJECTION_ROW_PARALLEL='1',
                   DF_MODEL_PROFILE='1' if args.mode == 'profile' else '0')
        cpus = '0,2,4'
        if enabled:
            env.update(DF_CPU_THREADPOOL='1', DF_CPU_THREADS=str(args.workers),
                       DF_CPU_AFFINITY={3: 'list:0,2,4', 29: 'numa:0', 58: 'physical'}[args.workers])
            env.update({name: '1' for name in TOGGLES})
            cpus = {3: '0,2,4', 29: '0-56:2', 58: '0-114:2'}[args.workers]
        command = ['taskset', '-c', cpus, PYTHON, str(ROOT / 'tools/text_generate.py'),
                   '--runner', str(RUNNER), '--checkpoint', str(CHECKPOINT),
                   '--engram-tables', str(TABLES), '--tokenizer', str(TOKENIZER),
                   '--text', 'Hello world', '--capacity', '4', '--generate', '3',
                   '--metrics', str(output / f'{label}.metrics.json'),
                   '--logits', str(output / f'{label}.logits.bin')]
        print('START', label, cpus, time.strftime('%H:%M:%S'), flush=True)
        start = time.monotonic()
        with (output / f'{label}.json').open('x') as stdout, (output / f'{label}.stderr').open('x') as stderr:
            process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr)
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
        run = {'label': label, 'enabled': enabled, 'command': command,
               'environment': {k: v for k, v in env.items() if k.startswith('DF_')},
               'cpus': cpus, 'returncode': process.returncode,
               'wall_seconds': time.monotonic() - start, 'maxrss_kib': usage.ru_maxrss}
        manifest['runs'].append(run)
        if process.returncode:
            manifest['status'] = 'run-failed'
            save(output / 'manifest.json', manifest)
            return process.returncode
        raw = json.loads((output / f'{label}.json').read_text())
        metrics = json.loads((output / f'{label}.metrics.json').read_text())
        assert len(raw['steps']) == 4 and len(raw['prompt_token_ids']) == 2
        assert len(metrics['steps']) == 4
        validate_logits(output / f'{label}.logits.bin', logits_bytes)
        decoded.append(raw)
        run['logits_bytes'] = (output / f'{label}.logits.bin').stat().st_size
        run.update(model_seconds=metrics['summary']['model_seconds'],
                   logits_sha256=digest(output / f'{label}.logits.bin'),
                   output=raw)
        save(output / 'manifest.json', manifest)
        print('DONE', label, 'wall', run['wall_seconds'], 'model', run['model_seconds'], flush=True)
    if args.mode == 'abba':
        first = (output / 'off1.logits.bin').read_bytes()
        manifest['raw_logits_equal'] = all((output / f'{label}.logits.bin').read_bytes() == first for label, _ in order)
        manifest['tokens_text_steps_equal'] = all(
            raw[key] == decoded[0][key] for raw in decoded[1:]
            for key in ('prompt_token_ids', 'generated_token_ids', 'generated_text', 'steps'))
        timing = {}
        for state in (False, True):
            runs = [run for run in manifest['runs'] if run['enabled'] == state]
            timing['on' if state else 'off'] = {key: statistics.median(run[key] for run in runs)
                                                    for key in ('wall_seconds', 'model_seconds')}
        manifest['timing'] = timing
        manifest['strict_improvement'] = all(timing['on'][key] < timing['off'][key]
                                               for key in ('wall_seconds', 'model_seconds'))
        manifest['status'] = 'passed' if all(manifest[key] for key in (
            'raw_logits_equal', 'tokens_text_steps_equal', 'strict_improvement')) else 'failed'
    else:
        manifest['status'] = 'completed'
    verify_fingerprints(manifest['runner_sha256'], digest(RUNNER))
    verify_fingerprints(sources, {name: digest(ROOT / name) for name in sources})
    verify_fingerprints(python_info, python_fingerprint())
    verify_fingerprints(manifest['tokenizer_sha256'], digest(TOKENIZER))
    verify_fingerprints(manifest['tables_sha256'], digest(TABLES))
    verify_fingerprints(manifest['checkpoint_index_sha256'], digest(CHECKPOINT / 'model.safetensors.index.json'))
    verify_fingerprints(manifest['checkpoint_config_sha256'], digest(CHECKPOINT / 'config.json'))
    manifest['fingerprints_unchanged'] = True
    manifest['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    save(output / 'manifest.json', manifest)
    return 1 if manifest['status'] == 'failed' else 0


if __name__ == '__main__':
    raise SystemExit(main())
