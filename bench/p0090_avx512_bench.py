#!/usr/bin/env python3
"""P0090 real four-step C++ DF_CPU_SIMD=0 vs 1 AB/BA and profile benchmark."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path(
    '/mnt/pfs/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/'
    'snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027'
)
TABLES = Path('/root/dsv41fzp/scratch/p0079-validation/engram_tables.bin')
TOKENIZER = ROOT / 'third_party/reference/tokenizer.json'
PYTHON = '/root/dsv41fzp/scratch/p0079-draft/table-env/bin/python'
RUNNER = ROOT / 'build/cpu-release/src/program/df_model_run'
LOCKS = ('/tmp/dsv41fzp-benchmark.lock', '/tmp/dsv41fzp-cpu-work.lock')
POOL_TOGGLES = (
    'DF_EXPERT_ROW_PARALLEL',
    'DF_PROJECTION_ROW_PARALLEL',
    'DF_HEAD_PARALLEL',
    'DF_ATTENTION_PARALLEL',
    'DF_SHARED_EXPERT_PARALLEL',
    'DF_ENGRAM_PARALLEL',
)
BASELINE_LOGITS_SHA256 = '12f3a212d19e884ce512bed473e4616e2dd2ba5c6c636e2b0633c9e5593cb3a5'
BASELINE_TOKENS = [201, 1, 201]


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


def python_fingerprint():
    probe = '''import sys, json, pathlib, importlib.util, tokenizers
p = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(p / "tools"))
spec = importlib.util.spec_from_file_location("p0090_text_generate", p / "tools/text_generate.py")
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


def collect_sources():
    names = capture(['git', '-C', str(ROOT), 'ls-files', '-co', '--exclude-standard']).splitlines()
    sources = {
        name: digest(ROOT / name)
        for name in sorted(set(names))
        if name.startswith(('src/', 'include/', 'cmake/'))
        or name in ('CMakeLists.txt', 'bench/p0090_avx512_bench.py')
    }
    sources.update({
        name: digest(ROOT / name)
        for name in ('tools/text_generate.py', 'tools/text_codec.py', 'docs/MODEL.md')
    })
    return sources


def capture_git_info():
    dirty = bool(capture(['git', '-C', str(ROOT), 'status', '--porcelain']))
    version = (ROOT / 'VERSION').read_text().strip() + ('+dirty' if dirty else '')
    sha = capture(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'])
    metadata = (ROOT / 'build/cpu-release/generated/df/version_info.h').read_text()
    assert f'#define DF_VERSION_STRING "{version}"' in metadata
    assert f'#define DF_GIT_SHA "{sha}"' in metadata
    return {
        'version': version,
        'git_sha': sha,
        'dirty': dirty,
        'git_status': capture(['git', '-C', str(ROOT), 'status', '--short']),
    }


def make_manifest(mode, output, sources, python_info, logits_bytes, git_info):
    whitelist = (
        'PATH', 'PYTHONPATH', 'PYTHONHOME', 'PYTHONNOUSERSITE', 'LD_PRELOAD',
        'LD_LIBRARY_PATH', 'OMP_NUM_THREADS', 'OMP_PROC_BIND', 'OMP_PLACES',
        'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TOKENIZERS_PARALLELISM',
        'RAYON_NUM_THREADS', 'LANG', 'LC_ALL',
    )
    return {
        'python': python_info,
        'loading_environment': {k: os.environ[k] for k in whitelist if k in os.environ},
        'expected_logits_bytes': logits_bytes,
        'expected_logits_sha256': BASELINE_LOGITS_SHA256,
        'logits_contract': 'docs/MODEL.md section 1; checkpoint config vocab_size; 4 steps of uint32 logits',
        'plan': 'P0090',
        'mode': mode,
        'workers': 58,
        'version': git_info['version'],
        'git_sha': git_info['git_sha'],
        'dirty': git_info['dirty'],
        'git_status': git_info['git_status'],
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'locks': list(LOCKS),
        'lock_pid': os.getpid(),
        'lscpu': capture(['lscpu']),
        'topology': capture(['lscpu', '-p=CPU,CORE,SOCKET,NODE']),
        'allowed_cpus': sorted(os.sched_getaffinity(0)),
        'compiler': capture(['/usr/bin/c++', '--version']),
        'runner': str(RUNNER),
        'runner_sha256': digest(RUNNER),
        'sources_sha256': sources,
        'checkpoint': str(CHECKPOINT),
        'checkpoint_config_sha256': digest(CHECKPOINT / 'config.json'),
        'checkpoint_index_sha256': digest(CHECKPOINT / 'model.safetensors.index.json'),
        'tables': str(TABLES),
        'tables_sha256': digest(TABLES),
        'tokenizer': str(TOKENIZER),
        'tokenizer_sha256': digest(TOKENIZER),
        'cache_policy': 'fresh process each run; no warmup or page-cache eviction',
        'input': {'text': 'Hello world', 'capacity': 4, 'generate': 3},
        'before_processes': capture(['ps', '-eo', 'pid,ppid,comm,pcpu,pmem']),
        'runs': [],
        'status': 'running',
    }


def run_once(label, simd_enabled, profile_enabled, work_dir, logits_bytes):
    env = {k: v for k, v in os.environ.items() if not k.startswith('DF_')}
    env.update(
        DF_CPU_THREADPOOL='1',
        DF_CPU_THREADS='58',
        DF_CPU_AFFINITY='physical',
        DF_EXPERT_PRODUCT_LOOKUP='1',
        DF_CPU_SIMD='1' if simd_enabled else '0',
        DF_MODEL_PROFILE='1' if profile_enabled else '0',
    )
    env.update({name: '1' for name in POOL_TOGGLES})
    cpus = '0-114:2'
    metrics_path = work_dir / f'{label}.metrics.json'
    logits_path = work_dir / f'{label}.logits.bin'
    command = [
        'taskset', '-c', cpus, PYTHON, str(ROOT / 'tools/text_generate.py'),
        '--runner', str(RUNNER),
        '--checkpoint', str(CHECKPOINT),
        '--engram-tables', str(TABLES),
        '--tokenizer', str(TOKENIZER),
        '--text', 'Hello world',
        '--capacity', '4',
        '--generate', '3',
        '--metrics', str(metrics_path),
        '--logits', str(logits_path),
    ]
    print('START', label, cpus, f'DF_CPU_SIMD={env["DF_CPU_SIMD"]}', time.strftime('%H:%M:%S'), flush=True)
    start = time.monotonic()
    with (work_dir / f'{label}.json').open('x') as stdout, (work_dir / f'{label}.stderr').open('x') as stderr:
        process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
    wall_seconds = time.monotonic() - start
    run = {
        'label': label,
        'enabled': simd_enabled,
        'command': command,
        'environment': {k: v for k, v in env.items() if k.startswith('DF_')},
        'cpus': cpus,
        'returncode': process.returncode,
        'wall_seconds': wall_seconds,
        'maxrss_kib': usage.ru_maxrss,
    }
    if process.returncode != 0:
        return run, None, None
    raw = json.loads((work_dir / f'{label}.json').read_text())
    metrics = json.loads(metrics_path.read_text())
    assert len(raw['steps']) == 4 and len(raw['prompt_token_ids']) == 2
    assert len(metrics['steps']) == 4
    if logits_path.stat().st_size != logits_bytes:
        raise ValueError(f'incomplete logits: {logits_path}')
    logits_sha = digest(logits_path)
    run['logits_bytes'] = logits_bytes
    run['logits_sha256'] = logits_sha
    run['model_seconds'] = metrics['summary']['model_seconds']
    run['metrics_summary'] = metrics['summary']
    if profile_enabled:
        run['metrics'] = metrics
    run['output'] = raw
    print('DONE', label, 'wall', f'{wall_seconds:.3f}', 'model', f'{run["model_seconds"]:.3f}', 'sha', logits_sha[:12], flush=True)
    return run, raw, logits_sha


def aggregate_profile(metrics):
    totals = {}
    calls = {}
    for step in metrics['steps']:
        for item in step.get('components', []):
            comp = item['component']
            totals[comp] = totals.get(comp, 0.0) + item['seconds']
            calls[comp] = calls.get(comp, 0) + item['calls']
    model_s = metrics['summary']['model_seconds']
    rows = []
    for comp, secs in sorted(totals.items(), key=lambda kv: -kv[1]):
        rows.append({
            'component': comp,
            'seconds': secs,
            'share_percent': (secs / model_s * 100.0) if model_s > 0 else 0.0,
            'calls': calls[comp],
        })
    return {
        'model_seconds': model_s,
        'classified_seconds': sum(totals.values()),
        'unclassified_seconds': model_s - sum(totals.values()),
        'components': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('all', 'abba', 'profile'), default='all')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workdir', type=Path, required=True)
    args = parser.parse_args()

    locks = []
    for name in LOCKS:
        handle = open(name, 'a')
        fcntl.flock(handle, fcntl.LOCK_EX)
        locks.append(handle)

    git_info = capture_git_info()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    sources = collect_sources()
    python_info = python_fingerprint()
    logits_bytes = expected_logits_bytes()
    manifests_to_verify = []

    # 1. AB/BA run
    if args.mode in ('all', 'abba'):
        abba_manifest = make_manifest('abba', output, sources, python_info, logits_bytes, git_info)
        save(output / 'abba58-manifest.json', abba_manifest)
        order = [('off1', False), ('on1', True), ('on2', True), ('off2', False)]
        decoded = []
        shas = []
        for label, enabled in order:
            run, raw, sha = run_once(label, enabled, False, workdir, logits_bytes)
            abba_manifest['runs'].append(run)
            if run['returncode'] != 0:
                abba_manifest['status'] = 'run-failed'
                save(output / 'abba58-manifest.json', abba_manifest)
                return run['returncode']
            decoded.append(raw)
            shas.append(sha)
            save(output / 'abba58-manifest.json', abba_manifest)

        abba_manifest['raw_logits_equal'] = all(s == BASELINE_LOGITS_SHA256 for s in shas)
        abba_manifest['tokens_text_steps_equal'] = all(
            raw[key] == decoded[0][key]
            for raw in decoded[1:]
            for key in ('prompt_token_ids', 'generated_token_ids', 'generated_text', 'steps')
        ) and decoded[0]['generated_token_ids'] == BASELINE_TOKENS
        timing = {}
        for state in (False, True):
            runs = [r for r in abba_manifest['runs'] if r['enabled'] == state]
            timing['on' if state else 'off'] = {
                key: statistics.median(r[key] for r in runs)
                for key in ('wall_seconds', 'model_seconds')
            }
        abba_manifest['timing'] = timing
        abba_manifest['strict_improvement'] = all(
            timing['on'][k] < timing['off'][k] for k in ('wall_seconds', 'model_seconds')
        )
        abba_manifest['status'] = 'passed' if all(
            abba_manifest[k] for k in ('raw_logits_equal', 'tokens_text_steps_equal', 'strict_improvement')
        ) else 'failed'
        manifests_to_verify.append((abba_manifest, 'abba58-manifest.json'))

    # 2. Profile run
    if args.mode in ('all', 'profile'):
        prof_manifest = make_manifest('profile', output, sources, python_info, logits_bytes, git_info)
        run_p, raw_p, sha_p = run_once('profile', True, True, workdir, logits_bytes)
        prof_manifest['runs'].append(run_p)
        if run_p['returncode'] != 0:
            prof_manifest['status'] = 'run-failed'
            save(output / 'profile58-manifest.json', prof_manifest)
            return run_p['returncode']
        prof_manifest['raw_logits_equal'] = (sha_p == BASELINE_LOGITS_SHA256)
        prof_manifest['tokens_match_baseline'] = (raw_p['generated_token_ids'] == BASELINE_TOKENS)
        prof_manifest['component_breakdown'] = aggregate_profile(run_p['metrics'])
        prof_manifest['status'] = 'passed' if (
            prof_manifest['raw_logits_equal'] and prof_manifest['tokens_match_baseline']
        ) else 'failed'
        manifests_to_verify.append((prof_manifest, 'profile58-manifest.json'))

    for manifest, name in manifests_to_verify:
        assert manifest['runner_sha256'] == digest(RUNNER)
        assert sources == collect_sources()
        assert python_info == python_fingerprint()
        assert manifest['tokenizer_sha256'] == digest(TOKENIZER)
        assert manifest['tables_sha256'] == digest(TABLES)
        assert manifest['checkpoint_index_sha256'] == digest(CHECKPOINT / 'model.safetensors.index.json')
        assert manifest['checkpoint_config_sha256'] == digest(CHECKPOINT / 'config.json')
        manifest['fingerprints_unchanged'] = True
        manifest['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        save(output / name, manifest)

    return 0 if all(m['status'] == 'passed' for m, _ in manifests_to_verify) else 1


if __name__ == '__main__':
    raise SystemExit(main())
