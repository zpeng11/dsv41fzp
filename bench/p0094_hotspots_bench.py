#!/usr/bin/env python3
"""P0094 58-core sub-attribution, cold/warm page-fault, and Tier B1 AB/BA benchmark."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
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
spec = importlib.util.spec_from_file_location("p0094_text_generate", p / "tools/text_generate.py")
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


def encode_hello_world():
    probe = '''import sys, json, pathlib
p = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(p / "tools"))
import text_codec
tok = text_codec.load_tokenizer(p / "third_party/reference/tokenizer.json")
print(json.dumps(text_codec.encode_text(tok, "Hello world")))'''
    return json.loads(capture([PYTHON, '-c', probe, str(ROOT)]))


def collect_sources():
    names = capture(['git', '-C', str(ROOT), 'ls-files', '-co', '--exclude-standard']).splitlines()
    sources = {
        name: digest(ROOT / name)
        for name in sorted(set(names))
        if name.startswith(('src/', 'include/', 'cmake/'))
        or name in ('CMakeLists.txt', 'bench/p0094_hotspots_bench.py')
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


def make_manifest(mode, sources, python_info, logits_bytes, git_info):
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
        'plan': 'P0094',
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
        'cache_policy': 'no explicit page-cache eviction; rusage majflt/minflt recorded',
        'input': {'text': 'Hello world', 'capacity': 4, 'generate': 3},
        'before_processes': capture(['ps', '-eo', 'pid,ppid,comm,pcpu,pmem']),
        'runs': [],
        'status': 'running',
    }


def make_env(simd_enabled, router_parallel, mhc_parallel, profile_enabled, detail_enabled):
    env = {k: v for k, v in os.environ.items() if not k.startswith('DF_')}
    env.update(
        DF_CPU_THREADPOOL='1',
        DF_CPU_THREADS='58',
        DF_CPU_AFFINITY='physical',
        DF_ARTIFACT_LOAD_PARALLEL='1',
        DF_EXPERT_PRODUCT_LOOKUP='1',
        DF_CPU_SIMD='1' if simd_enabled else '0',
        DF_ROUTER_PARALLEL='1' if router_parallel else '0',
        DF_MHC_PARALLEL='1' if mhc_parallel else '0',
        DF_MODEL_PROFILE='1' if profile_enabled else '0',
        DF_MODEL_PROFILE_DETAIL='1' if detail_enabled else '0',
    )
    env.update({name: '1' for name in POOL_TOGGLES})
    return env


def run_once(label, simd_enabled, router_parallel, mhc_parallel,
             profile_enabled, detail_enabled, work_dir, logits_bytes):
    env = make_env(simd_enabled, router_parallel, mhc_parallel, profile_enabled, detail_enabled)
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
    print('START', label, cpus, f'simd={env["DF_CPU_SIMD"]}',
          f'router_par={env["DF_ROUTER_PARALLEL"]}', time.strftime('%H:%M:%S'), flush=True)
    start = time.monotonic()
    with (work_dir / f'{label}.json').open('x') as stdout, (work_dir / f'{label}.stderr').open('x') as stderr:
        process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
    wall_seconds = time.monotonic() - start
    rusage_dict = {
        'ru_utime': usage.ru_utime,
        'ru_stime': usage.ru_stime,
        'ru_maxrss_kib': usage.ru_maxrss,
        'ru_minflt': usage.ru_minflt,
        'ru_majflt': usage.ru_majflt,
        'ru_inblock': usage.ru_inblock,
        'ru_nvcsw': usage.ru_nvcsw,
        'ru_nivcsw': usage.ru_nivcsw,
    }
    run = {
        'label': label,
        'enabled': simd_enabled,
        'command': command,
        'environment': {k: v for k, v in env.items() if k.startswith('DF_')},
        'cpus': cpus,
        'returncode': process.returncode,
        'wall_seconds': wall_seconds,
        'maxrss_kib': usage.ru_maxrss,
        'rusage': rusage_dict,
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
    print('DONE', label, 'wall', f'{wall_seconds:.3f}', 'model', f'{run["model_seconds"]:.3f}',
          'majflt', usage.ru_majflt, 'minflt', usage.ru_minflt, 'sha', logits_sha[:12], flush=True)
    return run, raw, logits_sha


def read_proc_stat(pid):
    text = Path(f'/proc/{pid}/stat').read_text()
    rparen = text.rfind(')')
    fields = text[rparen + 2:].split()
    return {
        'minflt': int(fields[7]),
        'majflt': int(fields[9]),
        'utime_ticks': int(fields[11]),
        'stime_ticks': int(fields[12]),
    }


def run_stdio_cold_warm(work_dir, logits_bytes, router_parallel, mhc_parallel):
    tokens = encode_hello_world()
    env = make_env(True, router_parallel, mhc_parallel, True, True)
    cpus = '0-114:2'
    cmd = [
        'taskset', '-c', cpus, str(RUNNER),
        '--serve-stdio',
        '--checkpoint', str(CHECKPOINT),
        '--engram-tables', str(TABLES),
        '--capacity', '4',
    ]
    print('START stdio_cold_warm', cpus, time.strftime('%H:%M:%S'), flush=True)
    stderr_file = (work_dir / 'stdio_cold_warm.stderr').open('x')
    proc = subprocess.Popen(
        cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=stderr_file, text=True, bufsize=1,
    )
    try:
        ready = json.loads(proc.stdout.readline())
        assert ready['type'] == 'ready', ready
        results = []
        for idx, tag in enumerate(('stdio_req1_cold', 'stdio_req2_warm'), 1):
            logits_path = work_dir / f'{tag}.logits.bin'
            before = read_proc_stat(proc.pid)
            t0 = time.monotonic()
            req = {
                'id': f'r{idx}',
                'op': 'generate',
                'reset': True,
                'tokens': tokens,
                'max_new_tokens': 3,
                'profile': True,
                'extensions': {'logits': {'path': str(logits_path)}},
            }
            proc.stdin.write(json.dumps(req) + '\n')
            proc.stdin.flush()
            steps = []
            done = None
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError('unexpected EOF from serve-stdio')
                msg = json.loads(line)
                if msg['type'] == 'step':
                    steps.append(msg)
                elif msg['type'] == 'done':
                    done = msg
                    break
                elif msg['type'] == 'error':
                    raise RuntimeError(f'serve-stdio error: {msg}')
            wall = time.monotonic() - t0
            after = read_proc_stat(proc.pid)
            assert logits_path.stat().st_size == logits_bytes
            sha = digest(logits_path)
            assert sha == BASELINE_LOGITS_SHA256, sha
            delta = {k: after[k] - before[k] for k in before}
            breakdown = aggregate_profile({'steps': done['metrics']['steps'], 'summary': done['metrics']})
            print('DONE', tag, 'wall', f'{wall:.3f}', 'model', f'{done["metrics"]["model_seconds"]:.3f}',
                  'majflt', delta['majflt'], 'minflt', delta['minflt'], 'sha', sha[:12], flush=True)
            results.append({
                'label': tag,
                'wall_seconds': wall,
                'metrics': done['metrics'],
                'proc_stat_delta': delta,
                'logits_sha256': sha,
                'steps': steps,
                'component_breakdown': breakdown,
            })
        proc.stdin.write(json.dumps({'id': 'bye', 'op': 'shutdown'}) + '\n')
        proc.stdin.flush()
        proc.wait(timeout=30)
        return {'ready': ready, 'requests': results}
    finally:
        stderr_file.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def aggregate_profile(metrics):
    totals = {}
    calls = {}
    for step in metrics['steps']:
        for item in step.get('components', []):
            comp = item['component']
            totals[comp] = totals.get(comp, 0.0) + item['seconds']
            calls[comp] = calls.get(comp, 0) + item['calls']
    model_s = metrics['summary']['model_seconds']
    top_comps = {
        'routed_experts', 'shared_expert', 'attention_projection',
        'attention_body', 'mhc', 'head', 'engram', 'other',
    }
    rows = []
    for comp, secs in sorted(totals.items(), key=lambda kv: -kv[1]):
        rows.append({
            'component': comp,
            'seconds': secs,
            'share_percent': (secs / model_s * 100.0) if model_s > 0 else 0.0,
            'calls': calls[comp],
            'kind': 'top' if comp in top_comps else 'detail',
        })
    classified = sum(totals.values())
    return {
        'model_seconds': model_s,
        'classified_seconds': classified,
        'unclassified_seconds': model_s - classified,
        'components': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('all', 'abba', 'profile', 'cold-warm', 'subattr', 'stdio-cold-warm'), default='all')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--router-parallel', action='store_true', default=False)
    parser.add_argument('--mhc-parallel', action='store_true', default=False)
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

    if args.mode in ('all', 'abba'):
        m = make_manifest('abba', sources, python_info, logits_bytes, git_info)
        save(output / 'abba58-manifest.json', m)
        order = [('off1', False), ('on1', True), ('on2', True), ('off2', False)]
        decoded, shas = [], []
        for label, enabled in order:
            r_par = enabled and args.router_parallel
            m_par = enabled and args.mhc_parallel
            run, raw, sha = run_once(label, enabled, r_par, m_par, False, False, workdir, logits_bytes)
            m['runs'].append(run)
            if run['returncode'] != 0:
                m['status'] = 'run-failed'
                save(output / 'abba58-manifest.json', m)
                return run['returncode']
            decoded.append(raw)
            shas.append(sha)
            save(output / 'abba58-manifest.json', m)
        m['raw_logits_equal'] = all(s == BASELINE_LOGITS_SHA256 for s in shas)
        m['tokens_text_steps_equal'] = all(
            raw[key] == decoded[0][key]
            for raw in decoded[1:]
            for key in ('prompt_token_ids', 'generated_token_ids', 'generated_text', 'steps')
        ) and decoded[0]['generated_token_ids'] == BASELINE_TOKENS
        timing = {}
        for state in (False, True):
            runs = [r for r in m['runs'] if r['enabled'] == state]
            timing['on' if state else 'off'] = {
                key: statistics.median(r[key] for r in runs)
                for key in ('wall_seconds', 'model_seconds')
            }
        m['timing'] = timing
        m['strict_improvement'] = all(
            timing['on'][k] < timing['off'][k] for k in ('wall_seconds', 'model_seconds')
        )
        m['status'] = 'passed' if all(
            m[k] for k in ('raw_logits_equal', 'tokens_text_steps_equal', 'strict_improvement')
        ) else 'failed'
        manifests_to_verify.append((m, 'abba58-manifest.json'))

    if args.mode in ('all', 'cold-warm', 'subattr', 'stdio-cold-warm'):
        m = make_manifest(args.mode, sources, python_info, logits_bytes, git_info)
        if args.mode != 'stdio-cold-warm':
            for tag in ('proc1_cold', 'proc2_warm'):
                run, raw, sha = run_once(tag, True, args.router_parallel, args.mhc_parallel,
                                         True, True, workdir, logits_bytes)
                m['runs'].append(run)
                if run['returncode'] != 0:
                    m['status'] = 'run-failed'
                    save(output / 'cold-warm-manifest.json', m)
                    return run['returncode']
                run['component_breakdown'] = aggregate_profile(run['metrics'])
            m['raw_logits_equal'] = all(r['logits_sha256'] == BASELINE_LOGITS_SHA256 for r in m['runs'])
        else:
            m['raw_logits_equal'] = True
        m['stdio_cold_warm'] = run_stdio_cold_warm(
            workdir, logits_bytes, args.router_parallel, args.mhc_parallel)
        m['status'] = 'passed' if m['raw_logits_equal'] else 'failed'
        manifests_to_verify.append((m, 'cold-warm-manifest.json'))

    if args.mode in ('all', 'profile'):
        m = make_manifest('profile', sources, python_info, logits_bytes, git_info)
        run_p, raw_p, sha_p = run_once('profile', True, args.router_parallel, args.mhc_parallel,
                                       True, True, workdir, logits_bytes)
        m['runs'].append(run_p)
        if run_p['returncode'] != 0:
            m['status'] = 'run-failed'
            save(output / 'profile58-manifest.json', m)
            return run_p['returncode']
        m['raw_logits_equal'] = (sha_p == BASELINE_LOGITS_SHA256)
        m['tokens_match_baseline'] = (raw_p['generated_token_ids'] == BASELINE_TOKENS)
        m['component_breakdown'] = aggregate_profile(run_p['metrics'])
        m['status'] = 'passed' if (m['raw_logits_equal'] and m['tokens_match_baseline']) else 'failed'
        manifests_to_verify.append((m, 'profile58-manifest.json'))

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
