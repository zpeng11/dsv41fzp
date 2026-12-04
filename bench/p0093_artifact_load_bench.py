#!/usr/bin/env python3
"""P0093 real-checkpoint ModelArtifact cold-load AB/BA benchmark (Tier B1)."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path(
    '/mnt/pfs/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/'
    'snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027'
)
TABLES = Path('/root/dsv41fzp/scratch/p0079-validation/engram_tables.bin')
RUNNER = ROOT / 'build/cpu-release/src/program/df_model_run'
LOCKS = ('/tmp/dsv41fzp-benchmark.lock', '/tmp/dsv41fzp-cpu-work.lock')
CPUS = '0-114:2'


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
    return vocabulary * 4


def verify_fingerprints(before, after):
    if before != after:
        raise ValueError('measurement dependency fingerprints changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=58)
    args = parser.parse_args()

    locks = []
    for name in LOCKS:
        handle = open(name, 'a')
        fcntl.flock(handle, fcntl.LOCK_EX)
        locks.append(handle)

    try:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)

        dirty = bool(capture(['git', '-C', str(ROOT), 'status', '--porcelain']))
        version = (ROOT / 'VERSION').read_text().strip() + ('+dirty' if dirty else '')
        sha = capture(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'])
        metadata = (ROOT / 'build/cpu-release/generated/df/version_info.h').read_text()
        assert f'#define DF_VERSION_STRING "{version}"' in metadata
        assert f'#define DF_GIT_SHA "{sha}"' in metadata

        names = capture(['git', '-C', str(ROOT), 'ls-files', '-co', '--exclude-standard']).splitlines()
        sources = {
            name: digest(ROOT / name)
            for name in sorted(set(names))
            if name.startswith(('src/', 'include/', 'cmake/'))
            or name in ('CMakeLists.txt', 'bench/p0093_artifact_load_bench.py', 'docs/MODEL.md')
        }
        logits_bytes = expected_logits_bytes()
        whitelist = (
            'PATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH', 'LANG', 'LC_ALL',
        )
        manifest = {
            'plan': 'P0093',
            'mode': 'abba',
            'workers': args.workers,
            'cpus': CPUS,
            'version': version,
            'git_sha': sha,
            'dirty': dirty,
            'git_status': capture(['git', '-C', str(ROOT), 'status', '--short']),
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'locks': list(LOCKS),
            'lock_pid': os.getpid(),
            'loading_environment': {k: os.environ[k] for k in whitelist if k in os.environ},
            'expected_logits_bytes': logits_bytes,
            'logits_contract': 'docs/MODEL.md section 1; 1 step (token 3) of uint32 logits',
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
            'cache_policy': 'fresh process each run; no warmup or page-cache eviction',
            'input': {'tokens': [3], 'capacity': 1, 'generate': 0},
            'before_processes': capture(['ps', '-eo', 'pid,ppid,comm,pcpu,pmem']),
            'runs': [],
            'status': 'running',
        }
        save(output / 'manifest.json', manifest)

        order = [('off1', False), ('on1', True), ('on2', True), ('off2', False)]
        steps_outputs = []
        for label, enabled in order:
            env = {k: v for k, v in os.environ.items() if not k.startswith('DF_')}
            env.update(
                DF_ARTIFACT_LOAD_PARALLEL='1' if enabled else '0',
                DF_CPU_THREADPOOL='1',
                DF_CPU_THREADS=str(args.workers),
                DF_CPU_AFFINITY='physical',
            )
            logits_path = output / f'{label}.logits.bin'
            metrics_path = output / f'{label}.metrics.json'
            command = [
                'taskset', '-c', CPUS,
                str(RUNNER),
                '--checkpoint', str(CHECKPOINT),
                '--engram-tables', str(TABLES),
                '--tokens', '3',
                '--capacity', '1',
                '--generate', '0',
                '--metrics', str(metrics_path),
                '--logits', str(logits_path),
            ]
            print('START', label, CPUS, time.strftime('%H:%M:%S'), flush=True)
            start = time.monotonic()
            with (output / f'{label}.stdout').open('x') as stdout, \
                 (output / f'{label}.stderr').open('x') as stderr:
                process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr)
                _, status, usage = os.wait4(process.pid, 0)
                process.returncode = os.waitstatus_to_exitcode(status)
            wall_seconds = time.monotonic() - start
            run = {
                'label': label,
                'enabled': enabled,
                'command': command,
                'environment': {k: v for k, v in env.items() if k.startswith('DF_')},
                'cpus': CPUS,
                'returncode': process.returncode,
                'wall_seconds': wall_seconds,
                'maxrss_kib': usage.ru_maxrss,
            }
            manifest['runs'].append(run)
            if process.returncode != 0:
                manifest['status'] = 'run-failed'
                save(output / 'manifest.json', manifest)
                return process.returncode

            if logits_path.stat().st_size != logits_bytes:
                raise ValueError(
                    f'incomplete logits: {logits_path}: {logits_path.stat().st_size} != {logits_bytes}'
                )
            metrics = json.loads(metrics_path.read_text())
            stdout_lines = [json.loads(line) for line in (output / f'{label}.stdout').read_text().splitlines() if line.strip()]
            assert len(stdout_lines) == 1 and len(metrics['steps']) == 1
            steps_outputs.append(stdout_lines)
            load = metrics['load']
            run.update(
                artifact_seconds=load['artifact_seconds'],
                lookup_init_seconds=load['lookup_init_seconds'],
                session_init_seconds=load['session_init_seconds'],
                load_seconds=load['load_seconds'],
                model_seconds=metrics['summary']['model_seconds'],
                total_seconds=metrics['summary']['total_seconds'],
                peak_rss_kib=metrics['summary']['peak_rss_kib'],
                logits_bytes=logits_path.stat().st_size,
                logits_sha256=digest(logits_path),
                steps=stdout_lines,
            )
            save(output / 'manifest.json', manifest)
            print(
                'DONE', label,
                f"artifact={run['artifact_seconds']:.3f}s",
                f"wall={run['wall_seconds']:.3f}s",
                flush=True,
            )

        first_bytes = (output / 'off1.logits.bin').read_bytes()
        manifest['raw_logits_equal'] = all(
            (output / f'{label}.logits.bin').read_bytes() == first_bytes for label, _ in order
        )
        manifest['steps_equal'] = all(s == steps_outputs[0] for s in steps_outputs[1:])
        timing = {}
        for state in (False, True):
            runs = [r for r in manifest['runs'] if r['enabled'] == state]
            timing['on' if state else 'off'] = {
                key: statistics.median(r[key] for r in runs)
                for key in ('artifact_seconds', 'load_seconds', 'wall_seconds', 'model_seconds')
            }
        timing['speedup'] = {
            key: timing['off'][key] / timing['on'][key]
            for key in ('artifact_seconds', 'load_seconds', 'wall_seconds')
        }
        manifest['timing'] = timing
        manifest['strict_improvement'] = (
            timing['on']['artifact_seconds'] < timing['off']['artifact_seconds']
            and timing['on']['wall_seconds'] < timing['off']['wall_seconds']
        )
        manifest['status'] = (
            'passed'
            if manifest['raw_logits_equal'] and manifest['steps_equal'] and manifest['strict_improvement']
            else 'failed'
        )
        verify_fingerprints(manifest['runner_sha256'], digest(RUNNER))
        verify_fingerprints(sources, {name: digest(ROOT / name) for name in sources})
        verify_fingerprints(manifest['checkpoint_index_sha256'], digest(CHECKPOINT / 'model.safetensors.index.json'))
        verify_fingerprints(manifest['checkpoint_config_sha256'], digest(CHECKPOINT / 'config.json'))
        verify_fingerprints(manifest['tables_sha256'], digest(TABLES))
        manifest['fingerprints_unchanged'] = True
        manifest['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        save(output / 'manifest.json', manifest)
        return 0 if manifest['status'] == 'passed' else 1
    finally:
        for handle in reversed(locks):
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()


if __name__ == '__main__':
    raise SystemExit(main())
