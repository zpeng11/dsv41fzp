#!/usr/bin/env python3
"""P0089: verify the archived evidence; print recorded commands without rerunning them."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


RECIPE = r'''
P0089 fresh reproduction recipe (commands are printed, never automatically executed):
Use ENV-A tools from docs/BUILD.md, tokenizers==0.22.1, and an exclusive CPU window.
Historical dirty post cannot be reconstructed exactly: two untracked cache files
have only historical hashes. This recipe compares the committed baseline against
CURRENT post code; its timings must receive a new manifest, not replace old values.
Set absolute REPO, PYTHON, and NEW (a not-yet-existing directory under REPO/build).
ARCHIVE="$REPO/bench/results/2026-12-03-p0089-gate-sharding"
mkdir "$NEW"
git clone --local --no-hardlinks "$REPO" "$NEW/baseline-src"
git -C "$NEW/baseline-src" checkout --detach 2a2d074e687e1d40683cebc2941bb5bb371525db
# Configure each side/configuration once; builds and tests are separate stages.
cmake -S "$NEW/baseline-src" -B "$NEW/baseline-debug" -G Ninja -DCMAKE_BUILD_TYPE=Debug -DPython3_EXECUTABLE="$PYTHON"
cmake -S "$REPO" -B "$NEW/post-debug" -G Ninja -DCMAKE_BUILD_TYPE=Debug -DPython3_EXECUTABLE="$PYTHON"
cmake -S "$NEW/baseline-src" -B "$NEW/baseline-release" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PYTHON"
cmake -S "$REPO" -B "$NEW/post-release" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PYTHON"
# Execute each build separately with: cmake --build "$BUILD" --parallel 8
# Before EACH full/fast stage set BUILD and EVIDENCE to its absolute build and
# a new stage evidence directory, then preserve/reset only reference/cost caches:
mkdir "$EVIDENCE"
if test -e "$BUILD/test_cache"; then mv "$BUILD/test_cache" "$EVIDENCE/test_cache.before"; fi
if test -e "$BUILD/Testing/Temporary/CTestCostData.txt"; then mv "$BUILD/Testing/Temporary/CTestCostData.txt" "$EVIDENCE/CTestCostData.before"; fi
# Fresh build directories have neither. Do not evict the OS page cache.
# Run ONE stage per tool invocation, in this order:
# baseline Debug full/fast, post Debug full/fast,
# baseline Release full/fast, post Release full/fast.
flock -n /tmp/dsv41fzp-benchmark.lock flock -n /tmp/dsv41fzp-cpu-work.lock \
  taskset -c 0-46:2 ctest --test-dir "$BUILD" --no-tests=error --output-on-failure -j 24
# For fast add: -LE golden. Record raw output and show-only=json-v1 inventory.
# On other hardware select available CPUs explicitly; do not compare as ENV-A.
# Record actual version/git_sha/dirty, source hashes, tools, CPU, affinity,
# commands, exit status and cache state. If a stage exceeds a tool deadline,
# execute its existing lossless test-name shards separately; do not relax limits.

# ASan reproduction in a fresh disposable local clone (not another existing worktree):
git clone --local --no-hardlinks "$REPO" "$NEW/asan-src"
# From that clone run separately:
# cmake --preset cpu-asan; cmake --build --preset cpu-asan --parallel 8
# cmake --preset cpu-asan-core; cmake --build --preset cpu-asan-core --parallel 8
# Configure Python3_EXECUTABLE explicitly if the default lacks tokenizers.
python3 -I "$ARCHIVE/sanitizer_environment.py" "$NEW/asan-src"
python3 -I "$ARCHIVE/reproduce.py" --asan-lists "$NEW/asan-lists"
# Run each list separately, using cpu-asan for cpu-asan-0.txt and
# cpu-asan-core for cpu-asan-core-{0,1,2}.txt (43+27+14 affected tests).
# CTest 4.4.4 supports --tests-from-file; names in each file are exact.
ctest --test-dir "$NEW/asan-src/build/$PRESET" --tests-from-file "$LIST" \
  --no-tests=error --output-on-failure -j 8
# Do not use sanitizer test presets here: the generated C++-only launchers
# set LD_PRELOAD and strict ASAN/UBSAN options; Python/CTest are not preloaded.
# Setup must run only after fresh CMake generation; original registrations are
# backed up and repeat setup refuses overwrite. Never change source registrations.
'''


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_run(archive, run):
    log = archive / run['raw_log']
    assert digest(log) == run['raw_log_sha256'], log
    if 'passed' not in run:
        return
    text = log.read_text()
    names = re.findall(r'Test\s+#\d+: (\S+)\s+\.+\s+Passed', text)
    assert len(names) == len(set(names)) == run['passed'], log
    assert Counter(names) == Counter(run['tests']), log
    seconds = float(re.search(r'Total Test time \(real\) =\s*([\d.]+)', text)[1])
    assert seconds == run['ctest_seconds'], log
    assert f'100% tests passed' in text, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commands', action='store_true', help='print original build/test commands')
    parser.add_argument('--recipe', action='store_true', help='print portable fresh baseline/current-post reproduction recipe')
    parser.add_argument('--asan-lists', type=Path, help='write exact accepted ASan batch name lists to a new directory')
    parser.add_argument('--local-sources', action='store_true', help='also verify ignored original evidence hashes')
    args = parser.parse_args()
    archive = Path(__file__).resolve().parent
    root = archive.parents[2]
    data = json.loads((archive / 'manifest.json').read_text())
    for run in data['runs'].values():
        check_run(archive, run)
        assert run['exit_code'] == 0
        if args.commands:
            print(json.dumps(run['metadata']['commands']))
    for side in ('baseline', 'post'):
        full = set(data['runs'][f'{side}-debug-full']['tests'])
        fast = set(data['runs'][f'{side}-debug-fast']['tests'])
        assert fast <= full
        assert full == set(data['runs'][f'{side}-release-full']['tests'])
        assert fast == set(data['runs'][f'{side}-release-fast']['tests'])
    assert set(data['runs']['post-debug-fast']['tests']) - set(data['runs']['baseline-debug-fast']['tests']) == {'tools.bench_prompts', 'tools.ref_cache'}
    for preset in ('cpu-asan', 'cpu-asan-core'):
        counts = Counter()
        for run in data['sanitizer'][preset]['runs']:
            check_run(archive, run)
            counts.update(run['tests'])
        assert all(n == 1 for n in counts.values()), preset
        assert len(counts) == (49 if preset == 'cpu-asan' else 84), preset
    for run in data.get('directed_validation', {}).values():
        check_run(archive, run)
        assert run['exit_code'] == 0
        for name, sha in run.get('source_sha256', {}).items():
            assert digest(root / name) == sha, name
        if args.commands:
            print(json.dumps(run['command']))
    prompts = data['prompt_manifest']
    assert digest(root / prompts['path']) == prompts['sha256']
    entries = json.loads((root / prompts['path']).read_text())['prompts']
    assert len(entries) == 6 and len({p['category'] for p in entries}) == 5
    directory = root / 'bench/prompts'
    assert {p.name for p in directory.iterdir() if p.is_file()} == {'.gitkeep', 'manifest.json', *(p['path'] for p in entries)}
    for entry in entries:
        path = directory / entry['path']
        assert path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256'], path
        path.read_text(encoding='utf-8')
    if args.local_sources:
        records = list(data['sources'].values())
        records += [run['original_manifest'] for run in data['runs'].values()]
        for record in records:
            assert digest(root / record['path']) == record['sha256'], record['path']
    if args.asan_lists:
        args.asan_lists.mkdir(parents=True, exist_ok=False)
        for preset in ('cpu-asan', 'cpu-asan-core'):
            for index, run in enumerate(data['sanitizer'][preset]['runs']):
                (args.asan_lists / f'{preset}-{index}.txt').write_text('\n'.join(run['tests']) + '\n')
    if args.recipe:
        print(RECIPE)
    print('P0089 archived logs, exact test sets, timings and six/five-category prompts verified.')
    print('Debug-fast: 488.75 seconds; approximately two-minute design target NOT met; P hard target is minute-scale.')
    print('Initial frozen-area W remains; user-approved disposition is recorded, not a strict-green claim.')
    print('Historical full runs and current directed validation are distinct evidence sets.')


if __name__ == '__main__':
    main()
