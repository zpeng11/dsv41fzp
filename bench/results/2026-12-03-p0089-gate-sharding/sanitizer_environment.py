"""P0089 ENV-A C++-only launcher setup; generated files only, originals preserved."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import shutil

root = Path(sys.argv[1]).resolve()
ctest = shutil.which("ctest")
libasan = subprocess.check_output(["/usr/bin/c++", "-print-file-name=libasan.so"], text=True).strip()
for preset in ("cpu-asan", "cpu-asan-core"):
    output = root / "build" / preset / "p0089-local-launchers"
    if output.exists():
        raise SystemExit(f"refuse to overwrite launcher evidence: {output}")
for preset in ("cpu-asan", "cpu-asan-core"):
    build = root / "build" / preset
    output = build / "p0089-local-launchers"
    output.mkdir(exist_ok=True)
    before = json.loads(subprocess.check_output([ctest, "--test-dir", str(build), "--show-only=json-v1"]))
    mapping = {}
    elf_hashes = {}
    registrations = list(build.rglob("CTestTestfile.cmake"))
    for registration in registrations:
        text = registration.read_text()
        for token in re.findall(r'"([^"\n]+)"', text):
            path = Path(token)
            if not path.is_absolute() or not path.is_relative_to(build) or not path.is_file():
                continue
            with path.open("rb") as stream:
                if stream.read(4) != b"\x7fELF":
                    continue
            launcher = output / path.relative_to(build)
            launcher.parent.mkdir(parents=True, exist_ok=True)
            launcher.write_text("#!/bin/sh\n"
                                f"export LD_PRELOAD={shlex.quote(libasan)}\n"
                                "export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:exitcode=86\n"
                                "export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1\n"
                                f"exec {shlex.quote(str(path))} \"$@\"\n")
            launcher.chmod(0o755)
            mapping[str(path)] = str(launcher)
            elf_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        changed = text
        for original, launcher in mapping.items():
            changed = changed.replace(f'"{original}"', f'"{launcher}"')
        if changed != text:
            backup = output / "original-registration" / registration.relative_to(build)
            backup.parent.mkdir(parents=True, exist_ok=True)
            if backup.exists():
                raise RuntimeError(f"refuse to overwrite original registration: {backup}")
            backup.write_text(text)
            registration.write_text(changed)
    after = json.loads(subprocess.check_output([ctest, "--test-dir", str(build), "--show-only=json-v1"]))
    expected = json.loads(json.dumps(before))
    for test in expected["tests"]:
        test["command"] = [mapping.get(arg, arg) for arg in test["command"]]
    assert after == expected, "registration changed beyond executor path substitution"
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
               for path, digest in elf_hashes.items())
    (output / "environment.json").write_text(json.dumps({
        "plan": "P0089", "libasan": libasan,
        "source": "docs/BUILD.md ENV-A C++-only preload launcher",
        "reproduce": f"python3 -I {__file__} {root} (after fresh CMake generation)",
        "mapping": mapping, "unchanged_elf_sha256": elf_hashes,
        "test_count": len(after["tests"]),
        "registration_check": "only exact C++ executable paths changed; names, arguments and properties preserved",
    }, indent=2) + "\n")
    print(preset, len(mapping), "C++ launchers; unchanged test inventory", len(after["tests"]))
