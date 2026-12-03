"""P0089: content-addressed cache for deterministic synthetic Python oracles."""

import errno
import hashlib
import json
import os
import platform
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV = "DF_TEST_REF_CACHE_DIR"
SPARSE_THRESHOLD = 16 << 20


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _digest(path):
    """Hash regular files directly and large sparse fixtures by data extents."""
    st = path.stat()
    size = st.st_size
    if size > SPARSE_THRESHOLD and st.st_blocks * 512 < size and hasattr(os, "SEEK_DATA"):
        digest = hashlib.sha256(b"sparse\0" + struct.pack("<Q", size))
        fd = os.open(path, os.O_RDONLY)
        try:
            pos = 0
            while pos < size:
                try:
                    data = os.lseek(fd, pos, os.SEEK_DATA)
                except OSError as error:
                    if error.errno == errno.ENXIO:
                        break
                    raise
                hole = min(os.lseek(fd, data, os.SEEK_HOLE), size)
                digest.update(struct.pack("<QQ", data, hole - data))
                offset, remaining = data, hole - data
                while remaining:
                    chunk = os.pread(fd, min(remaining, 1 << 20), offset)
                    if not chunk:
                        raise OSError("unexpected EOF while hashing sparse file")
                    digest.update(chunk)
                    offset += len(chunk)
                    remaining -= len(chunk)
                pos = hole
        finally:
            os.close(fd)
        return "sparse:" + digest.hexdigest()
    with path.open("rb") as stream:
        return "full:" + hashlib.file_digest(stream, "sha256").hexdigest()


def _files(root, pattern):
    return [(path.relative_to(root).as_posix(), _digest(path))
            for path in sorted(root.rglob(pattern)) if path.is_file()]


def reference(name, checkpoint, parameters, compute, *, materials=(), disabled=False):
    """Cache only `compute`'s integer oracle output; callers always run C++ live."""
    directory = os.environ.get(ENV)
    if disabled or not directory:
        return compute()
    details = {
        "schema": "df.synthetic_test_reference/1",
        "name": name,
        "python": sys.version,
        "machine": platform.machine(),
        "byteorder": sys.byteorder,
        "sources": {tree: _files(ROOT / tree, "*.py")
                    for tree in ("ref", "tools", "tests")},
        "checkpoint": _files(Path(checkpoint), "*"),
        "materials": [(path.name, _digest(path))
                      for path in materials],
        "parameters": parameters,
    }
    key = hashlib.sha256(_json(details)).hexdigest()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / f"{name}-{key}.json"
    try:
        artifact = json.loads(cache.read_bytes())
        if (isinstance(artifact, dict) and artifact.get("key") == key and
                hashlib.sha256(_json(artifact["result"])).hexdigest() == artifact.get("sha256")):
            print(f"ref-cache hit: {name}", flush=True)
            return artifact["result"]
    except (FileNotFoundError, KeyError, ValueError):
        pass

    result = compute()
    artifact = {"key": key, "result": result,
                "sha256": hashlib.sha256(_json(result)).hexdigest()}
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(_json(artifact))
            stream.close()
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"ref-cache stored: {name}", flush=True)
    return result
