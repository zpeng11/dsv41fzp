#!/usr/bin/env python3
"""P0089 cache bookkeeping checks; numeric acceptance remains in the callers."""

import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref_cache


class CacheTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="p0089-ref-cache-")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        for tree in ("ref", "tools", "tests", "ckpt"):
            (self.root / tree).mkdir()
            (self.root / tree / "fixture.py").write_bytes(b"original")
        self.material = self.root / "tables.bin"
        self.material.write_bytes(b"rows")
        self.cache = self.root / "cache"
        for context in (patch.object(ref_cache, "ROOT", self.root),
                        patch.dict(os.environ, {ref_cache.ENV: str(self.cache)})):
            context.start()
            self.addCleanup(context.stop)
        self.compute = Mock(return_value=[{"bits": [1, 2], "token": 3}])

    def run_reference(self, **kwargs):
        return ref_cache.reference("test", self.root / "ckpt", {"steps": 2},
                                   self.compute, materials=(self.material,), **kwargs)

    def test_hit_skips_only_oracle(self):
        expected = self.run_reference()
        self.assertEqual(self.run_reference(), expected)
        self.compute.assert_called_once_with()

    def test_source_checkpoint_and_material_bytes_invalidate(self):
        self.run_reference()
        paths = [self.root / tree / "fixture.py" for tree in ("ref", "tools", "tests", "ckpt")]
        for path in (*paths, self.material):
            with self.subTest(path=path):
                calls = self.compute.call_count
                path.write_bytes(path.read_bytes() + b"changed")
                self.run_reference()
                self.assertEqual(self.compute.call_count, calls + 1)
        extra = self.root / "ckpt" / "extra.bin"
        extra.write_bytes(b"extra")
        self.run_reference()
        self.assertEqual(self.compute.call_count, 7)

    def test_parameters_and_layout_invalidate(self):
        self.run_reference()
        for parameters in ({"steps": 3}, {"steps": 2, "layout": ["new"]}):
            ref_cache.reference("test", self.root / "ckpt", parameters, self.compute,
                                materials=(self.material,))
        self.assertEqual(self.compute.call_count, 3)

    def test_disabled_and_empty_directory_force_recompute(self):
        self.run_reference()
        self.run_reference(disabled=True)
        with patch.dict(os.environ, {ref_cache.ENV: ""}):
            self.run_reference()
        self.assertEqual(self.compute.call_count, 3)

    def test_corrupt_or_incomplete_entries_recompute(self):
        self.run_reference()
        artifact, = self.cache.glob("*.json")
        original = json.loads(artifact.read_bytes())
        for invalid in (b"{", b"[]", b"{}", json.dumps({**original, "key": "wrong"}).encode(),
                        json.dumps({**original, "result": [99]}).encode()):
            with self.subTest(invalid=invalid):
                artifact.write_bytes(invalid)
                calls = self.compute.call_count
                self.assertEqual(self.run_reference(), self.compute.return_value)
                self.assertEqual(self.compute.call_count, calls + 1)

    def test_failure_does_not_publish(self):
        self.compute.side_effect = RuntimeError("oracle failed")
        with self.assertRaisesRegex(RuntimeError, "oracle failed"):
            self.run_reference()
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_parallel_publish_leaves_complete_artifact(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: self.run_reference(), range(4)))
        self.assertTrue(all(result == self.compute.return_value for result in results))
        self.assertEqual(len(list(self.cache.iterdir())), 1)
        calls = self.compute.call_count
        self.run_reference()
        self.assertEqual(self.compute.call_count, calls)

    def test_sparse_checkpoint_extents_and_size_invalidate(self):
        sparse = self.root / "ckpt" / "sparse.safetensors"
        size = 32 << 20
        with sparse.open("wb") as stream:
            stream.write(b"hdr")
            stream.seek(24 << 20)
            stream.write(b"rowA")
            stream.truncate(size)
        self.assertTrue(ref_cache._digest(sparse).startswith("sparse:"))
        self.run_reference()
        self.run_reference()
        self.assertEqual(self.compute.call_count, 1)
        for offset, payload, new_size in (
                (24 << 20, b"rowB", size),
                (12 << 20, b"mid!", size),
                (0, b"hdr", size + 4096)):
            calls = self.compute.call_count
            with sparse.open("r+b") as stream:
                stream.seek(offset)
                stream.write(payload)
                stream.truncate(new_size)
            self.run_reference()
            self.assertEqual(self.compute.call_count, calls + 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
