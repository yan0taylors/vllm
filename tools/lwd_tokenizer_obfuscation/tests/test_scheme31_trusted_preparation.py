"""Preparation/reuse publishes private lookup metadata without exporting it."""

from __future__ import annotations

import unittest

import test_scheme31_startup_catalog as catalog_fixtures

from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.scheme31_trusted_loader import load_trusted_runtime


class TrustedPreparationTests(unittest.TestCase):
    def setUp(self):
        self.catalog = catalog_fixtures.ModelCatalogTests()
        self.catalog.setUp()
        self.addCleanup(self.catalog.doCleanups)
        self.fixture = self.catalog.fixture
        self.root = self.fixture.demo / "tokenizer-build/trusted"

    def test_new_and_changed_service_variants_share_one_private_index(self):
        first = self.catalog.prepare()
        (index,) = (self.root / "bindings").glob("*.json")
        timestamp = index.stat().st_mtime_ns
        self.fixture.effective["max_model_len"] = 1024
        second = self.catalog.prepare()
        self.assertNotEqual(first, second)
        self.assertEqual(list((self.root / "bindings").glob("*.json")), [index])
        self.assertEqual(index.stat().st_mtime_ns, timestamp)
        self.assertEqual(
            load_trusted_runtime(first, self.root).mapping_path,
            load_trusted_runtime(second, self.root).mapping_path,
        )
        for path in first.parent.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"table_base64", path.read_bytes())
                self.assertNotIn(b"scheme31-trusted-map-index-v1", path.read_bytes())

    def test_existing_cloud_bundle_gets_missing_index_on_reuse(self):
        manifest = self.catalog.prepare()
        (index,) = (self.root / "bindings").glob("*.json")
        index.unlink()
        cloud_bytes = manifest.read_bytes()
        self.assertEqual(self.catalog.prepare(expect_reuse=True), manifest)
        self.assertEqual(manifest.read_bytes(), cloud_bytes)
        self.assertTrue(index.exists())
        self.assertEqual(
            load_trusted_runtime(manifest, self.root).mapping_path,
            (self.root / "byte_permutation.json").resolve(),
        )

    def test_catalog_hit_does_not_hide_missing_or_wrong_private_mapping(self):
        self.catalog.prepare()
        path = self.root / "byte_permutation.json"
        original = path.read_bytes()
        path.unlink()
        with self.assertRaises((FileNotFoundError, ValueError)):
            self.catalog.prepare(expect_reuse=True)
        path.write_bytes(original)
        document = load_json(path)
        document["artifact_sha256"] = "b" * 64
        path.write_bytes(canonical_json(document))
        with self.assertRaisesRegex(ValueError, "binding"):
            self.catalog.prepare(expect_reuse=True)


if __name__ == "__main__":
    unittest.main()
