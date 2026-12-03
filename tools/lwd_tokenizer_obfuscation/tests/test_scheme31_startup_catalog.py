"""Model catalog reuse keeps one shared component across deployment variants."""

from __future__ import annotations

import shutil
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_scheme31_prepare_startup as preparation_fixture

from mixed_tokenizer import scheme31_startup_catalog as catalog
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.scheme31_startup import load_startup_manifest


class ModelCatalogTests(unittest.TestCase):
    def setUp(self):
        self.fixture = preparation_fixture.StartupPreparationTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.model_key = "a" * 64
        self.fixture.config.model_config = SimpleNamespace(hf_config=None)
        self.output = self.fixture.root / "catalog"

    def prepare(self, *, expect_reuse=False):
        fixture = self.fixture

        def build(_demo, _source, output, _argv):
            return fixture.build(output=output)

        with (
            patch.object(
                catalog,
                "parse_native_service_args",
                return_value=(fixture.namespace, fixture.config),
            ),
            patch.object(
                catalog, "effective_config_snapshot", return_value=fixture.effective
            ),
            patch.object(
                catalog, "requested_capabilities", return_value=fixture.capabilities
            ),
            patch.object(catalog, "prepare_startup", side_effect=build) as builder,
            patch.object(catalog, "_hf_digest", return_value=self.model_key),
        ):
            path = catalog.prepare_model_startup(
                fixture.demo, fixture.source, self.output, []
            )
            if expect_reuse:
                builder.assert_not_called()
        return path

    def test_two_configurations_share_tokenizer_and_text_without_duplicate_bytes(self):
        first = self.prepare()
        self.fixture.effective["max_model_len"] = 1024
        second = self.prepare()
        self.assertEqual(first.parent, second.parent)
        self.assertNotEqual(first.name, second.name)
        for key in ("tokenizer", "text_config"):
            self.assertEqual(
                load_json(first)["assets"][key], load_json(second)["assets"][key]
            )
        self.assertEqual(len(list(first.parent.glob("tokenizers/*"))), 1)
        self.assertEqual(len(list(first.parent.glob("text/*"))), 1)
        self.assertEqual(len(list(first.parent.glob("startup-*.json"))), 2)

    def test_identical_configuration_reuses_without_generation_or_timestamp_changes(
        self,
    ):
        path = self.prepare()
        before = {
            p: p.stat().st_mtime_ns
            for p in path.parent.rglob("*")
            if p.is_file() and p.name != ".catalog.lock"
        }
        self.assertEqual(path, self.prepare(expect_reuse=True))
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in before})

    def test_whole_model_directory_copy_preserves_all_manifest_references(self):
        first = self.prepare()
        self.fixture.effective["max_model_len"] = 1024
        second = self.prepare()
        target = self.fixture.root / "cloud/model"
        shutil.copytree(first.parent, target)
        shutil.rmtree(self.output)
        for filename in (first.name, second.name):
            record = load_startup_manifest(target / filename)
            self.assertEqual(record["binding"]["model_vocab_size"], 257)
            self.assertFalse(any(p.is_symlink() for p in target.rglob("*")))

    def test_model_identity_change_creates_another_model_directory(self):
        first = self.prepare()
        self.model_key = "b" * 64
        second = self.prepare()
        self.assertNotEqual(first.parent, second.parent)

    def test_reuse_rejects_corrupt_shared_component(self):
        path = self.prepare()
        (path.parent / load_json(path)["assets"]["text_config"]).write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.prepare(expect_reuse=True)

    def test_source_change_between_selection_and_export_does_not_publish_wrong_key(
        self,
    ):
        build = self.fixture.build

        def changed(**kwargs):
            path = build(**kwargs)
            document = load_json(path)
            document["effective_config"] = {"different_export": True}
            path.write_bytes(canonical_json(document))
            return path

        with (
            patch.object(self.fixture, "build", side_effect=changed),
            self.assertRaisesRegex(ValueError, "changed during catalog build"),
        ):
            self.prepare()
        self.assertFalse(list(self.output.rglob("startup-*.json")))
