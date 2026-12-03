"""Private lookup and real portable-manifest binding without model execution."""

from __future__ import annotations

import copy
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from mixed_tokenizer.codec import canonical_json, digest_json, encode_bytes, load_json
from mixed_tokenizer.deployment import build_tokenizer_deployment, file_digest
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_startup import STARTUP_FORMAT
from mixed_tokenizer.scheme31_trusted_loader import (
    load_trusted_runtime,
    register_trusted_mapping,
    runtime_binding,
    validate_runtime_mapping,
)


class TrustedLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.private = self.root / "private"
        self.private.mkdir(mode=0o700)
        self.bundle = self.root / "portable"
        self.profile = "11111111-1111-4111-8111-111111111111"
        table = bytearray(range(256))
        table[ord("g")], table[ord("h")] = ord("h"), ord("g")
        self.pi = BytePermutation(bytes(table))
        self.runtime, self.manifest, self.mapping = self.make_bundle(
            self.bundle, self.profile, self.pi, self.private / "byte_permutation.json"
        )

    def make_bundle(self, bundle, profile, pi, mapping):
        payload = {
            "format": "mixed-byte-bpe-v1",
            "profile_id": profile,
            "source": {
                "model_id": "test/byte-model",
                "revision": "fixture",
                "files_sha256": {"tokenizer.json": "a" * 64},
            },
            "model_vocab_size": 257,
            "ordinary_vocab": [
                [value, encode_bytes(pi.apply(bytes([value])))] for value in range(256)
            ],
            "merges": [],
            "added_tokens": [{
                "id": 256,
                "bytes": encode_bytes(pi.apply(b"<eos>")),
                "flags": {
                    "special": True, "normalized": False, "single_word": False,
                    "lstrip": False, "rstrip": False,
                },
            }],
            "control_ids": {role: [256] for role in (
                "tokenizer_eos", "model_eos", "generation_eos", "generation_bos",
                "generation_pad",
            )},
            "input_contract": "canonical-presegmented-bytes-v1",
            "permutation_commitment": pi.commitment(profile),
        }
        artifact = {"payload": payload, "sha256": digest_json(payload)}
        runtime = MixedTokenizer(artifact)
        bundle.mkdir()
        source = bundle / "source-artifact.json"
        source.write_bytes(canonical_json(artifact))
        build_tokenizer_deployment(source, bundle / "tokenizer")
        source.unlink()
        mapping.parent.mkdir(parents=True, exist_ok=True)
        mapping.write_bytes(canonical_json({
            "format": "trusted-byte-permutation-v1",
            "profile_id": profile,
            "artifact_sha256": runtime.artifact_digest,
            "table_base64": encode_bytes(pi.table),
        }))
        mapping.chmod(0o600)
        record = {
            "format": STARTUP_FORMAT,
            "binding": runtime_binding(runtime),
            "effective_config": {},
            "capabilities": {key: False for key in (
                "native_text", "structured_outputs", "reasoning", "multimodal",
                "control_queries",
            )},
            "assets": {"tokenizer": "tokenizer"},
            "files_sha256": {
                str(path.relative_to(bundle)): file_digest(path)
                for path in (bundle / "tokenizer").iterdir()
            },
        }
        manifest = bundle / "startup.json"
        manifest.write_bytes(canonical_json(record))
        return runtime, manifest, mapping

    def register(self):
        return register_trusted_mapping(self.private, self.runtime, self.mapping)

    def test_lookup_roundtrip_reuses_exact_map_and_manifest_assets(self):
        self.register()
        context = load_trusted_runtime(self.manifest, self.private)
        data = "gh中文 stop".encode()
        self.assertEqual(context.permutation.restore(context.permutation.apply(data)), data)
        self.assertEqual(context.permutation.table, self.pi.table)
        self.assertEqual(context.mapping_path, self.mapping)
        self.assertEqual(context.binding, runtime_binding(self.runtime))
        self.assertEqual(context.asset_path("tokenizer"), self.bundle / "tokenizer")
        self.assertEqual(context.runtime.encode_segment(self.pi.apply(b"gh")), [103, 104])

    def test_registration_idempotent_and_has_private_permissions_without_map_copy(self):
        original = self.mapping.read_bytes()
        first = self.register()
        inode = first.stat().st_ino
        second = self.register()
        self.assertEqual(first, second)
        self.assertEqual(second.stat().st_ino, inode)
        self.assertEqual(stat.S_IMODE(first.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(first.parent.stat().st_mode), 0o700)
        self.assertEqual(self.mapping.read_bytes(), original)
        self.assertEqual(len(list(self.private.rglob("*.json"))), 2)
        self.assertNotIn("table_base64", first.read_text())
        self.assertEqual(load_json(first)["mapping_path"], "byte_permutation.json")

    def test_relative_mapping_and_nested_private_storage_supported(self):
        nested = self.private / "maps" / "one.json"
        nested.parent.mkdir()
        self.mapping.rename(nested)
        register_trusted_mapping(self.private, self.runtime, "maps/one.json")
        self.assertEqual(load_trusted_runtime(self.manifest, self.private).mapping_path, nested)

    def test_two_profiles_select_two_distinct_maps_from_one_root(self):
        self.register()
        second_runtime, second_manifest, second_map = self.make_bundle(
            self.root / "portable-two", "22222222-2222-4222-8222-222222222222",
            BytePermutation(bytes(range(256))), self.private / "maps" / "two.json",
        )
        register_trusted_mapping(self.private, second_runtime, second_map)
        self.assertEqual(load_trusted_runtime(self.manifest, self.private).mapping_path, self.mapping)
        self.assertEqual(load_trusted_runtime(second_manifest, self.private).mapping_path, second_map)

    def test_missing_index_or_wrong_root_never_scans_or_falls_back(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            load_trusted_runtime(self.manifest, self.private)
        self.register()
        other = self.root / "wrong-private"
        other.mkdir()
        shutil.copy2(self.mapping, other / "byte_permutation.json")
        with self.assertRaisesRegex(ValueError, "missing"):
            load_trusted_runtime(self.manifest, other)

    def test_missing_map_rejects_even_when_index_exists(self):
        self.register()
        self.mapping.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            load_trusted_runtime(self.manifest, self.private)

    def test_actual_table_tamper_rejected_despite_unchanged_labels(self):
        self.register()
        value = load_json(self.mapping)
        value["table_base64"] = encode_bytes(bytes(range(256)))
        self.mapping.write_bytes(canonical_json(value))
        with self.assertRaisesRegex(ValueError, "commitment"):
            load_trusted_runtime(self.manifest, self.private)

    def test_foreign_mapping_labels_and_index_binding_rejected(self):
        index = self.register()
        original = load_json(self.mapping)
        for key, value in (("profile_id", "22222222-2222-4222-8222-222222222222"),
                           ("artifact_sha256", "f" * 64)):
            changed = {**original, key: value}
            self.mapping.write_bytes(canonical_json(changed))
            with self.assertRaisesRegex(ValueError, "binding"):
                load_trusted_runtime(self.manifest, self.private)
        self.mapping.write_bytes(canonical_json(original))
        record = load_json(index)
        record["binding"]["model_vocab_size"] += 1
        index.write_bytes(canonical_json(record))
        with self.assertRaisesRegex(ValueError, "index binding"):
            load_trusted_runtime(self.manifest, self.private)

    def test_index_path_escape_absolute_path_and_symlink_escape_rejected(self):
        index = self.register()
        original = load_json(index)
        outside = self.root / "outside.json"
        shutil.copy2(self.mapping, outside)
        for path in ("../outside.json", str(outside)):
            index.write_bytes(canonical_json({**original, "mapping_path": path}))
            with self.assertRaisesRegex(ValueError, "relative path"):
                load_trusted_runtime(self.manifest, self.private)
        (self.private / "outside-link.json").symlink_to(outside)
        index.write_bytes(canonical_json({**original, "mapping_path": "outside-link.json"}))
        with self.assertRaisesRegex(ValueError, "escapes"):
            load_trusted_runtime(self.manifest, self.private)

    def test_register_rejects_outside_map_and_escaping_index_directory(self):
        outside = self.root / "outside.json"
        shutil.copy2(self.mapping, outside)
        with self.assertRaisesRegex(ValueError, "escapes"):
            register_trusted_mapping(self.private, self.runtime, outside)
        outside_dir = self.root / "outside-indices"
        outside_dir.mkdir()
        (self.private / "bindings").symlink_to(outside_dir)
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.register()

    def test_existing_index_cannot_silently_retarget_to_duplicate_file(self):
        self.register()
        duplicate = self.private / "copy.json"
        shutil.copy2(self.mapping, duplicate)
        with self.assertRaisesRegex(ValueError, "different mapping path"):
            register_trusted_mapping(self.private, self.runtime, duplicate)

    def test_portable_manifest_relocation_keeps_lookup_and_contains_no_private_index(self):
        self.register()
        relocated = self.root / "relocated"
        shutil.copytree(self.bundle, relocated)
        context = load_trusted_runtime(relocated / "startup.json", self.private)
        self.assertEqual(context.mapping_path, self.mapping)
        for path in relocated.rglob("*.json"):
            text = path.read_text()
            self.assertNotIn("table_base64", text)
            self.assertNotIn("trusted-byte-permutation-v1", text)
            self.assertNotIn("scheme31-trusted-map-index-v1", text)
            self.assertNotIn(str(self.private), text)

    def test_private_root_inside_portable_bundle_is_rejected(self):
        misplaced = self.bundle / "private"
        shutil.copytree(self.private, misplaced)
        with self.assertRaisesRegex(ValueError, "outside the portable bundle"):
            load_trusted_runtime(self.manifest, misplaced)

    def test_private_root_cannot_contain_portable_bundle(self):
        with self.assertRaisesRegex(ValueError, "roots must be disjoint"):
            load_trusted_runtime(self.manifest, self.root)

    def test_manifest_or_tokenizer_changes_are_rejected_before_map_selection(self):
        self.register()
        original = load_json(self.manifest)
        record = copy.deepcopy(original)
        record["binding"]["profile_id"] = "22222222-2222-4222-8222-222222222222"
        self.manifest.write_bytes(canonical_json(record))
        with self.assertRaisesRegex(ValueError, "binding"):
            load_trusted_runtime(self.manifest, self.private)
        self.manifest.write_bytes(canonical_json(original))
        (self.bundle / "tokenizer/tokenizer.json").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_trusted_runtime(self.manifest, self.private)

    def test_context_manifest_copy_and_frozen_fields_cannot_retarget_lookup(self):
        self.register()
        context = load_trusted_runtime(self.manifest, self.private)
        context.manifest["assets"]["tokenizer"] = "other"
        context.binding["profile_id"] = "wrong"
        self.assertEqual(context.asset_path("tokenizer"), self.bundle / "tokenizer")
        self.assertEqual(context.binding["profile_id"], self.profile)
        with self.assertRaises(FrozenInstanceError):
            context.permutation = BytePermutation(bytes(range(256)))
        with self.assertRaisesRegex(ValueError, "path asset"):
            context.asset_path("default_context_id")
        self.assertNotIn(encode_bytes(self.pi.table), repr(context))

    def test_manual_runtime_map_validation_rejects_unbound_objects(self):
        validate_runtime_mapping(self.runtime, self.pi)
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_runtime_mapping(self.runtime, BytePermutation(bytes(range(256))))
        with self.assertRaisesRegex(ValueError, "validated mixed tokenizer"):
            validate_runtime_mapping(object(), self.pi)
        with self.assertRaisesRegex(ValueError, "validated byte permutation"):
            validate_runtime_mapping(self.runtime, object())

    def test_plain_loader_does_not_import_vllm_xgrammar_or_registrar(self):
        self.register()
        code = (
            "import sys; from mixed_tokenizer.scheme31_trusted_loader import load_trusted_runtime; "
            "load_trusted_runtime(sys.argv[1],sys.argv[2]); "
            "assert not any(n == 'vllm' or n.startswith('vllm.') for n in sys.modules); "
            "assert 'xgrammar' not in sys.modules; "
            "assert 'mixed_tokenizer.scheme31_registration' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", code, str(self.manifest), str(self.private)],
            env=os.environ.copy(), capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
