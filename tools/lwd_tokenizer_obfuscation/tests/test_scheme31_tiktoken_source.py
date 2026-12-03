"""Native token-rank imports: preserve IDs and keep native control roles."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import tiktoken

from mixed_tokenizer.build import construct_payload
from mixed_tokenizer.codec import canonical_json, digest_json
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_tiktoken_source import (
    NATIVE_DEPENDENCIES_FILE,
    load_bound_native_tokenizer,
    load_tiktoken_reference,
    native_tiktoken_snapshot,
    tiktoken_encoding,
    token_ids_to_segments,
)


class TiktokenSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ranks = {bytes([value]): value for value in range(256)}
        ranks.update({b"ab": 256, b"bc": 257, b"abc": 258})
        cls.encoding = tiktoken.Encoding(
            name="scheme31-source-test",
            pat_str=r"\S+|\s+",
            mergeable_ranks=ranks,
            special_tokens={"[EOS]": 259, "[MARK]": 260},
        )
        cls.native = SimpleNamespace(
            model=cls.encoding,
            eos_token_id=259,
            bos_token_id=None,
            pad_token_id=None,
            all_special_ids=[259],
        )
        cls.pi = BytePermutation(bytes(reversed(range(256))))
        cls.binding = {
            "model_id": "test/tiktoken",
            "revision": "fixed",
            "files_sha256": {"tiktoken.model": "a" * 64},
        }
        cls.documents = {
            "config.json": {"vocab_size": 264, "eos_token_id": 259},
            "tokenizer_config.json": {"eos_token": "[EOS]"},
            "generation_config.json": {},
        }

    def reference(self):
        with patch(
            "mixed_tokenizer.scheme31_tiktoken_source.load_bound_native_tokenizer",
            return_value=self.native,
        ):
            return load_tiktoken_reference(
                Path("unused"), self.binding, "kimi_k3", self.documents
            )

    def runtime(self, reference):
        with patch("mixed_tokenizer.build.load_reference", return_value=reference):
            payload = construct_payload(
                Path("unused"), self.pi, "a769146b-0d57-4a50-84cf-511007b80bfb"
            )
        return MixedTokenizer({"payload": payload, "sha256": digest_json(payload)})

    def test_all_pair_splits_keep_token_rank(self):
        reference = self.reference()
        self.assertIn((256, 99, 258, 258), reference.merges)
        self.assertIn((97, 257, 258, 258), reference.merges)
        self.assertEqual(
            reference.bpe_options, {"ignore_merges": True, "rank_kind": "token_rank"}
        )
        runtime = self.runtime(reference)
        for text in ["abc", "abcbc", "aabc", "中文", " a b ", "[MARK]"]:
            with self.subTest(text=text):
                self.assertEqual(
                    runtime.encode_segment(self.pi.apply(text.encode())),
                    self.encoding._encode_single_piece(text.encode()),
                )

    def test_added_recognition_and_output_special_roles_are_distinct(self):
        reference = self.reference()
        self.assertEqual(
            {row["id"] for row in reference.tokenizer["added_tokens"]}, {259, 260}
        )
        self.assertEqual(
            {
                row["id"]
                for row in reference.tokenizer["added_tokens"]
                if row["special"]
            },
            {259},
        )
        self.assertEqual(self.runtime(reference).special_ids, frozenset({259}))

    def test_native_permission_boundaries_survive_segments(self):
        runtime = self.runtime(self.reference())
        for allow in [False, True]:
            text = "abc[MARK]中文[EOS]"
            ids = self.encoding.encode(
                text, allowed_special="all" if allow else set(), disallowed_special=()
            )
            segments = token_ids_to_segments(
                ids, native_tokenizer=self.native, permutation=self.pi
            )
            actual = []
            from mixed_tokenizer.codec import decode_bytes

            for segment in segments:
                actual.extend(
                    [segment["id"]]
                    if segment["kind"] == "added"
                    else runtime.encode_segment(decode_bytes(segment["bytes_b64"]))
                )
            self.assertEqual(actual, ids)
            self.assertEqual(
                sum(x["kind"] == "added" for x in segments), 2 if allow else 0
            )

    def test_native_encoding_discovery_is_by_protocol_not_model_name(self):
        self.assertIs(tiktoken_encoding(self.encoding), self.encoding)
        self.assertIs(
            tiktoken_encoding(SimpleNamespace(tokenizer=self.encoding)), self.encoding
        )
        self.assertIsNone(tiktoken_encoding(SimpleNamespace(model="fake")))

    def test_semantic_snapshot_contains_exact_rank_and_pattern(self):
        snapshot = native_tiktoken_snapshot(self.native)
        self.assertEqual(snapshot["pattern"], self.encoding._pat_str)
        self.assertEqual(snapshot["ranks"][-1], [258, "YWJj"])
        self.assertEqual(snapshot["special_tokens"], [("[EOS]", 259), ("[MARK]", 260)])
        self.assertEqual(
            snapshot, native_tiktoken_snapshot(SimpleNamespace(tokenizer=self.encoding))
        )

    def source_files(self, root, *, external=False):
        files = {
            "tiktoken.model": b"test source ranks",
            NATIVE_DEPENDENCIES_FILE: canonical_json(
                {
                    "format": "scheme31-native-dependencies-v1",
                    "versions": {"tiktoken": version("tiktoken")},
                }
            ),
            "tokenizer_config.json": canonical_json(
                {
                    "auto_map": {
                        "AutoTokenizer": [
                            "other/repo--loader.Tokenizer"
                            if external
                            else "loader.Tokenizer",
                            None,
                        ]
                    }
                }
            ),
            "loader.py": b"# reviewed fixture loader\n",
        }
        for name, data in files.items():
            (root / name).write_bytes(data)
        return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}

    def test_native_loader_validates_all_files_before_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hashes = self.source_files(root)
            with patch(
                "transformers.AutoTokenizer.from_pretrained", return_value=self.native
            ) as loader:
                self.assertIs(load_bound_native_tokenizer(root, hashes), self.native)
                loader.assert_called_once_with(
                    str(root), local_files_only=True, trust_remote_code=True
                )
            (root / "loader.py").write_text("changed")
            with patch("transformers.AutoTokenizer.from_pretrained") as loader:
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    load_bound_native_tokenizer(root, hashes)
                loader.assert_not_called()

    def test_unbound_helper_and_external_loader_are_rejected(self):
        for external in [False, True]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                hashes = self.source_files(root, external=external)
                if not external:
                    (root / "helper.py").write_text("unbound")
                with patch("transformers.AutoTokenizer.from_pretrained") as loader:
                    with self.assertRaisesRegex(ValueError, "unbound"):
                        load_bound_native_tokenizer(root, hashes)
                    loader.assert_not_called()

    def test_missing_native_dependency_binding_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hashes = self.source_files(root)
            del hashes[NATIVE_DEPENDENCIES_FILE]
            with patch("transformers.AutoTokenizer.from_pretrained") as loader:
                with self.assertRaisesRegex(ValueError, "missing required files"):
                    load_bound_native_tokenizer(root, hashes)
                loader.assert_not_called()

    def test_native_dependency_version_mismatch_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hashes = self.source_files(root)
            with (
                patch(
                    "mixed_tokenizer.scheme31_tiktoken_source.version",
                    return_value="0.0.changed",
                ),
                patch("transformers.AutoTokenizer.from_pretrained") as loader,
            ):
                with self.assertRaisesRegex(
                    ValueError, "version mismatch.*scheme31-native-dependencies.json"
                ):
                    load_bound_native_tokenizer(root, hashes)
                loader.assert_not_called()

    def test_native_dependency_shape_is_not_silently_extended(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hashes = self.source_files(root)
            data = canonical_json(
                {
                    "format": "scheme31-native-dependencies-v1",
                    "versions": {
                        "tiktoken": version("tiktoken"),
                        "unbound_library": "1",
                    },
                }
            )
            (root / NATIVE_DEPENDENCIES_FILE).write_bytes(data)
            hashes[NATIVE_DEPENDENCIES_FILE] = hashlib.sha256(data).hexdigest()
            with patch("transformers.AutoTokenizer.from_pretrained") as loader:
                with self.assertRaisesRegex(
                    ValueError, "invalid bound tiktoken native-dependencies"
                ):
                    load_bound_native_tokenizer(root, hashes)
                loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
