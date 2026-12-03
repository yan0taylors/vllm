"""Keep native generation defaults bound at the trusted handler entry."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mixed_tokenizer.scheme31_rewriter import validate_source_tokenizer


class GenerationEntryBindingTests(unittest.TestCase):
    def test_absent_generation_file_cannot_appear_after_artifact_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            tokenizer = b"{}"
            (source / "tokenizer.json").write_bytes(tokenizer)
            runtime = SimpleNamespace(
                source_files_sha256={
                    "tokenizer.json": hashlib.sha256(tokenizer).hexdigest()
                }
            )
            validate_source_tokenizer(runtime, source)
            (source / "generation_config.json").write_text('{"eos_token_id": 7}')
            with self.assertRaises(ValueError):
                validate_source_tokenizer(runtime, source)

    def test_existing_generation_file_must_keep_its_bound_content(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            contents = {
                "tokenizer.json": b"{}",
                "generation_config.json": b'{"eos_token_id": 7}',
            }
            for name, raw in contents.items():
                (source / name).write_bytes(raw)
            runtime = SimpleNamespace(
                source_files_sha256={
                    name: hashlib.sha256(raw).hexdigest()
                    for name, raw in contents.items()
                }
            )
            validate_source_tokenizer(runtime, source)
            generation = source / "generation_config.json"
            generation.write_text('{"eos_token_id": 8}')
            with self.assertRaises(ValueError):
                validate_source_tokenizer(runtime, source)
            generation.unlink()
            with self.assertRaises(ValueError):
                validate_source_tokenizer(runtime, source)
