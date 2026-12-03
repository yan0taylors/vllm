"""Optional native generation defaults must preserve source and role binding."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mixed_tokenizer.bytelevel import BYTE_TO_CARRIER
from mixed_tokenizer.reference import (
    load_native_generation_defaults,
    load_reference,
    source_control_documents,
    validate_generation_file_binding,
    validate_source_file_binding,
)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n")


def hashes(root):
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.iterdir()
        if p.is_file() and p.name != "scheme31-source.json"
    }


def bind_source(root):
    manifest = {
        "format": "scheme31-source-v1",
        "model_id": "test/optional-generation",
        "revision": "fixed",
        "native_tokenizer_mode": "hf",
        "files_sha256": hashes(root),
    }
    write_json(root / "scheme31-source.json", manifest)
    return manifest


def source_fixture(root):
    """Use real HF BPE and native DeepSeek config flattening, not fake IDs."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(
        models.BPE({BYTE_TO_CARRIER[b]: b for b in range(256)}, merges=[])
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    native = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        eos_token="<eos>",
        bos_token="<bos>",
        pad_token="<pad>",
    )
    native.save_pretrained(root)
    # This matches the shape that broke raw text_config role lookup: model
    # roles are top-level, while vocabulary/network fields are nested.
    write_json(
        root / "config.json",
        {
            "model_type": "deepseek_v41",
            "architectures": ["DeepseekV41ForCausalLM"],
            "text_config": {
                "vocab_size": 264,
                "hidden_size": 32,
                "num_attention_heads": 1,
                "num_hidden_layers": 1,
            },
            "bos_token_id": native.bos_token_id,
            "eos_token_id": native.eos_token_id,
            "pad_token_id": 0,
        },
    )
    bind_source(root)
    return native


class OptionalGenerationBindingTests(unittest.TestCase):
    def test_missing_present_changed_and_deleted_generation_are_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            validate_generation_file_binding(root, {})
            path = root / "generation_config.json"
            write_json(path, {"eos_token_id": 1})
            with self.assertRaisesRegex(ValueError, "unbound native generation file"):
                validate_source_file_binding(root, {})
            binding = hashes(root)
            validate_generation_file_binding(root, binding)
            write_json(path, {"eos_token_id": 2})
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                validate_generation_file_binding(root, binding)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                validate_generation_file_binding(root, binding)

    def test_existing_generation_document_keeps_legacy_roles_without_new_loader(self):
        documents = {
            "config.json": {
                "model_type": "legacy-custom-not-a-new-native-loader",
                "text_config": {"vocab_size": 10, "eos_token_id": 2},
            },
            "generation_config.json": {"eos_token_id": [3, 4], "pad_token_id": None},
        }
        with patch("mixed_tokenizer.reference.load_native_generation_defaults") as load:
            model, generation = source_control_documents(Path("unused"), {}, documents)
        load.assert_not_called()
        self.assertIs(model, documents["config.json"]["text_config"])
        self.assertIs(generation, documents["generation_config.json"])

    def test_native_missing_file_fallback_uses_effective_roles_not_raw_nested_fields(
        self,
    ):
        from vllm.transformers_utils.config import try_get_generation_config

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            native = source_fixture(root)
            before = hashes(root)
            reference = load_reference(root)
            effective = try_get_generation_config(str(root), trust_remote_code=False)
            self.assertEqual(reference.vocab_size, 264)
            self.assertEqual(reference.control_ids["model_eos"], [native.eos_token_id])
            self.assertEqual(
                reference.control_ids["tokenizer_eos"], [native.eos_token_id]
            )
            self.assertEqual(
                reference.control_ids["tokenizer_pad"], [native.pad_token_id]
            )
            for role in ("bos", "eos", "pad"):
                self.assertEqual(
                    reference.control_ids[f"generation_{role}"],
                    [getattr(effective, f"{role}_token_id")],
                )
            self.assertEqual(reference.control_ids["generation_pad"], [0])
            self.assertNotIn(
                "generation_config.json", reference.source_binding["files_sha256"]
            )
            self.assertFalse((root / "generation_config.json").exists())
            self.assertEqual(hashes(root), before)

    def test_native_nested_text_config_selection_is_reused(self):
        from transformers import LlamaConfig, LlavaConfig
        from vllm.transformers_utils.config import (
            get_config,
            get_hf_text_config,
            try_get_generation_config,
        )

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = LlavaConfig(
                text_config=LlamaConfig(vocab_size=29, eos_token_id=7, bos_token_id=6),
                image_token_index=28,
            )
            config.save_pretrained(root)
            model, generation = load_native_generation_defaults(root, hashes(root))
            expected = get_hf_text_config(
                get_config(str(root), trust_remote_code=False)
            )
            self.assertEqual(model["eos_token_id"], expected.eos_token_id)
            self.assertEqual(model["vocab_size"], expected.vocab_size)
            self.assertEqual(
                generation,
                try_get_generation_config(str(root), trust_remote_code=False).to_dict(),
            )

    def test_new_unbound_generation_during_native_loading_is_rejected(self):
        from vllm.transformers_utils.config import try_get_generation_config

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source_fixture(root)
            binding = hashes(root)

            def change_after_native_read(*args, **kwargs):
                value = try_get_generation_config(*args, **kwargs)
                write_json(root / "generation_config.json", {"eos_token_id": 3})
                return value

            with (
                patch(
                    "vllm.transformers_utils.config.try_get_generation_config",
                    side_effect=change_after_native_read,
                ),
                self.assertRaisesRegex(ValueError, "unbound native generation file"),
            ):
                load_native_generation_defaults(root, binding)

    def test_native_unknown_model_rejection_is_not_replaced_by_raw_json_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "config.json", {"model_type": "scheme31_unknown_native"})
            with self.assertRaises(ValueError):
                load_native_generation_defaults(root, hashes(root))

    def test_tiny_fixture_exports_fallback_without_rewriting_official_source(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from validate_scheme31_tokenizer_matrix import build_tiny

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source"
            source.mkdir()
            native = source_fixture(source)
            before = hashes(source)
            row = {
                "source_dir": str(source),
                "model_id": "test/optional-generation",
                "revision": "fixed",
                "tokenizer_mode": "hf",
            }
            target = root / "tiny"
            result = build_tiny(row, target, seed=19)
            self.assertEqual(
                result["generation_origin"], "native_model_config_fallback"
            )
            self.assertEqual(
                result["vocabulary_tensor_shapes"]["lm_head.weight"], [264, 32]
            )
            self.assertEqual(
                json.loads((target / "config.json").read_text())["eos_token_id"],
                native.eos_token_id,
            )
            self.assertEqual(
                json.loads((target / "generation_config.json").read_text())[
                    "pad_token_id"
                ],
                0,
            )
            self.assertEqual(build_tiny(row, target, seed=19), result)
            self.assertEqual(hashes(source), before)
            self.assertFalse((source / "generation_config.json").exists())


if __name__ == "__main__":
    unittest.main()
