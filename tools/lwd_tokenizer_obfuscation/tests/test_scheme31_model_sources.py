"""Compare configured source pipelines with actual native backend tokenizers.

The optional full DeepSeek fixture is built by the deployment instructions.
Tests compare IDs and pipeline boundaries, not just restored strings. No test
substitutes a short vocabulary for the official model's complete ID space.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import unittest
from pathlib import Path

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.reference import (
    BPE_OPTIONS,
    is_identity_normalizer,
    load_reference,
    validate_byte_bpe_options,
    validate_source_file_binding,
)
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_guidance_tokenization import (
    GuidanceTokenization,
    _translate_split_pattern,
)
from mixed_tokenizer.transport import encode_envelope


class SourceCapabilityTests(unittest.TestCase):
    def test_native_optional_inputs_must_be_bound_including_non_json_templates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tokenizer.json").write_text("{}")
            hashes = {"tokenizer.json": hashlib.sha256(b"{}").hexdigest()}
            validate_source_file_binding(root, hashes)
            template = b"{{ messages[0].content }}"
            (root / "chat_template.jinja").write_bytes(template)
            with self.assertRaisesRegex(ValueError, "unbound native tokenizer files"):
                validate_source_file_binding(root, hashes)
            hashes["chat_template.jinja"] = hashlib.sha256(template).hexdigest()
            validate_source_file_binding(root, hashes)
            (root / "chat_template.jinja").write_text("changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                validate_source_file_binding(root, hashes)

    def test_missing_native_defaults_do_not_change_ranked_bpe_semantics(self):
        model = dict(BPE_OPTIONS, vocab={}, merges=[])
        model.pop("ignore_merges")
        model["continuing_subword_prefix"] = None
        model["end_of_word_suffix"] = None
        validate_byte_bpe_options(model)
        for option, value in (
            ("dropout", 0.1),
            ("ignore_merges", "true"),
            ("byte_fallback", True),
            ("unk_token", "unk"),
        ):
            with self.subTest(option=option), self.assertRaises(ValueError):
                validate_byte_bpe_options(dict(model, **{option: value}))

    def test_only_empty_native_normalization_sequences_are_identity(self):
        for value in (
            None,
            {"type": "Sequence", "normalizers": []},
            {"type": "Sequence", "normalizers": [None]},
        ):
            self.assertTrue(is_identity_normalizer(value))
        self.assertFalse(is_identity_normalizer({"type": "NFC"}))
        self.assertFalse(is_identity_normalizer({"type": "Lowercase"}))

    def test_deployment_regex_does_not_approximate_word_boundary_or_flags(self):
        for pattern in (r"\bword", r"(?x:other)", r"(a)\1"):
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                _translate_split_pattern(pattern, lambda x: x)


@unittest.skipUnless(
    os.environ.get("MIXED_DEEPSEEK_TEST_ROOT"),
    "DeepSeek full-vocab fixture not configured",
)
class DeepSeekNativePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import llguidance.hf
        from transformers import AutoTokenizer
        from vllm.tokenizers import get_tokenizer

        cls.root = Path(os.environ["MIXED_DEEPSEEK_TEST_ROOT"])
        cls.source = cls.root / "source-assets"
        bundle = cls.root / "demo/tokenizer-build"
        cls.runtime = MixedTokenizer.from_file(bundle / "runtime/mixed_tokenizer.json")
        cls.pi = load_trusted_mapping(
            bundle / "trusted/byte_permutation.json",
            profile_id=cls.runtime.profile_id,
            artifact_digest=cls.runtime.artifact_digest,
            permutation_commitment=cls.runtime.permutation_commitment,
        )
        cls.reference = load_reference(cls.source)
        cls.frontend = TrustedFrontend(
            cls.source,
            cls.pi,
            profile_id=cls.runtime.profile_id,
            artifact_digest=cls.runtime.artifact_digest,
            permutation_commitment=cls.runtime.permutation_commitment,
            expected_source_files=cls.runtime.source_files_sha256,
        )
        cls.hf = AutoTokenizer.from_pretrained(cls.source, local_files_only=True)
        cls.native = get_tokenizer(
            str(cls.source), tokenizer_mode="deepseek_v4", local_files_only=True
        )
        cls.llg = llguidance.hf.from_tokenizer(
            cls.hf, n_vocab=cls.runtime.model_vocab_size
        )
        cls.callback = GuidanceTokenization(
            json.loads((cls.root / "demo/guidance-tokenization.json").read_text()),
            cls.runtime,
        )

    def assert_input(self, text):
        expected = self.native.encode(text, add_special_tokens=False)
        actual = encode_envelope(
            serialize_envelope(self.frontend.prepare_text(text)), self.runtime
        )
        self.assertEqual(actual, expected)
        # Guidance's own embedded tokenizer is the canonical callback oracle.
        self.assertEqual(
            self.callback(self.pi.apply(text.encode()).decode()),
            self.llg.tokenize_str(text),
        )

    def test_complete_id_space_and_overlap_removal_preserve_control_identity(self):
        self.assertEqual(self.runtime.model_vocab_size, 129280)
        self.assertEqual(set(self.runtime.vocab_bytes), set(range(129280)))
        self.assertEqual(len(self.reference.vocab), 127997)
        self.assertEqual(len(self.runtime.added_ids), 1283)
        self.assertTrue({0, 1, 2} <= self.runtime.added_ids)
        self.assertFalse({0, 1, 2} & self.reference.vocab.keys())
        self.assertEqual(self.runtime.control_ids["generation_pad"], ())
        self.assertEqual(self.runtime.control_ids["tokenizer_pad"], (1,))
        from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

        facade = MixedVllmTokenizer(self.root / "demo/service/tokenizer")
        self.assertEqual(facade.pad_token_id, self.native.pad_token_id)
        self.assertEqual(facade.bos_token_id, self.native.bos_token_id)
        self.assertEqual(facade.eos_token_id, self.native.eos_token_id)

    def test_frontend_rejects_an_unbound_or_different_source_snapshot(self):
        kwargs = dict(
            profile_id=self.runtime.profile_id,
            artifact_digest=self.runtime.artifact_digest,
            permutation_commitment=self.runtime.permutation_commitment,
        )
        with self.assertRaisesRegex(ValueError, "requires bound source"):
            TrustedFrontend(self.source, self.pi, **kwargs)
        with self.assertRaisesRegex(ValueError, "source differs"):
            TrustedFrontend(self.source, self.pi, expected_source_files={}, **kwargs)

    def test_import_uses_loaded_hf_added_flags_and_binds_optional_template(self):
        native = json.loads(self.hf.backend_tokenizer.to_str())
        self.assertEqual(self.reference.tokenizer, native)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = json.loads((self.source / "scheme31-source.json").read_text())
            for name in manifest["files_sha256"]:
                (root / name).symlink_to((self.source / name).resolve())
            template = b"{{ messages[0].content }}"
            (root / "chat_template.jinja").write_bytes(template)
            manifest["files_sha256"]["chat_template.jinja"] = hashlib.sha256(
                template
            ).hexdigest()
            (root / "scheme31-source.json").write_text(json.dumps(manifest))
            self.assertEqual(load_reference(root).tokenizer, native)

    def test_auxiliary_eos_override_keeps_generation_eos_independent(self):
        from transformers import AutoTokenizer

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = json.loads((self.source / "scheme31-source.json").read_text())
            for name in spec["files_sha256"]:
                (root / name).symlink_to((self.source / name).resolve())
            override = root / "special_tokens_map.json"
            override.write_text(
                json.dumps({"eos_token": "<｜▁pad▁｜>"}, ensure_ascii=False)
            )
            spec["files_sha256"][override.name] = hashlib.sha256(
                override.read_bytes()
            ).hexdigest()
            (root / "scheme31-source.json").write_text(json.dumps(spec))
            native = AutoTokenizer.from_pretrained(root, local_files_only=True)
            actual = load_reference(root)
            self.assertEqual(native.eos_token_id, 2)
            self.assertEqual(actual.control_ids["tokenizer_eos"], [2])
            self.assertEqual(actual.control_ids["generation_eos"], [1])

    def test_versioned_tokenizer_cannot_bypass_direct_file_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = json.loads((self.source / "scheme31-source.json").read_text())
            for name in spec["files_sha256"]:
                (root / name).symlink_to((self.source / name).resolve())
            config = json.loads((self.source / "tokenizer_config.json").read_text())
            config["fast_tokenizer_files"] = ["variant/tokenizer.5.0.json"]
            path = root / "tokenizer_config.json"
            path.unlink()
            path.write_text(json.dumps(config))
            spec["files_sha256"][path.name] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            (root / "variant").mkdir()
            (root / "variant/tokenizer.5.0.json").symlink_to(
                (self.source / "tokenizer.json").resolve()
            )
            with self.assertRaisesRegex(ValueError, "bound direct source file"):
                validate_source_file_binding(root, spec["files_sha256"])

    def test_every_added_token_is_native_in_literal_and_ordinary_context(self):
        for entry in self.reference.tokenizer["added_tokens"]:
            for text in (entry["content"], "x" + entry["content"] + "中"):
                with self.subTest(
                    token_id=entry["id"], surrounded=text != entry["content"]
                ):
                    self.assert_input(text)

    def test_native_multilingual_code_and_normalization_boundaries(self):
        samples = [
            "",
            "  hello",
            "1234567890",
            "中文カタカナひらがな한국어",
            "def fn(x):\n\treturn x + 1\n",
            " a\r\n\r\n b  ",
            "cafe\u0301éKſ",
            "😀\u200d🧑",
            '[!"#$%&()*+,./:;<=>?@[]^_`{|}~]Agent',
            "<think>plan</think><｜tool▁calls▁begin｜>",
        ]
        generator = random.Random(20261120)
        alphabet = 'abcXYZ 0123中文一龥あカ한\n\r\t!#{}_\\"é\u0301Kſ😀'
        samples += [
            "".join(generator.choices(alphabet, k=generator.randrange(1, 120)))
            for _ in range(300)
        ]
        for index, text in enumerate(samples):
            with self.subTest(index=index):
                self.assert_input(text)

    def test_chat_uses_the_same_vllm_python_renderer_in_both_thinking_modes(self):
        messages = [{"role": "user", "content": "修复 foo.py 中的错误 <｜User｜>"}]
        for thinking in (False, True):
            native = self.native.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
            candidate = self.frontend.render_native_chat(
                messages, template_kwargs={"enable_thinking": thinking}
            )
            self.assertEqual(candidate, native)
            self.assert_input(native)

    def test_native_tools_rendering_keeps_template_control_ids(self):
        messages = [{"role": "user", "content": "读文件"}]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ]
        native = self.native.apply_chat_template(
            messages, tools=tools, tokenize=False, enable_thinking=False
        )
        candidate = self.frontend.render_native_chat(
            messages, tools=tools, template_kwargs={"enable_thinking": False}
        )
        self.assertEqual(candidate, native)
        self.assert_input(native)


if __name__ == "__main__":
    unittest.main()
