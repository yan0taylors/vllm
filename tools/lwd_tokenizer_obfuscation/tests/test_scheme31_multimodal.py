"""Native MM tensor/field transport, fail-closed validation and engine dispatch."""

from __future__ import annotations

import copy
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch
from vllm.config.multimodal import MultiModalConfig
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalKwargsItems,
    PlaceholderRange,
)
from vllm.multimodal.registry import MultiModalRegistry

from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.scheme31_mm_processor import (
    MM_MANIFEST_ENV,
    _mm_config_digest,
    export_processor_manifest,
    factory_from_environment,
    model_config_digest,
)
from mixed_tokenizer.scheme31_multimodal import (
    _MAGIC,
    ProcessedInputBinding,
    ProcessedInputCodec,
)


class ProcessedMultimodalTests(unittest.TestCase):
    def setUp(self):
        self.binding = ProcessedInputBinding(
            "12940131-c727-44e1-8957-2c327331579f",
            "a" * 64,
            "b" * 64,
            "c" * 64,
            300000,
            512,
            1024 * 1024,
        )
        self.codec = ProcessedInputCodec(self.binding)

    @staticmethod
    def input(modality="image"):
        fields = {
            "pixels": MultiModalFieldElem(
                torch.arange(24, dtype=torch.float32).reshape(4, 6),
                MultiModalFieldConfig.flat(modality, [slice(0, 4)]).field,
            ),
            "grid": MultiModalFieldElem(
                torch.tensor([1, 2, 2]),
                MultiModalFieldConfig.batched(modality).field,
            ),
            "shared": MultiModalFieldElem(
                torch.tensor(1.5),
                MultiModalFieldConfig.shared(modality, 1).field,
            ),
        }
        return {
            "type": "multimodal",
            "prompt_token_ids": [1, 2, 3, 4],
            "mm_kwargs": MultiModalKwargsItems(
                {modality: [MultiModalKwargsItem(fields)]}
            ),
            "mm_hashes": {modality: ["0" * 64]},
            "mm_placeholders": {
                modality: [PlaceholderRange(1, 2, torch.tensor([True, False]))]
            },
        }

    def test_native_fields_tensors_masks_and_arbitrary_native_modality_roundtrip(self):
        for modality in ("image", "video", "audio", "native_future_modality"):
            with self.subTest(modality=modality):
                original = self.input(modality)
                restored = self.codec.decode(self.codec.encode(original))
                self.assertEqual(
                    restored["prompt_token_ids"], original["prompt_token_ids"]
                )
                self.assertEqual(restored["mm_hashes"], original["mm_hashes"])
                for key, elem in original["mm_kwargs"][modality][0].items():
                    actual = restored["mm_kwargs"][modality][0][key]
                    self.assertEqual(actual.field, elem.field)
                    self.assertTrue(torch.equal(actual.data, elem.data))
                self.assertTrue(
                    torch.equal(
                        restored["mm_placeholders"][modality][0].is_embed,
                        original["mm_placeholders"][modality][0].is_embed,
                    )
                )

    def test_encoder_decoder_keeps_independent_native_id_sequences(self):
        encoder = self.input("audio")
        encoder["encoder_prompt_token_ids"] = encoder["prompt_token_ids"]
        encoder["prompt_token_ids"] = [6]
        value = {
            "type": "enc_dec",
            "encoder_prompt": encoder,
            "decoder_prompt": {"type": "token", "prompt_token_ids": [6, 7]},
        }
        restored = self.codec.decode(self.codec.encode(value))
        self.assertEqual(
            restored["encoder_prompt"]["encoder_prompt_token_ids"], [1, 2, 3, 4]
        )
        self.assertEqual(restored["decoder_prompt"]["prompt_token_ids"], [6, 7])

    def test_trusted_export_removes_text_but_wire_encode_refuses_it(self):
        value = self.input()
        value["prompt"] = "private original prompt"
        with self.assertRaises(ValueError):
            self.codec.encode(value)
        payload = self.codec.export_native(value)
        self.assertNotIn(b"private original prompt", payload)
        self.assertNotIn("prompt", self.codec.decode(payload))

    def test_foreign_binding_is_rejected(self):
        other = msgspec.structs.replace(self.binding, processor_sha256="d" * 64)
        with self.assertRaisesRegex(ValueError, "another deployment"):
            ProcessedInputCodec(other).decode(self.codec.encode(self.input()))

    def test_native_disabled_modality_empty_hash_entry_is_preserved(self):
        value = self.input()
        value["mm_hashes"]["video"] = []
        restored = self.codec.decode(self.codec.encode(value))
        self.assertEqual(restored["mm_hashes"]["video"], [])
        self.assertNotIn("video", restored["mm_kwargs"])

    def test_empty_metadata_names_do_not_bypass_validation(self):
        value = self.input()
        value["mm_hashes"]["private ordinary prompt text"] = []
        with self.assertRaisesRegex(ValueError, "metadata name"):
            self.codec.encode(value)

    def test_corrupt_framing_and_buffer_sizes_are_rejected(self):
        payload = self.codec.encode(self.input())
        for invalid in (payload[:-1], payload + b"x", b"wrong" + payload, _MAGIC):
            with self.subTest(length=len(invalid)), self.assertRaises(ValueError):
                self.codec.decode(invalid)

    def test_plaintext_pickle_extension_is_rejected_even_if_environment_enabled(self):
        body = msgspec.msgpack.encode(msgspec.msgpack.Ext(1, b"not executed"))
        payload = _MAGIC + struct.pack(">IQ", 1, len(body)) + body
        with patch.dict(os.environ, {"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"}):
            with self.assertRaises(ValueError):
                self.codec.decode(payload)

    def test_ids_placeholders_counts_masks_and_cache_holes_are_rejected(self):
        mutations = [
            lambda value: value.update(prompt_token_ids=[True]),
            lambda value: value.update(prompt_token_ids=[300000]),
            lambda value: value["mm_hashes"].update(image=[]),
            lambda value: value["mm_kwargs"].update(image=[None]),
            lambda value: value["mm_placeholders"].update(
                image=[PlaceholderRange(3, 2)]
            ),
            lambda value: value["mm_placeholders"].update(
                image=[PlaceholderRange(1, 2, torch.ones(2))]
            ),
        ]
        for mutate in mutations:
            value = self.input()
            mutate(value)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                self.codec.encode(value)
        value = self.input()
        value["mm_kwargs"]["image"].append(
            copy.deepcopy(value["mm_kwargs"]["image"][0])
        )
        value["mm_hashes"]["image"].append("1" * 64)
        value["mm_placeholders"]["image"].append(PlaceholderRange(2, 1))
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.codec.encode(value)

    def test_tensor_transport_refuses_object_data(self):
        value = self.input()
        value["mm_kwargs"]["image"][0]["pixels"].data = "private media transcript"
        with self.assertRaises(ValueError):
            self.codec.encode(value)

    def test_add_request_passes_processed_native_input_without_reprocessing(self):
        recorded = []
        engine = SimpleNamespace(add_request=lambda *args: recorded.append(args))
        params = object()
        self.codec.add_request(engine, self.codec.encode(self.input()), params, "case")
        self.assertEqual(recorded[0][0], "case")
        self.assertEqual(recorded[0][1]["type"], "multimodal")
        self.assertIs(recorded[0][2], params)

    def test_native_registry_hook_is_optional_and_local_to_tokenizer(self):
        original, selected = object(), object()
        model = SimpleNamespace(_processor_factory=original)
        self.assertIs(
            MultiModalRegistry._resolve_processor_factories(
                model, SimpleNamespace(tokenizer=object())
            ),
            original,
        )
        facade = SimpleNamespace(
            create_multimodal_processor_factory=lambda ctx: selected
        )
        self.assertIs(
            MultiModalRegistry._resolve_processor_factories(
                model, SimpleNamespace(tokenizer=facade)
            ),
            selected,
        )

    def test_native_dummy_export_binding_combined_warmup_and_raw_media_rejection(self):
        mm = MultiModalConfig(limit_per_prompt={"image": 1, "video": 1})
        config = {"model_type": "unit_native_processor"}
        model = SimpleNamespace(hf_config=config, max_model_len=512)
        ctx = SimpleNamespace(model_config=model, get_mm_config=lambda: mm)
        info = SimpleNamespace(
            ctx=ctx,
            allowed_mm_limits={"image": 1, "video": 1},
            supported_mm_limits={"image": None, "video": None},
            skip_prompt_length_check=False,
            get_mm_max_tokens_per_item=lambda **kwargs: {"image": 17, "video": 23},
        )
        binding = msgspec.structs.replace(
            self.binding, model_config_sha256=model_config_digest(config)
        )
        requested = []

        def get_dummy(counts):
            requested.append(dict(counts))
            selected = list(counts)
            value = self.input(selected[0])
            if len(selected) == 2:
                value["prompt_token_ids"] += [5, 6, 7, 8]
                other = self.input(selected[1])
                value["mm_kwargs"].update(other["mm_kwargs"])
                value["mm_hashes"].update(other["mm_hashes"])
                value["mm_placeholders"][selected[1]] = [PlaceholderRange(5, 2)]
            return value

        native = SimpleNamespace(info=info, get_dummy_mm_inputs=get_dummy)
        facade = SimpleNamespace(
            mixed=SimpleNamespace(
                profile_id=binding.profile_id,
                artifact_digest=binding.artifact_sha256,
                model_vocab_size=binding.vocab_size,
            )
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = export_processor_manifest(
                native, binding, Path(temporary) / "export"
            )
            self.assertEqual(requested[-1], {"image": 1, "video": 1})
            with patch.dict(os.environ, {MM_MANIFEST_ENV: str(path)}):
                record = load_json(path)
                self.assertEqual(record["format"], "scheme31-native-mm-processor-v3")
                legacy_digest = _mm_config_digest(ctx, legacy=True)
                mm.mm_processor_cache_gb = 8
                mm.mm_processor_cache_type = "shm"
                mm.mm_shm_cache_max_object_size_mb = 256
                # Version 3 shares exact dummy bytes across resource settings.
                factory_from_environment(ctx, facade)
                legacy = record | {
                    "format": "scheme31-native-mm-processor-v2",
                    "mm_config_sha256": legacy_digest,
                }
                path.write_bytes(canonical_json(legacy))
                with self.assertRaisesRegex(ValueError, "deployment"):
                    factory_from_environment(ctx, facade)
                mm.mm_processor_cache_gb = 4
                mm.mm_processor_cache_type = "lru"
                mm.mm_shm_cache_max_object_size_mb = 128
                factory_from_environment(ctx, facade)  # Existing v2 still loads.
                path.write_bytes(canonical_json(record))
                factories = factory_from_environment(ctx, facade)
                adapted = factories.build_processor(ctx)
                self.assertEqual(
                    adapted.info.get_mm_max_tokens_per_item(
                        512, {"image": 1, "video": 1}
                    ),
                    {"image": 17, "video": 23},
                )
                dummy = adapted.get_dummy_mm_inputs({"image": 1, "video": 1})
                self.assertEqual(dummy["mm_placeholders"]["video"][0].offset, 5)
                dummy["prompt_token_ids"][0] = 99
                self.assertEqual(
                    adapted.get_dummy_mm_inputs({"image": 1, "video": 1})[
                        "prompt_token_ids"
                    ][0],
                    1,
                )
                with self.assertRaisesRegex(ValueError, "processed EngineInput"):
                    adapted.apply("private original prompt")
                with self.assertRaisesRegex(ValueError, "exported native dummy"):
                    adapted.get_dummy_mm_inputs({"image": 2})
                mm.enable_mm_embeds = True
                with self.assertRaisesRegex(ValueError, "deployment"):
                    factory_from_environment(ctx, facade)
                mm.enable_mm_embeds = False
                (path.parent / "dummy-0.bin").write_bytes(b"damaged")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    factories.build_processor(ctx)


if __name__ == "__main__":
    unittest.main()
