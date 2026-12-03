"""Route by the bound algorithm even when a fast source has auxiliary ranks.

The HF cases load an actual complete-byte fast tokenizer through native vLLM.
The token-rank cases use a real v2 MixedTokenizer and mock only the separately
tested reviewed slow-loader boundary; no Kimi Guidance bridge is substituted.
"""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_scheme31_prepare_startup as fixtures
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from mixed_tokenizer.bytelevel import BYTE_TO_CARRIER
from mixed_tokenizer.codec import digest_json
from mixed_tokenizer.deployment import file_digest
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_backend_artifacts import native_guidance_available
from mixed_tokenizer.scheme31_backend_router import TrustedBackendRouter
from mixed_tokenizer.scheme31_native_session import _validate_native_tokenizer


class SourceAlgorithmRoutingTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.StartupPreparationTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.source = fixture.source
        backend = Tokenizer(
            models.BPE({c: i for i, c in enumerate(BYTE_TO_CARRIER)}, [])
        )
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        self.native = PreTrainedTokenizerFast(
            tokenizer_object=backend, eos_token="<eos>"
        )
        self.native.save_pretrained(self.source)
        (self.source / "config.json").write_text(
            '{"model_type":"llama","vocab_size":257}\n'
        )
        # This file is allowed native auxiliary data, not the selected loader.
        (self.source / "tiktoken.model").write_bytes(b"unused auxiliary rank file\n")
        self.payload = copy.deepcopy(fixture.artifact["payload"])
        self.payload["source"]["files_sha256"] = {
            p.name: file_digest(p) for p in self.source.iterdir() if p.is_file()
        }
        self.model = SimpleNamespace(
            tokenizer_mode="hf",
            trust_remote_code=False,
            runner_type="generate",
            tokenizer_revision=None,
        )
        self.online = SimpleNamespace(
            renderer=SimpleNamespace(get_tokenizer=lambda: self.native),
            model_config=self.model,
        )

    def runtime(self, token_rank=False):
        payload = copy.deepcopy(self.payload)
        if token_rank:
            payload.update(
                format="mixed-byte-bpe-v2",
                bpe_options={"rank_kind": "token_rank", "ignore_merges": True},
            )
        return MixedTokenizer({"payload": payload, "sha256": digest_json(payload)})

    def router(self, runtime):
        router = TrustedBackendRouter.__new__(TrustedBackendRouter)
        router.runtime = runtime
        router._source_dir = self.source
        router._native_tokenizer = None
        router._native_tokenizer_options = {
            "tokenizer_mode": "hf",
            "trust_remote_code": False,
            "revision": None,
        }
        return router

    def test_fast_auxiliary_rank_file_keeps_native_guidance_eligibility(self):
        from vllm.v1.structured_output.backend_guidance import GuidanceBackend

        self.assertTrue(GuidanceBackend.is_tokenizer_supported(self.native))
        with patch(
            "mixed_tokenizer.scheme31_tiktoken_source.load_bound_native_tokenizer",
            side_effect=AssertionError("wrong slow path"),
        ):
            self.assertTrue(native_guidance_available(self.source, self.runtime()))

    def test_fast_auxiliary_rank_file_keeps_router_native_factory(self):
        router = self.router(self.runtime())
        with patch(
            "mixed_tokenizer.scheme31_tiktoken_source.load_bound_native_tokenizer",
            side_effect=AssertionError("wrong slow path"),
        ):
            loaded = router._tokenizer()
            self.assertEqual(
                loaded.encode("  hello中", add_special_tokens=False),
                self.native.encode("  hello中", add_special_tokens=False),
            )
            self.assertIs(router._tokenizer(), loaded)

    def test_fast_auxiliary_rank_file_keeps_independent_native_session_binding(self):
        with patch(
            "mixed_tokenizer.scheme31_tiktoken_source.load_bound_native_tokenizer",
            side_effect=AssertionError("wrong slow path"),
        ):
            self.assertIs(
                _validate_native_tokenizer(self.online, self.runtime(), self.source),
                self.native,
            )

    def test_token_rank_v2_preserves_native_guidance_rejection(self):
        slow_native = object()
        with patch(
            "mixed_tokenizer.scheme31_tiktoken_source.load_bound_native_tokenizer",
            return_value=slow_native,
        ) as load:
            self.assertFalse(native_guidance_available(self.source, self.runtime(True)))
        load.assert_called_once()

    def test_token_rank_v2_preserves_bound_router_loader_and_reuse(self):
        slow_native = object()
        router = self.router(self.runtime(True))
        with (
            patch(
                "mixed_tokenizer.scheme31_tiktoken_source.load_bound_native_tokenizer",
                return_value=slow_native,
            ) as load,
            patch(
                "vllm.tokenizers.get_tokenizer",
                side_effect=AssertionError("wrong fast path"),
            ),
        ):
            self.assertIs(router._tokenizer(), slow_native)
            self.assertIs(router._tokenizer(), slow_native)
        load.assert_called_once()

    def test_token_rank_v2_preserves_session_bound_loader(self):
        self.model.trust_remote_code = True
        with (
            patch(
                "mixed_tokenizer.scheme31_tiktoken_source.load_bound_native_tokenizer",
                return_value=self.native,
            ) as load,
            patch(
                "vllm.tokenizers.get_tokenizer",
                side_effect=AssertionError("wrong fast path"),
            ),
        ):
            self.assertIs(
                _validate_native_tokenizer(
                    self.online, self.runtime(True), self.source
                ),
                self.native,
            )
        load.assert_called_once()
