"""Native speculative grammar operations with real A/B compilation.

The vocabulary and logits are small deterministic fixtures. Manager, Matcher,
mask application and rejection sampling are real native implementations; these
tests do not claim that an MTP network or a model runner was executed.
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import xgrammar as xgr
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus
from vllm.v1.sample.logits_processor import BatchUpdate, LogitsProcessors
from vllm.v1.sample.logits_processor.builtin import MinTokensLogitsProcessor
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.sample.sampler import Sampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend, XgrammarGrammar
from vllm.v1.structured_output.request import get_structured_output_key
from vllm.v1.structured_output.utils import apply_grammar_bitmask

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_certificate import build_raw_tokenizer_info
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY, groups_for_policy
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar
from mixed_tokenizer.scheme31_runtime import Scheme31Registry, Scheme31Runtime
from mixed_tokenizer.scheme31_speculative import (
    ALLOW_SPECULATIVE_ENV,
    validate_speculative_activation,
)


def manager_config(k):
    """Only load-free config fields consumed by the real native manager/backend."""
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            distributed_executor_backend="external_launcher"
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        model_config=SimpleNamespace(
            skip_tokenizer_init=True,
            is_diffusion=False,
            hf_config=SimpleNamespace(model_type="qwen3_5"),
        ),
        structured_outputs_config=SimpleNamespace(
            enable_in_reasoning=False,
            disable_any_whitespace=False,
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=k),
        num_speculative_tokens=k,
    )


def greedy_metadata():
    return SamplingMetadata(
        temperature=None,
        all_greedy=True,
        all_random=False,
        top_p=None,
        top_k=None,
        generators={},
        max_num_logprobs=None,
        no_penalties=True,
        prompt_token_ids=None,
        frequency_penalties=torch.empty(0),
        presence_penalties=torch.empty(0),
        repetition_penalties=torch.empty(0),
        output_token_ids=[],
        spec_token_ids=[],
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
        logitsprocs=LogitsProcessors(),
    )


class SpeculativeActivationTests(unittest.TestCase):
    def test_default_rejects_nonzero_k_and_explicit_opt_in_preserves_zero(self):
        with patch.dict(os.environ, {}, clear=True):
            validate_speculative_activation(0)
            with self.assertRaisesRegex(ValueError, "opt-in"):
                validate_speculative_activation(3)
        for flag in ("0", "1"):
            with patch.dict(os.environ, {ALLOW_SPECULATIVE_ENV: flag}):
                validate_speculative_activation(0)
                if flag == "1":
                    validate_speculative_activation(3)

    def test_malformed_count_and_environment_never_silently_enable(self):
        for count in (True, False, -1, 1.0, "3", None):
            with self.subTest(count=count), self.assertRaises(ValueError):
                validate_speculative_activation(count)
        for flag in ("", "true", "yes", " 1", "2"):
            with patch.dict(os.environ, {ALLOW_SPECULATIVE_ENV: flag}):
                for count in (0, 3):
                    with (
                        self.subTest(flag=flag, count=count),
                        self.assertRaises(ValueError),
                    ):
                        validate_speculative_activation(count)


class NativeSpeculativeGrammarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vllm.platforms import current_platform

        # A real Worker does this once on startup. Register native CPU kernels
        # once for these segmented tests, without replacing the sampler.
        current_platform.register_triton_kernel_overrides()
        table = bytearray(range(256))
        for group in groups_for_policy(EXTENDED_POLICY):
            for left, right in zip(group, group[1:] + group[:1], strict=True):
                table[left] = right
        cls.permutation = BytePermutation(bytes(table))
        words = {i: bytes([i]) for i in range(256)} | {256: b"<eos>"}
        cls.mixed = SimpleNamespace(
            profile_id="afab13e1-38ca-44e8-b627-3ad3cd9ea135",
            artifact_digest="a" * 64,
            model_vocab_size=257,
            vocab_bytes={i: cls.permutation.apply(w) for i, w in words.items()},
            control_ids={"tokenizer_eos": [256], "generation_eos": [256]},
        )
        cls.mixed.permutation_commitment = cls.permutation.commitment(
            cls.mixed.profile_id
        )
        cls.registrar = ConstraintRegistrar(
            cls.mixed,
            cls.permutation,
            build_raw_tokenizer_info(words, vocab_size=257, stop_token_ids=[256]),
            policy=EXTENDED_POLICY,
        )

    def pair(self, kind, schema, k=3, extra_stops=()):
        admitted = self.registrar.register(kind, schema, stop_token_ids=extra_stops)
        effective_stops = admitted.registry_entry["stop_token_ids"]
        runtime = Scheme31Runtime(
            self.mixed,
            257,
            disable_any_whitespace=False,
            num_speculative_tokens=k,
            registry=Scheme31Registry(self.registrar.registry()),
        )
        # This tiny facade invokes the same existing backend hook as the real
        # deployment tokenizer; it supplies actual RAW TI and owned compilers.
        tokenizer = SimpleNamespace(init_xgrammar_backend=lambda *a, **kw: runtime)
        config = manager_config(k)
        backend = XgrammarBackend(config, tokenizer, 257)
        key = get_structured_output_key(
            StructuredOutputsParams(**admitted.mixed_request)
        )
        right = backend.compile_grammar(*key, set(effective_stops))
        left = XgrammarGrammar(
            matcher=xgr.GrammarMatcher(
                admitted.reference_compiled, override_stop_tokens=effective_stops
            ),
            vocab_size=257,
            ctx=admitted.reference_compiled,
        )
        pairs = []
        for name, grammar in (("reference", left), ("mixed", right)):
            manager = StructuredOutputManager(config)
            manager.backend = backend  # Allocation only; each request owns its matcher.
            request = Request(
                request_id=name,
                prompt_token_ids=[],
                sampling_params=SamplingParams(
                    structured_outputs=StructuredOutputsParams(regex="fixture"),
                    stop_token_ids=list(extra_stops),
                ),
                pooling_params=None,
            )
            request.structured_output_request.grammar = grammar
            request.sampling_params.update_from_generation_config({}, 256)
            pairs.append((manager, request))
        return pairs, backend, admitted

    @staticmethod
    def masks(manager, request, drafts=()):
        return manager.grammar_bitmask(
            {request.request_id: request},
            [request.request_id],
            {request.request_id: list(drafts)},
        ).copy()

    def test_validate_mask_rollback_and_commit_for_invalid_padding_and_eos(self):
        with patch.dict(os.environ, {ALLOW_SPECULATIVE_ENV: "1"}):
            for drafts in (
                [103, 105, 107],
                [103, 122, 107],
                [122, 103],
                [103, -1, 107],
            ):
                with self.subTest(drafts=drafts):
                    pairs, _, _ = self.pair("regex", "gik")
                    before = [self.masks(*pair) for pair in pairs]
                    valid = [m.validate_tokens(r, list(drafts)) for m, r in pairs]
                    self.assertEqual(*valid)
                    padded = valid[0] + [-1] * (len(drafts) - len(valid[0]))
                    masks = [self.masks(*pair, padded) for pair in pairs]
                    np.testing.assert_array_equal(*masks)
                    self.assertEqual(masks[0].shape[0], len(drafts) + 1)
                    for index, (manager, request) in enumerate(pairs):
                        np.testing.assert_array_equal(
                            before[index], self.masks(manager, request)
                        )
                        self.assertEqual(
                            request.structured_output_request.grammar.num_processed_tokens,
                            0,
                        )
                        request.append_output_token_ids(valid[index])
                        self.assertTrue(manager.accept_tokens(request, valid[index]))
                    np.testing.assert_array_equal(
                        *(self.masks(*pair) for pair in pairs)
                    )
            pairs, _, _ = self.pair("regex", "g", k=3)
            valid = [m.validate_tokens(r, [103, 256, 105]) for m, r in pairs]
            self.assertEqual(valid, [[103, 256], [103, 256]])
            for manager, request in pairs:
                self.assertFalse(
                    request.structured_output_request.grammar.is_terminated()
                )
                request.append_output_token_ids(valid[0])
                self.assertTrue(manager.accept_tokens(request, valid[0]))
                self.assertTrue(
                    request.structured_output_request.grammar.is_terminated()
                )

    def test_multirule_recursive_and_partial_utf8_drafts_restore_same_mask(self):
        cases = [
            ("grammar", 'root ::= "g" | "(" root ")"', b"((g))"),
            ("json", {"type": "string", "enum": ["新增", "修复"]}, '"新增"'.encode()),
            ("grammar", 'root ::= label ";"\nlabel[max_chars=3] ::= [a-z]*', b"gik;"),
        ]
        with patch.dict(os.environ, {ALLOW_SPECULATIVE_ENV: "1"}):
            for kind, schema, data in cases:
                with self.subTest(kind=kind, schema=schema):
                    pairs, _, admitted = self.pair(kind, schema)
                    self.assertFalse(
                        admitted.registry_entry["certificate"]["runtime_proof"]
                    )
                    for offset in range(0, len(data), 3):
                        drafts = list(data[offset : offset + 3])
                        before = [self.masks(*pair) for pair in pairs]
                        valids = [m.validate_tokens(r, drafts) for m, r in pairs]
                        self.assertEqual(valids, [drafts, drafts])
                        np.testing.assert_array_equal(
                            *(self.masks(*pair, drafts) for pair in pairs)
                        )
                        for i, (manager, request) in enumerate(pairs):
                            np.testing.assert_array_equal(
                                before[i], self.masks(manager, request)
                            )
                            request.append_output_token_ids(drafts)
                            self.assertTrue(manager.accept_tokens(request, drafts))
                    self.assertTrue(
                        all(
                            r.structured_output_request.grammar.matcher.is_completed()
                            for _, r in pairs
                        )
                    )

    def test_ctx_reuse_never_reuses_speculative_matcher_state(self):
        with patch.dict(os.environ, {ALLOW_SPECULATIVE_ENV: "1"}):
            pairs, backend, admitted = self.pair("regex", "gik")
            key = get_structured_output_key(
                StructuredOutputsParams(**admitted.mixed_request)
            )
            other = backend.compile_grammar(*key, {256})
            first = pairs[1][1].structured_output_request.grammar
            self.assertTrue(first.ctx._handle.same_as(other.ctx._handle))
            self.assertIsNot(first.matcher, other.matcher)
            first.accept_tokens("mixed", [103])
            self.assertEqual(other.num_processed_tokens, 0)
            self.assertEqual(other.validate_tokens([103, 105, 107]), [103, 105, 107])

    def test_real_cpu_mask_application_and_rejection_sampler(self):
        with patch.dict(os.environ, {ALLOW_SPECULATIVE_ENV: "1"}):
            pairs, _, _ = self.pair("regex", "[gik]{3}")
            drafts = [103, 105, 107]
            masks = [self.masks(*pair, drafts) for pair in pairs]
            np.testing.assert_array_equal(*masks)
            # Same target logits on both paths. The forbidden z logit is highest
            # before native masking. One target position differs from the draft,
            # so the real rejection sampler must keep g and replace i with k.
            outputs = []
            for (manager, request), mask in zip(pairs, masks, strict=True):
                logits = torch.full((4, 257), -100.0)
                logits[:, 122] = 100.0
                for i, token in enumerate([103, 107, 107, 256]):
                    logits[i, token] = 50.0
                scheduled = SimpleNamespace(
                    scheduled_spec_decode_tokens={request.request_id: drafts}
                )
                grammar_output = SimpleNamespace(
                    grammar_bitmask=mask,
                    structured_output_request_ids=[request.request_id],
                )
                apply_grammar_bitmask(
                    scheduled,
                    grammar_output,
                    SimpleNamespace(req_ids=[request.request_id]),
                    logits,
                )
                self.assertTrue(torch.isneginf(logits[:, 122]).all())
                meta = SpecDecodeMetadata.make_dummy(
                    [drafts], device=torch.device("cpu")
                )
                meta.target_logits_indices = torch.tensor([0, 1, 2], dtype=torch.int32)
                meta.bonus_logits_indices = torch.tensor([3], dtype=torch.int32)
                result = RejectionSampler(Sampler())(
                    meta, None, logits, greedy_metadata()
                )
                outputs.append(result.sampled_token_ids.tolist())
            self.assertEqual(*outputs)
            self.assertEqual(outputs[0], [[103, 107, -1, -1]])

    def test_scheduler_clips_48_plus_4_to_50_before_committing_matcher(self):
        with patch.dict(os.environ, {ALLOW_SPECULATIVE_ENV: "1"}):
            pairs, _, _ = self.pair("regex", "g{60}")
            for manager, request in pairs:
                request.max_tokens = request.sampling_params.max_tokens = 50
                request.append_output_token_ids([103] * 48)
                self.assertTrue(manager.accept_tokens(request, [103] * 48))
            initial = [self.masks(*pair) for pair in pairs]
            # Repeated speculative peeks must not add to the committed length.
            for _ in range(2):
                np.testing.assert_array_equal(
                    *(self.masks(*pair, [103] * 3) for pair in pairs)
                )
                for i, pair in enumerate(pairs):
                    np.testing.assert_array_equal(initial[i], self.masks(*pair))
            for manager, request in pairs:
                batch = [103] * 4
                clipped, stopped = Scheduler._update_request_with_output(
                    SimpleNamespace(max_model_len=512), request, batch
                )
                self.assertTrue(stopped)
                self.assertEqual(clipped, [103] * 2)
                self.assertEqual(request.num_output_tokens, 50)
                self.assertEqual(request.status, RequestStatus.FINISHED_LENGTH_CAPPED)
                self.assertTrue(manager.accept_tokens(request, clipped))
                grammar = request.structured_output_request.grammar
                self.assertEqual(grammar.num_processed_tokens, 50)
                self.assertFalse(grammar.matcher.is_completed())
                expected = xgr.GrammarMatcher(grammar.ctx, override_stop_tokens=[256])
                self.assertTrue(all(expected.accept_token(103) for _ in range(50)))
                mask = xgr.allocate_token_bitmask(1, 257)
                expected.fill_next_token_bitmask(mask)
                np.testing.assert_array_equal(
                    self.masks(manager, request), mask.numpy()
                )

    def test_scheduler_eos_and_numeric_stop_mid_batch_discard_uncommitted_tail(self):
        with patch.dict(os.environ, {ALLOW_SPECULATIVE_ENV: "1"}):
            for stop in (256, 107):
                with self.subTest(stop=stop):
                    pairs, _, _ = self.pair(
                        "regex", "g+", extra_stops=() if stop == 256 else (stop,)
                    )
                    for manager, request in pairs:
                        request.append_output_token_ids([103] * 2)
                        self.assertTrue(manager.accept_tokens(request, [103] * 2))
                        before = self.masks(manager, request)
                        for _ in range(2):
                            self.assertEqual(
                                manager.validate_tokens(request, [103, stop, 103]),
                                [103, stop],
                            )
                            np.testing.assert_array_equal(
                                before, self.masks(manager, request)
                            )
                        clipped, stopped = Scheduler._update_request_with_output(
                            SimpleNamespace(max_model_len=512),
                            request,
                            [103, stop, 103, 103],
                        )
                        self.assertTrue(stopped)
                        self.assertEqual(clipped, [103, stop])
                        self.assertEqual(request.num_output_tokens, 4)
                        self.assertEqual(request.status, RequestStatus.FINISHED_STOPPED)
                        if stop != 256:
                            self.assertEqual(request.stop_reason, stop)
                        self.assertTrue(manager.accept_tokens(request, clipped))
                        self.assertEqual(
                            request.structured_output_request.grammar.num_processed_tokens,
                            4,
                        )
                        self.assertTrue(
                            request.structured_output_request.grammar.is_terminated()
                        )

    def min_tokens_sample(self, manager, request, drafts, min_tokens):
        """Real mask→native min-token processor→native rejection sampler."""
        request.sampling_params.min_tokens = min_tokens
        processor = MinTokensLogitsProcessor(
            manager_config(len(drafts)), torch.device("cpu"), False
        )
        processor.update_state(
            BatchUpdate(
                batch_size=1,
                removed=[],
                moved=[],
                added=[
                    (0, request.sampling_params, [], list(request.output_token_ids))
                ],
            )
        )
        mask = self.masks(manager, request, drafts)
        logits = torch.zeros((len(drafts) + 1, 257))
        logits[:, 256] = 10.0
        apply_grammar_bitmask(
            SimpleNamespace(scheduled_spec_decode_tokens={request.request_id: drafts}),
            SimpleNamespace(
                grammar_bitmask=mask, structured_output_request_ids=[request.request_id]
            ),
            SimpleNamespace(req_ids=[request.request_id]),
            logits,
        )
        processed = processor.apply_with_spec_decode(logits[:-1].clone(), [len(drafts)])
        metadata = SpecDecodeMetadata.make_dummy([drafts], device=torch.device("cpu"))
        metadata.target_logits_indices = torch.arange(len(drafts), dtype=torch.int32)
        metadata.bonus_logits_indices = torch.tensor([len(drafts)], dtype=torch.int32)
        sampling = greedy_metadata()
        sampling.logitsprocs = LogitsProcessors([processor])
        result = RejectionSampler(Sampler())(metadata, None, logits, sampling)
        return processed, result.sampled_token_ids.tolist()

    def test_min_tokens_masks_speculative_stop_only_until_threshold(self):
        with patch.dict(os.environ, {ALLOW_SPECULATIVE_ENV: "1"}):
            pairs, _, _ = self.pair("regex", "g+", k=4)
            outputs = []
            for manager, request in pairs:
                request.append_output_token_ids([103, 103])
                self.assertTrue(manager.accept_tokens(request, [103, 103]))
                logits, ids = self.min_tokens_sample(manager, request, [103] * 4, 5)
                self.assertTrue(torch.isneginf(logits[:3, 256]).all())
                self.assertTrue(torch.isfinite(logits[3, 256]))
                outputs.append(ids)
            self.assertEqual(*outputs)
            self.assertEqual(outputs[0], [[103, 103, 103, 256, -1]])

    def test_completed_grammar_restores_only_stop_before_min_tokens(self):
        with patch.dict(os.environ, {ALLOW_SPECULATIVE_ENV: "1"}):
            pairs, _, _ = self.pair("regex", "g", k=1)
            for manager, request in pairs:
                _, ids = self.min_tokens_sample(manager, request, [103], 5)
                # The bonus row has only EOS. Native min_tokens restores it
                # rather than producing an all-negative-infinity distribution.
                self.assertEqual(ids, [[103, 256]])
                clipped, stopped = Scheduler._update_request_with_output(
                    SimpleNamespace(max_model_len=512), request, ids[0]
                )
                self.assertTrue(stopped)
                self.assertEqual(request.num_output_tokens, 2)
                self.assertLess(
                    request.num_output_tokens, request.sampling_params.min_tokens
                )
                self.assertEqual(request.status, RequestStatus.FINISHED_STOPPED)
                self.assertTrue(manager.accept_tokens(request, clipped))
                self.assertTrue(
                    request.structured_output_request.grammar.is_terminated()
                )


if __name__ == "__main__":
    unittest.main()
