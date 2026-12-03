"""Opt-in full-tokenizer input/output matrix, without production model weights.

MIXED_FIVE_MODEL_RUN points at the matrix directory containing */run.json.
Chat checks below exercise the tokenizer's native template API, not the whole
vLLM chat renderer/processor chain. Output uses vLLM's actual fast/slow dispatch;
in particular, the Kimi oracle must remain SlowIncrementalDetokenizer.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import unittest
from collections import Counter
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_detokenizer import _load_context, _MixedTextDetokenizer
from mixed_tokenizer.transport import (
    bytes_to_carrier,
    carrier_to_bytes,
    encode_envelope,
)


@unittest.skipUnless(
    os.environ.get("MIXED_FIVE_MODEL_RUN"), "full tokenizer fixtures are opt-in"
)
class FiveModelInputsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["MIXED_FIVE_MODEL_RUN"]).resolve()
        cls.runs = {
            json.loads(path.read_text())["name"]: json.loads(path.read_text())
            for path in sorted(cls.root.glob("*/run.json"))
        }
        if len(cls.runs) != 5:
            raise AssertionError("five complete matrix run.json fixtures are required")
        cls.contexts = {}
        cls.results = []

    @classmethod
    def tearDownClass(cls):
        report = {
            "format": "scheme31-five-model-input-output-tests-v1",
            "scope": "complete tokenizer fixtures; native tokenizer template API and preset-ID incremental output, not model forward or full vLLM chat renderer",
            "summary": dict(Counter(row["status"] for row in cls.results)),
            "cases": len(cls.results),
            "rows": cls.results,
            "model_artifacts": {
                name: {
                    "artifact_digest": ctx.runtime.artifact_digest,
                    "vocab_size": ctx.runtime.model_vocab_size,
                    "added_ids": len(ctx.runtime.added_ids),
                    "mixed_special_ids": len(ctx.runtime.special_ids),
                    "native_hf_special_ids": len(ctx.native.all_special_ids),
                    "native_tokenizer_class": type(ctx.native).__name__,
                }
                for name, ctx in cls.contexts.items()
            },
        }
        (cls.root / "tokenizer-input-output-results.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )

    @classmethod
    def context(cls, name):
        if name not in cls.contexts:
            from vllm.tokenizers import get_tokenizer

            row = cls.runs[name]
            demo = Path(row["demo"])
            runtime = MixedTokenizer.from_file(
                demo / "tokenizer-build/runtime/mixed_tokenizer.json"
            )
            pi = load_trusted_mapping(
                demo / "tokenizer-build/trusted/byte_permutation.json",
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
            )
            native = get_tokenizer(
                row["source_dir"],
                tokenizer_mode=row["tokenizer_mode"],
                trust_remote_code=row.get("trust_remote_code", False),
                local_files_only=True,
            )
            frontend = TrustedFrontend(
                Path(row["source_dir"]),
                pi,
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
                expected_source_files=runtime.source_files_sha256,
            )
            output = _load_context(
                SimpleNamespace(mixed=runtime), demo / "service/text-config.json"
            )
            cls.contexts[name] = SimpleNamespace(
                runtime=runtime,
                pi=pi,
                native=native,
                frontend=frontend,
                output=output,
                byte_ids={
                    pi.restore(raw)[0]: tid
                    for tid, raw in runtime.vocab_bytes.items()
                    if len(raw) == 1
                },
            )
        return cls.contexts[name]

    def record(self, name, case, check, **metadata):
        row = {"model": name, "case": case, **metadata}
        try:
            value = check() or {}
        except Exception as error:
            row.update(
                status="FAIL", error_type=type(error).__name__, error=str(error)[:600]
            )
            self.results.append(row)
            raise
        row.update(status="PASS", **value)
        self.results.append(row)

    def compare_input(self, ctx, text):
        expected = ctx.native.encode(text, add_special_tokens=False)
        actual = encode_envelope(
            serialize_envelope(ctx.frontend.prepare_text(text)), ctx.runtime
        )
        self.assertEqual(actual, expected)
        return {
            "input_chars": len(text),
            "token_ids": len(actual),
            "ids_sha256": hashlib.sha256(json.dumps(actual).encode()).hexdigest(),
        }

    def test_plain_unicode_and_coding_inputs(self):
        rng = random.Random(20261120)
        points = [rng.randrange(0x110000) for _ in range(256)]
        samples = [
            "Hello world! Review this code and return JSON.",
            "中文调试：变量名、路径、工具参数。日本語 한글 😀 e\u0301 é Ａ 𝒜",
            " leading\tspaces\n\ntrailing  \r\n",
            "A\x00B\x01C\x1fD",
            "def solve(xs):\n    return [x ** 2 for x in xs if x > 0]\n# 修复边界\n",
            '{"tool":"edit_file","arguments":{"path":"src/a.py","patch":"a\\nb"}}',
            "".join(chr(p) for p in points if not 0xD800 <= p <= 0xDFFF),
        ]
        for name in self.runs:
            ctx = self.context(name)
            for index, text in enumerate(samples):
                with self.subTest(model=name, sample=index):
                    self.record(
                        name,
                        "ordinary_unicode_code",
                        partial(self.compare_input, ctx, text),
                        sample=index,
                    )

    def test_real_text_configuration_and_stops_share_guard_binding(self):
        from mixed_tokenizer.scheme31_detokenizer import TEXT_CONFIG_ENV, TEXT_POLICY
        from mixed_tokenizer.service_guard import TextStopBinding

        for name in self.runs:
            ctx = self.context(name)

            def check(ctx=ctx):
                registry = SimpleNamespace(
                    profile_id=ctx.runtime.profile_id,
                    artifact_digest=ctx.runtime.artifact_digest,
                    binding={"policy": TEXT_POLICY},
                )
                with patch.dict(os.environ, {TEXT_CONFIG_ENV: str(ctx.output.path)}):
                    binding = TextStopBinding.from_environment(registry)
                self.assertEqual(binding.sigma, ctx.output.sigma)
                envelope = serialize_envelope(
                    ctx.frontend.prepare_text("stop binding 中")
                )
                binding.validate(
                    [bytes_to_carrier(ctx.pi.apply("结束".encode()))], [envelope]
                )
                metadata = json.loads(ctx.output.path.read_text())
                output = metadata.get("native_output")
                if ctx.runtime.bpe_options["rank_kind"] == "token_rank":
                    self.assertEqual(output["kind"], "slow-bytelevel")
                else:
                    self.assertIsNone(output)
                return {"native_output": "slow-bytelevel" if output else "fast-legacy"}

            with self.subTest(model=name):
                self.record(name, "real_text_stop_guard_binding", check)

    def test_every_added_token_in_native_input_groups(self):
        for name in self.runs:
            ctx = self.context(name)
            added = sorted(ctx.runtime.added_ids)
            for start in range(0, len(added), 32):
                group = added[start : start + 32]
                text = (
                    "prefix中 "
                    + "\n".join(
                        ctx.pi.restore(ctx.runtime.token_bytes(tid)).decode()
                        for tid in group
                    )
                    + " é suffix"
                )
                with self.subTest(model=name, first_added=start):
                    self.record(
                        name,
                        "all_added_input",
                        partial(self.compare_input, ctx, text),
                        added_start=start,
                        added_count=len(group),
                    )

    def test_kimi_template_preserves_literal_marker_permissions(self):
        name = "kimi-k3"
        ctx = self.context(name)
        literal = "user literal <|open|><|close|><|sep|>[EOS][BOS]"
        simple = [{"role": "user", "content": literal}]
        tool = [
            {"role": "user", "content": literal},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "inspect",
                            "arguments": {"path": "<|open|>[EOS]"},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": "tool literal <|sep|>[EOS]",
            },
            {"role": "user", "content": "summarize [BOS]"},
        ]
        for index, messages in enumerate([simple, tool]):
            for thinking in [False, True]:

                def check(messages=messages, thinking=thinking, index=index):
                    expected = ctx.native.apply_chat_template(
                        copy.deepcopy(messages),
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=thinking,
                    )
                    actual = encode_envelope(
                        serialize_envelope(
                            ctx.frontend.prepare_native_chat(
                                copy.deepcopy(messages),
                                template_kwargs={"enable_thinking": thinking},
                            )
                        ),
                        ctx.runtime,
                    )
                    self.assertEqual(actual, expected)
                    if index == 0 and not thinking:
                        self.assertEqual(
                            encode_envelope(
                                serialize_envelope(ctx.frontend.prepare_chat(simple)),
                                ctx.runtime,
                            ),
                            expected,
                        )
                    return {
                        "token_ids": len(expected),
                        "scope": "tokenizer_template_API_only",
                    }

                with self.subTest(template=index, thinking=thinking):
                    self.record(
                        name,
                        "native_template_permissions",
                        check,
                        template=index,
                        thinking=thinking,
                    )

    def test_kimi_native_long_input_chunk_boundaries(self):
        ctx = self.context("kimi-k3")
        for length in (25001, 400001):
            text = "a" * length + "[EOS]中"
            with self.subTest(length=length):
                self.record(
                    "kimi-k3",
                    "native_long_text_chunking",
                    partial(self.compare_input, ctx, text),
                    length=length,
                )

    def request(self, *, skip, spaces, stop=(), include=False, minimum=0, prompt=()):
        from vllm.sampling_params import SamplingParams
        from vllm.v1.engine import EngineCoreRequest

        return EngineCoreRequest(
            request_id="five-model-output",
            external_req_id="five-model-output",
            prompt_token_ids=list(prompt),
            mm_features=None,
            sampling_params=SamplingParams(
                temperature=0,
                max_tokens=50,
                skip_special_tokens=skip,
                spaces_between_special_tokens=spaces,
                stop=list(stop),
                include_stop_str_in_output=include,
                min_tokens=minimum,
            ),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )

    def compare_output(self, name, ids, *, width=1, **options):
        from vllm.v1.engine.detokenizer import (
            IncrementalDetokenizer,
            SlowIncrementalDetokenizer,
        )

        ctx = self.context(name)
        request = self.request(**options)
        mixed_request = copy.copy(request)
        mixed_request.sampling_params = copy.copy(request.sampling_params)
        mixed_request.sampling_params.stop = [
            bytes_to_carrier(ctx.pi.apply(text.encode()))
            for text in request.sampling_params.stop
        ]
        native = IncrementalDetokenizer.from_new_request(ctx.native, request)
        if name == "kimi-k3":
            self.assertIsInstance(native, SlowIncrementalDetokenizer)
        mixed = _MixedTextDetokenizer(ctx.output, mixed_request)
        updates = 0
        for start in range(0, len(ids), width):
            chunk = ids[start : start + width]
            a_stop, b_stop = native.update(chunk, False), mixed.update(chunk, False)
            if b_stop is not None:
                b_stop = ctx.pi.restore(carrier_to_bytes(b_stop)).decode()
            self.assertEqual(b_stop, a_stop, f"stop differs at token offset {start}")
            finished = start + width >= len(ids) or a_stop is not None
            expected = native.get_next_output_text(finished, True)
            actual = ctx.pi.restore(
                carrier_to_bytes(mixed.get_next_output_text(finished, True))
            ).decode()
            self.assertEqual(
                actual,
                expected,
                f"output delta differs at offset {start}; IDs={chunk[:8]}",
            )
            self.assertEqual(mixed.output_token_ids, native.output_token_ids)
            if finished:
                self.assertEqual(
                    ctx.pi.restore(
                        carrier_to_bytes(mixed.get_next_output_text(True, False))
                    ).decode(),
                    native.get_next_output_text(True, False),
                )
            updates += 1
            if a_stop is not None:
                break
        return {
            "updates": updates,
            "kept_ids": len(native.output_token_ids),
            "native_detokenizer": type(native).__name__,
        }

    def test_every_added_output_and_ordinary_boundaries(self):
        for name in self.runs:
            ctx = self.context(name)
            added = sorted(ctx.runtime.added_ids)
            boundary = [ctx.byte_ids[b] for b in "中é ".encode()]
            samples = [
                added + added,
                [token for tid in added for token in boundary + [tid, tid]],
            ]
            for skip in (False, True):
                for spaces in (False, True):
                    for index, ids in enumerate(samples):
                        with self.subTest(
                            model=name, skip=skip, spaces=spaces, sample=index
                        ):
                            self.record(
                                name,
                                "all_added_output",
                                partial(
                                    self.compare_output,
                                    name,
                                    ids,
                                    width=7,
                                    skip=skip,
                                    spaces=spaces,
                                ),
                                skip=skip,
                                spaces=spaces,
                                sample=index,
                                added_ids=len(added),
                            )

    def test_unicode_split_stop_and_minimum_tokens(self):
        for name in self.runs:
            ctx = self.context(name)
            added = sorted(ctx.runtime.added_ids)[:2]
            raw_cases = [
                "Aé中😀Z结束tail".encode(),
                b"x\xe4\xb8",
                bytes.fromhex("c0afeda080ff6162"),
            ]
            for skip in (False, True):
                for spaces in (False, True):
                    for index, raw in enumerate(raw_cases):
                        ids = (
                            [ctx.byte_ids[b] for b in raw[:2]]
                            + added
                            + [ctx.byte_ids[b] for b in raw[2:]]
                        )
                        for width in (1, 3):
                            with self.subTest(
                                model=name,
                                skip=skip,
                                spaces=spaces,
                                raw=index,
                                width=width,
                            ):
                                self.record(
                                    name,
                                    "unicode_output_boundary",
                                    partial(
                                        self.compare_output,
                                        name,
                                        ids,
                                        width=width,
                                        skip=skip,
                                        spaces=spaces,
                                    ),
                                    raw=index,
                                    width=width,
                                    skip=skip,
                                    spaces=spaces,
                                )

                    ids = [ctx.byte_ids[b] for b in "ab结束tail".encode()]
                    for minimum in (0, 3):
                        for include in (False, True):
                            with self.subTest(
                                model=name,
                                minimum=minimum,
                                include=include,
                                skip=skip,
                                spaces=spaces,
                            ):
                                self.record(
                                    name,
                                    "stop_min_tokens",
                                    partial(
                                        self.compare_output,
                                        name,
                                        ids,
                                        width=1,
                                        skip=skip,
                                        spaces=spaces,
                                        stop=["ab", "结束"],
                                        minimum=minimum,
                                        include=include,
                                    ),
                                    minimum=minimum,
                                    include=include,
                                    skip=skip,
                                    spaces=spaces,
                                )

    def test_stops_across_added_boundaries_preserve_selected_ids(self):
        for name in self.runs:
            ctx = self.context(name)
            added = sorted(ctx.runtime.added_ids)[:2]
            texts = [
                ctx.pi.restore(ctx.runtime.token_bytes(tid)).decode() for tid in added
            ]
            ids = [ctx.byte_ids[ord("x")]] + added + [ctx.byte_ids[b] for b in b"tail"]
            for spaces in (False, True):
                stop = texts[0] + (" " if spaces else "") + texts[1]
                for width in (1, 3):
                    for minimum in (0, 4):
                        for include in (False, True):
                            with self.subTest(
                                model=name,
                                spaces=spaces,
                                width=width,
                                minimum=minimum,
                                include=include,
                            ):
                                self.record(
                                    name,
                                    "stop_across_added",
                                    partial(
                                        self.compare_output,
                                        name,
                                        ids,
                                        width=width,
                                        skip=False,
                                        spaces=spaces,
                                        stop=[stop],
                                        minimum=minimum,
                                        include=include,
                                    ),
                                    width=width,
                                    spaces=spaces,
                                    minimum=minimum,
                                    include=include,
                                )

    def test_prompt_context_and_partial_unicode_output(self):
        for name in self.runs:
            ctx = self.context(name)
            added = sorted(ctx.runtime.added_ids)[:2]
            prompts = [added, [ctx.byte_ids[b] for b in b"prefix\xe4\xb8"]]
            ids = (
                [ctx.byte_ids[b] for b in b"\xad tail"]
                + added
                + [ctx.byte_ids[b] for b in "é中".encode()]
            )
            for prompt_index, prompt in enumerate(prompts):
                for skip in (False, True):
                    for spaces in (False, True):
                        for width in (1, 3):
                            with self.subTest(
                                model=name,
                                prompt=prompt_index,
                                skip=skip,
                                spaces=spaces,
                                width=width,
                            ):
                                self.record(
                                    name,
                                    "prompt_unicode_context",
                                    partial(
                                        self.compare_output,
                                        name,
                                        ids,
                                        width=width,
                                        skip=skip,
                                        spaces=spaces,
                                        prompt=prompt,
                                    ),
                                    prompt=prompt_index,
                                    skip=skip,
                                    spaces=spaces,
                                    width=width,
                                )


if __name__ == "__main__":
    unittest.main()
