"""Bounded, process-local Guidance A/B mask diagnostics; never a certificate.

The caller owns both native LLTokenizers. Token paths are original numeric IDs,
so every compared mask is in exactly the same model vocabulary. These checks
cannot establish all-prefix equivalence, including for paths they do not visit.
No artifact, database, global cache or network handoff is created here.
"""

from __future__ import annotations


def compare_guidance_masks(
    reference_tokenizer,
    mixed_tokenizer,
    original_grammar,
    mixed_grammar,
    token_paths=(),
    *,
    max_prefixes=512,
):
    """Compile both actual native matchers and inspect complete sampled masks.

    A supplied path can intentionally be illegal: both sides rejecting the
    same next ID is a matched observation, not a legal-generation success.
    Return statuses distinguish native failures from actual A/B disagreements.
    Error strings may contain original schema text and belong in trusted debug
    output only. Production forwarding must not treat PASS_SAMPLED as proof.
    """
    import llguidance

    if type(max_prefixes) is not int or max_prefixes <= 0:
        raise ValueError("positive diagnostic prefix budget required")
    paths = list(token_paths) or [[]]
    total = 0
    results = []
    for path_index, path in enumerate(paths):
        a = llguidance.LLMatcher(reference_tokenizer, original_grammar, log_level=0)
        b = llguidance.LLMatcher(mixed_tokenizer, mixed_grammar, log_level=0)
        errors = [a.get_error(), b.get_error()]
        if any(errors):
            return {
                "status": (
                    "ERROR_STATE_MISMATCH"
                    if bool(errors[0]) != bool(errors[1])
                    else "NATIVE_COMPILE_ERROR"
                ),
                "error_state_equal": bool(errors[0]) == bool(errors[1]),
                "errors": errors,
                "prefixes": total,
                "paths": results,
            }
        record = {
            "path_length": len(path),
            "accepted_tokens": 0,
            "equal_rejection": False,
        }
        for index in range(len(path) + 1):
            ma, mb = a.compute_bitmask(), b.compute_bitmask()
            total += 1
            errors = [a.get_error(), b.get_error()]
            if a.is_error() or b.is_error():
                return {
                    "status": (
                        "NATIVE_RUNTIME_ERROR"
                        if a.is_error() == b.is_error()
                        else "ERROR_STATE_MISMATCH"
                    ),
                    "error_state_equal": a.is_error() == b.is_error(),
                    "mask_equal_when_error": ma == mb,
                    "errors": errors,
                    "prefixes": total,
                    "token_prefix": list(path[:index]),
                    "paths": results,
                }
            if ma != mb:
                differences = []
                for byte_index, (av, bv) in enumerate(zip(ma, mb)):
                    bits = av ^ bv
                    for bit in range(8):
                        if bits & (1 << bit):
                            tid = byte_index * 8 + bit
                            differences.append(
                                {
                                    "token_id": tid,
                                    "native_allowed": bool(av & (1 << bit)),
                                    "mixed_allowed": bool(bv & (1 << bit)),
                                }
                            )
                            if len(differences) >= 12:
                                break
                    if len(differences) >= 12:
                        break
                return {
                    "status": "MASK_MISMATCH",
                    "prefixes": total,
                    "path_index": len(results),
                    "token_prefix": list(path[:index]),
                    "differences": differences,
                    "mask_lengths": [len(ma), len(mb)],
                    "paths": results,
                }
            if (
                a.is_stopped() != b.is_stopped()
                or a.is_accepting() != b.is_accepting()
                or a.stop_reason() != b.stop_reason()
            ):
                return {
                    "status": "STOP_MISMATCH",
                    "prefixes": total,
                    "token_prefix": list(path[:index]),
                    "paths": results,
                }
            if total >= max_prefixes and not (
                path_index == len(paths) - 1 and index == len(path)
            ):
                return {
                    "status": "PASS_SAMPLED_BUDGET",
                    "prefixes": total,
                    "token_prefix": list(path[:index]),
                    "path_index": path_index,
                    "paths": results
                    + [record | {"partial": True, "stopped": a.is_stopped()}],
                }
            if index == len(path):
                break
            tid = path[index]
            if tid < 0 or tid // 8 >= len(ma) or not ma[tid // 8] & (1 << (tid % 8)):
                record["equal_rejection"] = True
                record["rejected_token_id"] = tid
                break
            ca, cb = a.consume_token(tid), b.consume_token(tid)
            if a.is_error() or b.is_error():
                return {
                    "status": (
                        "NATIVE_RUNTIME_ERROR"
                        if a.is_error() == b.is_error()
                        else "ERROR_STATE_MISMATCH"
                    ),
                    "error_state_equal": a.is_error() == b.is_error(),
                    "consume_result_equal": ca == cb,
                    "errors": [a.get_error(), b.get_error()],
                    "prefixes": total,
                    "paths": results,
                }
            if ca != cb or a.is_error() != b.is_error():
                return {
                    "status": "CONSUME_MISMATCH",
                    "prefixes": total,
                    "token_prefix": list(path[: index + 1]),
                    "paths": results,
                }
            record["accepted_tokens"] += 1
        record["stopped"] = a.is_stopped()
        results.append(record)
    return {"status": "PASS_SAMPLED", "prefixes": total, "paths": results}


class GuidanceDebugChecker:
    """Optional trusted diagnostic using three bounded native token walks.

    This samples at most 96 consumed tokens and compares full masks on those
    paths. It catches real mismatches but must never be called a certificate.
    Source text, original tokenizer and cache remain inside this process.
    """

    def __init__(self, runtime, source_dir, document, *, tokenization_document=None):
        from collections import OrderedDict

        import llguidance.hf
        from transformers import AutoTokenizer

        from .scheme31_guidance_runtime import build_guidance_tokenizer

        original = AutoTokenizer.from_pretrained(
            source_dir, local_files_only=True, trust_remote_code=False
        )
        self.reference = llguidance.hf.from_tokenizer(
            original, runtime.model_vocab_size
        )
        self.mixed = build_guidance_tokenizer(
            runtime, runtime.model_vocab_size, tokenization_document
        )
        self.options = {
            key: document[key]
            for key in ("disable_any_whitespace", "disable_additional_properties")
        }
        self.cache = OrderedDict()
        self.last_result = None

    def __call__(self, request_type, specification, mixed):
        import json
        import logging

        import llguidance
        from vllm.v1.structured_output.backend_guidance import (
            serialize_guidance_grammar,
        )
        from vllm.v1.structured_output.backend_types import StructuredOutputOptions

        kind = StructuredOutputOptions[request_type.upper()]
        # get_structured_output_key sends choice as JSON, not a Python list.
        native = (
            json.dumps(specification) if request_type == "choice" else specification
        )
        mixed_spec = json.dumps(mixed) if request_type == "choice" else mixed
        original_grammar = serialize_guidance_grammar(kind, native, **self.options)
        mixed_grammar = serialize_guidance_grammar(kind, mixed_spec, **self.options)
        key = (original_grammar, mixed_grammar)
        if key in self.cache:
            self.last_result = self.cache[key]
            self.cache.move_to_end(key)
            return
        paths = []
        for selector in (0, 1, 2):
            matcher = llguidance.LLMatcher(
                self.reference, original_grammar, log_level=0
            )
            path = []
            for _ in range(32):
                mask = matcher.compute_bitmask()
                if matcher.is_error() or matcher.is_stopped():
                    break
                allowed = [
                    index * 8 + bit
                    for index, value in enumerate(mask)
                    if value
                    for bit in range(8)
                    if value & (1 << bit)
                ]
                if not allowed:
                    break
                token = allowed[(len(allowed) - 1) * selector // 2]
                path.append(token)
                if not matcher.consume_token(token):
                    break
            paths.append(path)
        result = compare_guidance_masks(
            self.reference, self.mixed, original_grammar, mixed_grammar, paths
        )
        self.last_result = result
        if not result["status"].startswith("PASS_SAMPLED"):
            logging.getLogger(__name__).error(
                "Guidance A/B diagnostic failed: %s; request not forwarded",
                result["status"],
            )
            # Payload and original vocabulary must not enter service errors.
            raise ValueError(
                "Guidance A/B finite diagnostic found a disagreement or compile error"
            )
        self.cache[key] = result
        if len(self.cache) > 128:
            self.cache.popitem(last=False)
