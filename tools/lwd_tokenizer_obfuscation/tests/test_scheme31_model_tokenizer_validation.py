"""Contract tests for the multi-model full-vocabulary HTTP validation harness."""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import validate_scheme31_model_tokenizer as validation


class VocabularyAuditTests(unittest.TestCase):
    def setUp(self):
        self.reference = SimpleNamespace(
            vocab={0: b"a", 1: b"b"},
            tokenizer={"added_tokens": [{"id": 2, "content": "<end>"}]},
            vocab_size=4,
        )
        self.mapping = SimpleNamespace(apply=lambda value: value.replace(b"a", b"g"))
        self.runtime = SimpleNamespace(
            vocab_bytes={0: b"g", 1: b"b", 2: b"<end>"}, model_vocab_size=4
        )
        self.native = {"a": 0, "b": 1, "<end>": 2}

    def audit(self):
        return validation.vocabulary_audit(
            self.reference, self.runtime, self.mapping, self.native
        )

    def test_all_real_tokens_checked_and_padding_kept(self):
        result = self.audit()
        self.assertEqual(result["all_real_ids_compared"], 3)
        self.assertEqual(result["all_real_token_bytes_compared"], 3)
        self.assertEqual(result["model_vocab_size"], 4)
        self.assertEqual(result["padded_slots"], 1)
        self.assertFalse(result["vocabulary_reduced"])

    def test_missing_source_id_is_not_hidden_by_matching_width(self):
        del self.runtime.vocab_bytes[1]
        with self.assertRaisesRegex(AssertionError, "complete tokenizer ID sets"):
            self.audit()

    def test_native_tokenizer_id_set_is_also_checked(self):
        self.native["b"] = 3
        with self.assertRaisesRegex(AssertionError, "complete tokenizer ID sets"):
            self.audit()

    def test_unchanged_ids_do_not_hide_wrong_mixed_bytes(self):
        self.runtime.vocab_bytes[0] = b"a"
        with self.assertRaisesRegex(AssertionError, "per-ID mixed bytes"):
            self.audit()

    def test_model_width_cannot_be_reduced_to_real_count(self):
        self.runtime.model_vocab_size = 3
        with self.assertRaisesRegex(AssertionError, "model width"):
            self.audit()


class RequestAndEvidenceTests(unittest.TestCase):
    def test_both_backends_receive_common_agent_cases(self):
        for backend in validation.BACKENDS:
            cases = validation.request_cases(backend, "<official-control>")
            names = {row["name"] for row in cases}
            self.assertTrue(
                {
                    "choice",
                    "agent_json",
                    "regex_code_indent",
                    "regex_chinese",
                    "stop_string",
                    "constraint_cache_hit",
                }
                <= names
            )
            self.assertIn("plain_literal_model_special_token", names)
            first_constraint = next(
                i for i, row in enumerate(cases) if row.get("constraint")
            )
            self.assertTrue(
                all("constraint" not in row for row in cases[:first_constraint])
            )
            self.assertTrue(
                all("constraint" in row for row in cases[first_constraint:])
            )

    def test_backend_specific_grammar_syntax_is_not_interchanged(self):
        xgrammar = {row["name"]: row for row in validation.request_cases("xgrammar")}
        guidance = {row["name"]: row for row in validation.request_cases("guidance")}
        self.assertIn("root ::=", xgrammar["ebnf"]["constraint"]["grammar"])
        self.assertIn("start:", guidance["lark"]["constraint"]["grammar"])
        self.assertNotIn("ebnf", guidance)
        self.assertNotIn("numeric_multipleof", xgrammar)

    def test_success_requires_ids_prompt_text_and_termination(self):
        result = {"ids": [4], "prompt_ids": [1], "finish_reason": "stop", "text": "ok"}
        native = {"status": "GENERATED", "result": result}
        mixed = {"status": "GENERATED", "result": {}}
        restored = result | {"restored_text": "ok"}
        with patch.object(validation.startup, "restore", return_value=restored):
            self.assertEqual(
                validation.compare_results(native, mixed, None)["status"], "PASS"
            )
        for field, value in (
            ("ids", [5]),
            ("prompt_ids", [2]),
            ("finish_reason", "length"),
            ("restored_text", "bad"),
        ):
            with (
                self.subTest(field=field),
                patch.object(
                    validation.startup,
                    "restore",
                    return_value=restored | {field: value},
                ),
            ):
                self.assertEqual(
                    validation.compare_results(native, mixed, None)["status"],
                    "MISMATCH",
                )

    def test_equal_rejections_are_not_reported_as_generation_passes(self):
        rejected = {
            "status": "HTTP_ERROR",
            "http_status": 400,
            "error": "native rejection",
        }
        result = validation.compare_results(rejected, rejected, None)
        self.assertEqual(result["status"], "BOTH_HTTP_REJECTED")
        self.assertFalse(result["generation_equality_verified"])

    def test_missing_prompt_ids_on_both_sides_is_not_a_pass(self):
        result = {"ids": [4], "prompt_ids": None, "finish_reason": "stop", "text": "ok"}
        response = {"status": "GENERATED", "result": result}
        with patch.object(
            validation.startup, "restore", return_value=result | {"restored_text": "ok"}
        ):
            compared = validation.compare_results(response, response, None)
        self.assertEqual(compared["status"], "MISMATCH")
        self.assertFalse(compared["checks"]["id_fields_present"])

    def test_trusted_errors_remain_distinct_from_native_http_errors(self):
        with patch.object(
            validation, "execute", side_effect=ValueError("rewrite failed")
        ):
            result = validation.safe_execute("http://test", {"prompt": "p"})
        self.assertEqual(result["status"], "CLIENT_OR_PROTOCOL_ERROR")
        self.assertEqual(result["error_type"], "ValueError")

    def test_verify_only_uses_prepared_plan_paths(self):
        args = validation.parse_args(["--phase", "verify", "--output", "/tmp/evidence"])
        self.assertIsNone(args.source_dir)
        self.assertEqual(args.phase, "verify")

    def test_prepare_requires_real_asset_inputs(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            validation.parse_args(["--phase", "prepare", "--output", "/tmp/evidence"])

    def test_native_mode_is_not_guessed_from_tiny_architecture(self):
        arguments = validation.service_arguments(
            Path("/model"), Path("/tokenizer"), "deepseek_v4"
        )
        self.assertEqual(
            arguments[arguments.index("--tokenizer-mode") + 1], "deepseek_v4"
        )


if __name__ == "__main__":
    unittest.main()
