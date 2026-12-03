"""Capability and carrier failures that could otherwise silently change IDs."""

import asyncio
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mixed_tokenizer.service import service_environment
from mixed_tokenizer.service_guard import validate_completion_request
from mixed_tokenizer.transport import bytes_to_carrier, carrier_to_bytes


class ServiceBoundaryTests(unittest.TestCase):
    def test_dynamic_config_and_legacy_registry_cannot_be_combined(self):
        with self.assertRaisesRegex(ValueError, "choose one"):
            service_environment(
                scheme31_config=Path("dynamic.json"),
                scheme31_registry=Path("legacy.json"),
            )

    def test_completion_gate_rejects_unadapted_paths_and_raw_id_bypass(self):
        valid = {"model": "mixed-tiny", "prompt": "mixed-input-v1:{}"}
        validate_completion_request(valid)
        for changes in (
            {"prompt": [1, 2]},
            {"prompt": "plaintext"},
            {"prompt": []},
            {"stop": "text"},
            {"echo": True},
            {"logprobs": 1},
            {"structured_outputs": {"json": {}}},
            {"bad_words": ["word"]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_completion_request(valid | changes)

    def test_edge_guard_allows_chat_and_passes_body_through_uninspected(self):
        from mixed_tokenizer.service_guard import MixedRequestGuard

        environment = {
            "MIXED_TOKENIZER_STARTUP_MANIFEST": "manifest.json",
            "MIXED_TOKENIZER_TRUSTED_ROOT": "root",
            "MIXED_TOKENIZER_SOURCE_DIR": "source",
        }
        seen = []

        async def call_next(request):
            seen.append(request.url.path)
            return "sentinel"

        with (
            patch.dict(os.environ, environment, clear=True),
            patch(
                "mixed_tokenizer.service_guard.registry_from_environment",
                return_value=None,
            ),
            patch(
                "mixed_tokenizer.service_guard.TextStopBinding.from_environment",
                return_value=None,
            ),
        ):
            guard = MixedRequestGuard(None)
            self.assertEqual(guard._edge_paths, {"/v1/chat/completions"})
            chat = SimpleNamespace(
                method="POST", url=SimpleNamespace(path="/v1/chat/completions")
            )
            self.assertEqual(asyncio.run(guard.dispatch(chat, call_next)), "sentinel")
            self.assertEqual(seen, ["/v1/chat/completions"])
            rejected = SimpleNamespace(
                method="POST", url=SimpleNamespace(path="/v1/models")
            )
            response = asyncio.run(guard.dispatch(rejected, call_next))
            self.assertEqual(response.status_code, 400)

    def test_non_edge_guard_keeps_the_envelope_only_path_set(self):
        from mixed_tokenizer.service_guard import MixedRequestGuard

        async def call_next(request):
            return "sentinel"

        with (
            patch.dict(os.environ, {}, clear=True),
            patch(
                "mixed_tokenizer.service_guard.registry_from_environment",
                return_value=None,
            ),
            patch(
                "mixed_tokenizer.service_guard.TextStopBinding.from_environment",
                return_value=None,
            ),
        ):
            guard = MixedRequestGuard(None)
            self.assertEqual(guard._edge_paths, set())
            chat = SimpleNamespace(
                method="POST", url=SimpleNamespace(path="/v1/chat/completions")
            )
            response = asyncio.run(guard.dispatch(chat, call_next))
            self.assertEqual(response.status_code, 400)

    def test_carrier_is_lossless_for_every_byte_and_all_pair_boundaries(self):
        raw = bytes(range(256))
        for first in range(256):
            data = bytes([first]) + raw
            carrier = bytes_to_carrier(data)
            self.assertEqual(carrier_to_bytes(carrier), data)
            self.assertEqual(len(carrier), len(data))
            for split in (0, 1, 128, 257):
                self.assertEqual(
                    carrier_to_bytes(carrier[:split])
                    + carrier_to_bytes(carrier[split:]),
                    data,
                )

    def test_invalid_carrier_rejects_instead_of_silently_inserting_bytes(self):
        for invalid in (" ", "a", "\ue100", "\ufffd", "\ue000x"):
            with self.subTest(invalid=repr(invalid)), self.assertRaises(ValueError):
                carrier_to_bytes(invalid)


if __name__ == "__main__":
    unittest.main()
