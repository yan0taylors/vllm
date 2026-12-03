"""Minimal MM artifact identity; no whole-service configuration comparison."""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

import torch
from vllm.config.multimodal import MultiModalConfig

from mixed_tokenizer.scheme31_mm_processor import _mm_config_digest
from mixed_tokenizer.scheme31_startup_inputs import semantic_mm_options


class MultimodalArtifactIdentityTests(unittest.TestCase):
    def config(self, **changes):
        options = {
            "limit_per_prompt": {"image": {"count": 1, "width": 64, "height": 64}},
            "mm_processor_kwargs": {"images_kwargs": {"size": {"shortest_edge": 64}}},
        }
        options.update(changes)
        return MultiModalConfig(**options)

    def context(self, config, dtype=torch.float32):
        return SimpleNamespace(
            get_mm_config=lambda: config,
            model_config=SimpleNamespace(dtype=dtype),
        )

    def test_cache_capacity_type_shm_and_ipc_do_not_change_artifact_identity(self):
        original = self.config()
        changed = self.config(
            mm_processor_cache_gb=8,
            mm_processor_cache_type="shm",
            mm_shm_cache_max_object_size_mb=256,
            mm_tensor_ipc="torch_shm",
            mm_ipc_gpu_memory_gb=2,
            mm_encoder_tp_mode="data",
            skip_mm_profiling=True,
        )
        self.assertEqual(semantic_mm_options(original), semantic_mm_options(changed))
        self.assertEqual(
            _mm_config_digest(self.context(original)),
            _mm_config_digest(self.context(changed)),
        )

    def test_full_dummy_limits_processor_size_and_pruning_do_change_identity(self):
        original = semantic_mm_options(self.config())
        for options in (
            {"limit_per_prompt": {"image": {"count": 1, "width": 128, "height": 64}}},
            {"limit_per_prompt": {"image": 2}},
            {"limit_per_prompt": {"video": {"count": 1, "num_frames": 8}}},
            {
                "mm_processor_kwargs": {
                    "images_kwargs": {"size": {"shortest_edge": 128}}
                }
            },
            {"video_pruning_rate": 0.5},
            {"media_io_kwargs": {"video": {"num_frames": 8}}},
            {"mm_hasher_algorithm": "sha256"},
        ):
            with self.subTest(options=options):
                self.assertNotEqual(
                    original, semantic_mm_options(self.config(**options))
                )

    def test_disabled_pruning_method_does_not_invalidate_but_enabled_method_does(self):
        self.assertEqual(
            semantic_mm_options(self.config(video_pruning_rate=None)),
            semantic_mm_options(
                self.config(video_pruning_rate=0, video_pruning_method="vidcom2")
            ),
        )
        self.assertNotEqual(
            semantic_mm_options(self.config(video_pruning_rate=0.5)),
            semantic_mm_options(
                self.config(video_pruning_rate=0.5, video_pruning_method="vidcom2")
            ),
        )

    def test_native_floating_tensor_dtype_remains_an_artifact_dependency(self):
        config = self.config()
        self.assertNotEqual(
            _mm_config_digest(self.context(config, torch.float32)),
            _mm_config_digest(self.context(config, torch.float16)),
        )

    def test_legacy_v2_retains_its_original_full_config_validation(self):
        first = self.context(self.config())
        second = self.context(self.config(mm_processor_cache_gb=8))
        self.assertEqual(_mm_config_digest(first), _mm_config_digest(second))
        self.assertNotEqual(
            _mm_config_digest(first, legacy=True),
            _mm_config_digest(second, legacy=True),
        )

    def test_projection_does_not_mutate_config_or_expose_resource_fields(self):
        config = self.config()
        before = copy.deepcopy(config)
        result = semantic_mm_options(config)
        self.assertEqual(config, before)
        self.assertNotIn("mm_processor_cache_gb", result)
        self.assertNotIn("mm_tensor_ipc", result)
        self.assertIsNone(semantic_mm_options(None))


if __name__ == "__main__":
    unittest.main()
