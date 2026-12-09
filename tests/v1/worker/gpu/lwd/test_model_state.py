# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from transformers import PreTrainedConfig

from vllm.config import VllmConfig
from vllm.config.model import ModelConfig
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.lwd.model_state import LwdCloudModelState
from vllm.v1.worker.gpu.model_states.default import DefaultModelState


class _EmbeddingModel(torch.nn.Module):
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids.to(torch.bfloat16)


class _RowEmbeddingModel(_EmbeddingModel):
    """Embedding shaped ``[num_tokens, 1]`` as the runner expects."""

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return super().embed_input_ids(input_ids).unsqueeze(-1)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * 2


class _Qwen3Config(PreTrainedConfig):
    model_type = "qwen3"


def _model_config(tmp_path) -> ModelConfig:
    hf_config = _Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        hidden_size=2,
        vocab_size=8,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
    )
    hf_config.model_type = "qwen3"
    hf_config.save_pretrained(tmp_path)
    return ModelConfig(model=str(tmp_path), enable_prompt_embeds=True, max_model_len=16)


def test_lwd_state_owns_fixed_buffers_and_captures_logits(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    state = LwdCloudModelState(config, _EmbeddingModel(), None, torch.device("cpu"))

    assert state.prompt_embeds_state is None
    dummy_ptr = state.dummy_inputs_embeds(1).data_ptr()
    assert dummy_ptr == state.remote_inputs_embeds.data_ptr()

    logits = state.compute_sample_logits(torch.tensor([1.0, 2.0]))
    assert logits.tolist() == [2.0, 4.0]
    assert state.take_lwd_sample_logits() is logits

    state.clear_lwd_sample_logits()
    assert state.take_lwd_sample_logits() is None


def test_lwd_state_skips_sample_logits_capture_when_down_disabled(
    tmp_path, monkeypatch
) -> None:
    # The switch is read once when the state is built, like at process start.
    monkeypatch.setenv("VLLM_ASCEND_LWD_DISABLE_DOWN", "1")
    config = VllmConfig(model_config=_model_config(tmp_path))
    state = LwdCloudModelState(config, _EmbeddingModel(), None, torch.device("cpu"))

    # Sampling still gets its logits; only the DOWN-side capture is skipped.
    logits = state.compute_sample_logits(torch.tensor([1.0, 2.0]))

    assert logits.tolist() == [2.0, 4.0]
    assert state.take_lwd_sample_logits() is None


def test_lwd_state_embeds_real_prompt_ids_when_injection_disabled(
    tmp_path, monkeypatch
) -> None:
    # The switch is read once when the state is built, like at process start.
    monkeypatch.setenv("VLLM_ASCEND_LWD_DISABLE_EMBED_INJECT", "1")
    config = VllmConfig(model_config=_model_config(tmp_path))
    state = LwdCloudModelState(config, _RowEmbeddingModel(), None, torch.device("cpu"))
    buffers = InputBuffers(3, 4, torch.device("cpu"))
    batch = replace(
        InputBatch.make_dummy(1, 3, buffers, is_padding=False),
        input_ids=torch.tensor([5, 6, 7], dtype=torch.int32),
        req_ids=["r1"],
        idx_mapping_np=np.array([2]),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        prompt_len_np=np.array([3], dtype=np.int32),
    )
    req_states = SimpleNamespace(prompt_len=SimpleNamespace(np=np.array([0, 0, 3])))

    with patch.object(state.lwd_input_assembler, "stage_prompt_window") as stage:
        embeds = state.prepare_inputs_embeds({}, batch, req_states)

    # The prompt rows keep their real ids, so the local embedding is final.
    assert not state.lwd_input_assembler.injects_prompt_embeddings
    assert embeds.shape[0] == 3
    assert embeds[:, 0].tolist() == [5.0, 6.0, 7.0]
    # The assembler still runs so the host stage cursor advances.
    stage.assert_called_once()


def test_lwd_state_prepares_dummy_embeds_without_local_mm_inputs(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    state = LwdCloudModelState(config, _EmbeddingModel(), None, torch.device("cpu"))
    assert not state.supports_mm_inputs
    assert state.prompt_embeds_state is None

    model_inputs = state.prepare_dummy_inputs(num_reqs=1, num_tokens=3)

    inputs_embeds = model_inputs["inputs_embeds"]
    assert inputs_embeds.shape == (3, 2)
    assert inputs_embeds.data_ptr() == state.remote_inputs_embeds.data_ptr()


def test_default_state_delegates_sample_logits_to_model(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    state = DefaultModelState(config, _EmbeddingModel(), None, torch.device("cpu"))

    logits = state.compute_sample_logits(torch.tensor([1.0, 2.0]))

    assert logits.tolist() == [2.0, 4.0]
