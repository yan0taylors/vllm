# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from vllm.config.lwd import LwdConnectionId
from vllm.v1.worker.gpu.lwd.pinned_staging import LwdPinnedStaging
from vllm.v1.worker.gpu.lwd.token_rank import LwdTokenRankEncoder


class LwdDownBatch(NamedTuple):
    sample_hidden_states: torch.Tensor
    logits: torch.Tensor
    sampled_token_ids: torch.Tensor
    req_ids: list[str]
    valid_rows: np.ndarray
    num_draft_tokens_per_req: np.ndarray | None = None
    num_sampled_tokens: torch.Tensor | None = None
    connection: LwdConnectionId = LwdConnectionId(0, 0, 0)


class LwdDownPayload(NamedTuple):
    hidden: torch.Tensor
    meta_dev: torch.Tensor
    seg_lens_host: list[int] | None
    ready_event: torch.cuda.Event
    req_ids: list[str]
    connection: LwdConnectionId = LwdConnectionId(0, 0, 0)


class LwdDownSelection(NamedTuple):
    hidden_packet: torch.Tensor
    ranks: list[torch.Tensor]
    counts_dev: torch.Tensor | None
    seg_lens_host: list[int] | None


@dataclass
class LwdDownPayloadBuilder:
    device: torch.device

    def __post_init__(self) -> None:
        self._rank_encoder = LwdTokenRankEncoder()
        self._index_staging = LwdPinnedStaging(
            dtype=torch.int64,
            min_capacity=1024,
            device=self.device,
        )
        self._encode_stream: torch.cuda.Stream | None = None
        self._last_ready_event: torch.cuda.Event | None = None

    def wait_previous_encode(self) -> None:
        """Order the current stream after the previous step's side-stream encode.

        The encode reads the previous logits tensor and the staged row indices,
        which live in a small ring of device slots that the main stream
        rewrites a few steps later. The encode is small and started one step
        earlier, so this wait is normally already satisfied.
        """
        if self._last_ready_event is not None:
            torch.cuda.current_stream().wait_event(self._last_ready_event)
            self._last_ready_event = None

    @contextmanager
    def _encode_after(self, main_stream: torch.cuda.Stream | None):
        """Run the block on the side stream, after the main stream's work so far.

        The rank and count encode reads the sampler outputs but feeds only the
        DOWN metadata, which the executor harvests behind ``ready_event``.
        Keeping it off the main stream lets the sampled-ids D2H copy and the
        next step start without waiting for it. The hidden packet does not
        move: the DOWN send only orders itself after the main stream.
        """
        if main_stream is None:
            # CPU (unit tests): no streams, run in place.
            yield
            return
        if self._encode_stream is None:
            self._encode_stream = torch.cuda.Stream(self.device)
        self._encode_stream.wait_stream(main_stream)
        with torch.cuda.stream(self._encode_stream):
            yield

    def build(self, batch: LwdDownBatch) -> LwdDownPayload | None:
        sampled = batch.sampled_token_ids
        if sampled.dim() != 2:
            return None
        valid = batch.valid_rows[: len(batch.req_ids)].astype(bool)
        main_stream = None if self.device.type == "cpu" else torch.cuda.current_stream()
        if batch.num_sampled_tokens is not None:
            positions = torch.arange(sampled.shape[1], device=sampled.device)
            sampled = sampled.masked_fill(
                positions.unsqueeze(0) >= batch.num_sampled_tokens.unsqueeze(1), -1
            )
            batch = batch._replace(sampled_token_ids=sampled)
        if batch.num_draft_tokens_per_req is None:
            selection = self._pack_plain_rows(batch, valid, main_stream)
        else:
            selection = self._pack_spec_rows(batch, valid, main_stream)
        if selection is None:
            return None
        hidden_packet, ranks_list, counts_dev, seg_lens_host = selection
        with self._encode_after(main_stream):
            if seg_lens_host is not None:
                assert counts_dev is not None
                meta_dev = torch.cat(ranks_list + [counts_dev])
            else:
                n_req = int(valid.sum())
                counts_dev = torch.ones(n_req, dtype=torch.int32, device=self.device)
                meta_dev = torch.cat(ranks_list + [counts_dev, counts_dev])
            ready_event = torch.cuda.Event()
            ready_event.record()
        if main_stream is not None:
            # Allocated on the main stream and read on the side stream: the
            # allocator must not hand these blocks out again before the encode
            # is done.
            assert self._encode_stream is not None
            for tensor in (
                batch.logits,
                batch.sampled_token_ids,
                batch.num_sampled_tokens,
            ):
                if tensor is not None:
                    tensor.record_stream(self._encode_stream)
            self._last_ready_event = ready_event
        req_ids = [req_id for req_id, keep in zip(batch.req_ids, valid) if keep]
        return LwdDownPayload(
            hidden_packet,
            meta_dev,
            seg_lens_host,
            ready_event,
            req_ids,
            batch.connection,
        )

    def _pack_plain_rows(
        self,
        batch: LwdDownBatch,
        valid: np.ndarray,
        main_stream: torch.cuda.Stream | None,
    ) -> LwdDownSelection | None:
        idx = np.nonzero(valid)[0].tolist()
        if not idx:
            return None
        full_cover = bool(valid.all())
        # The DOWN frame carries the hidden rows. The send only waits for the
        # main stream, so the gather has to stay on it.
        hidden_packet = torch.cat([batch.sample_hidden_states[i : i + 1] for i in idx])
        with self._encode_after(main_stream):
            logits = batch.logits if full_cover else batch.logits[idx]
            sampled = batch.sampled_token_ids
            sampled = sampled[:, 0] if full_cover else sampled[idx][:, 0]
            ranks = [self._rank_encoder.encode(logits, sampled)]
        return LwdDownSelection(hidden_packet, ranks, None, None)

    def _pack_spec_rows(
        self,
        batch: LwdDownBatch,
        valid: np.ndarray,
        main_stream: torch.cuda.Stream | None,
    ) -> LwdDownSelection | None:
        assert batch.num_draft_tokens_per_req is not None
        seg_lens_np = batch.num_draft_tokens_per_req.astype(np.int32) + 1
        seg_starts = np.cumsum(seg_lens_np) - seg_lens_np
        total_rows = batch.sample_hidden_states.shape[0]
        rows_per_req = np.minimum(seg_lens_np, np.maximum(total_rows - seg_starts, 0))
        valid_indices = np.nonzero(valid & (rows_per_req >= 1))[0].astype(np.int64)
        if valid_indices.size == 0:
            return None
        valid_lens = rows_per_req[valid_indices].astype(np.int64)
        starts = seg_starts[valid_indices].astype(np.int64)
        n_rows = int(valid_lens.sum())
        req_idx_np = np.repeat(valid_indices, valid_lens)
        pos_idx_np = np.arange(n_rows, dtype=np.int64) - np.repeat(
            np.cumsum(valid_lens) - valid_lens, valid_lens
        )
        row_sel_np = np.repeat(starts, valid_lens) + pos_idx_np
        indices = np.concatenate(
            [req_idx_np, pos_idx_np, row_sel_np, valid_indices, valid_lens]
        )
        # Main stream: stage the row indices and gather the hidden rows. The
        # DOWN send only waits for this stream, so both have to stay on it.
        buf = self._index_staging.stage_to_device(indices, indices.size)
        n_valid = valid_indices.size
        req_d, pos_d = buf[:n_rows], buf[n_rows : 2 * n_rows]
        sel_d = buf[2 * n_rows : 3 * n_rows]
        vidx_d = buf[3 * n_rows : 3 * n_rows + n_valid]
        vlen_d = buf[3 * n_rows + n_valid :]
        if n_rows == total_rows:
            hidden_packet = batch.sample_hidden_states[:n_rows]
        else:
            hidden_packet = batch.sample_hidden_states[sel_d]
        # Side stream, after the index staging just enqueued on the main stream.
        with self._encode_after(main_stream):
            sampled = batch.sampled_token_ids
            sampled_rows = sampled[req_d, pos_d]
            if n_rows == total_rows:
                logits = batch.logits[:n_rows]
            else:
                logits = batch.logits[sel_d]
            ranks = [self._rank_encoder.encode(logits, sampled_rows)]
            counts_all = (sampled != -1).sum(dim=1)
            counts_dev = torch.minimum(counts_all[vidx_d], vlen_d).to(torch.int32)
        return LwdDownSelection(
            hidden_packet,
            ranks,
            counts_dev,
            valid_lens.tolist(),
        )
