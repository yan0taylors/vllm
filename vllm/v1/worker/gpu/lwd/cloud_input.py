# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from collections.abc import Callable
from typing import NamedTuple, Protocol

import numpy as np
import torch

from vllm.config.lwd import LwdConnectionId
from vllm.v1.lwd_control.lwd_control_diag.lwd_itl_trace import (
    LwdEmbedTrace,
    LwdInjTrace,
)


class LwdCloudBatchView(NamedTuple):
    req_ids: list[str]
    idx_mapping_np: np.ndarray
    num_scheduled_tokens: np.ndarray
    num_computed_tokens_np: np.ndarray
    prompt_len_np: np.ndarray
    query_start_loc_np: np.ndarray


class LwdPromptWindow(NamedTuple):
    req_id: str
    req_index: int
    start: int
    rows: int


class LwdPromptStageRequest(Protocol):
    host: torch.Tensor


class LwdPromptStage(Protocol):
    def take_req(self, req_id: str) -> LwdPromptStageRequest | None: ...

    def recv_rows(self, req_id: str) -> int: ...

    def consumed_rows(self, req_id: str) -> int: ...

    def segment_for(self, req_id: str, n_rows: int) -> tuple[int, int, int]: ...

    def consume(self, req_id: str, n_rows: int) -> None: ...

    def rewind_consumed(self, req_id: str, to_rows: int) -> bool: ...

    def skip_consumed(self, req_id: str, to_rows: int) -> bool: ...


class LwdStagedWindow(NamedTuple):
    device_payload: torch.Tensor
    window_index: int | None
    plan: list[LwdPromptWindow]


class LwdCloudInputAssembler:
    def __init__(
        self,
        *,
        device: torch.device,
        hidden_size: int,
        max_num_tokens: int,
        enable_lookahead: bool,
        prompt_stage: LwdPromptStage | None = None,
    ) -> None:
        self.device = device
        self.hidden_size = hidden_size
        self.max_num_tokens = max_num_tokens
        self.enable_lookahead = enable_lookahead
        self.prompt_stage = prompt_stage
        self._request_connection: Callable[[str], LwdConnectionId] = lambda _req_id: (
            LwdConnectionId(0, 0, 0)
        )
        self._up_src_ranks: dict[LwdConnectionId, int] | None = None
        self._local_rank = 0
        self._copy_stream: torch.cuda.Stream | None = None
        self._window_device: list[torch.Tensor] | None = None
        self._window_flip = 0
        self._window_used_events: list[torch.cuda.Event | None] = [None, None]
        # Req-state rows the previous step's lookahead copy wrote. They are the
        # only rows that can go stale, so a decode step clears none of them.
        self._lookahead_rows: set[int] = set()
        # [embed-azy] Sub-phase record of one step's embedding injection.
        self._embed_trace = LwdEmbedTrace()
        # [inj-azy] Sub-phase record of the window inject call inside it.
        self._inj_trace = LwdInjTrace()
        # Cached "this is the TP leader" flag; see begin_embed_trace.
        self._embed_log_ok: bool | None = None

    def begin_embed_trace(self) -> LwdEmbedTrace:
        """Reset this step's embedding records; log on the TP leader only.

        The worker-side ``[itl-azy]`` line is also the TP leader, so one
        ``[embed-azy]`` line pairs with it and the other ranks stay quiet.
        """
        if self._embed_log_ok is None:
            self._embed_log_ok = self._is_tp_leader()
        self._embed_trace.reset(allow=self._embed_log_ok)
        self._inj_trace.reset(allow=self._embed_log_ok)
        return self._embed_trace

    @staticmethod
    def _is_tp_leader() -> bool:
        # ``_local_rank`` is the global rank, which need not be 0 on the cloud
        # side. Gate by the TP-local rank so exactly one worker logs.
        try:
            from vllm.distributed.parallel_state import get_tp_group

            return get_tp_group().rank_in_group == 0
        except Exception:
            # Single-process or CPU tests have no TP group; log from this rank.
            return True

    def bind_prompt_stage(
        self,
        prompt_stage: LwdPromptStage | None,
        request_connection: Callable[[str], LwdConnectionId] | None = None,
        up_src_ranks: dict[LwdConnectionId, int] | None = None,
        local_rank: int = 0,
    ) -> None:
        self.prompt_stage = prompt_stage
        if request_connection is not None:
            self._request_connection = request_connection
        self._up_src_ranks = up_src_ranks
        self._local_rank = local_rank

    def align_consumed(self, view: LwdCloudBatchView) -> None:
        if self.prompt_stage is None:
            return
        for req_id, computed in zip(view.req_ids, view.num_computed_tokens_np):
            consumed = self.prompt_stage.consumed_rows(req_id)
            new_computed = int(computed)
            if consumed > new_computed and not self.prompt_stage.rewind_consumed(
                req_id, new_computed
            ):
                raise RuntimeError(f"[LWD] cannot rewind {req_id} to {new_computed}")
            recv_rows = self.prompt_stage.recv_rows(req_id)
            if consumed < new_computed and consumed < recv_rows:
                skip_to = min(new_computed, recv_rows)
                if not self.prompt_stage.skip_consumed(req_id, skip_to):
                    raise RuntimeError(f"[LWD] cannot skip {req_id} to {skip_to}")

    def stage_prompt_window(
        self,
        view: LwdCloudBatchView,
        inputs_embeds: torch.Tensor,
        next_prompt_embeds: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        plan: list[LwdPromptWindow] | None = None,
    ) -> None:
        del input_ids
        if plan is None:
            plan = self.prompt_plan(view)
        # Drop the lookahead rows written last step: a request whose prompt
        # window is gone never overwrites its row again. Only those rows can be
        # stale, so a decode step clears nothing instead of one kernel launch
        # per request.
        for req_state_idx in self._lookahead_rows:
            next_prompt_embeds[req_state_idx].zero_()
        self._lookahead_rows.clear()
        grouped: dict[LwdConnectionId, list[LwdPromptWindow]] = {}
        for window in plan:
            connection = self._request_connection(window.req_id)
            grouped.setdefault(connection, []).append(window)
        self._embed_trace.note("conns", len(grouped))
        for connection in sorted(grouped):
            plan = grouped[connection]
            # [embed-azy] Split the window staging so a slow prefill step can be
            # attributed to the H2D copy, the TP broadcast, or the write-back.
            started = time.monotonic()
            staged = self._harvest_window(plan, next_prompt_embeds, view, connection)
            self._embed_trace.lap("harvest", started)
            started = time.monotonic()
            self._broadcast_lookahead(plan, next_prompt_embeds, view, connection)
            self._embed_trace.lap("lookahead", started)
            started = time.monotonic()
            self._inject_window(staged, view, inputs_embeds)
            self._embed_trace.lap("inject", started)
            self._inj_trace.lap("total", started)
        self._inj_trace.emit()

    def prompt_plan(self, view: LwdCloudBatchView) -> list[LwdPromptWindow]:
        """Prompt rows this step takes from the remote window, per request."""
        plan: list[LwdPromptWindow] = []
        for index, req_id in enumerate(view.req_ids):
            if view.idx_mapping_np[index] < 0:
                continue
            start = int(view.num_computed_tokens_np[index])
            prompt_len = int(view.prompt_len_np[index])
            scheduled = int(view.num_scheduled_tokens[index])
            rows = min(scheduled, prompt_len - start)
            if rows > 0:
                plan.append(LwdPromptWindow(req_id, index, start, rows))
        return plan

    def decode_row_index(
        self,
        view: LwdCloudBatchView,
        plan: list[LwdPromptWindow],
        num_tokens: int,
    ) -> torch.Tensor:
        """Device rows of this step that the remote window does not cover.

        Prompt rows are overwritten by :meth:`stage_prompt_window`, so only the
        rest need a local embedding. The index is derived from the shared
        scheduler output, so every TP rank builds the same one: a
        vocab-parallel embedding all-reduce requires that.
        """
        covered = np.zeros(num_tokens, dtype=bool)
        for window in plan:
            start = int(view.query_start_loc_np[window.req_index])
            covered[start : start + window.rows] = True
        index = np.flatnonzero(~covered)
        return torch.from_numpy(index).to(self.device)

    def _harvest_window(
        self,
        plan: list[LwdPromptWindow],
        next_prompt_embeds: torch.Tensor,
        view: LwdCloudBatchView,
        connection: LwdConnectionId,
    ) -> LwdStagedWindow:
        del connection
        if self.prompt_stage is None:
            raise RuntimeError("[LWD] prompt stage is required for remote embeddings")
        numel = sum(window.rows for window in plan) * self._elements_per_row()
        device_payload, window_index = self._window_buffer(numel)
        self._stage_window(plan, device_payload, next_prompt_embeds, view)
        return LwdStagedWindow(device_payload, window_index, plan)

    def _elements_per_row(self) -> int:
        return self.hidden_size

    def _window_buffer(self, numel: int) -> tuple[torch.Tensor, int]:
        if self._window_device is None or self._window_device[0].numel() < numel:
            for event in self._window_used_events:
                if event is not None:
                    event.synchronize()
            capacity = (
                max(numel, self.max_num_tokens * self._elements_per_row())
                if self._window_device is None
                else numel
            )
            self._window_device = [
                torch.empty(capacity, dtype=torch.bfloat16, device=self.device)
                for _ in range(2)
            ]
            if self.device.type == "cpu":
                self._window_used_events = [None, None]
            else:
                allocated = torch.cuda.current_stream(self.device).record_event()
                self._window_used_events = [allocated, allocated]
        index = self._window_flip
        self._window_flip ^= 1
        return self._window_device[index][:numel], index

    def _stage_window(
        self,
        plan: list[LwdPromptWindow],
        device_payload: torch.Tensor,
        next_prompt_embeds: torch.Tensor,
        view: LwdCloudBatchView,
    ) -> None:
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(self.device)
        used_event = self._window_used_events[self._window_flip ^ 1]
        with torch.cuda.stream(self._copy_stream):
            if used_event is not None:
                self._copy_stream.wait_event(used_event)
            embed_offset = 0
            for window in plan:
                self._stage_one_request(window, device_payload, embed_offset)
                embed_offset += window.rows * self.hidden_size
            self._stage_window_extras(plan, device_payload, embed_offset)
            self._stage_lookahead(plan, next_prompt_embeds, view)
            ready_event = torch.cuda.Event()
            ready_event.record(self._copy_stream)
        torch.cuda.current_stream().wait_event(ready_event)
        assert self.prompt_stage is not None
        for window in plan:
            self.prompt_stage.consume(window.req_id, window.rows)

    def _stage_one_request(
        self,
        window: LwdPromptWindow,
        device_payload: torch.Tensor,
        embed_offset: int,
    ) -> None:
        assert self.prompt_stage is not None
        consumed = self.prompt_stage.consumed_rows(window.req_id)
        if consumed != window.start:
            raise RuntimeError(
                f"[LWD] stage position mismatch req={window.req_id}: "
                f"consumed={consumed}, window_start={window.start}"
            )
        host_start, numel, _ = self.prompt_stage.segment_for(window.req_id, window.rows)
        if numel != window.rows * self.hidden_size:
            raise RuntimeError(f"[LWD] invalid host window for {window.req_id}")
        request = self.prompt_stage.take_req(window.req_id)
        assert request is not None
        device_payload[embed_offset : embed_offset + numel].copy_(
            request.host[host_start : host_start + numel], non_blocking=True
        )

    def _stage_window_extras(
        self,
        plan: list[LwdPromptWindow],
        device_payload: torch.Tensor,
        embed_offset: int,
    ) -> None:
        del plan, device_payload, embed_offset

    def _lookahead_indices(
        self,
        plan: list[LwdPromptWindow],
        view: LwdCloudBatchView,
    ) -> list[int]:
        indices = []
        for window in plan:
            next_row = window.start + window.rows
            if next_row < int(view.prompt_len_np[window.req_index]):
                indices.append(int(view.idx_mapping_np[window.req_index]))
        return indices

    def _stage_lookahead(
        self,
        plan: list[LwdPromptWindow],
        next_prompt_embeds: torch.Tensor,
        view: LwdCloudBatchView,
    ) -> None:
        if not self.enable_lookahead:
            return
        assert self.prompt_stage is not None
        for window in plan:
            req_state_idx = int(view.idx_mapping_np[window.req_index])
            next_row = window.start + window.rows
            if next_row >= int(view.prompt_len_np[window.req_index]):
                continue
            if next_row >= int(self.prompt_stage.recv_rows(window.req_id)):
                raise RuntimeError(
                    f"[LWD] missing prompt lookahead for {window.req_id} "
                    f"at row {next_row}"
                )
            request = self.prompt_stage.take_req(window.req_id)
            assert request is not None
            host_start = next_row * self.hidden_size
            next_prompt_embeds[req_state_idx].copy_(
                request.host[host_start : host_start + self.hidden_size],
                non_blocking=True,
            )
            self._lookahead_rows.add(req_state_idx)

    def _broadcast_lookahead(
        self,
        plan: list[LwdPromptWindow],
        next_prompt_embeds: torch.Tensor,
        view: LwdCloudBatchView,
        connection: LwdConnectionId,
    ) -> None:
        del plan, next_prompt_embeds, view, connection

    def _inject_window(
        self,
        staged: LwdStagedWindow,
        view: LwdCloudBatchView,
        inputs_embeds: torch.Tensor,
    ) -> None:
        # [inj-azy] Split one window injection into the row copy, the buffer
        # event bookkeeping, and the hash/Engram handling of the tail segments.
        started = time.monotonic()
        total_rows = sum(window.rows for window in staged.plan)
        embeds = staged.device_payload[: total_rows * self.hidden_size].view(
            -1, self.hidden_size
        )
        row = 0
        for window in staged.plan:
            output = int(view.query_start_loc_np[window.req_index])
            inputs_embeds[output : output + window.rows].copy_(
                embeds[row : row + window.rows], non_blocking=True
            )
            row += window.rows
        self._inj_trace.lap("copy", started)
        # [inj-azy] Drain the async window capture (the side-stream H2D plus the
        # broadcast) before the extras, so ``drain`` isolates the device-side
        # wait and ``extras`` the CPU-side bookkeeping that follows.
        if self._inj_trace.enabled and self.device.type != "cpu":
            started = time.monotonic()
            torch.accelerator.synchronize()
            self._inj_trace.lap("drain", started)
        started = time.monotonic()
        if staged.window_index is not None:
            used_event = torch.cuda.Event()
            used_event.record()
            self._window_used_events[staged.window_index] = used_event
        else:
            staged.device_payload.record_stream(torch.cuda.current_stream())
        self._inj_trace.lap("event", started)
        started = time.monotonic()
        self._inject_window_extras(staged, view)
        self._inj_trace.lap("extras", started)
        self._inj_trace.note("rows", total_rows)

    def _inject_window_extras(
        self,
        staged: LwdStagedWindow,
        view: LwdCloudBatchView,
    ) -> None:
        del staged, view
