# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""[azy] engine-side counters of the LWD cloud and edge (debug branch only).

Enabled by ``VLLM_LWD_PERF_TRACE=1``, read once per process. The cloud
engine logs a five-second summary: running and waiting requests, engine
loop iterations, harvested steps and the interval between them, new tokens
and therefore the decode throughput of this cloud. Two clouds that are
meant to share the load are compared on these lines.

The edge engine only hands two facts to the worker-side trace, which lives
in vllm-ascend because the edge worker runs in the engine process: the
arrival time of every c2e notify and the length of the unembed queue.
"""

from __future__ import annotations

import os
import time
from statistics import fmean, median
from typing import Any

from vllm.lwd_logger import lwd_logger

_ENABLED = os.getenv("VLLM_LWD_PERF_TRACE", "0") == "1"
_TAG = "[LWD][azy]"
_REPORT_INTERVAL_S = 5.0


class _CloudEngineCounters:
    """One report window of a cloud engine process."""

    def __init__(self) -> None:
        self.label = ""
        self.last_report = time.perf_counter()
        self.last_harvest: float | None = None
        self.reset()

    def reset(self) -> None:
        self.iterations = 0
        self.harvests = 0
        self.tokens = 0
        self.c2e = 0
        self.intervals: list[float] = []

    def step(self, scheduler: Any, outputs: Any, now: float) -> None:
        self.iterations += 1
        if not outputs:
            return
        self.harvests += 1
        if self.last_harvest is not None:
            self.intervals.append((now - self.last_harvest) * 1000.0)
        self.last_harvest = now
        for engine_outputs in outputs.values():
            for output in engine_outputs.outputs:
                self.tokens += len(output.new_token_ids)
        if now - self.last_report < _REPORT_INTERVAL_S:
            return
        elapsed = now - self.last_report
        self.last_report = now
        running = len(getattr(scheduler, "running", ()))
        waiting = len(getattr(scheduler, "waiting", ()))
        skipped = len(getattr(scheduler, "skipped_waiting", ()))
        interval = f"{fmean(self.intervals):.1f}/{median(self.intervals):.1f}" if self.intervals else "na"
        lwd_logger.info(
            "%s cloud-engine-5s %s win=%.1fs running=%d waiting=%d skipped=%d iterations=%d harvests=%d "
            "step_wall=%s tok=%d tok/s=%.0f c2e=%d",
            _TAG,
            self.label,
            elapsed,
            running,
            waiting,
            skipped,
            self.iterations,
            self.harvests,
            interval,
            self.tokens,
            self.tokens / elapsed,
            self.c2e,
        )
        self.reset()

    def c2e(self, count: int) -> None:
        self.c2e += count


_CLOUD: _CloudEngineCounters | None = None
_EDGE_TRACE: Any = None
_EDGE_TRACE_RESOLVED = False


def lwd_azy_cloud_engine_step(engine: Any, outputs: Any) -> None:
    """One engine loop iteration finished on a cloud engine."""
    global _CLOUD
    if not _ENABLED:
        return
    if _CLOUD is None:
        _CLOUD = _CloudEngineCounters()
        config = engine.lwd_config
        _CLOUD.label = f"cloud={config.instance_id} engine={engine._lwd_engine_index}"
    _CLOUD.step(engine.scheduler, outputs, time.perf_counter())


def lwd_azy_cloud_c2e(count: int) -> None:
    if _ENABLED and _CLOUD is not None:
        _CLOUD.c2e(count)


def _edge_trace() -> Any:
    """The vllm-ascend worker-side trace of the edge process, or None."""
    global _EDGE_TRACE, _EDGE_TRACE_RESOLVED
    if not _EDGE_TRACE_RESOLVED:
        _EDGE_TRACE_RESOLVED = True
        try:
            from vllm_ascend.worker.lwd_debug.lwd_perf_trace import lwd_perf_trace

            _EDGE_TRACE = lwd_perf_trace()
        except Exception:  # noqa: BLE001  diagnostics only
            _EDGE_TRACE = None
    return _EDGE_TRACE


def lwd_azy_edge_notify(dp_idx: int, seqno: int) -> None:
    """Control-plane IO thread: a c2e notify entered the edge queue."""
    if _ENABLED:
        trace = _edge_trace()
        if trace is not None:
            trace.edge_notify_enqueue(dp_idx, seqno)


def lwd_azy_unembed_queue_len(length: int) -> None:
    if _ENABLED:
        trace = _edge_trace()
        if trace is not None:
            trace.note_unembed_queue_len(length)
