# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""[azy] engine-side counters of the LWD cloud and edge (debug branch only).

Enabled by ``VLLM_LWD_PERF_TRACE=1``, read once per process; when disabled
every entry point returns at its first statement. The lines go through
``lwd_azy_logger`` and do not depend on ``VLLM_LWD_LOG_LEVEL``.

Cloud engine, every five seconds (``cloud-engine-5s``): engine loop
iterations, the harvests and the interval between them, the time of
``schedule()``, of ``update_from_output()``, of the c2e flush and of the LWD
housekeeping, the time left to the wait on the worker, the load (running,
waiting, per edge), admissions, finishes, tokens, the draft acceptance, the
preemptions and the refused control-plane sends. Two clouds meant to share a
load are compared on these lines.

Edge engine, every five seconds (``edge-engine-5s``): the loop iterations
and their split, the load, the requests routed to and the c2e notifies
received from each cloud, the time to the first token and the end-to-end
time.

Both engines log one line per finished request (``cloud-req``, ``edge-req``):
on the cloud the queue wait, the prefill and the decode time; on the edge the
route wait, the time to the first token and the end-to-end time.

The edge engine hands the c2e notify arrival time and the unembed queue
length to the worker-side trace, which lives in vllm-ascend because the edge
worker runs in the engine process.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from math import fsum
from statistics import fmean
from typing import Any

from vllm import envs
from vllm.lwd_logger import lwd_azy_logger

_ENABLED = bool(getattr(envs, "VLLM_LWD_PERF_TRACE", False))
_TAG = "[LWD][azy]"
_REPORT_INTERVAL_S = 5.0
_MAX_TRACKED = 4096
_MS = 1000.0
_TIMED = "_lwd_azy_timed"
_Observer = Callable[[float, Any], None]


# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------


def _plain(value: Any) -> str:
    if isinstance(value, dict):
        return (
            "{" + ",".join(f"{key}={_plain(item)}" for key, item in value.items()) + "}"
        )
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_plain(item) for item in value) + "]"
    return str(value)


def lwd_azy_key_values(fields: dict[str, Any]) -> str:
    """``key=value`` pairs of a (nested) mapping, for one-line log fields."""
    return " ".join(f"{key}={_plain(value)}" for key, value in fields.items())


def _lwd_fields(lwd: Any) -> dict[str, Any] | None:
    if lwd is None:
        return None
    topology = getattr(lwd, "topology", None)
    deployment = getattr(topology, "deployment", None)
    coordination = getattr(lwd, "coordination", None)
    features = getattr(topology, "feature_ctrl", None)
    return {
        "role": getattr(lwd, "role", None),
        "id": getattr(lwd, "instance_id", None),
        "scene": getattr(deployment, "scene", None),
        "comm": getattr(deployment, "data_plane_comm", None),
        "edges": len(getattr(topology, "edges", ()) or ()),
        "clouds": len(getattr(topology, "clouds", ()) or ()),
        "conns": len(getattr(lwd, "connections", ()) or ()),
        "gateway": bool(getattr(getattr(topology, "gateway", None), "enabled", False)),
        "coordination": getattr(coordination, "enabled", None),
        "placement_only": getattr(coordination, "placement_only", None),
        "scramble": bool(getattr(getattr(features, "scramble", None), "enable", False)),
    }


def lwd_azy_config_fields(vllm_config: Any) -> dict[str, Any]:
    """The resolved settings that decide the decode step time, for the
    ``trace-on`` line; every process of a deployment prints the same keys."""
    if vllm_config is None:
        return {}
    model = vllm_config.model_config
    parallel = vllm_config.parallel_config
    scheduler = vllm_config.scheduler_config
    spec = vllm_config.speculative_config
    compilation = vllm_config.compilation_config
    capture = getattr(compilation, "cudagraph_capture_sizes", None) or ()
    quant = getattr(getattr(model, "hf_config", None), "quantization_config", None)
    return {
        "model": os.path.basename(model.model),
        "dtype": str(getattr(model, "dtype", None)),
        "tp": parallel.tensor_parallel_size,
        "dp": parallel.data_parallel_size,
        "ep": getattr(parallel, "expert_parallel_size", None),
        "max_num_seqs": scheduler.max_num_seqs,
        "max_num_batched_tokens": scheduler.max_num_batched_tokens,
        "async_scheduling": scheduler.async_scheduling,
        "batches": getattr(vllm_config, "max_concurrent_batches", None),
        "spec": None
        if spec is None
        else f"{spec.method}/k{spec.num_speculative_tokens}",
        "graph": getattr(getattr(compilation, "cudagraph_mode", None), "name", None),
        "capture": f"{len(capture)}[{min(capture)}..{max(capture)}]"
        if capture
        else None,
        "eager": model.enforce_eager,
        "prefix_cache": vllm_config.cache_config.enable_prefix_caching,
        "quant": getattr(quant, "quant_method", None),
        "lwd": _lwd_fields(getattr(vllm_config, "lwd_config", None)),
    }


def _edge_of(request_id: str) -> int:
    """Edge id of a canonical ``e<edge>-...`` request id, else -1."""
    digits = request_id[1:].split("-", 1)[0]
    if request_id[:1] == "e" and digits.isdigit():
        return int(digits)
    return -1


def _stat(values: list[float]) -> str:
    """``mean/max`` in milliseconds of samples kept in seconds, or ``na``."""
    if not values:
        return "na"
    return f"{fmean(values) * _MS:.1f}/{max(values) * _MS:.1f}"


def _ms(seconds: float) -> float:
    return seconds * _MS if seconds else float("nan")


def _ratio(part: int, whole: int) -> str:
    return f"{part / whole:.2f}" if whole else "nan"


def _after(owner: Any, name: str, observe: _Observer) -> None:
    """Wrap the bound ``owner.name`` so that every call hands its wall time
    in seconds and its result to ``observe``."""
    original = getattr(owner, name, None)
    if original is None or getattr(original, _TIMED, False):
        return

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        output = original(*args, **kwargs)
        observe(time.perf_counter() - started, output)
        return output

    setattr(wrapped, _TIMED, True)
    setattr(owner, name, wrapped)


class _Counters:
    """Wall-time samples (kept in seconds) and event counts of one report
    interval."""

    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = {}
        self.counts: dict[str, int] = {}

    def reset(self) -> None:
        self.samples.clear()
        self.counts.clear()

    def count(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + n

    def get(self, key: str) -> int:
        return self.counts.get(key, 0)

    def add(self, key: str, value: float) -> None:
        if value == value:  # NaN never enters a statistic
            self.samples.setdefault(key, []).append(value)

    def stat(self, key: str) -> str:
        return _stat(self.samples.get(key, ()))

    def mean(self, key: str) -> str:
        values = self.samples.get(key, ())
        return f"{fmean(values):.0f}" if values else "na"

    def total(self, key: str) -> float:
        return fsum(self.samples.get(key, ()))

    def by_key(self, prefix: str) -> dict[str, int]:
        """The counts whose key starts with ``prefix``, keyed by the rest."""
        return {
            key[len(prefix) :]: value
            for key, value in sorted(self.counts.items())
            if key.startswith(prefix)
        }


class _RequestTimes:
    """Lifecycle timestamps (perf_counter) of one request on an engine."""

    __slots__ = (
        "added",
        "routed",
        "scheduled",
        "first_token",
        "prompt",
        "cloud",
        "dp",
        "steps",
        "decode_steps",
        "tokens",
        "accepted",
    )

    def __init__(self, prompt: int) -> None:
        self.added = time.perf_counter()
        self.routed = 0.0
        self.scheduled = 0.0
        self.first_token = 0.0
        self.prompt = prompt
        self.cloud = -1
        self.dp = -1
        self.steps = 0
        self.decode_steps = 0
        self.tokens = 0
        self.accepted = 0


def _finish_name(reason: Any) -> str:
    return str(getattr(reason, "name", reason)).lower()


def _engine_label(engine: Any, role: str) -> str:
    """``role=instance engine=index`` of one LWD engine."""
    instance = engine.lwd_config.instance_id
    return f"{role}={instance} engine={getattr(engine, 'engine_index', -1)}"


def _log_conf(role: str, vllm_config: Any, label: str) -> None:
    lwd_azy_logger.info(
        "%s trace-on role=%s pid=%d label=%s %s",
        _TAG,
        role,
        os.getpid(),
        label,
        lwd_azy_key_values(lwd_azy_config_fields(vllm_config)),
    )


_TRACE: Any = None
_TRACE_RESOLVED = False


def _edge_trace() -> Any:
    """The vllm-ascend worker-side trace of the edge process, or None."""
    global _TRACE, _TRACE_RESOLVED
    if not _TRACE_RESOLVED:
        _TRACE_RESOLVED = True
        try:
            from vllm_ascend.worker.lwd_debug.lwd_perf_trace import (
                lwd_perf_trace,
            )

            _TRACE = lwd_perf_trace()
        except Exception:  # noqa: BLE001  diagnostics only
            _TRACE = None
    return _TRACE


# ---------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------


class _EngineCounters:
    """Per-request lifecycle bookkeeping and the report clock of an engine."""

    role = "engine"

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.label = ""
        self.requests: dict[str, _RequestTimes] = {}
        self.counters = _Counters()
        self.last_report = time.perf_counter()
        self.step_started = 0.0
        self.step_spent = 0.0
        self.iteration: dict[str, float] = {}
        self.scheduled_output: Any = None
        self.last_harvest = 0.0
        self.harvest_gaps: list[float] = []

    def timed(self, key: str, seconds: float) -> None:
        """Account a phase of the engine thread; inside a step it also
        counts toward the step."""
        self.counters.add(key, seconds)
        if self.step_started:
            self.step_spent += seconds
            self.iteration[key] = self.iteration.get(key, 0.0) + seconds

    def watch_schedule(self) -> None:
        """Time ``schedule()``, keeping its output, and ``update_from_output()``."""

        def scheduled(seconds: float, output: Any) -> None:
            self.timed("sched", seconds)
            self.scheduled_output = output

        _after(self.engine.scheduler, "schedule", scheduled)
        _after(
            self.engine.scheduler,
            "update_from_output",
            lambda seconds, _output: self.timed("upd", seconds),
        )

    def add_request(self, request: Any) -> None:
        self.requests[request.request_id] = _RequestTimes(request.num_prompt_tokens)
        self.counters.count("admitted")
        while len(self.requests) > _MAX_TRACKED:
            self.requests.pop(next(iter(self.requests)))

    def step_begin(self) -> None:
        self.step_started = time.perf_counter()
        self.step_spent = 0.0
        self.iteration = {}
        self.scheduled_output = None

    def close_step(self) -> float:
        """Close the running iteration; return its duration in seconds."""
        elapsed = time.perf_counter() - self.step_started
        self.step_started = 0.0
        return elapsed

    def sample_running(self) -> None:
        self.counters.add("running", len(self.engine.scheduler.running))

    def snapshot(self) -> tuple[int, dict[int, int]]:
        """The waiting requests and the running requests per edge, right now."""
        scheduler = self.engine.scheduler
        waiting = len(scheduler.waiting) + len(
            getattr(scheduler, "skipped_waiting", ())
        )
        per_edge: dict[int, int] = {}
        for request in scheduler.running:
            request_id = getattr(request, "request_id", request)
            edge = _edge_of(request_id)
            per_edge[edge] = per_edge.get(edge, 0) + 1
        return waiting, per_edge

    def note_harvest(self, now: float) -> None:
        if self.last_harvest:
            self.harvest_gaps.append(now - self.last_harvest)
        self.last_harvest = now

    def maybe_report(self, now: float) -> None:
        elapsed = now - self.last_report
        if elapsed < _REPORT_INTERVAL_S:
            return
        self.last_report = now
        self.report(elapsed)
        self.counters.reset()
        self.harvest_gaps = []

    def report(self, elapsed: float) -> None:
        raise NotImplementedError


class _CloudEngine(_EngineCounters):
    """Counters of one cloud engine process."""

    role = "cloud-engine"
    housekeeping = (
        ("_lwd_poll_coordination", "coord"),
        ("_lwd_drain_irecv_completions", "drain"),
        ("_lwd_publish_finished_usage", "usage"),
        ("_lwd_retire_finished_outputs", "retire"),
    )

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.label = _engine_label(engine, "cloud")
        self.post_started = 0.0
        for method, key in self.housekeeping:
            _after(
                engine,
                method,
                lambda seconds, _output, key=key: self.timed(key, seconds),
            )
        _after(engine, "_lwd_send", self._sent)
        self.watch_schedule()
        _log_conf(self.role, engine.vllm_config, self.label)

    def _sent(self, _seconds: float, accepted: Any) -> None:
        if accepted is False:
            # The outbound queue refused the message: the engine sleeps
            # before it retries.
            self.counters.count("send_retry")

    def step_end(self, outputs: Any, executed: bool) -> None:
        """One engine loop iteration finished; ``outputs`` is None for an
        iteration that only dispatched a batch, ``executed`` is False for an
        iteration that scheduled nothing (the busy loop then sleeps 1 ms)."""
        now = time.perf_counter()
        counters = self.counters
        elapsed = self.close_step()
        counters.add("step", elapsed)
        counters.add("wait", elapsed - self.step_spent)
        counters.count("iters")
        counters.count("noexec", not executed)
        scheduled, self.scheduled_output = self.scheduled_output, None
        if scheduled is not None:
            preempted = getattr(scheduled, "preempted_req_ids", ()) or ()
            counters.count("preempt", len(preempted))
            for new_request in scheduled.scheduled_new_reqs:
                record = self.requests.get(new_request.req_id)
                if record is not None and not record.scheduled:
                    record.scheduled = now
        self.sample_running()
        if not outputs:
            counters.count("empty")
        else:
            counters.count("harvest")
            self.note_harvest(now)
            for engine_outputs in outputs.values():
                for output in engine_outputs.outputs:
                    self._observe(output, now)
                for request_id in engine_outputs.finished_requests or ():
                    self.requests.pop(request_id, None)
        self.maybe_report(now)

    def _observe(self, output: Any, now: float) -> None:
        record = self.requests.get(output.request_id)
        if record is None:
            return
        tokens = len(output.new_token_ids)
        record.tokens += tokens
        record.steps += 1
        self.counters.count("tokens", tokens)
        if record.first_token:
            record.decode_steps += 1
            record.accepted += max(tokens - 1, 0)
            self.counters.count("drafts")
            self.counters.count("accepted", max(tokens - 1, 0))
        else:
            record.first_token = now
        if output.finish_reason is None:
            return
        del self.requests[output.request_id]
        self.counters.count("finished")
        decode_s = now - record.first_token
        lwd_azy_logger.info(
            "%s cloud-req ts=%.3f req=%s edge=%d prompt=%d out=%d wait=%.0f "
            "prefill=%.0f decode=%.0f steps=%d dsteps=%d acc=%s tpot=%.1f fin=%s",
            _TAG,
            time.time(),
            output.request_id,
            _edge_of(output.request_id),
            record.prompt,
            record.tokens,
            _ms(record.scheduled - record.added),
            _ms(record.first_token - record.scheduled),
            _ms(decode_s),
            record.steps,
            record.decode_steps,
            _ratio(record.accepted, record.decode_steps),
            decode_s / max(record.tokens - 1, 1) * _MS,
            _finish_name(output.finish_reason),
        )

    def post_step_begin(self) -> None:
        self.post_started = time.perf_counter()
        self.counters.count("c2e", len(self.engine.scheduler.pending_c2e))

    def post_step_end(self) -> None:
        self.counters.add("post", time.perf_counter() - self.post_started)

    def report(self, elapsed: float) -> None:
        counters = self.counters
        waiting, per_edge = self.snapshot()
        busy = counters.total("step") + counters.total("post")
        tokens = counters.get("tokens")
        edges = {f"e{edge}": count for edge, count in sorted(per_edge.items())}
        lwd_azy_logger.info(
            "%s cloud-engine-5s %s win=%.1fs iters=%d harvests=%d empty=%d noexec=%d | "
            "step=%s harvest_gap=%s sched=%s upd=%s wait=%s coord=%s drain=%s "
            "usage=%s retire=%s post=%s idle=%.0f%% send_retry=%d c2e=%d | "
            "load: running=%s waiting=%d per_edge=%s | flow: admitted=%d "
            "finished=%d tokens=%d tok/s=%.0f acc=%s preempt=%d",
            _TAG,
            self.label,
            elapsed,
            counters.get("iters"),
            counters.get("harvest"),
            counters.get("empty"),
            counters.get("noexec"),
            counters.stat("step"),
            _stat(self.harvest_gaps),
            counters.stat("sched"),
            counters.stat("upd"),
            counters.stat("wait"),
            counters.stat("coord"),
            counters.stat("drain"),
            counters.stat("usage"),
            counters.stat("retire"),
            counters.stat("post"),
            100.0 * max(elapsed - busy, 0.0) / elapsed,
            counters.get("send_retry"),
            counters.get("c2e"),
            counters.mean("running"),
            waiting,
            lwd_azy_key_values(edges),
            counters.get("admitted"),
            counters.get("finished"),
            tokens,
            tokens / elapsed,
            _ratio(counters.get("accepted"), counters.get("drafts")),
            counters.get("preempt"),
        )


class _EdgeEngine(_EngineCounters):
    """Counters of one edge engine process."""

    role = "edge-engine"

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.label = _engine_label(engine, "edge")
        _after(
            engine,
            "_lwd_drain_probe_completions",
            lambda seconds, _output: self.timed("drain", seconds),
        )
        self.watch_schedule()
        _log_conf(self.role, engine.vllm_config, self.label)

    def step_end(self, executed: bool) -> None:
        """One engine loop iteration finished; ``executed`` is False for an
        iteration that scheduled nothing (the busy loop then sleeps 1 ms)."""
        now = time.perf_counter()
        elapsed = self.close_step()
        self.counters.add("iter", elapsed)
        self.counters.add("wait", elapsed - self.step_spent)
        self.counters.count("iters")
        self.counters.count("noexec", not executed)
        self.sample_running()
        trace = _edge_trace()
        if trace is not None:
            trace.note_engine_iter(
                elapsed,
                self.iteration.get("sched", 0.0),
                self.iteration.get("upd", 0.0),
            )
        self.maybe_report(now)

    def route(self, request_id: str, connection: Any) -> None:
        """Engine thread: the request was pinned to a cloud DP."""
        cloud = int(getattr(connection, "cloud_id", -1))
        self.counters.count(f"route_c{cloud}")
        record = self.requests.get(request_id)
        if record is not None:
            record.cloud = cloud
            record.dp = int(getattr(connection, "dp_idx", -1))
            record.routed = time.perf_counter()

    def notify(self, connection: Any, seqno: int) -> None:
        """Control-plane IO thread: a c2e notify entered the edge queue."""
        self.counters.count(f"c2e_c{int(getattr(connection, 'cloud_id', -1))}")
        trace = _edge_trace()
        if trace is not None:
            trace.edge_notify_enqueue(
                int(getattr(connection, "cloud_id", -1)),
                int(getattr(connection, "dp_idx", -1)),
                seqno,
            )

    def deliver(self, request_id: str, tokens: int, finished: bool) -> None:
        """Engine thread: tokens of one request came back from a cloud."""
        record = self.requests.get(request_id)
        if record is None:
            return
        now = time.perf_counter()
        record.tokens += tokens
        self.counters.count("tokens", tokens)
        if record.first_token:
            record.decode_steps += 1
            record.accepted += max(tokens - 1, 0)
        else:
            record.first_token = now
            self.counters.add("ttft", now - record.added)
        if not finished:
            return
        del self.requests[request_id]
        self.counters.count("finished")
        self.counters.add("e2e", now - record.added)
        decode_s = now - record.first_token
        lwd_azy_logger.info(
            "%s edge-req ts=%.3f req=%s cloud=%d dp=%d prompt=%d out=%d route=%.0f "
            "ttft=%.0f e2e=%.0f dsteps=%d acc=%s tpot=%.1f",
            _TAG,
            time.time(),
            request_id,
            record.cloud,
            record.dp,
            record.prompt,
            record.tokens,
            _ms(record.routed - record.added),
            _ms(record.first_token - record.added),
            _ms(now - record.added),
            record.decode_steps,
            _ratio(record.accepted, record.decode_steps),
            decode_s / max(record.tokens - 1, 1) * _MS,
        )

    def report(self, elapsed: float) -> None:
        counters = self.counters
        waiting, _per_edge = self.snapshot()
        routed = {
            f"c{cloud}": count for cloud, count in counters.by_key("route_c").items()
        }
        notified = {
            f"c{cloud}": count for cloud, count in counters.by_key("c2e_c").items()
        }
        lwd_azy_logger.info(
            "%s edge-engine-5s %s win=%.1fs iters=%d noexec=%d iter=%s sched=%s upd=%s "
            "drain=%s wait=%s | load: running=%s waiting=%d | flow: admitted=%d "
            "finished=%d routed=%s c2e=%s tokens=%d ttft=%s e2e=%s idle=%.0f%%",
            _TAG,
            self.label,
            elapsed,
            counters.get("iters"),
            counters.get("noexec"),
            counters.stat("iter"),
            counters.stat("sched"),
            counters.stat("upd"),
            counters.stat("drain"),
            counters.stat("wait"),
            counters.mean("running"),
            waiting,
            counters.get("admitted"),
            counters.get("finished"),
            lwd_azy_key_values(routed),
            lwd_azy_key_values(notified),
            counters.get("tokens"),
            counters.stat("ttft"),
            counters.stat("e2e"),
            100.0 * max(elapsed - counters.total("iter"), 0.0) / elapsed,
        )


_CLOUD: _CloudEngine | None = None
_EDGE: _EdgeEngine | None = None


def _cloud_engine(engine: Any) -> _CloudEngine:
    global _CLOUD
    if _CLOUD is None:
        _CLOUD = _CloudEngine(engine)
    return _CLOUD


def _edge_engine(engine: Any) -> _EdgeEngine:
    global _EDGE
    if _EDGE is None:
        _EDGE = _EdgeEngine(engine)
    return _EDGE


# ---------------------------------------------------------------------
# Cloud engine hooks
# ---------------------------------------------------------------------


def lwd_azy_cloud_add_request(engine: Any, request: Any) -> None:
    """Engine thread: a RequestNotify reached the cloud's add_request."""
    if _ENABLED:
        _cloud_engine(engine).add_request(request)


def lwd_azy_cloud_step_begin(engine: Any) -> None:
    """One engine loop iteration starts on a cloud engine."""
    if _ENABLED:
        _cloud_engine(engine).step_begin()


def lwd_azy_cloud_step_end(engine: Any, outputs: Any, executed: bool) -> None:
    """One engine loop iteration finished on a cloud engine."""
    if _ENABLED:
        _cloud_engine(engine).step_end(outputs, executed)


def lwd_azy_cloud_post_step_begin(engine: Any) -> None:
    """The c2e flush at the end of an engine iteration starts."""
    if _ENABLED:
        _cloud_engine(engine).post_step_begin()


def lwd_azy_cloud_post_step_end(engine: Any) -> None:
    """The c2e flush at the end of an engine iteration finished."""
    if _ENABLED:
        _cloud_engine(engine).post_step_end()


# ---------------------------------------------------------------------
# Edge engine hooks
# ---------------------------------------------------------------------


def lwd_azy_edge_add_request(engine: Any, request: Any) -> None:
    """Engine thread: a request was admitted for probing."""
    if _ENABLED:
        _edge_engine(engine).add_request(request)


def lwd_azy_edge_step_begin(engine: Any) -> None:
    """One engine loop iteration starts on an edge engine."""
    if _ENABLED:
        _edge_engine(engine).step_begin()


def lwd_azy_edge_step_end(engine: Any, executed: bool) -> None:
    """One engine loop iteration finished on an edge engine."""
    if _ENABLED:
        _edge_engine(engine).step_end(executed)


def lwd_azy_edge_route(request_id: str, connection: Any) -> None:
    """Engine thread: the request was routed to a cloud DP."""
    if _ENABLED and _EDGE is not None:
        _EDGE.route(request_id, connection)


def lwd_azy_edge_notify(connection: Any, seqno: int) -> None:
    """Control-plane IO thread: a c2e notify entered the edge queue."""
    if _ENABLED and _EDGE is not None:
        _EDGE.notify(connection, seqno)


def lwd_azy_edge_deliver(request_id: str, tokens: int, finished: bool) -> None:
    """Engine thread: tokens of one request came back from a cloud."""
    if _ENABLED and _EDGE is not None:
        _EDGE.deliver(request_id, tokens, finished)


def lwd_azy_unembed_queue_len(length: int) -> None:
    """Engine thread: notifies waiting ahead of the one just scheduled."""
    if _ENABLED:
        trace = _edge_trace()
        if trace is not None:
            trace.note_unembed_queue_len(length)
