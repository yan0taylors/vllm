# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""[itl-azy] worker-side per-step timing marks.

The engine side cannot see inside the worker process, so the MRV2 runner keeps
this record and the worker logs it as its own line (``owner=worker``). The line
covers the host work of one step: request bookkeeping, embedding injection, the
model call, and the sampler.

The line goes through ``lwd_logger``: set ``VLLM_LWD_LOG_LEVEL=info`` to see
it, otherwise it is not even formatted.
"""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
from typing import Any, TypeVar

from vllm.lwd_logger import lwd_logger

LWD_ITL_TAG = "[itl-azy]"

# Field order of a worker-side step line: the container first, then the parts
# inside it. Both a centralized runner and an LWD one fill these; LWD adds
# ``embeds`` because it prepares embeddings for the model.
_PHASE_ORDER: tuple[str, ...] = (
    "worker",
    "update_requests",
    "inputs",
    "embeds",
    "forward",
    "sample_tokens",
    "sample",
)


class LwdStepPhases:
    """Phase durations of one runner step, inside the worker process.

    Owned by the native model runner, so a centralized deployment and an LWD
    one report the same fields and can be compared line by line. The worker
    opens the record at the start of ``execute_model`` and logs it when
    ``sample_tokens`` returns.

    Phases:

    - ``round``: worker step to worker step; the step cadence a client sees as
      ITL when the engine runs back to back;
    - ``worker``: the whole ``execute_model`` call as the worker sees it;
    - ``update_requests``: request bookkeeping (connection resolution and
      host-stage alignment under LWD);
    - ``inputs``: input preparation (device buffers, attention metadata);
    - ``embeds``: ``prepare_inputs_embeds`` (LWD only: local embed, device
      copy, prompt window staging);
    - ``forward``: the model call itself (one graph launch in graph mode);
    - ``sample_tokens``: the sampler call as the worker sees it;
    - ``sample``: the runner's ``sample`` inside ``sample_tokens``.
    """

    def __init__(self) -> None:
        self.steps = 0
        self._active = False
        self._prev_begin: float | None = None
        self._round_ms: float | None = None
        self._ms: dict[str, float] = {}
        self._info: dict[str, object] = {}

    def begin(self) -> None:
        """Open a step: drop the previous step's phases and stamp the cadence."""
        now = time.monotonic()
        self._round_ms = (
            None if self._prev_begin is None else (now - self._prev_begin) * 1000.0
        )
        self._prev_begin = now
        self._ms = {}
        self._info = {}
        self._active = True
        self.steps += 1

    @staticmethod
    def stamp() -> float:
        return time.monotonic()

    def lap(self, name: str, started: float) -> None:
        """Add the time since ``started`` to phase ``name``."""
        if not self._active:
            return
        spent = (time.monotonic() - started) * 1000.0
        self._ms[name] = self._ms.get(name, 0.0) + spent

    def note(self, name: str, value: object) -> None:
        """Attach a count or flag to the current step's line."""
        if not self._active:
            return
        self._info[name] = value

    def emit(self, owner: str) -> None:
        """Log one line for the current step, if one is open."""
        if not self._active:
            return
        self._active = False
        if not lwd_logger.isEnabledFor(logging.INFO):
            return
        fields: list[str] = []
        if self._round_ms is not None:
            fields.append(f"round={self._round_ms:.3f}")
        for name in _PHASE_ORDER:
            if name in self._ms:
                fields.append(f"{name}={self._ms[name]:.3f}")
        for name in sorted(self._ms.keys() - set(_PHASE_ORDER)):
            fields.append(f"{name}={self._ms[name]:.3f}")
        # Whatever the container holds that the named phases do not.
        worker = self._ms.get("worker")
        if worker is not None:
            known = sum(
                self._ms.get(name, 0.0)
                for name in ("update_requests", "inputs", "embeds", "forward")
            )
            fields.append(f"prepare_other={max(worker - known, 0.0):.3f}")
        for name in sorted(self._info):
            fields.append(f"{name}={self._info[name]}")
        lwd_logger.info(
            "%s owner=%s step=%d %s",
            LWD_ITL_TAG,
            owner,
            self.steps,
            " ".join(fields),
        )


_Method = TypeVar("_Method", bound=Callable[..., Any])


def lwd_step_phase(name: str) -> Callable[[_Method], _Method]:
    """Time one method into the ``lwd_itl`` phases of its host object.

    The host object must expose ``lwd_itl``; the MRV2 runner and its model
    state do. Without it the wrapper is a no-op, so the same class definition
    still serves a runner that never initializes the LWD state.
    """

    def wrap(fn: _Method) -> _Method:
        @functools.wraps(fn)
        def timed(self: Any, *args: Any, **kwargs: Any) -> Any:
            phases = getattr(self, "lwd_itl", None)
            if phases is None:
                return fn(self, *args, **kwargs)
            started = phases.stamp()
            try:
                return fn(self, *args, **kwargs)
            finally:
                phases.lap(name, started)

        return timed  # type: ignore[return-value]

    return wrap
