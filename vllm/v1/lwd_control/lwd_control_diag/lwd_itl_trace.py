# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""[itl-azy] per-step timing marks of one LWD engine thread.

What a client sees as ITL is the interval between two scheduling rounds. This
trace splits one interval into the phases that produce it, so a slow step can
be attributed from the log alone::

    round = gap + total
    total = poll + drain + pre + sched + exec + update + epi + tail + post
    exec  = native schedule tail + execute_model + wait for the model output

Marks land in one object per engine thread from three places:

- the engine step wrapper: ``in`` / ``after_poll`` / ``after_drain`` / ``out``;
- the cloud scheduler: ``sched_in`` ... ``sched_out`` and ``upd_in`` / ``upd_out``;
- the post-step hook: ``post_in`` / ``c2e_in`` / ``c2e_out`` / ``post_out``.

Exactly one line is logged per step, at the end of the post-step hook. It goes
through ``lwd_logger``: set ``VLLM_LWD_LOG_LEVEL=info`` to see it, otherwise the
line is not even formatted.
"""

from __future__ import annotations

import logging
import time

from vllm.lwd_logger import lwd_logger

LWD_ITL_TAG = "[itl-azy]"

# (field, begin mark, end mark); a field whose marks are missing is left out,
# so the same shape covers the synchronous step and the batch-queue step.
_SPANS: tuple[tuple[str, str, str], ...] = (
    ("total", "in", "post_out"),
    ("poll", "in", "after_poll"),
    ("drain", "after_poll", "after_drain"),
    ("pre", "after_drain", "sched_in"),
    ("sched", "sched_in", "sched_out"),
    ("decode", "sched_in", "after_decode"),
    ("consumption", "after_decode", "after_consumption"),
    ("windows", "after_consumption", "after_windows"),
    ("dispatch", "after_windows", "after_dispatch"),
    ("sched_epi", "after_dispatch", "sched_out"),
    ("exec", "sched_out", "upd_in"),
    ("update", "upd_in", "upd_out"),
    ("epi", "upd_out", "out"),
    ("tail", "out", "post_in"),
    ("post", "post_in", "post_out"),
    ("c2e", "c2e_in", "c2e_out"),
)


class LwdItlTrace:
    """Mark set shared by the participants of one engine thread's step."""

    def __init__(self, owner: str) -> None:
        self.owner = owner
        self.steps = 0
        self._marks: dict[str, float] = {}
        self._info: dict[str, object] = {}
        self._prev_in: float | None = None
        self._prev_out: float | None = None

    def begin(self) -> None:
        """Start a step: drop the previous step's marks and notes."""
        self._marks = {"in": time.monotonic()}
        self._info = {}
        self.steps += 1

    def mark(self, name: str) -> None:
        """Stamp one phase boundary of the current step."""
        self._marks[name] = time.monotonic()

    def note(self, name: str, value: object) -> None:
        """Attach a count or flag to the current step's line."""
        self._info[name] = value

    def reset(self) -> None:
        """Forget the current step (it produced no scheduling work)."""
        self._marks = {}
        self._info = {}

    def _ms(self, begin: str, end: str) -> float | None:
        start = self._marks.get(begin)
        stop = self._marks.get(end)
        if start is None or stop is None:
            return None
        return (stop - start) * 1000.0

    def emit(self) -> None:
        """Log the current step's one line and advance the round anchors."""
        start = self._marks.get("in")
        if start is None:
            return
        round_ms = None if self._prev_in is None else (start - self._prev_in) * 1000.0
        gap_ms = None if self._prev_out is None else (start - self._prev_out) * 1000.0
        self._prev_in = start
        stop = self._marks.get("post_out")
        if stop is not None:
            self._prev_out = stop
        if not lwd_logger.isEnabledFor(logging.INFO):
            return
        fields: list[str] = []
        if round_ms is not None:
            fields.append(f"round={round_ms:.3f}")
        if gap_ms is not None:
            fields.append(f"gap={gap_ms:.3f}")
        for name, begin_mark, end_mark in _SPANS:
            value = self._ms(begin_mark, end_mark)
            if value is not None:
                fields.append(f"{name}={value:.3f}")
        # exec minus update is the part spent waiting for the model output:
        # execute_model launch plus the NPU forward.
        exec_ms = self._ms("sched_out", "upd_in")
        update_ms = self._ms("upd_in", "upd_out")
        if exec_ms is not None and update_ms is not None:
            fields.append(f"model={exec_ms - update_ms:.3f}")
        for name in sorted(self._info):
            fields.append(f"{name}={self._info[name]}")
        lwd_logger.info(
            "%s owner=%s step=%d %s",
            LWD_ITL_TAG,
            self.owner,
            self.steps,
            " ".join(fields),
        )
