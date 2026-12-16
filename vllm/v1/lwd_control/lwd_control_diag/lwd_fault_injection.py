# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Simulated crash of the cloud engine core, to test what the file log keeps.

VLLM_LWD_FAULT_INJECTION=`<mode>[:<n>]` crashes the cloud engine core while it
handles its n-th request notify (n defaults to 1). Right before the crash the
hook writes ERROR records with a traceback on both the vLLM and the LWD logger,
so the file can be checked afterwards for how many of them survived.

Modes:

- abort: SIGABRT, the crash of a device or HCCL failure. No Python code runs
  afterwards; the kernel may write a core dump.
- kill: SIGKILL, the OOM killer or a forced kill. No Python code runs and no
  core dump is written.

Unset (the default) keeps the hook silent. The hook sits on the cloud request
path only, so the edge and the workers never trigger it even when the variable
is exported for the whole service.
"""

from __future__ import annotations

import os
import signal

from vllm import envs
from vllm.logger import init_logger
from vllm.lwd_logger import lwd_logger

logger = init_logger(__name__)

ERROR_RECORDS_BEFORE_CRASH = 3
"""ERROR records each logger writes before the crash; count them in the file."""

_CRASH_MODES = ("abort", "kill")
_ERROR_RECORD = "[LWD][fault-injection] %s: ERROR %d/%d before the crash"
_calls: dict[str, int] = {}
"""Calls seen per point; the crash fires when the count reaches n."""


class LwdSimulatedFaultError(Exception):
    """The traceback the ERROR records before the crash carry."""


def _parse(value: str) -> tuple[str, int] | None:
    """Turn `<mode>[:<n>]` into (mode, n); an empty value turns the hook off."""
    value = value.strip().lower()
    if not value:
        return None
    mode, _, count = value.partition(":")
    if mode not in _CRASH_MODES:
        raise ValueError(
            f"VLLM_LWD_FAULT_INJECTION={value!r}: unknown mode {mode!r}, "
            f"expected one of {_CRASH_MODES}."
        )
    if not count:
        return mode, 1
    if not count.isdigit() or int(count) < 1:
        raise ValueError(
            f"VLLM_LWD_FAULT_INJECTION={value!r}: the request count must be "
            "a positive integer."
        )
    return mode, int(count)


def _crash(mode: str) -> None:
    if mode == "kill":
        os.kill(os.getpid(), signal.SIGKILL)
    os.abort()


def lwd_inject_fault(point: str, detail: str = "") -> None:
    """Crash this process when `point` is reached for the n-th time.

    Args:
        point: Name of the call site; the count is kept per point.
        detail: Text for the records, such as the request being handled.

    """
    plan = _parse(envs.VLLM_LWD_FAULT_INJECTION)
    if plan is None:
        return
    mode, n = plan
    seen = _calls.get(point, 0) + 1
    _calls[point] = seen
    if seen != n:
        return
    where = f"{point} #{seen}/{n} {detail}".rstrip()
    for i in range(1, ERROR_RECORDS_BEFORE_CRASH + 1):
        try:
            raise LwdSimulatedFaultError(f"simulated corruption step {i}")
        except LwdSimulatedFaultError:
            for log in (logger, lwd_logger):
                log.exception(_ERROR_RECORD, where, i, ERROR_RECORDS_BEFORE_CRASH)
    logger.critical("[LWD][fault-injection] %s: crashing with mode=%s", where, mode)
    lwd_logger.critical("[LWD][fault-injection] %s: crashing with mode=%s", where, mode)
    _crash(mode)
