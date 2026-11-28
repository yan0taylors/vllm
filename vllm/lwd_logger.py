# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lightweight loggers independent of the global VLLM_LOGGING_LEVEL.

Provides `lwd_logger`, a drop-in replacement for `vllm.logger.logger` whose
level is controlled by VLLM_LWD_LOG_LEVEL instead of VLLM_LOGGING_LEVEL, and
`lwd_azy_logger`, the same kind of logger for the [LWD][azy] performance
trace, controlled by VLLM_LWD_PERF_TRACE. Every message is prefixed with
"[lwd] ".
"""

import logging
import sys

from vllm import envs
from vllm.logging_utils import ColoredFormatter, NewLineFormatter

_FORMAT = (
    f"{envs.VLLM_LOGGING_PREFIX}%(levelname)s %(asctime)s "
    "[%(fileinfo)s:%(lineno)d] %(message)s"
)
_DATE_FORMAT = "%m-%d %H:%M:%S"

_LWD_LOG_LEVELS = {
    "DISABLE": logging.CRITICAL + 1,
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def _use_color() -> bool:
    if envs.NO_COLOR or envs.VLLM_LOGGING_COLOR == "0":
        return False
    if envs.VLLM_LOGGING_COLOR == "1":
        return True
    if envs.VLLM_LOGGING_STREAM == "ext://sys.stdout":
        return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
    if envs.VLLM_LOGGING_STREAM == "ext://sys.stderr":
        return hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
    return False


class _LwdPrefixFilter(logging.Filter):
    """Prepend "[lwd] " to every message emitted by the lwd logger."""

    def filter(self, record):
        record.msg = "[lwd] " + record.getMessage()
        record.args = ()
        return True


def _build_lwd_logger(name: str, level: int) -> logging.Logger:
    """Create `name` once with one stream handler at `level`."""
    target = logging.getLogger(name)
    if target.handlers:
        return target
    target.setLevel(level)
    target.propagate = False

    stream = (
        sys.stdout if envs.VLLM_LOGGING_STREAM == "ext://sys.stdout" else sys.stderr
    )
    handler = logging.StreamHandler(stream)
    handler.setLevel(level)
    handler.addFilter(_LwdPrefixFilter())
    formatter_cls = ColoredFormatter if _use_color() else NewLineFormatter
    handler.setFormatter(formatter_cls(fmt=_FORMAT, datefmt=_DATE_FORMAT))

    target.addHandler(handler)

    return target


def init_lwd_logger(name: str) -> logging.Logger:
    """Return a logger named `name` controlled by VLLM_LWD_LOG_LEVEL.

    Similar to `vllm.logger.init_logger`, callers pass their module name (e.g.
    `__name__`) to obtain a logger. Both the logger and its handler use
    VLLM_LWD_LOG_LEVEL, which is independent of VLLM_LOGGING_LEVEL. Every
    message is prefixed with "[lwd] ". Set VLLM_LWD_LOG_LEVEL to one of
    disable/debug/info/warning/error/critical (default: disable, which prints
    nothing).
    """
    raw_level = envs.VLLM_LWD_LOG_LEVEL
    level = _LWD_LOG_LEVELS.get(raw_level, logging.CRITICAL + 1)
    return _build_lwd_logger(name, level)


def init_lwd_azy_logger(name: str) -> logging.Logger:
    """Return a logger named `name` for the [LWD][azy] performance trace.

    Its level follows VLLM_LWD_PERF_TRACE instead of VLLM_LWD_LOG_LEVEL: a
    trace run keeps the regular LWD logging, and with it the per-step probes,
    at their configured level.
    """
    level = logging.INFO if envs.VLLM_LWD_PERF_TRACE else logging.CRITICAL + 1
    return _build_lwd_logger(name, level)


lwd_logger = init_lwd_logger("vllm.lwd")
lwd_azy_logger = init_lwd_azy_logger("vllm.lwd.azy")
