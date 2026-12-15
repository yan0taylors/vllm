# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lightweight logger independent of the global VLLM_LOGGING_LEVEL.

Provides `lwd_logger`, a drop-in replacement for `vllm.logger.logger` whose
level is controlled by VLLM_LWD_LOG_LEVEL instead of VLLM_LOGGING_LEVEL.
Every console message is prefixed with "[lwd] "; the prefix sits in the format
string, so a handler that also serves the vLLM logger stays unmarked.

`lwd_file_logger` selects individual records for the file log: a call site that
uses it gets the record on the console and in the file, while `lwd_logger`
keeps only its WARNING records in the file.
"""

import logging
import sys

from vllm import envs
from vllm.logging_utils import ColoredFormatter, NewLineFormatter

_LWD_MARK = "[lwd] "
_FORMAT = (
    f"{envs.VLLM_LOGGING_PREFIX}{_LWD_MARK}%(levelname)s %(asctime)s "
    "[%(fileinfo)s:%(lineno)d] %(message)s"
)
_DATE_FORMAT = "%m-%d %H:%M:%S"

_FILE_LOGGER_CONSOLE_LEVEL = logging.INFO
"""Console level of `lwd_file_logger`, independent of VLLM_LWD_LOG_LEVEL."""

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


def init_lwd_logger(name: str, level: int | None = None) -> logging.Logger:
    """Return a logger named `name`.

    Similar to `vllm.logger.init_logger`, callers pass their module name (e.g.
    `__name__`) to obtain a logger. By default both the logger and its handler
    use VLLM_LWD_LOG_LEVEL, which is independent of VLLM_LOGGING_LEVEL. Every
    console message is prefixed with "[lwd] ". Set VLLM_LWD_LOG_LEVEL to one of
    disable/debug/info/warning/error/critical (default: disable, which prints
    nothing).

    Args:
        name: Logger name.
        level: Explicit level for a logger that must not follow
            VLLM_LWD_LOG_LEVEL, such as `lwd_file_logger`.

    """
    lwd_logger = logging.getLogger(name)
    if lwd_logger.handlers:
        return lwd_logger

    if level is None:
        raw_level = envs.VLLM_LWD_LOG_LEVEL
        level = _LWD_LOG_LEVELS.get(raw_level, logging.CRITICAL + 1)
    lwd_logger.setLevel(level)
    lwd_logger.propagate = False

    stream = (
        sys.stdout if envs.VLLM_LOGGING_STREAM == "ext://sys.stdout" else sys.stderr
    )
    handler = logging.StreamHandler(stream)
    handler.setLevel(level)
    formatter_cls = ColoredFormatter if _use_color() else NewLineFormatter
    handler.setFormatter(formatter_cls(fmt=_FORMAT, datefmt=_DATE_FORMAT))

    lwd_logger.addHandler(handler)

    return lwd_logger


def attach_lwd_log_file_handlers(
    lwd_handler: logging.Handler,
    vllm_handler: logging.Handler,
    file_logger_handler: logging.Handler,
) -> None:
    """Attach the file handlers that `vllm.lwd_log_file` built for this process.

    The console handler keeps VLLM_LWD_LOG_LEVEL, while the file handlers carry
    their own levels. A logger drops a record before reaching its handlers, so
    the lwd logger has to accept whatever the lowest of them accepts; otherwise
    a disabled console would silence the file too.

    `lwd_file_logger` never propagates, so the handler attached to it is the
    only one that sees those records: they are not duplicated on the console or
    in the file through `vllm.lwd`.
    """
    lwd_logger = logging.getLogger("vllm.lwd")
    lwd_logger.addHandler(lwd_handler)
    lwd_logger.setLevel(min(lwd_logger.level, lwd_handler.level))

    file_logger = logging.getLogger("vllm.lwd.file")
    file_logger.addHandler(file_logger_handler)
    file_logger.setLevel(min(file_logger.level, file_logger_handler.level))

    logging.getLogger("vllm").addHandler(vllm_handler)


lwd_logger = init_lwd_logger("vllm.lwd")
lwd_file_logger = init_lwd_logger("vllm.lwd.file", _FILE_LOGGER_CONSOLE_LEVEL)
