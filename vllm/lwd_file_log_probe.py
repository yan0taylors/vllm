# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Debug-only probe that keeps writing to the LWD file log at a steady rate.

Only the `dev_dfx_log_1215_debug` branch starts it. Its purpose is to watch, on
a real edge and cloud deployment, the three steps the demo script cannot show
end to end: the rotation at `MAX_FILE_SIZE_MB`, the gzip of the rotated files
and the deletion of the oldest ones once `MAX_FILES` is exceeded. Remove this
module and its call in `run_engine_core` before any merge.
"""

import os
import threading
import time

from vllm.lwd_log_file import lwd_log_file_path
from vllm.lwd_logger import lwd_file_logger

PROBE_INTERVAL_S = 0.1
"""Delay between two probe records."""

PROBE_PAYLOAD_BYTES = 32 * 1024
"""Random hex payload per record; random text keeps the gzip ratio realistic."""

_INTERVAL_ENV = "LWD_FILE_LOG_PROBE_INTERVAL_S"
_PAYLOAD_ENV = "LWD_FILE_LOG_PROBE_PAYLOAD_BYTES"


def start_lwd_file_log_probe(role: str, instance_id: int) -> None:
    """Start one daemon thread that writes probe records until the process exits.

    Does nothing when this process has no file log, so the frontend process and
    a deployment without `lwd_config` stay untouched.

    Args:
        role: "edge" or "cloud"; carried in every record, so a console that
            mixes both sides still shows which one wrote the line.
        instance_id: LWD instance number of this process.

    """
    path = lwd_log_file_path()
    if path is None:
        return
    interval = float(os.environ.get(_INTERVAL_ENV, PROBE_INTERVAL_S))
    payload_bytes = int(os.environ.get(_PAYLOAD_ENV, PROBE_PAYLOAD_BYTES))
    lwd_file_logger.info(
        "[LWD][probe] start role=%s i%d file=%s interval=%.3fs payload=%dB",
        role,
        instance_id,
        path,
        interval,
        payload_bytes,
    )
    threading.Thread(
        target=_loop,
        args=(role, instance_id, interval, payload_bytes),
        name="LwdFileLogProbe",
        daemon=True,
    ).start()


def _loop(role: str, instance_id: int, interval: float, payload_bytes: int) -> None:
    step = 0
    while True:
        lwd_file_logger.info(
            "[LWD][probe] role=%s i%d step=%d payload=%s",
            role,
            instance_id,
            step,
            os.urandom(payload_bytes // 2).hex(),
        )
        step += 1
        time.sleep(interval)
