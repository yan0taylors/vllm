# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure what the LWD file log costs the calling thread.

The rows mirror the paths a record can take: level switched off, level on with
no file, queue hand-off, a full queue that drops, and the background gzip. The
disk work of the writer thread is not on the calling thread, so it is not part
of the per-call numbers.

    python tools/lwd_log_file_bench.py
    python tools/lwd_log_file_bench.py --repeat 500000 --compress-mb 64
"""

import argparse
import gzip
import logging
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from vllm.lwd_log_file import (
    LwdLogFileFormatter,
    LwdLogFileHandler,
    LwdLogFileQueue,
    LwdLogFileSink,
    LwdLogFileSpec,
)

MESSAGE = "scheduler step=%d running=%d payload=" + "z" * 120


def _per_call_us(call: Callable[[int], None], repeat: int) -> float:
    start = time.perf_counter()
    for index in range(repeat):
        call(index)
    return (time.perf_counter() - start) / repeat * 1_000_000


def _bench_level_off(repeat: int) -> float:
    logger = logging.getLogger("lwd.bench.off")
    logger.setLevel(logging.CRITICAL + 1)
    return _per_call_us(lambda index: logger.info(MESSAGE, index, index), repeat)


def _bench_level_on_without_handler(repeat: int) -> float:
    logger = logging.getLogger("lwd.bench.empty")
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.NullHandler())
    return _per_call_us(lambda index: logger.info(MESSAGE, index, index), repeat)


def _bench_queue_handoff(repeat: int) -> float:
    queue = LwdLogFileQueue(repeat + 1)
    text = "record line " * 10
    return _per_call_us(lambda index: queue.put(logging.INFO, text), repeat)


def _bench_full_queue(repeat: int) -> float:
    queue = LwdLogFileQueue(1)
    queue.put(logging.INFO, "occupies the only slot")
    cost = _per_call_us(lambda index: queue.put(logging.INFO, "dropped"), repeat)
    dropped = queue.take_dropped()
    assert dropped >= repeat - 1, f"expected drops, got {dropped}"
    return cost


def _bench_writer_format(repeat: int) -> float:
    formatter = LwdLogFileFormatter("edge-i0", "[lwd] ")
    record = logging.LogRecord(
        "vllm.lwd",
        logging.INFO,
        "scheduler.py",
        1298,
        MESSAGE,
        (1, 2),
        None,
    )
    return _per_call_us(lambda index: formatter.format(record), repeat)


def _bench_sink_path(repeat: int) -> float:
    with tempfile.TemporaryDirectory() as directory:
        spec = LwdLogFileSpec(
            log_dir=Path(directory),
            process_kind="worker",
            role="edge",
            instance_id=0,
            rank=0,
            max_file_bytes=512 * 1024 * 1024,
            queue_size=repeat + 1,
        )
        sink = LwdLogFileSink(spec)
        assert sink.start()
        logger = logging.getLogger("lwd.bench.sink")
        handler = LwdLogFileHandler(sink, logging.INFO, "[lwd] ")
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        try:
            cost = _per_call_us(
                lambda index: logger.info(MESSAGE, index, index), repeat
            )
        finally:
            logger.removeHandler(handler)
            sink.close()
        return cost


def _bench_compress(megabytes: int) -> tuple[float, float]:
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "sample.log"
        line = (MESSAGE % (1, 2)) + "\n"
        with open(source, "w", encoding="utf-8") as handle:
            written = 0
            while written < megabytes * 1024 * 1024:
                handle.write(line * 256)
                written += len(line) * 256
        target = Path(directory) / "sample.log.gz"
        start = time.perf_counter()
        with (
            open(source, "rb") as raw,
            gzip.open(target, "wb", compresslevel=3) as packed,
        ):
            shutil.copyfileobj(raw, packed)
        elapsed = time.perf_counter() - start
        plain = source.stat().st_size / (1024 * 1024)
        compressed = target.stat().st_size / (1024 * 1024)
    return elapsed, plain / compressed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=200_000)
    parser.add_argument("--compress-mb", type=int, default=56)
    args = parser.parse_args()

    rows = [
        ("level off", _bench_level_off(args.repeat)),
        ("level on, no file", _bench_level_on_without_handler(args.repeat)),
        ("queue hand-off only", _bench_queue_handoff(args.repeat)),
        ("full queue, dropped", _bench_full_queue(args.repeat)),
        ("writer formatting one record", _bench_writer_format(args.repeat)),
        ("full path: format + queue", _bench_sink_path(args.repeat)),
    ]
    print(f"repeat={args.repeat} per scenario")
    for label, microseconds in rows:
        print(f"{label:<32} {microseconds:8.2f} us/call")

    elapsed, ratio = _bench_compress(args.compress_mb)
    print(
        f"{'gzip 3 one file':<32} {elapsed:8.2f} s "
        f"for {args.compress_mb} MiB, {ratio:.1f}x smaller"
    )


if __name__ == "__main__":
    main()
