# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Show the LWD file log without loading a model.

Writes fake records for both process kinds with small files, so the
subdirectories, the rotation, the compressed files and the deletion of the
oldest ones all happen within seconds. Run it, then look at `--log-dir`:

    python tools/lwd_log_file_demo.py
    python tools/lwd_log_file_demo.py --records 20000 --max-file-bytes 16384
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

from vllm.config.logging import LoggingConfig
from vllm.logger import configure_logging
from vllm.lwd_log_file import LwdLogFileHandler, LwdLogFileSink, LwdLogFileSpec
from vllm.lwd_logger import attach_lwd_log_file_handlers


@dataclass(frozen=True)
class DemoOptions:
    log_dir: Path
    records: int
    max_file_bytes: int
    max_files: int
    worker_count: int
    compress: bool


def _run_process_kind(
    process_kind: str, options: DemoOptions, rank: int | None = None
) -> Path | None:
    """Emulate one engine core or worker process writing its own file."""
    spec = LwdLogFileSpec(
        log_dir=options.log_dir,
        process_kind=process_kind,
        role="edge",
        instance_id=0,
        rank=rank,
        max_file_bytes=options.max_file_bytes,
        max_files=options.max_files,
        compress=options.compress,
    )
    label = process_kind if rank is None else f"{process_kind}-rank{rank}"
    sink = LwdLogFileSink(spec)
    if not sink.start():
        return None
    lwd_logger = logging.getLogger("vllm.lwd")
    file_logger = logging.getLogger("vllm.lwd.file")
    console_level = lwd_logger.level
    handlers = (
        # The demo keeps unmarked LWD INFO in the file to produce enough
        # volume for rotation; a real deployment uses LWD_FILE_LEVEL=WARNING.
        LwdLogFileHandler(sink, logging.INFO, "[lwd] "),
        LwdLogFileHandler(sink, logging.WARNING, ""),
        LwdLogFileHandler(sink, logging.INFO, "[lwd] "),
    )
    try:
        lwd_logger.setLevel(logging.INFO)
        attach_lwd_log_file_handlers(*handlers)
        file_logger.info("%s selected record", label)
        for index in range(options.records):
            lwd_logger.info(
                "%s step=%d payload=%s",
                label,
                index,
                "y" * 160,
            )
            if index % 250 == 0:
                logging.getLogger("vllm").warning(
                    "%s synthetic warning at step %d", process_kind, index
                )
    finally:
        lwd_logger.removeHandler(handlers[0])
        logging.getLogger("vllm").removeHandler(handlers[1])
        file_logger.removeHandler(handlers[2])
        lwd_logger.setLevel(console_level)
        sink.close()
    return sink.path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", default="/tmp/lwd_logs")
    parser.add_argument("--records", type=int, default=6000)
    parser.add_argument("--max-file-bytes", type=int, default=32 * 1024)
    parser.add_argument("--max-files", type=int, default=3)
    parser.add_argument(
        "--worker-count",
        type=int,
        default=4,
        help="Worker ranks to emulate; each writes its own worker/rankN directory.",
    )
    parser.add_argument(
        "--no-compress",
        action="store_true",
        help="Keep rotated files plain; the count limit still applies.",
    )
    args = parser.parse_args()

    options = DemoOptions(
        log_dir=Path(args.log_dir),
        records=args.records,
        max_file_bytes=args.max_file_bytes,
        max_files=args.max_files,
        worker_count=args.worker_count,
        compress=not args.no_compress,
    )
    # Real console logging, so the file can be compared against what a run shows.
    configure_logging(LoggingConfig())
    runs = [("engine_core", None)]
    runs.extend(("worker", rank) for rank in range(options.worker_count))
    written = [
        path
        for path in (_run_process_kind(kind, options, rank) for kind, rank in runs)
        if path is not None
    ]
    print(f"log directory: {options.log_dir}")
    for path in written:
        print(f"current file: {path}")
    for path in sorted(options.log_dir.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(options.log_dir)}  {path.stat().st_size} B")


if __name__ == "__main__":
    main()
