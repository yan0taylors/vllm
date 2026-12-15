# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-process LWD log files, kept on top of the console log.

Console output only keeps what already reached stdout, so a hung engine core or
worker loses its last seconds. This module writes the records worth keeping
into a file owned by the process itself: the ones a call site sends through
`lwd_file_logger`, plus every WARNING and above. The business thread only
formats the record and puts the text on a bounded queue, while one background
thread writes and rotates by size and another one gzips the rotated files and
deletes the oldest ones.

Every process writes its own file. Two processes sharing a file would interleave
lines and fight over rotation, so the file name carries role, instance, host and
pid, and a forked child reopens its own file as soon as it logs.
"""

import atexit
import contextlib
import gzip
import logging
import os
import queue
import re
import shutil
import socket
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING

import psutil

if TYPE_CHECKING:
    from vllm.config.lwd import LwdConfig


LOG_FILE_ENABLED = True
"""Engine core and worker processes write a file; frontend processes never do."""

LOG_DIR = "/tmp/lwd_logs"
"""Root directory; one subdirectory per process kind below it."""

MAX_FILE_SIZE_MB = 16
"""Size at which the current file is rotated."""

MAX_FILES = 5
"""Compressed files kept per process; the oldest sequence goes first."""

COMPRESS = True
"""gzip rotated files in the background; off keeps them plain, still capped."""

LWD_FILE_LEVEL = logging.WARNING
"""Level of the unmarked LWD records written to the file."""

LWD_FILE_LOGGER_LEVEL = logging.INFO
"""Level of the records a call site sends through `lwd_file_logger`."""

VLLM_FILE_LEVEL = logging.WARNING
"""Level of the vLLM records written to the same file."""

QUEUE_SIZE = 8192
"""Bounded queue between the business threads and the writer thread."""

FLUSH_INTERVAL_S = 1.0
"""Idle time after which the writer flushes, bounding what a hang can lose."""

GZIP_LEVEL = 3
"""Compression level: favour speed, the files are read by humans."""

JOIN_TIMEOUT_S = 5.0
"""How long shutdown waits for the background threads."""

MAX_RUN_DIRS = 2
"""Service start directories kept below `LOG_DIR`; the oldest run goes first."""

RUN_STAMP_ENV = "LWD_LOG_RUN_STAMP"
"""Carries the service start stamp from the frontend down to every child."""

PROCESS_KINDS = ("engine_core", "worker")
"""Directories below `LOG_DIR`; the name matches the tracing process kind."""

_FILE_NAME_RE = re.compile(
    r"^lwd-(?P<role>[a-z]+)-i(?P<instance>\d+)-(?P<host>.+?)-(?P<pid>\d+)"
    r"(?:\.(?P<sequence>\d+))?\.log(?P<state>\.gz\.tmp|\.gz|\.pending)?$"
)

_LWD_MARK = "[lwd] "

_IN_FLIGHT_STATES = (".pending", ".gz.tmp")
"""Rotated files still waiting for the compressor; never counted or deleted."""


@dataclass(frozen=True)
class LwdLogFileSpec:
    """Where one process writes, and how its file is rotated."""

    log_dir: Path
    process_kind: str
    role: str
    instance_id: int
    rank: int | None = None
    run_stamp: str = field(default_factory=lambda: _run_stamp())
    max_file_bytes: int = MAX_FILE_SIZE_MB * 1024 * 1024
    max_files: int = MAX_FILES
    compress: bool = COMPRESS
    queue_size: int = QUEUE_SIZE
    gzip_level: int = GZIP_LEVEL

    @property
    def run_directory(self) -> Path:
        """The directory of this service start; it holds every process of it."""
        return self.log_dir / self.run_stamp

    @property
    def directory(self) -> Path:
        """Where this process writes, below its run directory.

        The layout is `<LOG_DIR>/<start stamp>/<process kind>[/rank N]`. Each
        start gets its own top directory, so a restart in the same container
        never mixes two runs and never deletes the logs of the run that just
        died: that is the run whose last lines explain the restart.
        """
        base = self.run_directory / self.process_kind
        return base if self.rank is None else base / f"rank{self.rank}"

    @property
    def role_info(self) -> str:
        return f"{self.role}-i{self.instance_id}"

    def file_base(self, host: str, pid: int) -> str:
        return f"lwd-{self.role}-i{self.instance_id}-{host}-{pid}"


@dataclass(frozen=True)
class _LwdLogFileName:
    """The parts of a file name this module has to reason about."""

    host: str
    pid: int
    sequence: int | None
    state: str


def _parse_file_name(name: str) -> _LwdLogFileName | None:
    match = _FILE_NAME_RE.match(name)
    if match is None:
        return None
    sequence = match["sequence"]
    return _LwdLogFileName(
        host=match["host"],
        pid=int(match["pid"]),
        sequence=int(sequence) if sequence is not None else None,
        state=match["state"] or "",
    )


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _timestamp_compact() -> str:
    """Second-resolution start stamp: sortable and safe inside a file name."""
    return datetime.now().strftime("%Y%m%dT%H%M%S")


def _run_stamp() -> str:
    """The stamp of this service start, shared by every process it launches."""
    return os.environ.get(RUN_STAMP_ENV) or _timestamp_compact()


def init_lwd_run_stamp() -> str:
    """Stamp the service start once, before any engine core or worker exists.

    The frontend calls this and the children inherit the variable, so one
    service run writes into one directory. A later call keeps the first stamp,
    which is what an engine restarted inside the same frontend needs: it lands
    in the same directory as the run it replaced leaves untouched.

    Returns:
        The stamp, in `%Y%m%dT%H%M%S` form.

    """
    stamp = os.environ.get(RUN_STAMP_ENV)
    if stamp is None:
        stamp = _timestamp_compact()
        os.environ[RUN_STAMP_ENV] = stamp
    return stamp


def _warn_console(message: str) -> None:
    """Report a file log failure where the file log cannot reach.

    Logging through a logger here would recurse into the handler that just
    failed, so this writes to stderr and lets the process carry on.
    """
    print(f"[LWD] {message}", file=sys.stderr)


class LwdLogFileFormatter(logging.Formatter):
    """Record text with a millisecond timestamp and the process identity.

    The "[lwd] " mark lives in the format string rather than in a filter, so the
    vLLM records sharing the same file stay unmarked.
    """

    def __init__(self, role_info: str, mark: str) -> None:
        super().__init__(
            f"%(asctime)s %(levelname)s [{role_info} pid=%(process)d "
            f"thread=%(threadName)s] {mark}%(message)s %(filename)s:%(lineno)d"
        )

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        second = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S")
        return f"{second}.{int(record.msecs):03d}"


class LwdLogFileWriter:
    """The file this process appends to, including size-based rotation.

    Only the writer thread touches it, so it needs no lock of its own.
    """

    def __init__(self, spec: LwdLogFileSpec, on_rotate: Callable[[Path], None]) -> None:
        self._spec = spec
        self._on_rotate = on_rotate
        self._host = socket.gethostname()
        self._pid = os.getpid()
        self._path = spec.directory / f"{self._base_name()}.log"
        self._file: IO[str] | None = None
        self._sequence = 0
        self._bytes = 0

    @property
    def path(self) -> Path:
        return self._path

    def open(self) -> None:
        self._sequence = self._next_sequence()
        self._file = open(self._path, "a", encoding="utf-8")  # noqa: SIM115
        self._bytes = self._path.stat().st_size
        self._write_header()

    def write(self, text: str) -> None:
        payload = text + "\n"
        size = len(payload.encode("utf-8"))
        if self._bytes and self._bytes + size > self._spec.max_file_bytes:
            self._rotate()
        assert self._file is not None
        self._file.write(payload)
        self._bytes += size

    def flush(self) -> None:
        if self._file is not None:
            self._file.flush()

    def close(self) -> None:
        if self._file is None:
            return
        try:
            self._file.flush()
        finally:
            self._file.close()
            self._file = None

    def _base_name(self) -> str:
        return self._spec.file_base(self._host, self._pid)

    def _rotate(self) -> None:
        self.close()
        pending = self._path.with_name(
            f"{self._base_name()}.{self._sequence:04d}.log.pending"
        )
        self._sequence += 1
        os.replace(self._path, pending)
        self._file = open(self._path, "w", encoding="utf-8")  # noqa: SIM115
        self._bytes = 0
        self._write_header()
        self._on_rotate(pending)

    def _write_header(self) -> None:
        self.write(
            f"# lwd file log process={self._spec.process_kind} "
            f"role={self._spec.role_info} pid={self._pid} host={self._host} "
            f"opened={_timestamp()} max_file_size={self._spec.max_file_bytes} "
            f"max_files={self._spec.max_files} compress={self._spec.compress} "
            f"gzip_level={self._spec.gzip_level}"
        )

    def _next_sequence(self) -> int:
        highest = 0
        for path in self._spec.directory.iterdir():
            parsed = _parse_file_name(path.name)
            if parsed is not None and parsed.sequence is not None:
                highest = max(highest, parsed.sequence)
        return highest + 1


class LwdLogFileCompressor:
    """Give rotated files their final form, and keep only the newest ones.

    With compression on, that means gzip into `<base>.<seq>.log.gz`; with it off,
    the rotated file is only renamed to `<base>.<seq>.log`. Either way the count
    limit applies to the rotated files of this process, so turning compression
    off never lets them pile up.
    """

    def __init__(self, spec: LwdLogFileSpec) -> None:
        self._spec = spec
        self._base_name = spec.file_base(socket.gethostname(), os.getpid())
        self._queue: queue.Queue[Path | None] = queue.Queue()
        self._thread = threading.Thread(
            target=self._loop, name="LwdLogFileCompressor", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def submit(self, pending: Path) -> None:
        self._queue.put(pending)

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=JOIN_TIMEOUT_S)

    def _loop(self) -> None:
        while True:
            pending = self._queue.get()
            if pending is None:
                return
            try:
                self._finish(pending)
            except OSError as exc:
                _warn_console(f"cannot finish rotated file {pending}: {exc}")
            try:
                self._drop_old_files()
            except OSError as exc:
                _warn_console(f"cannot drop old log files: {exc}")

    def _finish(self, pending: Path) -> None:
        if not self._spec.compress:
            os.replace(
                pending, pending.with_name(pending.name.removesuffix(".pending"))
            )
            return
        self._compress(pending)

    def _compress(self, pending: Path) -> None:
        name = pending.name.removesuffix(".pending")
        target = pending.with_name(f"{name}.gz")
        partial = pending.with_name(f"{name}.gz.tmp")
        with (
            open(pending, "rb") as source,
            gzip.open(partial, "wb", compresslevel=self._spec.gzip_level) as compressed,
        ):
            shutil.copyfileobj(source, compressed)
        os.replace(partial, target)
        pending.unlink()

    def _drop_old_files(self) -> None:
        rotated: list[tuple[int, Path]] = []
        for path in self._spec.directory.iterdir():
            parsed = _parse_file_name(path.name)
            if parsed is None or parsed.sequence is None:
                continue
            if parsed.state in _IN_FLIGHT_STATES:
                continue
            if not path.name.startswith(f"{self._base_name}."):
                continue
            rotated.append((parsed.sequence, path))
        excess = len(rotated) - self._spec.max_files
        if excess <= 0:
            return
        rotated.sort()
        for _, path in rotated[:excess]:
            path.unlink(missing_ok=True)


class LwdLogFileQueue:
    """Bounded hand-off between the business threads and the writer thread.

    A record that arrives when the queue is full is dropped and counted instead
    of waiting, so a slow disk never blocks the caller and the writer can still
    report how many records were lost.
    """

    def __init__(self, capacity: int) -> None:
        self._queue: queue.Queue[tuple[int, str]] = queue.Queue(capacity)
        self._lock = threading.Lock()
        self._dropped = 0

    def put(self, levelno: int, text: str) -> None:
        try:
            self._queue.put_nowait((levelno, text))
        except queue.Full:
            with self._lock:
                self._dropped += 1

    def get(self, timeout: float) -> tuple[int, str]:
        return self._queue.get(timeout=timeout)

    def get_nowait(self) -> tuple[int, str]:
        return self._queue.get_nowait()

    def take_dropped(self) -> int:
        with self._lock:
            dropped, self._dropped = self._dropped, 0
        return dropped


class LwdLogFileSink:
    """Queue, writer thread and compression thread of one process.

    `write_line` is what the handlers call: it never touches the disk. The disk
    work happens in the two daemon threads started by `start`.
    """

    def __init__(self, spec: LwdLogFileSpec) -> None:
        self._spec = spec
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._enabled = False
        self._queue = LwdLogFileQueue(spec.queue_size)
        self._stop = threading.Event()
        self._writer: LwdLogFileWriter | None = None
        self._writer_thread: threading.Thread | None = None
        self._compressor = LwdLogFileCompressor(spec)

    @property
    def role_info(self) -> str:
        return self._spec.role_info

    @property
    def path(self) -> Path | None:
        return self._writer.path if self._writer is not None else None

    def start(self) -> bool:
        """Open the file and start the threads; False leaves file logging off."""
        self._enabled = False
        if not self._prepare_directory():
            return False
        self._writer = LwdLogFileWriter(self._spec, self._compressor.submit)
        try:
            self._writer.open()
        except OSError as exc:
            _warn_console(f"file log disabled, cannot open {self._writer.path}: {exc}")
            return False
        self._compressor.start()
        self._writer_thread = threading.Thread(
            target=self._writer_loop, name="LwdLogFileWriter", daemon=True
        )
        self._writer_thread.start()
        self._enabled = True
        return True

    def write_line(self, text: str, levelno: int) -> None:
        if not self._enabled:
            return
        if os.getpid() != self._pid:
            self._restart_after_fork()
        self._queue.put(levelno, text)

    def close(self) -> None:
        with self._lock:
            if not self._enabled:
                return
            self._enabled = False
            self._stop.set()
        if self._writer_thread is not None:
            self._writer_thread.join(timeout=JOIN_TIMEOUT_S)
        self._compressor.close()

    def _prepare_directory(self) -> bool:
        try:
            self._spec.directory.mkdir(parents=True, exist_ok=True)
            _discard_partial_files(self._spec.directory)
            _drop_old_runs(self._spec.log_dir, MAX_RUN_DIRS)
        except OSError as exc:
            _warn_console(
                f"file log disabled, cannot use {self._spec.directory}: {exc}"
            )
            return False
        return True

    def _restart_after_fork(self) -> None:
        with self._lock:
            if os.getpid() == self._pid:
                return
            self._pid = os.getpid()
            self._discard_inherited_state()
            self.start()

    def _discard_inherited_state(self) -> None:
        """A forked child inherits the parent's handle, threads and queue."""
        if self._writer is not None:
            with contextlib.suppress(OSError):
                self._writer.close()
        self._writer = None
        self._writer_thread = None
        self._compressor = LwdLogFileCompressor(self._spec)
        self._queue = LwdLogFileQueue(self._spec.queue_size)
        self._stop = threading.Event()

    def _writer_loop(self) -> None:
        writer = self._writer
        assert writer is not None
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=FLUSH_INTERVAL_S)
            except queue.Empty:
                if not self._flush(writer):
                    return
                continue
            if not self._write_item(writer, item):
                return
        self._drain(writer)

    def _write_item(self, writer: LwdLogFileWriter, item: tuple[int, str]) -> bool:
        levelno, text = item
        try:
            self._report_dropped(writer)
            writer.write(text)
            if levelno >= logging.WARNING:
                writer.flush()
        except OSError as exc:
            self._disable(exc)
            return False
        return True

    def _flush(self, writer: LwdLogFileWriter) -> bool:
        try:
            writer.flush()
        except OSError as exc:
            self._disable(exc)
            return False
        return True

    def _drain(self, writer: LwdLogFileWriter) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if not self._write_item(writer, item):
                return
        try:
            writer.close()
        except OSError as exc:
            _warn_console(f"closing {writer.path} failed: {exc}")

    def _report_dropped(self, writer: LwdLogFileWriter) -> None:
        """Write how many records the full queue lost since the last report."""
        dropped = self._queue.take_dropped()
        if not dropped:
            return
        writer.write(
            f"{_timestamp()} WARNING [{self._spec.role_info} pid={self._pid} "
            f"thread={threading.current_thread().name}] {_LWD_MARK}file log queue "
            f"full, dropped {dropped} records"
        )

    def _disable(self, exc: BaseException) -> None:
        self._enabled = False
        self._stop.set()
        _warn_console(f"file log disabled after write failure: {exc}")
        if self._writer is not None:
            with contextlib.suppress(OSError):
                self._writer.close()


class LwdLogFileHandler(logging.Handler):
    """Format a record in the business thread and queue the text.

    The record itself is not kept: the queue holds the finished line, so no
    object of the calling code stays referenced while the writer is busy.
    """

    def __init__(self, sink: LwdLogFileSink, level: int, mark: str) -> None:
        super().__init__(level)
        self._sink = sink
        self.setFormatter(LwdLogFileFormatter(sink.role_info, mark))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._sink.write_line(self.format(record), record.levelno)
        except Exception:
            self.handleError(record)


def _discard_partial_files(directory: Path) -> None:
    """Drop half-written compressed files; they can never be read back."""
    for path in directory.iterdir():
        parsed = _parse_file_name(path.name)
        if parsed is not None and parsed.state == ".gz.tmp":
            path.unlink(missing_ok=True)


def _holds_live_files(directory: Path) -> bool:
    """True when anything below this run directory may still be in use.

    Files of another host always count as live: their pids mean nothing here,
    so this host has no right to delete them.
    """
    host = socket.gethostname()
    for path in directory.rglob("*"):
        if not path.is_file():
            continue
        parsed = _parse_file_name(path.name)
        if parsed is None or parsed.host != host or psutil.pid_exists(parsed.pid):
            return True
    return False


def _drop_old_runs(log_dir: Path, keep: int) -> None:
    """Delete the start directories older than the newest `keep` ones.

    A directory that still holds files of a live process is skipped: another
    process of that run may be writing there.
    """
    runs = sorted(path for path in log_dir.iterdir() if path.is_dir())
    for path in runs[: max(0, len(runs) - keep)]:
        if not _holds_live_files(path):
            shutil.rmtree(path, ignore_errors=True)


_sink: LwdLogFileSink | None = None


def configure_lwd_log_file(
    lwd_config: "LwdConfig | None", process_kind: str, rank: int | None = None
) -> None:
    """Start the file log of this process and register its shutdown.

    Args:
        lwd_config: Resolved LWD config of this process, or None for a plain
            vLLM deployment, which writes no file.
        process_kind: "engine_core" or "worker"; picks the subdirectory. The
            process entry passes its own kind, so no code has to guess it.
        rank: Worker rank, which becomes its own subdirectory below `worker/` so
            every TP rank keeps its files and rotations apart. Engine core
            passes None and writes into `engine_core/` directly.

    Raises:
        ValueError: If `process_kind` is not a known process kind, or if a
            worker comes without a rank.

    """
    global _sink
    if not LOG_FILE_ENABLED or lwd_config is None or _sink is not None:
        return
    if process_kind not in PROCESS_KINDS:
        raise ValueError(
            f"Unknown LWD log process kind {process_kind!r}; "
            f"expected one of {PROCESS_KINDS}."
        )
    if process_kind == "worker" and rank is None:
        raise ValueError("A worker needs its rank: each rank writes its own directory.")
    sink = LwdLogFileSink(
        LwdLogFileSpec(
            log_dir=Path(LOG_DIR),
            process_kind=process_kind,
            role=lwd_config.role,
            instance_id=lwd_config.instance_id,
            rank=rank,
        )
    )
    if not sink.start():
        return
    _sink = sink
    from vllm.lwd_logger import attach_lwd_log_file_handlers

    attach_lwd_log_file_handlers(
        LwdLogFileHandler(sink, LWD_FILE_LEVEL, _LWD_MARK),
        LwdLogFileHandler(sink, VLLM_FILE_LEVEL, ""),
        LwdLogFileHandler(sink, LWD_FILE_LOGGER_LEVEL, _LWD_MARK),
    )
    atexit.register(shutdown_lwd_log_file)


def lwd_log_file_path() -> str | None:
    """Path of the file this process writes, or None when file logging is off.

    Later DFX means (thread stacks, state snapshots) can drop their output next
    to the log file with this.
    """
    if _sink is None:
        return None
    path = _sink.path
    return str(path) if path is not None else None


def shutdown_lwd_log_file() -> None:
    """Drain the queue, flush, close the file and stop the background threads."""
    global _sink
    sink, _sink = _sink, None
    if sink is not None:
        sink.close()
