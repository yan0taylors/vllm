# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Behaviour of the per-process LWD file log: rotation, retention, wiring."""

import gzip
import logging
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import vllm.lwd_log_file as log_file
from vllm.lwd_log_file import (
    LwdLogFileHandler,
    LwdLogFileQueue,
    LwdLogFileSink,
    LwdLogFileSpec,
)
from vllm.lwd_logger import attach_lwd_log_file_handlers


def _spec(tmp_path: Path, **overrides: Any) -> LwdLogFileSpec:
    params: dict[str, Any] = {
        "log_dir": tmp_path,
        "process_kind": "worker",
        "role": "edge",
        "instance_id": 0,
        "rank": 0,
        "max_file_bytes": 4096,
        "max_files": 2,
    }
    params.update(overrides)
    return LwdLogFileSpec(**params)


def _sequence(path: Path) -> int:
    return int(path.name.rsplit(".log.gz", 1)[0].rsplit(".", 1)[1])


def _sequence_plain(path: Path) -> int:
    return int(path.name.removesuffix(".log").rsplit(".", 1)[1])


def _read_gzip(path: Path) -> str:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return handle.read()


def _finished_process_pid() -> int:
    """A pid that no longer runs on this host."""
    output = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(output.stdout.strip())


def test_rotated_file_is_gzipped_and_keeps_its_records(tmp_path: Path) -> None:
    """A rotation leaves a compressed file behind, never a .pending one."""
    sink = LwdLogFileSink(_spec(tmp_path, max_file_bytes=600))
    assert sink.start()
    sink.write_line("first record " + "x" * 230, logging.INFO)
    sink.write_line("second record " + "x" * 230, logging.INFO)
    sink.close()
    assert sink.path is not None

    directory = sink.path.parent
    assert not list(directory.glob("*.pending"))
    assert not list(directory.glob("*.tmp"))
    assert "second record" in sink.path.read_text()

    compressed = list(directory.glob("*.log.gz"))
    assert len(compressed) == 1
    assert "first record" in _read_gzip(compressed[0])


def test_rotated_files_stay_plain_and_capped_when_compression_is_off(
    tmp_path: Path,
) -> None:
    """Turning compression off keeps the count limit; nothing stays .pending."""
    sink = LwdLogFileSink(
        _spec(tmp_path, max_file_bytes=300, max_files=2, compress=False)
    )
    assert sink.start()
    for index in range(30):
        sink.write_line(f"record {index:02d} " + "x" * 180, logging.INFO)
    sink.close()
    assert sink.path is not None

    directory = sink.path.parent
    assert not list(directory.glob("*.pending"))
    assert not list(directory.glob("*.gz"))

    rotated = sorted(directory.glob("*.log"))
    rotated = [path for path in rotated if path != sink.path]
    kept = sorted(_sequence_plain(path) for path in rotated)
    assert len(kept) == 2
    assert kept[1] == kept[0] + 1

    surviving = sink.path.read_text() + "".join(path.read_text() for path in rotated)
    assert "record 00 " not in surviving
    assert "record 29 " in surviving


def test_only_the_newest_files_survive_the_size_limit(tmp_path: Path) -> None:
    """Past `max_files` rotations, the oldest sequences are deleted."""
    sink = LwdLogFileSink(_spec(tmp_path, max_file_bytes=300, max_files=2))
    assert sink.start()
    for index in range(30):
        sink.write_line(f"record {index:02d} " + "x" * 180, logging.INFO)
    sink.close()
    assert sink.path is not None

    compressed = sorted(sink.path.parent.glob("*.log.gz"))
    kept = sorted(_sequence(path) for path in compressed)
    assert len(kept) == 2
    assert kept[1] == kept[0] + 1

    surviving = sink.path.read_text() + "".join(_read_gzip(path) for path in compressed)
    assert "record 00 " not in surviving
    assert "record 29 " in surviving


def test_line_carries_millisecond_time_level_and_process_identity(
    tmp_path: Path,
) -> None:
    """The file keeps a self-contained line: when, how bad, who, where."""
    sink = LwdLogFileSink(_spec(tmp_path))
    assert sink.start()
    handler = LwdLogFileHandler(sink, logging.INFO, "[lwd] ")
    lwd_logger = logging.getLogger("vllm.lwd")
    previous_level = lwd_logger.level
    lwd_logger.setLevel(logging.INFO)
    lwd_logger.addHandler(handler)
    try:
        lwd_logger.warning("hello %s", "world")
    finally:
        lwd_logger.removeHandler(handler)
        lwd_logger.setLevel(previous_level)
    sink.close()

    assert sink.path is not None
    line = next(
        text for text in sink.path.read_text().splitlines() if "hello world" in text
    )
    assert re.match(
        r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3} WARNING "
        rf"\[edge-i0 pid={os.getpid()} thread=MainThread\] \[lwd\] hello world "
        r".+:\d+$",
        line,
    )


def test_each_process_kind_and_worker_rank_writes_its_own_subdirectory(
    tmp_path: Path,
) -> None:
    """Under one start: engine core at the top, workers below their rank."""
    stamp = "20260101T000000"
    engine_core = LwdLogFileSink(
        _spec(tmp_path, process_kind="engine_core", rank=None, run_stamp=stamp)
    )
    rank_zero = LwdLogFileSink(_spec(tmp_path, rank=0, run_stamp=stamp))
    rank_three = LwdLogFileSink(_spec(tmp_path, rank=3, run_stamp=stamp))
    written = []
    for sink in (engine_core, rank_zero, rank_three):
        assert sink.start()
        sink.write_line("record", logging.INFO)
        sink.close()
        assert sink.path is not None
        written.append(sink.path)

    assert written[0].parent == tmp_path / stamp / "engine_core"
    assert written[1].parent == tmp_path / stamp / "worker" / "rank0"
    assert written[2].parent == tmp_path / stamp / "worker" / "rank3"
    assert written[2].name.startswith("lwd-edge-i0-")


def test_each_start_gets_its_own_run_directory(tmp_path: Path) -> None:
    """A restart into the same container must not reuse the previous run."""
    first = LwdLogFileSink(_spec(tmp_path, run_stamp="20260101T000000"))
    second = LwdLogFileSink(_spec(tmp_path, run_stamp="20260102T000000"))
    for sink in (first, second):
        assert sink.start()
        sink.write_line("record", logging.INFO)
        sink.close()
        assert sink.path is not None

    assert first.path is not None
    assert first.path.relative_to(tmp_path).parts[:3] == (
        "20260101T000000",
        "worker",
        "rank0",
    )
    assert second.path is not None
    assert second.path.relative_to(tmp_path).parts[:3] == (
        "20260102T000000",
        "worker",
        "rank0",
    )
    assert first.path != second.path
    assert first.path.exists() and second.path.exists()


def test_one_service_start_puts_every_process_in_one_run_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The frontend stamps once, so its engine core and workers share the dir."""
    monkeypatch.delenv(log_file.RUN_STAMP_ENV, raising=False)
    stamp = log_file.init_lwd_run_stamp()
    engine_core = LwdLogFileSink(_spec(tmp_path, process_kind="engine_core", rank=None))
    rank_three = LwdLogFileSink(_spec(tmp_path, rank=3))
    for sink in (engine_core, rank_three):
        assert sink.start()
        sink.write_line("record", logging.INFO)
        sink.close()
        assert sink.path is not None

    assert engine_core.path is not None
    assert engine_core.path.parent == tmp_path / stamp / "engine_core"
    assert rank_three.path is not None
    assert rank_three.path.parent == tmp_path / stamp / "worker" / "rank3"


def test_the_run_stamp_lasts_for_the_whole_frontend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later call keeps the stamp, so a restarted engine stays in this run."""
    monkeypatch.delenv(log_file.RUN_STAMP_ENV, raising=False)
    stamp = log_file.init_lwd_run_stamp()
    monkeypatch.setattr(log_file, "_timestamp_compact", lambda: "20990101T000000")
    assert log_file.init_lwd_run_stamp() == stamp


def test_old_run_directories_are_dropped_and_live_ones_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the newest starts stay, and a start with a live pid is never removed."""
    monkeypatch.setattr(log_file, "MAX_RUN_DIRS", 2)
    dead = f"lwd-edge-i0-{socket.gethostname()}-{_finished_process_pid()}"
    live = f"lwd-edge-i0-{socket.gethostname()}-{os.getpid()}"
    for name, file_name in (
        ("20200101T000000", f"{dead}.log"),
        ("20200102T000000", f"{live}.log"),
    ):
        leaf = tmp_path / name / "worker" / "rank0"
        leaf.mkdir(parents=True)
        (leaf / file_name).write_text("previous run\n")

    sink = LwdLogFileSink(_spec(tmp_path, run_stamp="20260101T000000"))
    assert sink.start()
    sink.close()
    assert sink.path is not None

    remaining = sorted(path.name for path in tmp_path.iterdir())
    assert remaining == ["20200102T000000", "20260101T000000"]
    assert (tmp_path / "20200102T000000" / "worker" / "rank0" / f"{live}.log").exists()
    assert sink.path.exists()


def test_a_log_directory_that_cannot_be_created_only_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A broken log directory must never stop the process from starting."""
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a directory")

    sink = LwdLogFileSink(_spec(blocker))
    assert sink.start() is False
    sink.write_line("dropped on the floor", logging.INFO)
    sink.close()

    assert "file log disabled" in capsys.readouterr().err


def test_full_queue_drops_and_counts_records() -> None:
    """A slow disk loses records instead of blocking, and the loss is counted."""
    queue = LwdLogFileQueue(2)
    queue.put(logging.INFO, "first")
    queue.put(logging.INFO, "second")
    queue.put(logging.INFO, "third")

    assert queue.take_dropped() == 1
    assert queue.take_dropped() == 0
    assert queue.get_nowait() == (logging.INFO, "first")


def test_file_logger_writes_when_the_console_is_disabled(tmp_path: Path) -> None:
    """VLLM_LWD_LOG_LEVEL=DISABLE silences the console, not `lwd_file_logger`."""
    sink = LwdLogFileSink(_spec(tmp_path))
    assert sink.start()
    file_logger = logging.getLogger("vllm.lwd.file")
    file_level = file_logger.level
    try:
        attach_lwd_log_file_handlers(
            LwdLogFileHandler(sink, logging.WARNING, "[lwd] "),
            LwdLogFileHandler(sink, logging.WARNING, ""),
            LwdLogFileHandler(sink, logging.INFO, "[lwd] "),
        )
        assert file_logger.level == logging.INFO
        file_logger.info("selected info record")
    finally:
        for handler in list(file_logger.handlers):
            if isinstance(handler, LwdLogFileHandler):
                file_logger.removeHandler(handler)
        file_logger.setLevel(file_level)
    sink.close()

    assert sink.path is not None
    assert "[lwd] selected info record" in sink.path.read_text()


def test_only_selected_and_warning_records_reach_the_file(tmp_path: Path) -> None:
    """Unmarked LWD INFO stays on the console; WARNING and the file logger go in."""
    sink = LwdLogFileSink(_spec(tmp_path))
    assert sink.start()
    lwd_logger = logging.getLogger("vllm.lwd")
    file_logger = logging.getLogger("vllm.lwd.file")
    vllm_logger = logging.getLogger("vllm")
    levels = (lwd_logger.level, file_logger.level, vllm_logger.level)
    try:
        attach_lwd_log_file_handlers(
            LwdLogFileHandler(sink, logging.WARNING, "[lwd] "),
            LwdLogFileHandler(sink, logging.WARNING, ""),
            LwdLogFileHandler(sink, logging.INFO, "[lwd] "),
        )
        lwd_logger.setLevel(logging.INFO)
        vllm_logger.setLevel(logging.INFO)
        lwd_logger.info("unselected info record")
        lwd_logger.warning("lwd warning record")
        file_logger.info("selected info record")
        vllm_logger.info("vllm info record")
        vllm_logger.warning("vllm warning record")
    finally:
        for logger in (lwd_logger, file_logger, vllm_logger):
            for handler in list(logger.handlers):
                if isinstance(handler, LwdLogFileHandler):
                    logger.removeHandler(handler)
        lwd_logger.setLevel(levels[0])
        file_logger.setLevel(levels[1])
        vllm_logger.setLevel(levels[2])
    sink.close()

    assert sink.path is not None
    text = sink.path.read_text()
    assert "unselected info record" not in text
    assert "[lwd] lwd warning record" in text
    assert "[lwd] selected info record" in text
    assert "vllm info record" not in text
    assert "vllm warning record" in text


@pytest.mark.skipif(sys.platform == "win32", reason="fork is POSIX only")
def test_forked_child_reopens_its_own_file(tmp_path: Path) -> None:
    """A child never appends to the file the parent opened."""
    sink = LwdLogFileSink(_spec(tmp_path))
    assert sink.start()
    sink.write_line("parent before fork", logging.INFO)
    child = os.fork()
    if child == 0:
        try:
            sink.write_line("child record", logging.INFO)
            sink.close()
        finally:
            os._exit(0)
    os.waitpid(child, 0)
    sink.write_line("parent after fork", logging.INFO)
    sink.close()

    files = sorted(sink.path.parent.glob("*.log")) if sink.path else []
    assert len(files) == 2
    child_text = next(
        text for text in (path.read_text() for path in files) if "child record" in text
    )
    assert "parent after fork" not in child_text
