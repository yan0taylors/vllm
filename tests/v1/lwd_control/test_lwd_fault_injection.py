"""LWD 故障注入:默认关闭、第 n 个请求触发、崩溃前每个 logger 的 ERROR 记录."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from vllm.v1.lwd_control.lwd_control_diag import lwd_fault_injection
from vllm.v1.lwd_control.lwd_control_diag.lwd_fault_injection import (
    ERROR_RECORDS_BEFORE_CRASH,
    lwd_inject_fault,
)

VLLM_LOGGER = "vllm.v1.lwd_control.lwd_control_diag.lwd_fault_injection"
LWD_LOGGER = "vllm.lwd"


class _Capture(logging.Handler):
    def __init__(self, records: list[logging.LogRecord]) -> None:
        super().__init__(level=logging.INFO)
        self._records = records

    def emit(self, record: logging.LogRecord) -> None:
        self._records.append(record)


@pytest.fixture
def crashes(monkeypatch) -> list[str]:
    """Record the crash mode instead of killing the test process."""
    modes: list[str] = []
    monkeypatch.setattr(lwd_fault_injection, "_crash", modes.append)
    monkeypatch.setattr(lwd_fault_injection, "_calls", {})
    return modes


@pytest.fixture
def records() -> Iterator[list[logging.LogRecord]]:
    """Capture the vLLM and the LWD logger; neither propagates to the root."""
    captured: list[logging.LogRecord] = []
    handler = _Capture(captured)
    lwd_logger = logging.getLogger(LWD_LOGGER)
    previous_level = lwd_logger.level
    lwd_logger.setLevel(logging.INFO)
    for name in (LWD_LOGGER, "vllm"):
        logging.getLogger(name).addHandler(handler)
    try:
        yield captured
    finally:
        for name in (LWD_LOGGER, "vllm"):
            logging.getLogger(name).removeHandler(handler)
        lwd_logger.setLevel(previous_level)


def test_unset_keeps_the_engine_alive(monkeypatch, crashes, records) -> None:
    monkeypatch.delenv("VLLM_LWD_FAULT_INJECTION", raising=False)
    lwd_inject_fault("cloud_request_notify", "req=a")
    lwd_inject_fault("cloud_request_notify", "req=b")
    assert crashes == []
    assert records == []


@pytest.mark.parametrize("mode", ["abort", "kill"])
def test_crashes_on_the_n_th_request(monkeypatch, crashes, records, mode) -> None:
    """`abort:2` 只在第 2 个请求触发:之前两个 logger 轮流各写 3 条带栈的
    ERROR,最后一条 CRITICAL 写明崩溃方式."""
    monkeypatch.setenv("VLLM_LWD_FAULT_INJECTION", f"{mode}:2")
    lwd_inject_fault("cloud_request_notify", "req=a")
    assert crashes == []
    assert records == []

    lwd_inject_fault("cloud_request_notify", "req=b")
    assert crashes == [mode]
    one_round = [(VLLM_LOGGER, logging.ERROR), (LWD_LOGGER, logging.ERROR)]
    assert [(r.name, r.levelno) for r in records] == one_round * (
        ERROR_RECORDS_BEFORE_CRASH
    ) + [
        (VLLM_LOGGER, logging.CRITICAL),
        (LWD_LOGGER, logging.CRITICAL),
    ]
    errors = [r for r in records if r.levelno == logging.ERROR]
    assert all(r.exc_info is not None for r in errors)
    text = logging.Formatter().format(errors[0])
    assert "cloud_request_notify #2/2 req=b: ERROR 1/3 before the crash" in text
    assert "LwdSimulatedFaultError: simulated corruption step 1" in text
    assert "mode=" + mode in logging.Formatter().format(records[-1])


def test_default_count_is_the_first_request(monkeypatch, crashes) -> None:
    monkeypatch.setenv("VLLM_LWD_FAULT_INJECTION", "abort")
    lwd_inject_fault("cloud_request_notify", "req=a")
    assert crashes == ["abort"]


@pytest.mark.parametrize("value", ["explode", "abort:0", "abort:x", "kill:-1"])
def test_bad_value_is_rejected(monkeypatch, crashes, value) -> None:
    monkeypatch.setenv("VLLM_LWD_FAULT_INJECTION", value)
    with pytest.raises(ValueError, match="VLLM_LWD_FAULT_INJECTION"):
        lwd_inject_fault("cloud_request_notify", "req=a")
    assert crashes == []
