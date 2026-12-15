"""vllm.lwd_logger 接口契约测试。

lwd_control 全量日志已切换到本接口(评审:日志换成最新合入的 lwd
日志接口),此处锚定三条契约:[lwd] 前缀、默认静默(DISABLE)、不向
root 传播(避免与 vllm.logger 双发)。完整链需 vllm.envs(Python>=3.10),
轻量环境模块级跳过。
"""

from __future__ import annotations

import logging

import pytest

try:
    import vllm.lwd_logger as lwd_logger_mod
except Exception:  # pragma: no cover - 轻量环境(见 conftest)
    pytest.skip(
        "vllm.lwd_logger 完整链不可用(需 Python>=3.10)",
        allow_module_level=True,
    )


def test_singleton_silent_by_default_and_no_propagate():
    """默认 VLLM_LWD_LOG_LEVEL=DISABLE:单例级别高于 CRITICAL(info 静默),
    且 propagate=False(不与全局 vllm.logger 双发)。"""
    lwd_logger = lwd_logger_mod.lwd_logger
    assert lwd_logger.propagate is False
    assert lwd_logger.getEffectiveLevel() > logging.CRITICAL
    assert lwd_logger.handlers, "至少挂一个 StreamHandler"


def test_console_format_carries_the_lwd_tag():
    """前缀 "[lwd] " 在控制台格式串里, 记录本身不改: 文件 handler 与 vllm
    logger 共用同一条记录, 改消息会导致重复加前缀。"""
    record = lwd_logger_mod.lwd_logger.makeRecord(
        "vllm.lwd",
        logging.INFO,
        __file__,
        1,
        "hello %s",
        ("world",),
        None,
    )
    console_handlers = [
        handler
        for handler in lwd_logger_mod.lwd_logger.handlers
        if isinstance(
            handler.formatter,
            (lwd_logger_mod.ColoredFormatter, lwd_logger_mod.NewLineFormatter),
        )
    ]
    assert console_handlers, "至少挂一个控制台 handler"
    for handler in console_handlers:
        assert lwd_logger_mod._LWD_MARK in handler.formatter._fmt
    assert record.getMessage() == "hello world"
    assert record.args == ("world",)


def test_file_logger_is_opt_in_and_does_not_propagate():
    """`lwd_file_logger` 固定 INFO 起、自带控制台 handler、不向 vllm.lwd 传播,
    这样同一条记录控制台和文件各写一次, 不会重复。"""
    file_logger = lwd_logger_mod.lwd_file_logger
    assert file_logger.name == "vllm.lwd.file"
    assert file_logger.propagate is False
    assert file_logger.getEffectiveLevel() == logging.INFO
    assert file_logger.handlers, "至少挂一个控制台 handler"
    assert lwd_logger_mod._LWD_MARK in file_logger.handlers[0].formatter._fmt


def test_level_table_disable_above_critical():
    """级别表:disable 映射为 CRITICAL+1(完全静默档),其余取标准值。"""
    levels = lwd_logger_mod._LWD_LOG_LEVELS
    assert levels["DISABLE"] == logging.CRITICAL + 1
    assert levels["INFO"] == logging.INFO
