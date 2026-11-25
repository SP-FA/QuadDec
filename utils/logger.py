import time
from typing import Optional, Union
from pathlib import Path

import logging
from logging import FileHandler

PathLike = Union[str, Path]
DEFAULT_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


class MultilineAlignFormatter(logging.Formatter):
    """多行日志时，续行左侧补空格，与首行消息正文对齐。

    假定格式串里 ``%(message)s`` 在最后（与 ``DEFAULT_FORMAT`` 一致），否则前缀长度推断可能不准。
    """
    def formatMessage(self, record: logging.LogRecord):
        msg = record.message
        try:
            lines = msg.splitlines()
            if len(lines) <= 1:
                return super().formatMessage(record)
            
            record.message = lines[0]
            first = super().formatMessage(record)
            prefix_len = len(first) - len(lines[0])
            if prefix_len < 0:
                prefix_len = 0
            indent = " " * prefix_len
            rest = "\n".join(indent + l for l in lines[1:])
            return f"{first}\n{rest}"
        finally:
            record.message = msg


class DistTimeLogger(logging.Logger):
    """适配分布式训练"""
    def __init__(self, name: str, level: int=logging.NOTSET):
        super().__init__(name, level)
        self._timers = {}
    
    def start_timer(self, rank: int, name: str):
        if rank != 0: return
        self._timers[name] = time.perf_counter()
    
    def stop_timer(
        self,
        rank: int,
        name: str,
        message: Optional[str]=None,
        level: int=logging.INFO,
        reset: bool=True,
    ):
        if rank != 0: return
        if name not in self._timers:
            self.warning(f"计时器 '{name}' 不存在或已被停止")
            return None

        elapsed = time.perf_counter() - self._timers[name]
        if message:
            self.log(level, f"{message} | 耗时：{elapsed:.4f}s")

        if reset: del self._timers[name]
        return elapsed


logging.setLoggerClass(DistTimeLogger)


def _add_file_handler(
    logger: logging.Logger,
    path: Path,
    level: int,
    formatter: logging.Formatter,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = FileHandler(path, encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(formatter)
    logger.addHandler(handler)


def get_logger(
    name: str,
    log_dir: PathLike,
    log_name: str,
    level: int = logging.DEBUG,
    console: bool = True,
    console_level: int = logging.INFO,
    fmt: str = DEFAULT_FORMAT,
    aggregate_log: Optional[PathLike] = None,
) -> logging.Logger:
    """为调用模块创建 logger，日志写入 ``log_dir / log_name``。

    典型用法：``get_logger(__name__, LOGS_DIR, log_name="vero_email.log")``

    Args:
        name: 一般传入 ``__name__``，便于区分日志来源
        log_dir: 日志目录（不存在则创建）
        log_name: 日志文件名
        level: 文件与 logger 的基准级别（控制台可用 ``console_level`` 单独控制）
        console: 是否同时输出到控制台
        console_level: 控制台最低级别
        fmt: 自定义格式字符串
        aggregate_log: 可选的聚合日志路径（如 ``<run_dir>/run.log``）。设置后，
            本 logger 的消息会同时追加到该文件；与主日志路径相同时自动跳过，
            避免重复写入。
    """
    logger = logging.getLogger(name)
    if logger.handlers: return logger

    logger.setLevel(level)
    logger.propagate = False

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_name

    formatter = MultilineAlignFormatter(fmt)
    _add_file_handler(logger, log_path, level, formatter)

    if aggregate_log is not None:
        aggregate_path = Path(aggregate_log)
        try:
            same_path = aggregate_path.resolve() == log_path.resolve()
        except OSError:
            same_path = aggregate_path.absolute() == log_path.absolute()
        if not same_path:
            _add_file_handler(logger, aggregate_path, level, formatter)

    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(console_level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger
