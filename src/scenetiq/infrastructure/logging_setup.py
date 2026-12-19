from __future__ import annotations

import inspect
import json
import logging
import os
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from loguru import Record

LOG_DIR = Path("./logs")

_LOG_FILE = "scenetiq.log"
_ROTATION = "10 MB"
_RETENTION = 5
_CONSOLE_FORMAT = "<green>{time:HH:mm:ss}</green> <level>{level: <8}</level> {message}"
_JSON_KEY = "_json"


class _InterceptHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        frame, depth = inspect.currentframe(), 0
        while frame is not None and (depth == 0 or frame.f_code.co_filename == logging.__file__):
            frame = frame.f_back
            depth += 1
        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


def _payload(record: Record) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "time": record["time"].isoformat(timespec="milliseconds"),
        "level": record["level"].name,
        "message": record["message"],
        "module": record["name"],
        "function": record["function"],
        "line": record["line"],
    }
    payload.update((k, v) for k, v in record["extra"].items() if k != _JSON_KEY)
    exception = record["exception"]
    if exception is not None:
        payload["exception"] = "".join(
            traceback.format_exception(exception.type, exception.value, exception.traceback)
        )
    return payload


def _json_format(record: Record) -> str:
    record["extra"][_JSON_KEY] = json.dumps(_payload(record), ensure_ascii=False, default=str)
    return "{extra[" + _JSON_KEY + "]}\n"


def configure_logging() -> None:
    level = os.environ.get("LOGURU_LEVEL", "INFO")
    logger.remove()
    logger.add(sys.stderr, level=level, format=_CONSOLE_FORMAT, backtrace=False, diagnose=False)
    logger.add(
        LOG_DIR / _LOG_FILE,
        level=level,
        format=_json_format,
        rotation=_ROTATION,
        retention=_RETENTION,
        compression="zip",
        encoding="utf-8",
        backtrace=False,
        diagnose=False,
    )
    logging.basicConfig(handlers=[_InterceptHandler()], level=logging.INFO, force=True)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        stdlib = logging.getLogger(name)
        stdlib.handlers = []
        stdlib.propagate = True
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    for name in ("openai", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
