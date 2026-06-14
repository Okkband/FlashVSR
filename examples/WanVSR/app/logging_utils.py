import json
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any


_CONFIGURED_LOGGERS: set[str] = set()


def get_logger(name: str, root_dir: Path) -> logging.Logger:
    logger = logging.getLogger(name)
    if name in _CONFIGURED_LOGGERS:
        return logger

    logs_dir = root_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "service.log"
    max_bytes = int(os.environ.get("APP_LOG_MAX_BYTES", str(20 * 1024 * 1024)))
    backup_count = int(os.environ.get("APP_LOG_BACKUP_COUNT", "5"))

    handler = RotatingFileHandler(
        filename=str(log_path),
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    handler.setFormatter(formatter)

    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    logger.propagate = False
    _CONFIGURED_LOGGERS.add(name)
    return logger


def log_event(logger: logging.Logger, event: str, **fields: Any) -> None:
    payload = {"event": event, **fields}
    try:
        logger.info(json.dumps(payload, ensure_ascii=False, default=str))
    except Exception:
        logger.info('{"event":"%s","note":"failed_to_serialize_payload"}', event)


_BANNER_WIDTH = int(os.environ.get("APP_LOG_BANNER_WIDTH", "100"))


def log_banner(
    logger: logging.Logger,
    title: str,
    fields: "dict[str, Any] | None" = None,
    *,
    char: str = "=",
) -> None:
    width = max(40, _BANNER_WIDTH)
    border = char * width

    lines: list[str] = ["", border, title]
    if fields:
        max_key = max((len(str(k)) for k in fields.keys()), default=0)
        for k, v in fields.items():
            lines.append(f"  {str(k).ljust(max_key)} : {v}")
    lines.append(border)

    logger.info("\n".join(lines))
