"""Shared logging utilities for SCMPC longitudinal project."""

from __future__ import annotations

import logging
from pathlib import Path

_PROJECT_LOGGER_NAME = "scmpc_longitudinal"
_DEFAULT_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


def configure_project_logging(
    *,
    level: int = logging.INFO,
    log_file: Path | str | None = None,
) -> logging.Logger:
    """Configure the project root logger once and return it.

    This sets console logging and optional file logging.
    """

    logger = logging.getLogger(_PROJECT_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        # Keep existing handlers but allow level updates.
        for handler in logger.handlers:
            handler.setLevel(level)
        if log_file is not None:
            add_project_file_handler(log_file, level=level)
        return logger

    formatter = logging.Formatter(_DEFAULT_FORMAT, datefmt=_DEFAULT_DATEFMT)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        file_path = Path(log_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def add_project_file_handler(log_file: Path | str, *, level: int = logging.INFO) -> None:
    """Attach an extra file handler if not already present."""

    logger = logging.getLogger(_PROJECT_LOGGER_NAME)
    file_path = Path(log_file).resolve()

    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            try:
                existing = Path(handler.baseFilename).resolve()
            except Exception:
                continue
            if existing == file_path:
                return

    formatter = logging.Formatter(_DEFAULT_FORMAT, datefmt=_DEFAULT_DATEFMT)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(file_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the project namespace."""

    root = logging.getLogger(_PROJECT_LOGGER_NAME)
    if not root.handlers:
        configure_project_logging()
    return logging.getLogger(f"{_PROJECT_LOGGER_NAME}.{name}")
