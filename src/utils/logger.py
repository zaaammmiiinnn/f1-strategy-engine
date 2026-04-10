"""
Centralized logging system for the F1 Strategy Engine.
Provides module-specific loggers with file and console handlers.
"""

import logging
import os
from pathlib import Path


_LOG_FORMAT = "%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_initialized = False


def setup_logging(
    level: str = "INFO",
    log_file: str = "logs/f1_strategy.log",
    fmt: str = _LOG_FORMAT,
) -> None:
    """Initialize the root logging configuration (called once)."""
    global _initialized
    if _initialized:
        return

    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter(fmt, datefmt=_DATE_FORMAT))
    root.addHandler(console_handler)

    # File handler
    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(fmt, datefmt=_DATE_FORMAT))
    root.addHandler(file_handler)

    _initialized = True


def get_logger(name: str) -> logging.Logger:
    """Get a module-specific logger. Auto-initializes if needed."""
    if not _initialized:
        setup_logging()
    return logging.getLogger(f"f1engine.{name}")
