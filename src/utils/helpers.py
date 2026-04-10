"""
Shared utility functions for the F1 Strategy Engine.
"""

import time
import functools
from pathlib import Path
from typing import Any, Dict

import yaml

from .logger import get_logger, setup_logging

logger = get_logger("utils")

_CONFIG_CACHE: Dict[str, Any] = {}


def load_config(config_path: str = None) -> Dict[str, Any]:
    """
    Load YAML configuration file with caching.
    
    Args:
        config_path: Path to YAML config file. Defaults to config/settings.yaml
        
    Returns:
        Configuration dictionary
    """
    if config_path is None:
        # Walk up to find config relative to project root
        config_path = str(
            Path(__file__).resolve().parent.parent.parent / "config" / "settings.yaml"
        )

    if config_path in _CONFIG_CACHE:
        return _CONFIG_CACHE[config_path]

    config_file = Path(config_path)
    if not config_file.exists():
        logger.warning(f"Config file not found: {config_path}. Using defaults.")
        return {}

    with open(config_file, "r") as f:
        config = yaml.safe_load(f)

    _CONFIG_CACHE[config_path] = config

    # Initialize logging from config
    log_conf = config.get("logging", {})
    setup_logging(
        level=log_conf.get("level", "INFO"),
        log_file=log_conf.get("log_file", "logs/f1_strategy.log"),
        fmt=log_conf.get("format", None),
    )

    logger.info(f"Configuration loaded from {config_path}")
    return config


def timer_decorator(func):
    """Decorator to measure and log function execution time."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"{func.__qualname__} completed in {elapsed:.2f}s")
        return result

    return wrapper


def compound_to_color(compound: str) -> str:
    """Map tire compound to F1 official color."""
    colors = {
        "SOFT": "#FF3333",
        "MEDIUM": "#FFC300",
        "HARD": "#FFFFFF",
        "INTERMEDIATE": "#39B54A",
        "WET": "#00AEEF",
        "UNKNOWN": "#888888",
    }
    return colors.get(compound.upper(), "#888888")


def format_lap_time(seconds: float) -> str:
    """Convert seconds to M:SS.mmm format."""
    if seconds is None or seconds <= 0:
        return "N/A"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}:{secs:06.3f}"


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a value between min and max."""
    return max(min_val, min(value, max_val))
