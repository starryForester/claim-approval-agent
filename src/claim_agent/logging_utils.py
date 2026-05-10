"""Project-wide logging configuration."""

from __future__ import annotations

import logging
import os


def get_logger(name: str = "claim_agent") -> logging.Logger:
    """Return a configured logger.

    Idempotent: calling multiple times does not add duplicate handlers.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    level = os.getenv("LOG_LEVEL", "INFO").upper()
    logger.setLevel(level)

    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)
    logger.propagate = False
    return logger
