"""Logging configuration utilities for Noise Studio."""

from __future__ import annotations

import logging

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def get_logger(name: str = "noise_studio") -> logging.Logger:
    """Return a logger within the ``noise_studio`` namespace."""
    logger = logging.getLogger(name)
    if not logging.getLogger("noise_studio").handlers:
        logging.getLogger("noise_studio").addHandler(logging.NullHandler())
    return logger


def configure_logging(level: int | str = logging.INFO, fmt: str = _DEFAULT_FORMAT) -> logging.Logger:
    """Configure a console stream handler on the root ``noise_studio`` logger."""
    logger = logging.getLogger("noise_studio")
    if isinstance(level, str):
        resolved = getattr(logging, level.upper(), None)
        if not isinstance(resolved, int):
            raise ValueError(f"Unknown log level: {level!r}")
        level = resolved

    logger.setLevel(level)
    has_stream = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.NullHandler)
        for h in logger.handlers
    )
    if not has_stream:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(fmt))
        logger.addHandler(handler)
    return logger
