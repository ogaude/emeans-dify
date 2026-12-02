"""stderr logger for the diversity rerank model.

The plugin daemon surfaces plugin stderr in its own log; stdout is the daemon's protocol
channel and must never be written to. Records carry indices, scores, counts and error class
names only, never chunk text, query text or keys.
"""

from __future__ import annotations

import logging
import sys

_NAME = "emeans_diversity"
_FORMAT = "%(levelname)s emeans_diversity: %(message)s"


def get_logger() -> logging.Logger:
    logger = logging.getLogger(_NAME)
    if not any(getattr(h, "_emeans_stderr", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_FORMAT))
        handler._emeans_stderr = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
