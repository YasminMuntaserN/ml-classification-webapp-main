"""Small, dependency-light helpers: logging, slugify and JSON IO.

Kept deliberately tiny and free of any ML or UI imports.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str = "ml_app", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger, attaching a stream handler only once."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


def slugify(text: str) -> str:
    """Turn an arbitrary label into a filesystem-safe slug.

    >>> slugify("Naive Bayes")
    'naive_bayes'
    >>> slugify("XGBoost (tuned)")
    'xgboost_tuned'
    """
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "model"


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (a directory) if missing and return it as a ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, path: str | Path) -> None:
    """Write ``data`` as pretty UTF-8 JSON, creating parent dirs as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, default=str)


def load_json(path: str | Path) -> Any:
    """Read JSON from ``path``; raises ``FileNotFoundError`` if it is missing."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)
