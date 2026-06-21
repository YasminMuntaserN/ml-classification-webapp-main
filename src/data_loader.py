"""Dataset loading: bundled Heart Disease default + arbitrary uploaded CSVs.

This module only *loads* data. It never fits any transformer or model — that
belongs in :mod:`src.preprocessing` and :mod:`src.trainer`.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import IO

import pandas as pd

from . import config
from .utils import get_logger

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Column-name normalisation
# --------------------------------------------------------------------------- #
def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with stripped, snake_cased column names.

    ``"Resting BP "`` -> ``"resting_bp"``. Duplicate names after normalisation
    are disambiguated with a numeric suffix.
    """
    new_cols: list[str] = []
    seen: dict[str, int] = {}
    for col in df.columns:
        name = str(col).strip().lower()
        name = re.sub(r"[^0-9a-z]+", "_", name).strip("_")
        if not name:
            name = "column"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        new_cols.append(name)
    out = df.copy()
    out.columns = new_cols
    return out


# --------------------------------------------------------------------------- #
# Default dataset — Heart Disease (UCI / Cleveland)
# --------------------------------------------------------------------------- #
def _clean_heart_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the Heart Disease specific cleaning to a freshly read frame."""
    df = raw.copy()
    df.columns = config.HEART_COLUMN_NAMES

    # "?" marks missing values in `ca` and `thal` (and possibly elsewhere).
    df = df.replace("?", pd.NA)

    # Everything in this dataset is numeric; coerce so "?"-bearing columns that
    # were read as object become proper floats with NaN.
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Binarise the target: any value > 0 means disease present.
    df["target"] = (df["target"] > 0).astype(int)
    return df


def load_default_dataset(force_download: bool = False) -> pd.DataFrame:
    """Load the bundled Heart Disease dataset, downloading/caching as needed.

    Order of operations:

    1. If a cleaned cache exists at ``data/heart_disease.csv`` (and we are not
       forcing a refresh), read and return it.
    2. Otherwise download the raw UCI file, clean it, save the cache, return it.
    3. If the download fails and no cache exists, raise a clear ``RuntimeError``.

    Returns a DataFrame whose target column is named ``target`` and binarised.
    """
    config.ensure_dirs()

    if config.HEART_DISEASE_CSV.exists() and not force_download:
        logger.info("Loading cached Heart Disease dataset from %s",
                    config.HEART_DISEASE_CSV)
        return pd.read_csv(config.HEART_DISEASE_CSV)

    logger.info("Downloading Heart Disease dataset from %s",
                config.HEART_DISEASE_URL)
    try:
        import requests  # imported lazily so offline cache use needs no requests

        resp = requests.get(config.HEART_DISEASE_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(io.StringIO(resp.text), header=None)
    except Exception as exc:  # noqa: BLE001 — we want a single friendly message
        if config.HEART_DISEASE_CSV.exists():
            logger.warning("Download failed (%s); falling back to cache.", exc)
            return pd.read_csv(config.HEART_DISEASE_CSV)
        raise RuntimeError(
            "Could not download the Heart Disease dataset and no cached copy "
            f"exists at '{config.HEART_DISEASE_CSV}'. Connect to the internet "
            "once to fetch it, or upload your own CSV instead.\n"
            f"Original error: {exc}"
        ) from exc

    df = _clean_heart_frame(raw)
    df.to_csv(config.HEART_DISEASE_CSV, index=False)
    logger.info("Saved cleaned Heart Disease dataset to %s (%d rows).",
                config.HEART_DISEASE_CSV, len(df))
    return df


# --------------------------------------------------------------------------- #
# Uploaded CSVs
# --------------------------------------------------------------------------- #
def read_uploaded_csv(
    file: str | Path | IO[bytes] | IO[str],
    sep: str = ",",
) -> pd.DataFrame:
    """Read a user-uploaded CSV into a normalised DataFrame.

    ``file`` may be a path or any file-like object (e.g. a Streamlit
    ``UploadedFile``). Column names are normalised and string cells are stripped
    of surrounding whitespace. No imputation/encoding happens here.
    """
    df = pd.read_csv(file, sep=sep)
    if df.shape[1] == 0:
        raise ValueError("The uploaded file has no columns — check the separator.")

    df = normalize_column_names(df)

    # Strip whitespace from string/object cells (common in messy CSVs).
    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip()
        # Re-coerce columns that are numeric-but-read-as-text back to numbers.
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.notna().sum() >= df[col].notna().sum() * 0.9:
            df[col] = coerced

    logger.info("Read uploaded CSV with shape %s.", df.shape)
    return df


# --------------------------------------------------------------------------- #
# Feature-type inference
# --------------------------------------------------------------------------- #
def infer_feature_types(
    df: pd.DataFrame,
    target: str,
    max_cardinality: int | None = None,
) -> tuple[list[str], list[str]]:
    """Split feature columns into ``(numeric_cols, categorical_cols)``.

    Rules:

    - The ``target`` column is excluded from both lists.
    - Non-numeric dtype -> categorical.
    - Numeric dtype with few distinct values (<= ``max_cardinality``) ->
      categorical (handles 0/1 flags and small integer codes such as
      ``cp``/``thal`` in the Heart dataset).
    - Otherwise -> numeric.
    """
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' is not in the DataFrame.")

    if max_cardinality is None:
        max_cardinality = config.MAX_CATEGORICAL_CARDINALITY

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in df.columns:
        if col == target:
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            if series.nunique(dropna=True) <= max_cardinality:
                categorical_cols.append(col)
            else:
                numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return numeric_cols, categorical_cols
