"""Load Excel claims; fix dtypes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from claim_agent.config import DATA, PATHS
from claim_agent.logging_utils import get_logger

log = get_logger(__name__)


def _coerce_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Some date columns arrive as datetimes, others as ``dd/mm/yyyy`` strings."""
    for col in DATA.date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=True)
    return df


def _coerce_bools(df: pd.DataFrame) -> pd.DataFrame:
    """Diagnostic flags load as object dtype with True/False/None — normalise."""
    for col in DATA.bool_cols:
        if col in df.columns:
            df[col] = df[col].map({True: 1, False: 0, "True": 1, "False": 0})
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int8")
    return df


def load_raw_claims(path: Path | str | None = None) -> pd.DataFrame:
    """Load the raw claims dataset.

    Parameters
    ----------
    path : Path | str | None
        Optional override for the dataset path. Defaults to ``PATHS.raw_dataset``.

    Returns
    -------
    pd.DataFrame
        The raw claims dataset with light dtype cleanup.
    """
    src = Path(path) if path else PATHS.raw_dataset
    if not src.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {src}. "
            "Run `cp claim_use_case_dataset.xlsx data/raw/` from the project root."
        )

    log.info("Loading raw claims from %s", src)
    df = pd.read_excel(src, engine="openpyxl")
    log.info("Loaded %d rows × %d columns", len(df), df.shape[1])

    df = _coerce_dates(df)
    df = _coerce_bools(df)
    return df
