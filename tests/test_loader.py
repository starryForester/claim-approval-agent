"""Smoke tests for the raw data loader."""

from __future__ import annotations

import pandas as pd
import pytest

from claim_agent.config import DATA, PATHS
from claim_agent.data import load_raw_claims


@pytest.mark.skipif(
    not PATHS.raw_dataset.exists(),
    reason="Raw dataset is not present in CI; place it at data/raw/ to enable.",
)
def test_load_raw_claims_returns_dataframe_with_target():
    df = load_raw_claims()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert DATA.target_col in df.columns
    # Target must contain only the two expected statuses (with rare NaNs ok).
    valid = {DATA.positive_class, DATA.negative_class}
    actual = set(df[DATA.target_col].dropna().unique())
    assert actual.issubset(valid), f"Unexpected target values: {actual - valid}"
