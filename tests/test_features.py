"""Unit tests for the deterministic feature-engineering layer."""

from __future__ import annotations

import pandas as pd
import pytest

from claim_agent.config import DATA
from claim_agent.features import build_features, build_preprocessor


def _sample_row() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "excessFee": 1989,
                "rrp": 11990,
                "balanceRRP": 11990,
                "oldBalanceRRP": 11990,
                "productName": "SE_ADLD+THEFT_12M_MONTHLY_SMARTPHONE",
                "productDesc": "irrelevant",
                "coverage": "ADLD/THEFT",
                "productCode": "SEADLDTHEFT12",
                "policyStartDate": pd.Timestamp("2022-04-01"),
                "policyEndDate": pd.Timestamp("2023-04-01"),
                "policyStatus": "Active",
                "retailerName": "WUAWEI eStore",
                "deviceType": None,
                "make": "WUAWEI",
                "model": "WUAWEI-AAA1",
                "purchaseDate": pd.Timestamp("2022-04-01"),
                "deviceCost": 0,
                "relationship": "self",
                "channel": "Online Portal",
                "claimType": "Theft",
                "country": "SE",
                "turnOnOff": None,
                "touchScreen": None,
                "smashed": None,
                "frontCamera": None,
                "backCamera": None,
                "frontOrBackCamera": None,
                "audio": None,
                "mic": None,
                "buttons": None,
                "connection": None,
                "charging": None,
                "other": None,
                "issueDesc": "Some redacted ***** narrative",
            }
        ]
    )


def test_build_features_engineers_expected_columns():
    df = build_features(_sample_row())
    for col in (
        "policyDurationDays",
        "daysFromPurchaseToPolicy",
        "deviceCostMissing",
        "balanceDelta",
        "diagFlagsAsserted",
        "issueDescLen",
    ):
        assert col in df.columns, f"missing engineered feature: {col}"
    # date and free-text columns must be dropped
    for col in DATA.date_cols + DATA.drop_cols:
        assert col not in df.columns, f"column {col!r} should have been dropped"


def test_build_features_is_idempotent_on_same_input():
    a = build_features(_sample_row())
    b = build_features(_sample_row())
    pd.testing.assert_frame_equal(a, b)


def test_preprocessor_fit_transform_shapes():
    df = build_features(_sample_row())
    pre = build_preprocessor(scale_numeric=False)
    out = pre.fit_transform(df)
    assert out.shape[0] == 1
    assert out.shape[1] > 0


def test_preprocessor_handles_unknown_categories():
    df = build_features(_sample_row())
    pre = build_preprocessor(scale_numeric=False).fit(df)
    # Mutate the categorical to an unseen value.
    df_unseen = df.copy()
    df_unseen.loc[:, "country"] = "ZZ"
    out = pre.transform(df_unseen)
    assert out.shape == (1, pre.transform(df).shape[1])
