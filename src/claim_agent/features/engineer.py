"""Feature engineering + sklearn preprocessor for the structured ML model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from claim_agent.config import DATA

_REFERENCE_DATE = pd.Timestamp("2023-12-31")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive columns + drop text/dates the tree model should not see."""

    df = df.copy()

    if {"policyStartDate", "policyEndDate"}.issubset(df.columns):
        df["policyDurationDays"] = (
            (df["policyEndDate"] - df["policyStartDate"]).dt.days
        ).astype("Float64")

    if {"purchaseDate", "policyStartDate"}.issubset(df.columns):
        df["daysFromPurchaseToPolicy"] = (
            (df["policyStartDate"] - df["purchaseDate"]).dt.days
        ).astype("Float64")

    if "policyEndDate" in df.columns:
        df["daysFromPolicyEndToRef"] = (
            (_REFERENCE_DATE - df["policyEndDate"]).dt.days
        ).astype("Float64")

    if {"deviceCost", "rrp"}.issubset(df.columns):
        df["deviceCostMissing"] = (df["deviceCost"].fillna(0) == 0).astype(int)
        df["rrpToDeviceCostRatio"] = np.where(
            df["deviceCost"].fillna(0) > 0,
            df["rrp"] / df["deviceCost"].replace(0, np.nan),
            np.nan,
        )

    if {"balanceRRP", "oldBalanceRRP"}.issubset(df.columns):
        df["balanceDelta"] = df["oldBalanceRRP"] - df["balanceRRP"]

    diag_present = [c for c in DATA.bool_cols if c in df.columns]
    if diag_present:
        diag = df[diag_present].astype("float")
        df["diagFlagsAsserted"] = diag.notna().sum(axis=1)
        df["diagFlagsTrue"] = (diag == 1).sum(axis=1)
        df["diagFlagsAnyTrue"] = (df["diagFlagsTrue"] > 0).astype(int)

    if "issueDesc" in df.columns:
        df["issueDescLen"] = df["issueDesc"].fillna("").astype(str).str.len()
        df["issueDescWordCount"] = (
            df["issueDesc"].fillna("").astype(str).str.split().str.len()
        )
        df["issueDescRedactionRatio"] = (
            df["issueDesc"].fillna("").astype(str).str.count(r"\*")
            / df["issueDescLen"].clip(lower=1)
        )

    drop = list(DATA.drop_cols) + list(DATA.date_cols)
    df = df.drop(columns=[c for c in drop if c in df.columns])

    return df


ENGINEERED_NUMERIC = (
    "policyDurationDays",
    "daysFromPurchaseToPolicy",
    "daysFromPolicyEndToRef",
    "deviceCostMissing",
    "rrpToDeviceCostRatio",
    "balanceDelta",
    "diagFlagsAsserted",
    "diagFlagsTrue",
    "diagFlagsAnyTrue",
    "issueDescLen",
    "issueDescWordCount",
    "issueDescRedactionRatio",
)


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Numeric median-impute; bool fill 0; categorical one-hot (unknown categories ignored)."""

    numeric_cols = list(DATA.numeric_cols) + list(ENGINEERED_NUMERIC)
    bool_cols = list(DATA.bool_cols)
    categorical_cols = list(DATA.categorical_cols)

    # keep_empty_features=True avoids shape mismatch when a column is all-NaN (e.g. ratio when deviceCost is always 0).
    numeric_steps: list[tuple[str, object]] = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)

    bool_pipe = Pipeline(
        [
            (
                "impute",
                SimpleImputer(
                    strategy="constant", fill_value=0, keep_empty_features=True
                ),
            )
        ]
    )

    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=10,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("bool", bool_pipe, bool_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
