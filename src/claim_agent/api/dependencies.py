"""Cached model bundle + claim dict → engineered row."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import pandas as pd

from claim_agent.config import GENAI, MODEL, PATHS
from claim_agent.features import build_features
from claim_agent.genai import LLMClient, get_default_client
from claim_agent.logging_utils import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Model bundle
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_model_bundle() -> dict[str, Any]:
    """Load the trained pipeline + metadata. Cached for the process lifetime."""
    path = PATHS.models / "latest.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Run `make train` before starting the API."
        )
    bundle = joblib.load(path)
    log.info(
        "Loaded model bundle: name=%s, trained_at=%s, threshold=%.3f",
        bundle.get("model_name"),
        bundle.get("trained_at_utc"),
        bundle.get("approval_decision_threshold", MODEL.decision_threshold),
    )
    return bundle


def reload_model_bundle() -> dict[str, Any]:
    """Force a re-load (used by an admin endpoint or hot-reload signal)."""
    get_model_bundle.cache_clear()
    return get_model_bundle()


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_llm_client() -> LLMClient:
    client = get_default_client()
    log.info("Initialised LLM client: %s (model=%s)", client.name, GENAI.model)
    return client


# ---------------------------------------------------------------------------
# Helpers used by the routes
# ---------------------------------------------------------------------------
def claim_to_engineered_row(claim: dict[str, Any]) -> pd.DataFrame:
    """Turn a raw claim dict into a single engineered-features row.

    Mirrors the ``data.loader`` + ``features.engineer`` flow, but operating on
    a dict (no Excel involved). Date fields are coerced to datetimes; bool
    flags to nullable Int8.
    """
    df = pd.DataFrame([{**claim}])

    # Dates: coerce strings → datetime
    for col in ("policyStartDate", "policyEndDate", "purchaseDate"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Bools: True/False/None → 1/0/<NA>
    for col in (
        "turnOnOff", "touchScreen", "smashed", "frontCamera", "backCamera",
        "frontOrBackCamera", "audio", "mic", "buttons", "connection",
        "charging", "other",
    ):
        if col in df.columns:
            df[col] = df[col].map({True: 1, False: 0, "True": 1, "False": 0, 1: 1, 0: 0})
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int8")

    return build_features(df)
