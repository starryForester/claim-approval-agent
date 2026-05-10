"""SHAP: global feature importance + per-claim factors for the GenAI layer."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from claim_agent.config import PATHS
from claim_agent.logging_utils import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Public dataclasses (these are also the GenAI input contract)
# ---------------------------------------------------------------------------
@dataclass
class FeatureContribution:
    feature: str
    raw_value: Any         # human-readable, e.g. "Theft" or 365.0
    shap_value: float      # contribution to P(decline) on the model's logit scale
    direction: str         # "↑decline" or "↑approval"


@dataclass
class ExplanationContext:
    """All structured context the LLM persona-explainer needs."""

    approval_probability: float        # P(approved) ∈ [0, 1]
    decline_probability: float         # = 1 - approval_probability
    decision: str                      # "approve" | "decline"
    decision_threshold: float
    top_factors_for_decline: list[FeatureContribution]
    top_factors_for_approval: list[FeatureContribution]
    raw_claim: dict[str, Any]          # subset of the original claim, for context

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["top_factors_for_decline"] = [asdict(c) for c in self.top_factors_for_decline]
        d["top_factors_for_approval"] = [asdict(c) for c in self.top_factors_for_approval]
        return d


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------
def _load_pipeline(path: Path | None = None) -> tuple[Any, dict[str, Any]]:
    src = path or (PATHS.models / "latest.joblib")
    if not src.exists():
        raise FileNotFoundError(f"No model at {src}. Train one first.")
    bundle = joblib.load(src)
    return bundle["model"], bundle


def _get_preprocessor_and_estimator(pipe):
    return pipe.named_steps["preprocess"], pipe.named_steps["clf"]


def _feature_names_after_preprocess(preprocess) -> list[str]:
    return list(preprocess.get_feature_names_out())


def _humanise_feature_name(name: str) -> str:
    """Strip transformer prefixes and the OneHot ``__category`` suffix nicely."""
    return name.replace("num__", "").replace("bool__", "").replace("cat__", "")


def _shap_explainer_for(estimator):
    """Return a SHAP explainer that fits the estimator class."""
    cls = estimator.__class__.__name__
    if cls in {"XGBClassifier", "LGBMClassifier", "RandomForestClassifier"}:
        return shap.TreeExplainer(estimator)
    return shap.LinearExplainer(estimator, np.zeros((1, estimator.coef_.shape[1])))


# ---------------------------------------------------------------------------
# Global feature importance
# ---------------------------------------------------------------------------
def compute_global_feature_importance(
    model_path: Path | None = None,
    top_n: int = 20,
) -> dict[str, Any]:
    """Compute mean(|SHAP|) over the holdout set and persist artefacts."""
    PATHS.ensure()
    pipe, _ = _load_pipeline(model_path)
    preprocess, estimator = _get_preprocessor_and_estimator(pipe)

    holdout_path = PATHS.data_processed / "holdout.parquet"
    if not holdout_path.exists():
        raise FileNotFoundError(f"Holdout missing at {holdout_path}; run training first.")
    df = pd.read_parquet(holdout_path).drop(columns=["_y_approved", "_y_declined"], errors="ignore")

    X_t = preprocess.transform(df)
    feature_names = _feature_names_after_preprocess(preprocess)

    explainer = _shap_explainer_for(estimator)
    shap_values = explainer.shap_values(X_t)
    # XGBoost binary returns a (n, p) array directly; LinearExplainer too.
    shap_arr = np.asarray(shap_values)
    if shap_arr.ndim == 3:  # some explainers return (classes, n, p)
        shap_arr = shap_arr[1]

    mean_abs = np.abs(shap_arr).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_n]
    importance = [
        {"feature": _humanise_feature_name(feature_names[i]), "mean_abs_shap": float(mean_abs[i])}
        for i in order
    ]

    out = {"top_features": importance, "n_features_total": int(len(feature_names))}
    (PATHS.metrics / "feature_importance.json").write_text(json.dumps(out, indent=2))
    log.info("Wrote feature importance → %s", PATHS.metrics / "feature_importance.json")

    # Summary plot.
    try:
        plt.figure()
        shap.summary_plot(
            shap_arr,
            features=X_t,
            feature_names=[_humanise_feature_name(n) for n in feature_names],
            max_display=top_n,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(PATHS.figures / "shap_summary.png", dpi=120)
        plt.close()
    except Exception as exc:  # pragma: no cover  (plotting is best-effort)
        log.warning("SHAP summary plot failed: %s", exc)

    return out


# ---------------------------------------------------------------------------
# Local (per-claim) explanation
# ---------------------------------------------------------------------------
def explain_single_claim(
    claim: pd.DataFrame,
    model_path: Path | None = None,
    top_k: int = 5,
    decision_threshold: float = 0.5,
    include_raw_claim_keys: tuple[str, ...] | None = None,
) -> ExplanationContext:
    """Produce the structured ``ExplanationContext`` for a single claim row.

    Parameters
    ----------
    claim : pd.DataFrame
        A single-row DataFrame containing the **engineered** feature columns
        (i.e. already passed through ``features.engineer.build_features``).
    decision_threshold : float
        P(decline) ≥ threshold → ``decline``. Default 0.5 — should be set to
        the value picked by ``models.evaluate``.
    include_raw_claim_keys : tuple[str, ...] | None
        Which raw fields to include in ``raw_claim`` for the LLM prompt.
        Defaults to a small business-relevant subset.
    """
    if len(claim) != 1:
        raise ValueError(f"Expected single-row DataFrame, got {len(claim)} rows")

    pipe, _ = _load_pipeline(model_path)
    preprocess, estimator = _get_preprocessor_and_estimator(pipe)

    p_decline = float(pipe.predict_proba(claim)[0, 1])
    p_approval = 1.0 - p_decline
    decision = "decline" if p_decline >= decision_threshold else "approve"

    X_t = preprocess.transform(claim)
    feature_names = _feature_names_after_preprocess(preprocess)
    explainer = _shap_explainer_for(estimator)
    shap_values = explainer.shap_values(X_t)
    shap_arr = np.asarray(shap_values)
    if shap_arr.ndim == 3:
        shap_arr = shap_arr[1]
    contributions = shap_arr[0]

    # Map back to original feature values (best-effort: we rely on names).
    raw_row = claim.iloc[0]

    def _raw_value_for(transformed_name: str) -> Any:
        clean = _humanise_feature_name(transformed_name)
        # OneHot expanded names look like "claimType_Theft" — collapse back.
        for col in claim.columns:
            if clean == col:
                return _to_jsonable(raw_row.get(col))
            if clean.startswith(f"{col}_"):
                return clean[len(col) + 1 :]
        return None

    paired = [
        FeatureContribution(
            feature=_humanise_feature_name(name),
            raw_value=_raw_value_for(name),
            shap_value=float(val),
            direction="↑decline" if val > 0 else "↑approval",
        )
        for name, val in zip(feature_names, contributions, strict=False)
    ]
    paired.sort(key=lambda c: abs(c.shap_value), reverse=True)

    top_decline = [c for c in paired if c.shap_value > 0][:top_k]
    top_approval = [c for c in paired if c.shap_value < 0][:top_k]

    keys = include_raw_claim_keys or (
        "claimType",
        "country",
        "make",
        "model",
        "coverage",
        "channel",
        "rrp",
        "deviceCost",
        "policyDurationDays",
        "daysFromPurchaseToPolicy",
        "diagFlagsAsserted",
        "diagFlagsTrue",
    )
    raw_claim = {k: _to_jsonable(raw_row.get(k)) for k in keys if k in raw_row.index}

    return ExplanationContext(
        approval_probability=p_approval,
        decline_probability=p_decline,
        decision=decision,
        decision_threshold=decision_threshold,
        top_factors_for_decline=top_decline,
        top_factors_for_approval=top_approval,
        raw_claim=raw_claim,
    )


def _to_jsonable(value: Any) -> Any:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


if __name__ == "__main__":
    compute_global_feature_importance()
