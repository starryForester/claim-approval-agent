"""Evaluate on holdout: metrics, plots, SHAP importance, threshold write-back."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from claim_agent.config import PATHS
from claim_agent.logging_utils import get_logger
from claim_agent.models.explainability import compute_global_feature_importance

log = get_logger(__name__)


def _load_bundle(path: Path | None = None) -> dict[str, Any]:
    src = path or (PATHS.models / "latest.joblib")
    if not src.exists():
        raise FileNotFoundError(
            f"No model found at {src}. Train one first with `make train`."
        )
    return joblib.load(src)


def _load_holdout() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    src = PATHS.data_processed / "holdout.parquet"
    if not src.exists():
        raise FileNotFoundError(
            f"Holdout parquet not found at {src}. Run training first."
        )
    df = pd.read_parquet(src)
    y_app = df.pop("_y_approved").astype(int)
    y_decl = df.pop("_y_declined").astype(int)
    return df, y_app, y_decl


def _tune_threshold_for_decline(y_true_decl: np.ndarray, p_decl: np.ndarray) -> dict[str, float]:
    """Pick a decision threshold that maximises F1 for the *declined* class."""
    precisions, recalls, thresholds = precision_recall_curve(y_true_decl, p_decl)
    f1 = 2 * precisions * recalls / np.clip(precisions + recalls, 1e-9, None)
    best = int(np.nanargmax(f1[:-1])) if len(thresholds) else 0
    return {
        "threshold_decl_f1_max": float(thresholds[best]) if len(thresholds) else 0.5,
        "f1_at_threshold": float(f1[best]) if len(f1) else 0.0,
        "precision_at_threshold": float(precisions[best]) if len(precisions) else 0.0,
        "recall_at_threshold": float(recalls[best]) if len(recalls) else 0.0,
    }


def _slice_metrics(
    df: pd.DataFrame, y_decl: np.ndarray, p_decl: np.ndarray, columns: list[str]
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute PR-AUC + decline-rate per categorical slice (fairness lens)."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for col in columns:
        if col not in df.columns:
            continue
        out[col] = {}
        for value, group in df.groupby(col, dropna=False):
            idx = group.index
            y_g = y_decl[df.index.get_indexer(idx)]
            p_g = p_decl[df.index.get_indexer(idx)]
            if len(np.unique(y_g)) < 2 or len(y_g) < 30:
                # not enough signal for AUC on this slice
                pr_auc = float("nan")
            else:
                pr_auc = float(average_precision_score(y_g, p_g))
            out[col][str(value)] = {
                "n": int(len(y_g)),
                "decline_rate": float(y_g.mean()),
                "predicted_decline_rate": float((p_g >= 0.5).mean()),
                "pr_auc_decline": pr_auc,
            }
    return out


def _save_pr_curve(y: np.ndarray, p: np.ndarray, out: Path) -> None:
    prec, rec, _ = precision_recall_curve(y, p)
    plt.figure(figsize=(5, 4))
    plt.plot(rec, prec, label=f"PR (AP={average_precision_score(y, p):.3f})")
    plt.xlabel("Recall (declined)")
    plt.ylabel("Precision (declined)")
    plt.title("Precision–Recall — declined class")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def _save_roc_curve(y: np.ndarray, p: np.ndarray, out: Path) -> None:
    fpr, tpr, _ = roc_curve(y, p)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"ROC (AUC={roc_auc_score(y, p):.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC — declined class")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def _save_confusion(y: np.ndarray, yhat: np.ndarray, out: Path) -> None:
    cm = confusion_matrix(y, yhat, labels=[0, 1])
    plt.figure(figsize=(4, 4))
    plt.imshow(cm, cmap="Blues")
    plt.xticks([0, 1], ["approved", "declined"])
    plt.yticks([0, 1], ["approved", "declined"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.title("Confusion matrix")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def _save_calibration(y: np.ndarray, p: np.ndarray, out: Path) -> None:
    try:
        prob_true, prob_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    except ValueError:
        return
    plt.figure(figsize=(5, 4))
    plt.plot(prob_pred, prob_true, marker="o", label="model")
    plt.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5, label="perfect")
    plt.xlabel("Predicted P(decline)")
    plt.ylabel("Empirical P(decline)")
    plt.title("Calibration — declined class")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def evaluate_model(model_path: Path | None = None) -> dict[str, Any]:
    PATHS.ensure()
    bundle = _load_bundle(model_path)
    pipe = bundle["model"]

    X, y_app, y_decl = _load_holdout()

    # The trained pipeline predicts P(declined).
    p_decl = pipe.predict_proba(X)[:, 1]
    p_app = 1.0 - p_decl

    # --- Headline metrics on declined class ---
    headline = {
        "pr_auc_decline": float(average_precision_score(y_decl, p_decl)),
        "roc_auc_decline": float(roc_auc_score(y_decl, p_decl)),
        "brier_decline": float(brier_score_loss(y_decl, p_decl)),
    }

    # --- Threshold tuning ---
    tuning = _tune_threshold_for_decline(y_decl.values, p_decl)
    chosen_threshold = tuning["threshold_decl_f1_max"]
    yhat_decl = (p_decl >= chosen_threshold).astype(int)

    headline.update(
        {
            "f1_decline_at_05": float(f1_score(y_decl, (p_decl >= 0.5).astype(int))),
            "precision_decline_at_05": float(precision_score(y_decl, (p_decl >= 0.5).astype(int), zero_division=0)),
            "recall_decline_at_05": float(recall_score(y_decl, (p_decl >= 0.5).astype(int), zero_division=0)),
            "f1_decline_tuned": float(f1_score(y_decl, yhat_decl)),
            "precision_decline_tuned": float(precision_score(y_decl, yhat_decl, zero_division=0)),
            "recall_decline_tuned": float(recall_score(y_decl, yhat_decl, zero_division=0)),
            "tuned_threshold": chosen_threshold,
        }
    )

    # --- Slice metrics (fairness lens) ---
    slices = _slice_metrics(
        X.reset_index(drop=True),
        y_decl.values,
        p_decl,
        columns=["country", "claimType", "channel", "make", "coverage"],
    )

    # --- Plots ---
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    fig_dir = PATHS.figures
    _save_pr_curve(y_decl.values, p_decl, fig_dir / f"pr_curve_{ts}.png")
    _save_pr_curve(y_decl.values, p_decl, fig_dir / "pr_curve_latest.png")
    _save_roc_curve(y_decl.values, p_decl, fig_dir / f"roc_curve_{ts}.png")
    _save_roc_curve(y_decl.values, p_decl, fig_dir / "roc_curve_latest.png")
    _save_confusion(y_decl.values, yhat_decl, fig_dir / f"confusion_{ts}.png")
    _save_confusion(y_decl.values, yhat_decl, fig_dir / "confusion_latest.png")
    _save_calibration(y_decl.values, p_decl, fig_dir / f"calibration_{ts}.png")
    _save_calibration(y_decl.values, p_decl, fig_dir / "calibration_latest.png")

    summary = {
        "evaluated_at_utc": ts,
        "model_name": bundle.get("model_name"),
        "model_trained_at_utc": bundle.get("trained_at_utc"),
        "n_holdout": int(len(X)),
        "headline_metrics": headline,
        "threshold_tuning": tuning,
        "slice_metrics": slices,
    }

    # Compute + persist global feature importance using SHAP. This is the
    # input contract for the GenAI persona-explainer in Part 2.
    try:
        importance = compute_global_feature_importance(model_path=model_path, top_n=20)
        summary["global_feature_importance"] = importance["top_features"]
    except Exception as exc:  # pragma: no cover  (best-effort for prototype)
        log.warning("SHAP feature importance failed: %s", exc)

    # Persist the tuned decision threshold back onto the model bundle so the
    # API and the GenAI explainer use a consistent threshold without having
    # to re-read the eval JSON.
    try:
        bundle["approval_decision_threshold"] = chosen_threshold
        joblib.dump(bundle, PATHS.models / "latest.joblib")
    except Exception as exc:  # pragma: no cover
        log.warning("Could not write back tuned threshold to model bundle: %s", exc)

    out_path = PATHS.metrics / f"eval_{ts}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    (PATHS.metrics / "latest_eval.json").write_text(json.dumps(summary, indent=2))
    log.info("Wrote eval metrics → %s", out_path)
    log.info(
        "Headline: PR-AUC=%.3f  ROC-AUC=%.3f  F1@tuned=%.3f (thr=%.2f)",
        headline["pr_auc_decline"],
        headline["roc_auc_decline"],
        headline["f1_decline_tuned"],
        chosen_threshold,
    )
    return summary


if __name__ == "__main__":
    evaluate_model()
