"""Train models (LogReg + XGBoost search). Run: python -m claim_agent.models.train"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import os
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from claim_agent.config import DATA, MODEL, PATHS
from claim_agent.data import load_raw_claims
from claim_agent.features import build_features, build_preprocessor
from claim_agent.logging_utils import get_logger

log = get_logger(__name__)


def _make_target(df: pd.DataFrame) -> pd.Series:
    """1 = Completed (approved)."""

    y = (df[DATA.target_col] == DATA.positive_class).astype(int)
    y.name = "approved"
    return y


@dataclass
class CandidateResult:
    name: str
    best_score_cv: float        # PR-AUC mean on CV folds
    best_params: dict[str, Any]
    cv_results_summary: dict[str, float]


def _build_logreg_pipeline() -> tuple[Pipeline, dict[str, Any]]:
    pipe = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=True)),
            (
                "clf",
                LogisticRegression(
                    solver="liblinear",
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=MODEL.random_state,
                ),
            ),
        ]
    )
    param_dist = {
        "clf__C": loguniform(1e-3, 1e2),
        "clf__penalty": ["l1", "l2"],
    }
    return pipe, param_dist


def _build_xgb_pipeline(scale_pos_weight: float) -> tuple[Pipeline, dict[str, Any]]:
    pipe = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=False)),
            (
                "clf",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="aucpr",
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=MODEL.random_state,
                    scale_pos_weight=scale_pos_weight,
                ),
            ),
        ]
    )
    param_dist = {
        "clf__n_estimators": randint(150, 600),
        "clf__max_depth": randint(3, 9),
        "clf__learning_rate": loguniform(1e-2, 3e-1),
        "clf__subsample": loguniform(0.6, 1.0),
        "clf__colsample_bytree": loguniform(0.6, 1.0),
        "clf__min_child_weight": randint(1, 10),
        "clf__reg_lambda": loguniform(1e-2, 1e1),
        "clf__reg_alpha": loguniform(1e-3, 1e1),
    }
    return pipe, param_dist


def train_and_select_model(
    n_iter: int | None = None,
    random_state: int | None = None,
) -> dict[str, Any]:
    PATHS.ensure()
    n_iter = n_iter or MODEL.n_iter_search
    random_state = random_state or MODEL.random_state

    df_raw = load_raw_claims()
    y = _make_target(df_raw)
    X = build_features(df_raw.drop(columns=[DATA.target_col]))

    log.info(
        "Class balance — approved=%d (%.1f%%) declined=%d (%.1f%%)",
        int(y.sum()), 100 * y.mean(),
        int((1 - y).sum()), 100 * (1 - y).mean(),
    )

    # Models optimise P(declined); evaluate.py reports metrics on that class too.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=MODEL.test_size,
        stratify=y,
        random_state=random_state,
    )
    log.info("Split: train=%d, test=%d", len(X_train), len(X_test))

    y_train_decl = 1 - y_train
    y_test_decl = 1 - y_test
    spw = float((y_train_decl == 0).sum() / max((y_train_decl == 1).sum(), 1))
    log.info("XGBoost scale_pos_weight (for declined class) = %.2f", spw)

    cv = StratifiedKFold(
        n_splits=MODEL.cv_folds, shuffle=True, random_state=random_state
    )

    candidates: dict[str, tuple[Pipeline, dict[str, Any], pd.Series]] = {
        "logreg": (*_build_logreg_pipeline(), y_train_decl),
        "xgboost": (*_build_xgb_pipeline(spw), y_train_decl),
    }

    results: list[CandidateResult] = []
    fitted: dict[str, RandomizedSearchCV] = {}

    for name, (pipe, dist, y_target) in candidates.items():
        log.info("Tuning %s with %d iterations of randomised search...", name, n_iter)
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=dist,
            n_iter=n_iter,
            scoring=MODEL.primary_metric,
            cv=cv,
            n_jobs=-1,
            verbose=1,
            random_state=random_state,
            refit=True,
        )
        search.fit(X_train, y_target)
        fitted[name] = search

        cv_res = search.cv_results_
        mean_scores = cv_res["mean_test_score"]
        best_idx = int(np.argmax(mean_scores))

        results.append(
            CandidateResult(
                name=name,
                best_score_cv=float(search.best_score_),
                best_params={k: _to_jsonable(v) for k, v in search.best_params_.items()},
                cv_results_summary={
                    "mean_score_top": float(mean_scores[best_idx]),
                    "std_score_top": float(cv_res["std_test_score"][best_idx]),
                    "n_candidates_evaluated": int(len(mean_scores)),
                },
            )
        )
        log.info("→ %s best CV PR-AUC (declined) = %.4f", name, search.best_score_)

    winner = max(results, key=lambda r: r.best_score_cv)
    log.info("Winner: %s (CV PR-AUC = %.4f)", winner.name, winner.best_score_cv)
    final_estimator: Pipeline = fitted[winner.name].best_estimator_

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    model_path = PATHS.models / f"claim_approval_{winner.name}_{timestamp}.joblib"
    latest_path = PATHS.models / "latest.joblib"
    metrics_path = PATHS.metrics / f"training_{timestamp}.json"
    latest_metrics_path = PATHS.metrics / "latest_training.json"

    bundle = {
        "model": final_estimator,
        "model_name": winner.name,
        "trained_at_utc": timestamp,
        "feature_columns": list(X_train.columns),
        # Saved pipeline predicts P(declined); approval prob = 1 - that.
        "positive_class_in_model": "declined",
        "approval_decision_threshold": MODEL.decision_threshold,
        "label_mapping": {"1": DATA.positive_class, "0": DATA.negative_class},
    }
    joblib.dump(bundle, model_path)
    joblib.dump(bundle, latest_path)
    log.info("Saved model → %s (and copied to %s)", model_path, latest_path)

    summary = {
        "trained_at_utc": timestamp,
        "winner": winner.name,
        "candidates": [asdict(r) for r in results],
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "primary_metric": MODEL.primary_metric,
        "approval_decision_threshold": MODEL.decision_threshold,
        "model_path": str(model_path),
    }
    metrics_path.write_text(json.dumps(summary, indent=2))
    latest_metrics_path.write_text(json.dumps(summary, indent=2))
    log.info("Saved training summary → %s", metrics_path)

    _maybe_log_to_mlflow(summary, final_estimator)

    holdout_dir = PATHS.data_processed
    holdout_dir.mkdir(parents=True, exist_ok=True)
    X_test.assign(_y_approved=y_test.values, _y_declined=y_test_decl.values).to_parquet(
        holdout_dir / "holdout.parquet", index=False
    )
    log.info("Saved holdout → %s", holdout_dir / "holdout.parquet")

    return summary


def _to_jsonable(value: Any) -> Any:
    """Convert numpy scalars in best_params dicts to JSON-serialisable types."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _maybe_log_to_mlflow(summary: dict[str, Any], model: Any) -> None:
    """Optional: set MLFLOW_TRACKING_URI to log this run."""

    if not os.getenv("MLFLOW_TRACKING_URI"):
        return
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:  # pragma: no cover
        log.warning("MLflow not installed — skipping tracking.")
        return

    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "claim-approval-agent"))
    with mlflow.start_run(run_name=summary["winner"]):
        mlflow.set_tag("git_sha", os.getenv("GITHUB_SHA", "local"))
        mlflow.set_tag("primary_metric", summary["primary_metric"])
        mlflow.log_params(
            {
                "winner": summary["winner"],
                "training_rows": summary["training_rows"],
                "test_rows": summary["test_rows"],
                "decision_threshold": summary["approval_decision_threshold"],
                **{f"best_param.{k}": v for k, v in
                   next(c for c in summary["candidates"] if c["name"] == summary["winner"])
                   ["best_params"].items()},
            }
        )
        for cand in summary["candidates"]:
            mlflow.log_metric(f"cv_pr_auc.{cand['name']}", cand["best_score_cv"])
        mlflow.sklearn.log_model(model, artifact_path="pipeline")
        log.info("Logged training run to MLflow tracking server.")


if __name__ == "__main__":
    train_and_select_model()
