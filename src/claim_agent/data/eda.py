"""EDA script → artifacts/metrics/eda_summary.json + figures."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from claim_agent.config import DATA, PATHS
from claim_agent.data import load_raw_claims
from claim_agent.logging_utils import get_logger

log = get_logger(__name__)

# Use a clean, non-interactive backend.
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.bbox"] = "tight"


# ---------------------------------------------------------------------------
def _summary_stats(df: pd.DataFrame) -> dict[str, Any]:
    target = df[DATA.target_col].fillna("__missing__")
    counts = target.value_counts(dropna=False).to_dict()
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "target_col": DATA.target_col,
        "target_distribution": {str(k): int(v) for k, v in counts.items()},
        "decline_rate": float((df[DATA.target_col] == DATA.negative_class).mean()),
        "missingness_pct": {
            col: float(df[col].isna().mean() * 100) for col in df.columns
        },
        "categorical_cardinality": {
            col: int(df[col].nunique(dropna=True))
            for col in DATA.categorical_cols
            if col in df.columns
        },
        "numeric_summary": {
            col: {
                "mean": float(pd.to_numeric(df[col], errors="coerce").mean()),
                "std": float(pd.to_numeric(df[col], errors="coerce").std()),
                "min": float(pd.to_numeric(df[col], errors="coerce").min()),
                "max": float(pd.to_numeric(df[col], errors="coerce").max()),
                "non_null_pct": float(df[col].notna().mean() * 100),
            }
            for col in DATA.numeric_cols
            if col in df.columns
        },
    }


def _decline_rate_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Decline rate + sample count grouped by a categorical column."""
    grouped = (
        df.assign(_decl=(df[DATA.target_col] == DATA.negative_class).astype(int))
        .groupby(col, dropna=False)
        .agg(n=("_decl", "size"), decline_rate=("_decl", "mean"))
        .sort_values("n", ascending=False)
    )
    return grouped


# ---------------------------------------------------------------------------
def _plot_class_balance(df: pd.DataFrame) -> None:
    counts = df[DATA.target_col].value_counts(dropna=False)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    counts.plot(kind="bar", ax=ax, color=["#4C9F70", "#E15759"])
    ax.set_title("Target distribution (status)")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f" {v}\n({v / len(df) * 100:.1f}%)", ha="center", va="bottom")
    fig.savefig(PATHS.figures / "eda_class_balance.png")
    plt.close(fig)


def _plot_missingness(df: pd.DataFrame) -> None:
    miss = df.isna().mean().sort_values(ascending=False) * 100
    miss = miss[miss > 0]
    if miss.empty:
        return
    fig, ax = plt.subplots(figsize=(7, max(3, 0.25 * len(miss))))
    miss.plot(kind="barh", ax=ax, color="#5B8FF9")
    ax.invert_yaxis()
    ax.set_xlabel("% missing")
    ax.set_title("Missingness per column")
    fig.savefig(PATHS.figures / "eda_missingness.png")
    plt.close(fig)


def _plot_decline_by_category(df: pd.DataFrame, col: str, top_n: int = 15) -> None:
    if col not in df.columns:
        return
    g = _decline_rate_by(df, col).head(top_n)
    if g.empty:
        return
    fig, ax = plt.subplots(figsize=(7, max(3, 0.32 * len(g))))
    bars = ax.barh(g.index.astype(str), g["decline_rate"] * 100, color="#E15759")
    ax.set_xlabel("Decline rate (%)")
    ax.set_title(f"Decline rate by {col} (top {len(g)} by volume)")
    ax.invert_yaxis()
    ax.axvline(
        df[DATA.target_col].eq(DATA.negative_class).mean() * 100,
        linestyle="--",
        color="gray",
        alpha=0.7,
        label="overall",
    )
    for bar, n in zip(bars, g["n"], strict=False):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f" n={n}",
            va="center",
            fontsize=8,
        )
    ax.legend()
    fig.savefig(PATHS.figures / f"eda_decline_by_{col}.png")
    plt.close(fig)


def _plot_narrative_lengths(df: pd.DataFrame) -> None:
    if "issueDesc" not in df.columns:
        return
    lens = df["issueDesc"].fillna("").astype(str).str.len()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for label, color in [(DATA.positive_class, "#4C9F70"), (DATA.negative_class, "#E15759")]:
        mask = df[DATA.target_col] == label
        ax.hist(
            np.clip(lens[mask], 0, 2000),
            bins=40,
            alpha=0.55,
            label=f"{label} (n={mask.sum()})",
            color=color,
        )
    ax.set_xlabel("issueDesc length (chars, clipped at 2000)")
    ax.set_ylabel("Count")
    ax.set_title("Narrative length by claim status")
    ax.legend()
    fig.savefig(PATHS.figures / "eda_narrative_lengths.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def run_eda() -> dict[str, Any]:
    """Produce all EDA artefacts. Returns the summary dict for programmatic use."""
    PATHS.ensure()
    df = load_raw_claims()

    summary = _summary_stats(df)

    decline_by: dict[str, dict[str, Any]] = {}
    for col in ("country", "claimType", "channel", "make", "coverage", "relationship"):
        if col in df.columns:
            g = _decline_rate_by(df, col)
            decline_by[col] = {
                str(k): {"n": int(v["n"]), "decline_rate": float(v["decline_rate"])}
                for k, v in g.iterrows()
            }
    summary["decline_rate_by_category"] = decline_by

    out_path = PATHS.metrics / "eda_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    log.info("Wrote EDA summary → %s", out_path)

    _plot_class_balance(df)
    _plot_missingness(df)
    for col in ("country", "claimType", "channel", "coverage", "relationship"):
        _plot_decline_by_category(df, col)
    _plot_narrative_lengths(df)
    log.info("Wrote EDA figures → %s", PATHS.figures)

    log.info(
        "Decline rate overall = %.2f%%  | %d rows, %d cols",
        summary["decline_rate"] * 100,
        summary["n_rows"],
        summary["n_cols"],
    )
    return summary


if __name__ == "__main__":
    run_eda()
