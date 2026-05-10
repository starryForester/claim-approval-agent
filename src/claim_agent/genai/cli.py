"""End-to-end demo: pick a holdout claim → run ML + GenAI → pretty-print.

Usage::

    python -m claim_agent.genai.cli explain --index 0
    python -m claim_agent.genai.cli explain --index 7 --personas customer claims_adjuster compliance_auditor
    python -m claim_agent.genai.cli synthetic --batch
    python -m claim_agent.genai.cli synthetic --claim-type Theft --target-outcome Declined --country SE
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from claim_agent.config import PATHS
from claim_agent.data import load_raw_claims
from claim_agent.features import build_features
from claim_agent.genai import (
    explain_claim,
    generate_synthetic_claim,
    get_default_client,
)
from claim_agent.genai.schemas import ScenarioSpec
from claim_agent.genai.synthetic import default_targeted_specs, generate_batch
from claim_agent.logging_utils import get_logger

log = get_logger("claim_agent.genai.cli")


def _pick_holdout_row(index: int) -> tuple[pd.DataFrame, str | None]:
    """Reload + re-engineer the row at a given holdout index, plus its narrative."""
    raw = load_raw_claims()
    # Re-create the deterministic 80/20 split used in train.py.
    from sklearn.model_selection import train_test_split

    from claim_agent.config import DATA, MODEL

    y = (raw[DATA.target_col] == DATA.positive_class).astype(int)
    _, X_test, _, _ = train_test_split(
        raw.drop(columns=[DATA.target_col]),
        y,
        test_size=MODEL.test_size,
        stratify=y,
        random_state=MODEL.random_state,
    )
    if not (0 <= index < len(X_test)):
        raise IndexError(f"index {index} out of range [0, {len(X_test)})")
    raw_row = X_test.iloc[[index]].reset_index(drop=True)
    narrative = raw_row.get("issueDesc", pd.Series([None])).iloc[0]
    eng = build_features(raw_row)
    return eng, narrative


def cmd_explain(args: argparse.Namespace) -> int:
    eng_row, narrative = _pick_holdout_row(args.index)
    client = get_default_client()
    log.info("Using LLM backend: %s", client.name)
    bundle = explain_claim(eng_row, personas=tuple(args.personas), narrative=narrative, client=client)
    payload = bundle.model_dump()
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, default=str))
        log.info("Saved → %s", args.out)
    return 0


def cmd_synthetic(args: argparse.Namespace) -> int:
    if args.batch:
        df = generate_batch(default_targeted_specs())
        print(df[[c for c in ("claimType", "country", "expectedStatus", "rationale") if c in df.columns]].to_string(index=False))
        return 0

    spec = ScenarioSpec(
        claim_type=args.claim_type,
        target_outcome=args.target_outcome,
        country=args.country,
        denial_pattern=args.denial_pattern,
    )
    claim = generate_synthetic_claim(spec)
    print(json.dumps(claim.model_dump(), indent=2, ensure_ascii=False, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="claim-agent-genai")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_explain = sub.add_parser("explain", help="Multi-persona explanation for a holdout claim")
    p_explain.add_argument("--index", type=int, default=0, help="Holdout row index (default 0)")
    p_explain.add_argument(
        "--personas",
        nargs="+",
        default=["customer", "claims_adjuster"],
        choices=["customer", "claims_adjuster", "compliance_auditor"],
    )
    p_explain.add_argument("--out", type=lambda s: PATHS.metrics / s, default=None,
                           help="Optional filename under artifacts/metrics/ to save the JSON.")
    p_explain.set_defaults(func=cmd_explain)

    p_syn = sub.add_parser("synthetic", help="Generate synthetic claim(s)")
    p_syn.add_argument("--batch", action="store_true", help="Generate the default targeted batch.")
    p_syn.add_argument("--claim-type", default="Theft", choices=["Accidental Damage", "Theft", "Liquid Damage"])
    p_syn.add_argument("--target-outcome", default="Declined", choices=["Completed", "Declined", "Borderline"])
    p_syn.add_argument("--country", default="SE", choices=["NL", "SE", "FI"])
    p_syn.add_argument("--denial-pattern", default=None)
    p_syn.set_defaults(func=cmd_synthetic)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
