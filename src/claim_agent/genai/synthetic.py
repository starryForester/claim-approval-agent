"""Generate synthetic claims from a ScenarioSpec (LLM + validation + retries)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

import pandas as pd
from pydantic import ValidationError

from claim_agent.config import DATA, GENAI, PATHS
from claim_agent.data import load_raw_claims
from claim_agent.logging_utils import get_logger

from ._prompt_loader import render_prompt
from .llm_client import LLMClient, OfflineHeuristicClient, get_default_client
from .schemas import ScenarioSpec, SyntheticClaim

log = get_logger(__name__)


_SYSTEM_PROMPT = "system_synthetic_v1.j2"
_USER_PROMPT = "user_synthetic_v1.j2"
_REFERENCE_NARRATIVE_LIMIT = 240
_REFERENCE_EXAMPLES_PER_CALL = 2


def _reference_narratives(spec: ScenarioSpec) -> list[str]:
    """Pull a couple of redacted narratives from the real dataset to stylise the LLM."""
    try:
        df = load_raw_claims()
    except FileNotFoundError:
        return []
    mask = (df["claimType"] == spec.claim_type) & (df["country"] == spec.country)
    pool = df.loc[mask, "issueDesc"].dropna().astype(str)
    if pool.empty:
        return []
    samples = pool.sample(min(_REFERENCE_EXAMPLES_PER_CALL, len(pool)), random_state=42)
    return [s[:_REFERENCE_NARRATIVE_LIMIT].strip() for s in samples]


def _validate_or_raise(payload: dict, spec: ScenarioSpec) -> SyntheticClaim:
    payload.setdefault("scenario_spec", spec.model_dump())
    expected_status = "Declined" if spec.target_outcome == "Declined" else "Completed"
    payload.setdefault("expectedStatus", expected_status)
    return SyntheticClaim.model_validate(payload)


def generate_synthetic_claim(
    spec: ScenarioSpec,
    *,
    client: LLMClient | None = None,
    max_retries: int = 2,
    seed: int | None = None,
) -> SyntheticClaim:
    """Generate ONE synthetic claim matching the supplied scenario spec."""
    client = client or get_default_client()
    references = _reference_narratives(spec)
    system = render_prompt(_SYSTEM_PROMPT)
    user = render_prompt(_USER_PROMPT, spec=spec, reference_examples=references)

    log.info(
        "Synthetic generation | spec=%s | client=%s",
        spec.model_dump(),
        client.name,
    )

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        response = client.complete_json(
            system=system,
            user=user if attempt == 0 else f"{user}\n\nNOTE: previous attempt failed validation: {last_error}\nReturn ONLY valid JSON.",
            temperature=GENAI.temperature_synthetic,
            max_tokens=GENAI.max_tokens,
            request_kind=f"synthetic.{spec.claim_type.lower().replace(' ', '_')}.{spec.target_outcome.lower()}",
            context={
                "scenario_spec": spec.model_dump(),
                "seed": seed if seed is not None else attempt,
            },
        )
        try:
            payload = json.loads(response.content)
            claim = _validate_or_raise(payload, spec)
            return claim.model_copy(update={"llm_model": response.model})
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            log.warning(
                "Synthetic claim validation failed (attempt %d/%d): %s",
                attempt + 1,
                max_retries + 1,
                exc,
            )

    # All retries failed — fall back to the offline backend's deterministic template.
    log.warning("Falling back to OfflineHeuristicClient for synthetic generation")
    fallback = OfflineHeuristicClient()
    payload_str = fallback.complete_json(
        system=system,
        user=user,
        temperature=GENAI.temperature_synthetic,
        max_tokens=GENAI.max_tokens,
        request_kind=f"synthetic.{spec.claim_type.lower().replace(' ', '_')}.{spec.target_outcome.lower()}",
        context={"scenario_spec": spec.model_dump(), "seed": seed or 0},
    ).content
    return _validate_or_raise(json.loads(payload_str), spec)


def generate_batch(
    specs: Iterable[ScenarioSpec],
    *,
    client: LLMClient | None = None,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Generate one claim per spec; persist as JSONL + return as DataFrame."""
    client = client or get_default_client()
    rows: list[dict] = []
    for i, spec in enumerate(specs):
        claim = generate_synthetic_claim(spec, client=client, seed=i)
        rows.append(claim.model_dump())

    df = pd.DataFrame(rows)
    if out_path is None:
        PATHS.ensure()
        out_path = PATHS.data_synthetic / "generated.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, default=str) + "\n")
    log.info("Wrote %d synthetic claims → %s", len(df), out_path)
    return df


# A small default set of "interesting" specs the brief explicitly asks for:
# rare claim types and borderline approvals.
def default_targeted_specs() -> list[ScenarioSpec]:
    return [
        ScenarioSpec(
            claim_type="Theft",
            target_outcome="Declined",
            country="SE",
            denial_pattern="Theft outside the coverage area; no police report supplied.",
        ),
        ScenarioSpec(
            claim_type="Theft",
            target_outcome="Borderline",
            country="NL",
            denial_pattern="Police report present but timeline inconsistent with location data.",
        ),
        ScenarioSpec(
            claim_type="Liquid Damage",
            target_outcome="Declined",
            country="FI",
            denial_pattern="Liquid damage reported but diagnostic flags show only screen smash; narrative inconsistent.",
        ),
        ScenarioSpec(
            claim_type="Liquid Damage",
            target_outcome="Completed",
            country="SE",
            denial_pattern=None,
        ),
        ScenarioSpec(
            claim_type="Accidental Damage",
            target_outcome="Declined",
            country="NL",
            denial_pattern="Damage reported but policy expired three weeks before the incident date.",
        ),
        ScenarioSpec(
            claim_type="Accidental Damage",
            target_outcome="Borderline",
            country="SE",
            denial_pattern="Diagnostic flags asserted only on touchScreen but narrative claims water exposure too.",
        ),
    ]


if __name__ == "__main__":
    generate_batch(default_targeted_specs())
