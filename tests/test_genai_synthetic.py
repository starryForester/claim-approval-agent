"""Tests for the synthetic claim generator (offline backend)."""

from __future__ import annotations

from claim_agent.genai import OfflineHeuristicClient, generate_synthetic_claim
from claim_agent.genai.schemas import ScenarioSpec, SyntheticClaim


def test_generate_synthetic_theft_decline_se():
    spec = ScenarioSpec(
        claim_type="Theft",
        target_outcome="Declined",
        country="SE",
        denial_pattern="No police report",
    )
    claim = generate_synthetic_claim(spec, client=OfflineHeuristicClient(), seed=1)
    assert isinstance(claim, SyntheticClaim)
    assert claim.claimType == "Theft"
    assert claim.country == "SE"
    assert claim.expectedStatus == "Declined"
    assert claim.coverage == "ADLD/THEFT"
    assert "Declined" in claim.rationale or "decline" in claim.rationale.lower()
    # Device model and LLM identifier must not be confused.
    assert claim.model.startswith("WUAWEI"), f"device model looks wrong: {claim.model!r}"
    assert claim.llm_model == "offline-heuristic"


def test_generate_synthetic_borderline_approves_in_completed():
    spec = ScenarioSpec(
        claim_type="Liquid Damage",
        target_outcome="Borderline",
        country="NL",
    )
    claim = generate_synthetic_claim(spec, client=OfflineHeuristicClient(), seed=2)
    assert claim.expectedStatus == "Completed"  # borderline → leans approve
    assert claim.country == "NL"
    assert claim.rrp >= 0
    assert 30 <= claim.policyDurationDays <= 730


def test_synthetic_generation_is_deterministic_for_same_seed():
    spec = ScenarioSpec(claim_type="Theft", target_outcome="Declined", country="SE")
    a = generate_synthetic_claim(spec, client=OfflineHeuristicClient(), seed=42)
    b = generate_synthetic_claim(spec, client=OfflineHeuristicClient(), seed=42)
    assert a.model_dump() == b.model_dump()
