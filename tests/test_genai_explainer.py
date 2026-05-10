"""Tests for the multi-persona explainer (offline backend)."""

from __future__ import annotations

from claim_agent.genai import (
    OfflineHeuristicClient,
    explain_claim,
)
from claim_agent.genai.schemas import MultiPersonaExplanation
from claim_agent.models.explainability import ExplanationContext, FeatureContribution


def _fake_context(decision: str = "decline") -> ExplanationContext:
    return ExplanationContext(
        approval_probability=0.30 if decision == "decline" else 0.85,
        decline_probability=0.70 if decision == "decline" else 0.15,
        decision=decision,
        decision_threshold=0.5,
        top_factors_for_decline=[
            FeatureContribution("policyDurationDays", 35, 0.42, "↑decline"),
            FeatureContribution("issueDescLen", 80, 0.21, "↑decline"),
        ],
        top_factors_for_approval=[
            FeatureContribution("rrp", 11990, -0.18, "↑approval"),
        ],
        raw_claim={
            "claimType": "Theft",
            "country": "SE",
            "make": "WUAWEI",
            "model": "WUAWEI-AAA1",
            "coverage": "ADLD/THEFT",
            "channel": "Online Portal",
            "rrp": 11990,
        },
    )


def test_explain_claim_two_personas_offline():
    bundle = explain_claim(
        _fake_context(decision="decline"),
        personas=("customer", "claims_adjuster"),
        client=OfflineHeuristicClient(),
        narrative="kort beskrivning av ***** händelse",
    )
    assert isinstance(bundle, MultiPersonaExplanation)
    assert bundle.decision == "decline"
    assert "customer" in bundle.explanations
    assert "claims_adjuster" in bundle.explanations
    cust = bundle.explanations["customer"]
    adj = bundle.explanations["claims_adjuster"]
    assert cust.decision == "decline"
    assert adj.decision == "decline"
    # Persona separation: adjuster mentions probabilities; customer must NOT.
    assert "P(decline)" in adj.headline or "DECLINE" in adj.headline
    assert "shap" not in cust.explanation.lower()
    assert "decline_probability" not in cust.explanation.lower()
    # Customer must mention review/appeal rights on declines.
    assert any(
        kw in (cust.explanation + " ".join(cust.next_steps)).lower()
        for kw in ("appeal", "review", "specialist")
    )


def test_explain_claim_includes_compliance_persona():
    bundle = explain_claim(
        _fake_context(decision="approve"),
        personas=("compliance_auditor",),
        client=OfflineHeuristicClient(),
    )
    aud = bundle.explanations["compliance_auditor"]
    assert aud.persona == "compliance_auditor"
    assert aud.decision == "approve"
    assert aud.confidence > 0.5
    assert "advisory" in aud.explanation.lower() or "automated" in aud.explanation.lower()


def test_personas_have_distinct_outputs():
    bundle = explain_claim(
        _fake_context(decision="decline"),
        personas=("customer", "claims_adjuster"),
        client=OfflineHeuristicClient(),
    )
    cust = bundle.explanations["customer"].explanation
    adj = bundle.explanations["claims_adjuster"].explanation
    assert cust != adj, "personas must produce different copy"
    # Adjuster should be longer / more technical
    assert len(adj) > len(cust) * 0.5
