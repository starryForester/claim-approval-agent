"""Pydantic schemas — the GenAI module's output / input contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------
Persona = Literal["customer", "claims_adjuster", "compliance_auditor"]


class PersonaExplanation(BaseModel):
    """One persona's view of a claim decision."""

    persona: Persona
    decision: Literal["approve", "decline"]
    headline: str = Field(
        ...,
        min_length=4,
        max_length=160,
        description="One-line summary suitable as an email subject / UI title.",
    )
    explanation: str = Field(
        ...,
        min_length=20,
        max_length=2400,
        description="Persona-tailored body of the explanation.",
    )
    key_factors: list[str] = Field(
        default_factory=list,
        description=(
            "Bulleted list of the most important contributing factors, "
            "phrased in the persona's voice."
        ),
    )
    next_steps: list[str] = Field(
        default_factory=list,
        description="Actionable steps for the reader.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model approval probability surfaced to the persona (0–1).",
    )
    prompt_version: str = Field(default="v1")
    model: str = Field(default="offline-heuristic")

    @field_validator("key_factors", "next_steps")
    @classmethod
    def _trim_lists(cls, v: list[str]) -> list[str]:
        return [s.strip() for s in v if s and s.strip()][:8]


class MultiPersonaExplanation(BaseModel):
    """Bundle of explanations across personas + the underlying decision."""

    decision: Literal["approve", "decline"]
    approval_probability: float = Field(..., ge=0.0, le=1.0)
    decline_probability: float = Field(..., ge=0.0, le=1.0)
    decision_threshold: float = Field(..., ge=0.0, le=1.0)
    explanations: dict[Persona, PersonaExplanation]


# ---------------------------------------------------------------------------
# Synthetic claim generation
# ---------------------------------------------------------------------------
ClaimType = Literal["Accidental Damage", "Theft", "Liquid Damage"]
Country = Literal["NL", "SE", "FI"]
TargetOutcome = Literal["Completed", "Declined", "Borderline"]


class ScenarioSpec(BaseModel):
    """Caller-supplied recipe for one synthetic claim.

    Used to steer the LLM towards underrepresented patterns (rare claim types,
    borderline approvals, specific denial reasons).
    """

    claim_type: ClaimType
    target_outcome: TargetOutcome
    country: Country = "SE"
    denial_pattern: str | None = Field(
        default=None,
        description=(
            "Free-text description of the rationale we want represented "
            "(e.g., 'policy expired before incident', "
            "'narrative inconsistent with diagnostic flags', "
            "'theft outside coverage area')."
        ),
        max_length=400,
    )


class SyntheticClaim(BaseModel):
    """A single generated claim — structured fields + narrative.

    NOTE: ``model`` here means the *device model* (e.g. "WUAWEI-AAA3"). The
    LLM identifier that produced this synthetic claim lives in ``llm_model``,
    deliberately renamed to avoid any silent field shadowing.
    """

    claimType: ClaimType
    country: Country
    coverage: Literal["ADLD", "ADLD/THEFT"] = "ADLD"
    productName: str
    deviceType: str = "smartphone"
    make: str = "WUAWEI"
    model: str  # the device model
    channel: Literal["Online Portal", "Email", "Phone Call"] = "Online Portal"
    relationship: Literal["self"] = "self"
    rrp: float = Field(..., ge=0)
    excessFee: float = Field(..., ge=0)
    policyDurationDays: int = Field(..., ge=0, le=730)
    daysFromPurchaseToPolicy: int = Field(..., ge=-30, le=365)
    issueDesc: str = Field(..., min_length=20, max_length=2000)
    expectedStatus: Literal["Completed", "Declined"]
    rationale: str = Field(
        ...,
        min_length=10,
        max_length=600,
        description="Short note explaining why this scenario should resolve as expectedStatus.",
    )
    scenario_spec: ScenarioSpec
    prompt_version: str = Field(default="v1")
    llm_model: str = Field(default="offline-heuristic")
