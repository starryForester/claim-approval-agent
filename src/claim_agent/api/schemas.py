"""REST request/response models (separate from internal genai schemas)."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from claim_agent.genai.schemas import MultiPersonaExplanation, ScenarioSpec, SyntheticClaim


class ClaimPayload(BaseModel):
    """Raw claim fields (all optional — missing values get imputed)."""

    model_config = ConfigDict(extra="allow")
    claimType: Literal["Accidental Damage", "Theft", "Liquid Damage"] | None = None
    country: Literal["NL", "SE", "FI"] | None = None
    coverage: Literal["ADLD", "ADLD/THEFT"] | None = None
    productName: str | None = None
    productCode: str | None = None
    policyStatus: str | None = None
    deviceType: str | None = None
    make: str | None = None
    model: str | None = None
    channel: str | None = None
    relationship: str | None = None

    excessFee: float | None = None
    rrp: float | None = None
    balanceRRP: float | None = None
    oldBalanceRRP: float | None = None
    deviceCost: float | None = None

    policyStartDate: date | None = None
    policyEndDate: date | None = None
    purchaseDate: date | None = None

    issueDesc: str | None = None

    turnOnOff: bool | None = None
    touchScreen: bool | None = None
    smashed: bool | None = None
    frontCamera: bool | None = None
    backCamera: bool | None = None
    frontOrBackCamera: bool | None = None
    audio: bool | None = None
    mic: bool | None = None
    buttons: bool | None = None
    connection: bool | None = None
    charging: bool | None = None
    other: bool | None = None


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    decision: Literal["approve", "decline"]
    approval_probability: float = Field(..., ge=0.0, le=1.0)
    decline_probability: float = Field(..., ge=0.0, le=1.0)
    decision_threshold: float = Field(..., ge=0.0, le=1.0)
    model_name: str
    model_trained_at_utc: str | None = None
    request_id: str


Persona = Literal["customer", "claims_adjuster", "compliance_auditor"]


class ExplanationRequest(BaseModel):
    claim: ClaimPayload
    personas: list[Persona] = Field(default_factory=lambda: ["customer", "claims_adjuster"], min_length=1, max_length=3)


class PredictionAndExplanationResponse(BaseModel):
    prediction: PredictionResponse
    explanation: MultiPersonaExplanation
    request_id: str


class SyntheticRequest(BaseModel):
    spec: ScenarioSpec
    seed: int | None = None


class SyntheticResponse(BaseModel):
    claim: SyntheticClaim
    request_id: str


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str | None = None
    model_trained_at_utc: str | None = None
    decision_threshold: float | None = None
    prompt_version: str
    llm_backend: str
