"""Turn ML output + SHAP into persona explanations (LLM or offline templates)."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from pydantic import ValidationError

from claim_agent.config import GENAI
from claim_agent.logging_utils import get_logger
from claim_agent.models.explainability import ExplanationContext, explain_single_claim

from ._prompt_loader import render_prompt
from .llm_client import LLMClient, OfflineHeuristicClient, get_default_client
from .schemas import MultiPersonaExplanation, Persona, PersonaExplanation

log = get_logger(__name__)


_SYSTEM_PROMPT_BY_PERSONA: dict[str, str] = {
    "customer": "system_customer_v1.j2",
    "claims_adjuster": "system_claims_adjuster_v1.j2",
    "compliance_auditor": "system_compliance_auditor_v1.j2",
}

_USER_PROMPT = "user_explanation_v1.j2"


def _truncate_narrative(text: str | None, max_chars: int = 600) -> str:
    if not text:
        return "(no narrative provided)"
    text = str(text).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + " …"


def _build_user_prompt(
    ctx: ExplanationContext,
    narrative: str | None,
) -> str:
    return render_prompt(
        _USER_PROMPT,
        decision=ctx.decision,
        approval_probability=ctx.approval_probability,
        decline_probability=ctx.decline_probability,
        decision_threshold=ctx.decision_threshold,
        raw_claim_json=json.dumps(ctx.raw_claim, indent=2, default=str),
        top_factors_for_decline=[fc.__dict__ for fc in ctx.top_factors_for_decline],
        top_factors_for_approval=[fc.__dict__ for fc in ctx.top_factors_for_approval],
        narrative_excerpt=_truncate_narrative(narrative),
    )


def _llm_call_for_persona(
    client: LLMClient,
    persona: Persona,
    ctx: ExplanationContext,
    narrative: str | None,
) -> PersonaExplanation:
    system = render_prompt(_SYSTEM_PROMPT_BY_PERSONA[persona])
    user = _build_user_prompt(ctx, narrative)

    # Offline backend reads structured context, not the prompt strings.
    llm_context: dict[str, Any] = ctx.to_dict()

    response = client.complete_json(
        system=system,
        user=user,
        temperature=GENAI.temperature_explanation,
        max_tokens=GENAI.max_tokens,
        request_kind=f"explain.{persona}",
        context=llm_context,
    )

    try:
        payload = json.loads(response.content)
    except json.JSONDecodeError as exc:
        log.warning("LLM returned invalid JSON for %s: %s", persona, exc)
        payload = OfflineHeuristicClient()._make_explanation(  # noqa: SLF001
            f"explain.{persona}", llm_context
        )

    payload.setdefault("persona", persona)
    payload.setdefault("model", response.model)
    payload.setdefault("prompt_version", GENAI.prompt_version)

    try:
        return PersonaExplanation.model_validate(payload)
    except ValidationError as exc:
        log.warning(
            "LLM output failed schema validation for %s: %s — using offline fallback",
            persona,
            exc.errors(include_url=False)[:2],
        )
        fallback = OfflineHeuristicClient()._make_explanation(  # noqa: SLF001
            f"explain.{persona}", llm_context
        )
        fallback["model"] = f"{response.model} → offline-fallback"
        return PersonaExplanation.model_validate(fallback)


def explain_claim(
    claim: pd.DataFrame | ExplanationContext,
    *,
    personas: tuple[Persona, ...] = ("customer", "claims_adjuster"),
    narrative: str | None = None,
    client: LLMClient | None = None,
) -> MultiPersonaExplanation:
    """Produce explanations for a single claim across the requested personas.

    Parameters
    ----------
    claim : pd.DataFrame | ExplanationContext
        Either an *engineered-features* one-row DataFrame, or a pre-computed
        :class:`ExplanationContext`. If a DataFrame is passed, we run the
        SHAP-based local explainer first.
    personas : tuple[Persona, ...]
        Personas to generate. Default = customer + claims_adjuster (the brief
        requires "at least two distinct personas").
    narrative : str | None
        The free-text ``issueDesc`` from the original (un-engineered) claim.
        We pass a truncated excerpt to the LLM as additional grounding.
    client : LLMClient | None
        Defaults to :func:`get_default_client` (OpenAI if key present, else
        offline backend).

    Returns
    -------
    MultiPersonaExplanation
    """
    if isinstance(claim, pd.DataFrame):
        ctx = explain_single_claim(claim)
    else:
        ctx = claim

    client = client or get_default_client()
    log.info(
        "Generating explanations | personas=%s | client=%s | decision=%s | P(decline)=%.3f",
        ",".join(personas),
        client.name,
        ctx.decision,
        ctx.decline_probability,
    )

    explanations: dict[Persona, PersonaExplanation] = {
        persona: _llm_call_for_persona(client, persona, ctx, narrative)
        for persona in personas
    }

    return MultiPersonaExplanation(
        decision=ctx.decision,
        approval_probability=ctx.approval_probability,
        decline_probability=ctx.decline_probability,
        decision_threshold=ctx.decision_threshold,
        explanations=explanations,
    )
