"""LLM backends: OpenAI-compatible API or offline templates (no network)."""

from __future__ import annotations

import abc
import json
import logging
from dataclasses import dataclass
from typing import Any

from claim_agent.config import GENAI

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
@dataclass
class LLMResponse:
    """A normalised LLM response."""

    content: str           # raw string the model returned
    model: str             # model id used
    usage: dict[str, Any]  # provider-supplied usage stats (optional)


class LLMClient(abc.ABC):
    """Minimal interface every backend must implement."""

    name: str = "abstract"

    @abc.abstractmethod
    def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
        request_kind: str,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Return a JSON string from the model.

        ``request_kind`` is a free-form tag (e.g. ``"explain.customer"``,
        ``"synthetic.theft.declined"``) used by the offline backend to choose
        a sensible templated response, and by monitoring to label requests.
        """


# ---------------------------------------------------------------------------
class OpenAIClient(LLMClient):
    """OpenAI-compatible client. Supports any provider that speaks the same API."""

    name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "openai package not installed. Run `pip install openai`."
            ) from exc

        self._client = OpenAI(
            api_key=api_key or GENAI.api_key,
            base_url=base_url or GENAI.base_url,
        )
        self.model = model or GENAI.model

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
        request_kind: str,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        log.debug("OpenAIClient calling model=%s kind=%s", self.model, request_kind)
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        choice = resp.choices[0]
        return LLMResponse(
            content=choice.message.content or "",
            model=resp.model,
            usage=getattr(resp, "usage", {}).model_dump() if hasattr(resp, "usage") else {},
        )


# ---------------------------------------------------------------------------
class OfflineHeuristicClient(LLMClient):
    """No-network deterministic backend used for tests, CI, and graceful degradation.

    The contract: every prompt comes with a ``context`` dict carrying enough
    structured data (decision, top factors, raw claim) for us to assemble a
    sensible templated answer — we don't try to "understand" the prompt
    string itself.
    """

    name = "offline-heuristic"

    # The raw factor names are technical; this small dictionary translates
    # the most-frequent ones into plain English for the customer persona.
    _FACTOR_PHRASING = {
        "rrp": "the original retail price of the device",
        "excessFee": "the policy excess fee",
        "balanceRRP": "the residual value remaining on the policy",
        "oldBalanceRRP": "the prior residual value on the policy",
        "issueDescLen": "the level of detail in your description",
        "issueDescWordCount": "the level of detail in your description",
        "issueDescRedactionRatio": "the proportion of redacted personal data in the description",
        "policyDurationDays": "how long your policy has been active",
        "daysFromPurchaseToPolicy": "the gap between buying the device and starting the policy",
        "daysFromPolicyEndToRef": "how recent the policy end date is",
        "diagFlagsAsserted": "the number of diagnostic checks recorded for the device",
        "diagFlagsTrue": "the number of confirmed device-fault indicators",
        "touchScreen": "whether the touchscreen was reported as damaged",
        "audio": "whether the audio was reported as faulty",
        "smashed": "whether the device was reported as physically smashed",
        "buttons": "whether the buttons were reported as faulty",
        "charging": "whether the charging was reported as faulty",
    }

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
        request_kind: str,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        ctx = context or {}
        if request_kind.startswith("explain."):
            payload = self._make_explanation(request_kind, ctx)
        elif request_kind.startswith("synthetic."):
            payload = self._make_synthetic(request_kind, ctx)
        else:
            payload = {"warning": f"OfflineHeuristicClient has no template for {request_kind}"}
        return LLMResponse(
            content=json.dumps(payload),
            model=self.name,
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        )

    # ----- explanation -----------------------------------------------------
    def _make_explanation(self, kind: str, ctx: dict[str, Any]) -> dict[str, Any]:
        persona = kind.split(".", 1)[1] if "." in kind else "customer"
        decision: str = ctx.get("decision", "approve")
        p_app = float(ctx.get("approval_probability", 1.0))
        top_decline = ctx.get("top_factors_for_decline", []) or []
        top_approve = ctx.get("top_factors_for_approval", []) or []
        raw = ctx.get("raw_claim", {}) or {}

        if decision == "decline":
            primary = top_decline[:3]
            secondary = top_approve[:2]
        else:
            primary = top_approve[:3]
            secondary = top_decline[:2]

        if persona == "customer":
            return self._customer_template(decision, p_app, primary, secondary, raw)
        if persona == "claims_adjuster":
            return self._adjuster_template(decision, p_app, primary, secondary, raw)
        if persona == "compliance_auditor":
            return self._auditor_template(decision, p_app, primary, secondary, raw)
        return self._customer_template(decision, p_app, primary, secondary, raw)

    def _phrase(self, factor_name: str) -> str:
        # Strip OneHot suffix, e.g. "channel_Online Portal" → "channel"
        base = factor_name.split("_", 1)[0] if "_" in factor_name else factor_name
        return self._FACTOR_PHRASING.get(base, factor_name.replace("_", " "))

    def _customer_template(
        self,
        decision: str,
        p_approval: float,
        primary: list[dict[str, Any]],
        _secondary: list[dict[str, Any]],
        raw: dict[str, Any],
    ) -> dict[str, Any]:
        claim_type = raw.get("claimType", "your claim")
        country = raw.get("country", "")
        if decision == "approve":
            headline = f"Good news — your {claim_type} claim has been approved"
            body = (
                f"Hi there,\n\nWe've reviewed your {claim_type.lower()} claim "
                f"{('in ' + country) if country else ''} and we're pleased to let you know "
                "it has been approved. Our review focused on the details you provided, "
                "the policy you hold, and the diagnostic information on file.\n\n"
                "If you have any questions, please reply to this message and a claims "
                "specialist will be in touch."
            )
            steps = [
                "Watch for a separate confirmation email with payment details.",
                "Keep the receipt and any repair documentation for your records.",
            ]
        else:
            headline = f"Update on your {claim_type} claim"
            body = (
                f"Hi there,\n\nThank you for submitting your {claim_type.lower()} claim. "
                "After reviewing the details, we're not able to approve it at this time. "
                "Our decision is based on the information we have on file together with "
                "your policy terms.\n\nA human claims specialist will independently "
                "review this decision before it is final. If you'd like to add more "
                "information, simply reply to this message."
            )
            steps = [
                "Reply with any extra context or evidence you have (photos, receipts, repair quotes).",
                "If you disagree with the decision, you can request an appeal at no cost.",
            ]

        key_factors = [
            f"{self._phrase(c.get('feature', ''))} — {('weighed against' if decision == 'decline' else 'supported')} the decision"
            for c in primary
        ][:4] or [
            "Your policy details and the information you provided",
        ]

        return {
            "persona": "customer",
            "decision": decision,
            "headline": headline,
            "explanation": body,
            "key_factors": key_factors,
            "next_steps": steps,
            "confidence": round(p_approval if decision == "approve" else 1 - p_approval, 3),
            "prompt_version": GENAI.prompt_version,
            "model": self.name,
        }

    def _adjuster_template(
        self,
        decision: str,
        p_approval: float,
        primary: list[dict[str, Any]],
        secondary: list[dict[str, Any]],
        raw: dict[str, Any],
    ) -> dict[str, Any]:
        verdict = "DECLINE" if decision == "decline" else "APPROVE"
        decline_prob = 1.0 - p_approval
        headline = (
            f"{verdict} — model P(decline)={decline_prob:.2f} | claim_type="
            f"{raw.get('claimType', 'n/a')} | country={raw.get('country', 'n/a')}"
        )
        lines = [
            f"Recommendation: **{verdict}** (P_decline={decline_prob:.3f}, "
            f"P_approval={p_approval:.3f}).",
            "",
            "Top contributing factors (signed SHAP, model-internal scale):",
        ]
        for c in primary[:5]:
            lines.append(
                f"  • {c.get('feature', 'unknown')} = {c.get('raw_value')} "
                f"→ shap={c.get('shap_value', 0):+.3f} "
                f"({c.get('direction', '')})"
            )
        if secondary:
            lines.append("")
            lines.append("Counter-evidence (factors pushing the other way):")
            for c in secondary[:3]:
                lines.append(
                    f"  • {c.get('feature', 'unknown')} = {c.get('raw_value')} "
                    f"→ shap={c.get('shap_value', 0):+.3f}"
                )

        lines.extend(
            [
                "",
                "Next checks before issuing a final letter:",
                f"  • Verify policy {raw.get('coverage', '')} covers '{raw.get('claimType', '')}' in {raw.get('country', '')}.",
                "  • Cross-reference the diagnostic flags against the customer narrative.",
                "  • Confirm the device IMEI / model matches the policy.",
            ]
        )

        return {
            "persona": "claims_adjuster",
            "decision": decision,
            "headline": headline,
            "explanation": "\n".join(lines),
            "key_factors": [c.get("feature", "") for c in primary[:5]],
            "next_steps": [
                "Verify policy coverage matches the claim type and country.",
                "Reconcile diagnostic flags with the narrative.",
                "Document the rationale and route to QA if the decline is borderline.",
            ],
            "confidence": round(p_approval if decision == "approve" else 1 - p_approval, 3),
            "prompt_version": GENAI.prompt_version,
            "model": self.name,
        }

    def _auditor_template(
        self,
        decision: str,
        p_approval: float,
        primary: list[dict[str, Any]],
        _secondary: list[dict[str, Any]],
        raw: dict[str, Any],
    ) -> dict[str, Any]:
        headline = (
            f"Compliance review — automated {decision.upper()} recommendation, "
            f"country={raw.get('country', 'n/a')}"
        )
        body = (
            "This decision was produced by an automated model and is **advisory** until "
            "reviewed by a human claims specialist. The structured factors used in the "
            "decision are listed below. No protected-class attributes were used as model "
            "inputs. The customer is informed of their right to appeal and to request "
            "human review.\n\n"
            f"Top factors weighing on the decision: "
            + ", ".join(c.get("feature", "") for c in primary[:5])
            + "."
        )
        return {
            "persona": "compliance_auditor",
            "decision": decision,
            "headline": headline,
            "explanation": body,
            "key_factors": [c.get("feature", "") for c in primary[:5]],
            "next_steps": [
                "Log the decision rationale and SHAP values to the audit trail.",
                "Trigger fairness slice monitoring if this is a flagged segment.",
                "Confirm the customer received an adverse-action notice (if declined).",
            ],
            "confidence": round(p_approval if decision == "approve" else 1 - p_approval, 3),
            "prompt_version": GENAI.prompt_version,
            "model": self.name,
        }

    # ----- synthetic claim --------------------------------------------------
    def _make_synthetic(self, kind: str, ctx: dict[str, Any]) -> dict[str, Any]:
        spec = ctx.get("scenario_spec", {})
        claim_type = spec.get("claim_type", "Accidental Damage")
        country = spec.get("country", "SE")
        outcome = spec.get("target_outcome", "Declined")
        denial = spec.get("denial_pattern") or "policy/coverage edge case"
        rng_seed = ctx.get("seed", 0)

        # Tiny deterministic value generator so the offline backend stays
        # reproducible without numpy.
        def _pick(values: list[Any]) -> Any:
            return values[rng_seed % len(values)]

        product_name = _pick(
            [
                f"{country}_ADLD_12M_MONTHLY_SMARTPHONE",
                f"{country}_ADLD+THEFT_12M_MONTHLY_SMARTPHONE",
                f"{country}_MANDATORY_ADLD_12M_UPFRONT_SMARTPHONE",
            ]
        )
        rrp = _pick([7990, 9990, 12990, 15490, 18990])
        excess = _pick([249, 449, 619, 1989])
        policy_dur = _pick([180, 365, 540, 730])
        days_purch = _pick([0, 7, 30, 60])
        model_name = _pick([f"WUAWEI-AAA{i}" for i in range(1, 10)])

        narratives_by_lang = {
            "SE": (
                "Användaren beskriver att telefonen ***** efter ett fall, "
                "men diagnostikflaggorna stämmer inte helt överens. "
                "Inträffade i {country} kring {dur} dagar in i policyperioden."
            ),
            "NL": (
                "Klant meldt dat het toestel ***** raakte; de diagnostiek vermeldt "
                "echter geen overeenkomstige schade. Beoordelaar moet narratief en "
                "diagnose vergelijken."
            ),
            "FI": (
                "Asiakas kuvaa, että puhelin ***** putoamisen jälkeen. "
                "Diagnostiikkamerkinnät eivät täysin tue tarinaa. "
                "Tarkistettava ennen päätöstä."
            ),
        }
        narrative = narratives_by_lang[country].format(country=country, dur=policy_dur)
        if outcome == "Declined":
            narrative += f" Likely decline reason: {denial}."
        elif outcome == "Borderline":
            narrative += " The diagnostic flags partially support the narrative — borderline call."

        expected = "Declined" if outcome == "Declined" else "Completed"

        return {
            "claimType": claim_type,
            "country": country,
            "coverage": "ADLD/THEFT" if claim_type == "Theft" else "ADLD",
            "productName": product_name,
            "deviceType": "smartphone",
            "make": "WUAWEI",
            "model": model_name,
            "channel": "Online Portal",
            "relationship": "self",
            "rrp": float(rrp),
            "excessFee": float(excess),
            "policyDurationDays": int(policy_dur),
            "daysFromPurchaseToPolicy": int(days_purch),
            "issueDesc": narrative,
            "expectedStatus": expected,
            "rationale": f"Targeted scenario for '{outcome}' under {claim_type}/{country}: {denial}.",
            "scenario_spec": spec,
            "prompt_version": GENAI.prompt_version,
            "llm_model": self.name,
        }


# ---------------------------------------------------------------------------
def get_default_client() -> LLMClient:
    """Pick a backend based on environment.

    If ``OPENAI_API_KEY`` looks like a real key, use :class:`OpenAIClient`;
    otherwise fall back to :class:`OfflineHeuristicClient`. This is what
    notebooks, the CLI demo, and the FastAPI service use by default.
    """
    key = GENAI.api_key
    if key and not key.startswith("sk-replace") and len(key) > 10:
        try:
            return OpenAIClient()
        except Exception as exc:  # pragma: no cover
            log.warning("Falling back to OfflineHeuristicClient: %s", exc)
    return OfflineHeuristicClient()
