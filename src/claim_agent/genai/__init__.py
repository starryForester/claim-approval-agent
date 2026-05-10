"""GenAI: LLM explainer, synthetic claims, clients."""

from .llm_client import LLMClient, OpenAIClient, OfflineHeuristicClient, get_default_client  # noqa: F401
from .schemas import (  # noqa: F401
    PersonaExplanation,
    MultiPersonaExplanation,
    SyntheticClaim,
    ScenarioSpec,
)
from .explainer import explain_claim  # noqa: F401
from .synthetic import generate_synthetic_claim  # noqa: F401
