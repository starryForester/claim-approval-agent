"""Paths and tuning knobs shared by scripts and API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    """Folders used by training and serving."""

    root: Path = PROJECT_ROOT
    data_raw: Path = PROJECT_ROOT / "data" / "raw"
    data_processed: Path = PROJECT_ROOT / "data" / "processed"
    data_synthetic: Path = PROJECT_ROOT / "data" / "synthetic"
    artifacts: Path = PROJECT_ROOT / "artifacts"
    models: Path = PROJECT_ROOT / "artifacts" / "models"
    metrics: Path = PROJECT_ROOT / "artifacts" / "metrics"
    figures: Path = PROJECT_ROOT / "artifacts" / "figures"
    raw_dataset: Path = PROJECT_ROOT / "data" / "raw" / "claim_use_case_dataset.xlsx"

    def ensure(self) -> None:
        for p in (
            self.data_processed,
            self.data_synthetic,
            self.models,
            self.metrics,
            self.figures,
        ):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DataConfig:
    """Dataset columns and lists used by preprocessing."""

    target_col: str = "status"
    positive_class: str = "Completed"
    negative_class: str = "Declined"

    drop_cols: tuple[str, ...] = (
        "productDesc",
        "issueDesc",
        "retailerName",
    )

    bool_cols: tuple[str, ...] = (
        "turnOnOff", "touchScreen", "smashed", "frontCamera", "backCamera",
        "frontOrBackCamera", "audio", "mic", "buttons", "connection",
        "charging", "other",
    )

    numeric_cols: tuple[str, ...] = (
        "excessFee", "rrp", "balanceRRP", "oldBalanceRRP", "deviceCost",
    )

    categorical_cols: tuple[str, ...] = (
        "productName", "coverage", "productCode", "policyStatus",
        "deviceType", "make", "model", "relationship", "channel",
        "claimType", "country",
    )

    date_cols: tuple[str, ...] = ("policyStartDate", "policyEndDate", "purchaseDate")


@dataclass(frozen=True)
class ModelConfig:
    random_state: int = 42
    test_size: float = 0.2
    val_size: float = 0.1
    cv_folds: int = 5
    primary_metric: str = "average_precision"
    n_iter_search: int = 30
    decision_threshold: float = 0.5


@dataclass(frozen=True)
class GenAIConfig:
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini"))
    base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    api_key: str | None = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    temperature_explanation: float = 0.2
    temperature_synthetic: float = 0.9
    max_tokens: int = 600
    prompt_version: str = "v1"


PATHS = Paths()
DATA = DataConfig()
MODEL = ModelConfig()
GENAI = GenAIConfig()
