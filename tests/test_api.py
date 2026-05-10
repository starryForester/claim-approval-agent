"""Integration tests for the FastAPI service (offline LLM backend)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from claim_agent.api import app
from claim_agent.config import PATHS


REQUIRES_TRAINED_MODEL = pytest.mark.skipif(
    not (PATHS.models / "latest.joblib").exists(),
    reason="Run `make train` before these integration tests.",
)


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def _sample_claim() -> dict:
    return {
        "claimType": "Accidental Damage",
        "country": "SE",
        "coverage": "ADLD",
        "productName": "SE_ADLD_12M_MONTHLY_SMARTPHONE",
        "productCode": "SEADLD1206",
        "policyStatus": "Active",
        "deviceType": "smartphone",
        "make": "WUAWEI",
        "model": "WUAWEI-AAA1",
        "channel": "Online Portal",
        "relationship": "self",
        "excessFee": 619,
        "rrp": 15490,
        "balanceRRP": 15490,
        "oldBalanceRRP": 15490,
        "deviceCost": 0,
        "policyStartDate": "2022-02-28",
        "policyEndDate": "2023-02-28",
        "purchaseDate": "2022-03-03",
        "issueDesc": "Tappade telefonen i marken och skärmen ***** ",
        "touchScreen": True,
        "smashed": True,
    }


@REQUIRES_TRAINED_MODEL
def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["llm_backend"] in {"openai", "offline-heuristic"}


@REQUIRES_TRAINED_MODEL
def test_version_includes_model_metadata(client: TestClient):
    body = client.get("/version").json()
    assert "model_name" in body
    assert "decision_threshold" in body
    assert "prompt_version" in body


@REQUIRES_TRAINED_MODEL
def test_predict_returns_decision_and_probabilities(client: TestClient):
    r = client.post("/predict", json=_sample_claim())
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] in {"approve", "decline"}
    assert 0.0 <= body["approval_probability"] <= 1.0
    assert 0.0 <= body["decline_probability"] <= 1.0
    assert abs(body["approval_probability"] + body["decline_probability"] - 1.0) < 1e-3
    assert body["request_id"]


@REQUIRES_TRAINED_MODEL
def test_predict_and_explain_returns_personas(client: TestClient):
    r = client.post(
        "/predict-and-explain",
        json={"claim": _sample_claim(), "personas": ["customer", "claims_adjuster"]},
    )
    assert r.status_code == 200
    body = r.json()
    assert "prediction" in body and "explanation" in body
    assert set(body["explanation"]["explanations"].keys()) == {"customer", "claims_adjuster"}
    cust = body["explanation"]["explanations"]["customer"]
    adj = body["explanation"]["explanations"]["claims_adjuster"]
    assert cust["explanation"] != adj["explanation"]


@REQUIRES_TRAINED_MODEL
def test_synthetic_endpoint(client: TestClient):
    r = client.post(
        "/synthetic",
        json={
            "spec": {
                "claim_type": "Theft",
                "target_outcome": "Declined",
                "country": "SE",
                "denial_pattern": "outside coverage area",
            },
            "seed": 1,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["claim"]["claimType"] == "Theft"
    assert body["claim"]["country"] == "SE"
    assert body["claim"]["expectedStatus"] == "Declined"


def test_predict_returns_503_when_model_missing(monkeypatch, client: TestClient):
    """If the model loader cannot find the artifact, the API must return a
    clean 503 Service Unavailable — not a 500 with a stack trace."""
    from claim_agent.api import main as api_main

    def _boom():
        raise FileNotFoundError("missing model")

    monkeypatch.setattr(api_main, "get_model_bundle", _boom)
    r = client.post("/predict", json=_sample_claim())
    assert r.status_code == 503
    assert "Model not available" in r.json()["detail"]


@REQUIRES_TRAINED_MODEL
def test_unknown_category_does_not_break_predict(client: TestClient):
    """Unseen retailer / channel must not crash the service (handle_unknown=ignore)."""
    payload = _sample_claim() | {"channel": "Carrier-Pigeon", "country": "FI"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    assert r.json()["decision"] in {"approve", "decline"}
