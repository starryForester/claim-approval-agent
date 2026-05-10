"""FastAPI: predict, explain, synthetic; cached model + LLM."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from claim_agent import __version__
from claim_agent.config import GENAI, MODEL
from claim_agent.genai import explain_claim, generate_synthetic_claim
from claim_agent.logging_utils import get_logger
from claim_agent.models.explainability import explain_single_claim

from .dependencies import (
    claim_to_engineered_row,
    get_llm_client,
    get_model_bundle,
    reload_model_bundle,
)
from .schemas import (
    ClaimPayload,
    ExplanationRequest,
    HealthResponse,
    PredictionAndExplanationResponse,
    PredictionResponse,
    SyntheticRequest,
    SyntheticResponse,
)

log = get_logger("claim_agent.api")


def _bundle_or_503():
    try:
        return get_model_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model not available: {exc}",
        ) from exc


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        bundle = get_model_bundle()
        log.info("Model ready: %s", bundle.get("model_name"))
    except FileNotFoundError as exc:
        log.error("Model not ready at startup: %s", exc)
    _ = get_llm_client()
    yield
    log.info("Shutting down — bye.")


app = FastAPI(
    title="Claim Approval Agent",
    version=__version__,
    description=(
        "GenAI-powered insurance claim approval prototype. "
        "Combines an XGBoost ML model with a multi-persona LLM explainer."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.request_id = rid
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("Unhandled error in request %s", rid)
        raise
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["x-request-id"] = rid
    response.headers["x-elapsed-ms"] = f"{elapsed_ms:.1f}"
    log.info(
        "%s %s -> %d (%.1fms) rid=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        rid,
    )
    return response


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    try:
        bundle = get_model_bundle()
        ml_ok = True
    except Exception:
        bundle = {}
        ml_ok = False

    llm = get_llm_client()
    return HealthResponse(
        status="ok" if ml_ok else "degraded",
        model_loaded=ml_ok,
        model_name=bundle.get("model_name"),
        model_trained_at_utc=bundle.get("trained_at_utc"),
        decision_threshold=bundle.get("approval_decision_threshold", MODEL.decision_threshold),
        prompt_version=GENAI.prompt_version,
        llm_backend=llm.name,
    )


@app.get("/version", tags=["meta"])
def version() -> dict[str, Any]:
    bundle = _bundle_or_503()
    return {
        "service_version": __version__,
        "model_name": bundle.get("model_name"),
        "model_trained_at_utc": bundle.get("trained_at_utc"),
        "decision_threshold": bundle.get("approval_decision_threshold", MODEL.decision_threshold),
        "prompt_version": GENAI.prompt_version,
        "llm_model": GENAI.model,
    }


def _predict(claim: ClaimPayload, request_id: str) -> PredictionResponse:
    bundle = _bundle_or_503()
    pipe = bundle["model"]
    threshold = float(
        bundle.get("approval_decision_threshold", MODEL.decision_threshold)
    )

    X = claim_to_engineered_row(claim.model_dump(mode="json"))
    try:
        p_decline = float(pipe.predict_proba(X)[0, 1])
    except Exception as exc:
        log.exception("Inference failed for %s", request_id)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Could not score claim: {exc}",
        ) from exc

    decision = "decline" if p_decline >= threshold else "approve"
    return PredictionResponse(
        decision=decision,
        approval_probability=round(1.0 - p_decline, 6),
        decline_probability=round(p_decline, 6),
        decision_threshold=threshold,
        model_name=str(bundle.get("model_name")),
        model_trained_at_utc=bundle.get("trained_at_utc"),
        request_id=request_id,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(claim: ClaimPayload, request: Request) -> PredictionResponse:
    return _predict(claim, request.state.request_id)


def _explain_with_context(claim: ClaimPayload, personas: list[str], request_id: str):
    X = claim_to_engineered_row(claim.model_dump(mode="json"))
    bundle = _bundle_or_503()
    threshold = float(
        bundle.get("approval_decision_threshold", MODEL.decision_threshold)
    )
    try:
        ctx = explain_single_claim(X, decision_threshold=threshold)
    except Exception as exc:
        log.exception("Explainability failed for %s", request_id)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Could not build explanation context: {exc}",
        ) from exc

    bundle_out = explain_claim(
        ctx,
        personas=tuple(personas),
        narrative=claim.issueDesc,
        client=get_llm_client(),
    )
    return ctx, bundle_out


@app.post("/explain", tags=["genai"])
def explain(req: ExplanationRequest, request: Request):
    rid = request.state.request_id
    _, bundle_out = _explain_with_context(req.claim, list(req.personas), rid)
    return {**bundle_out.model_dump(), "request_id": rid}


@app.post(
    "/predict-and-explain",
    response_model=PredictionAndExplanationResponse,
    tags=["inference"],
)
def predict_and_explain(req: ExplanationRequest, request: Request) -> PredictionAndExplanationResponse:
    rid = request.state.request_id
    prediction = _predict(req.claim, rid)
    _, explanation = _explain_with_context(req.claim, list(req.personas), rid)
    return PredictionAndExplanationResponse(
        prediction=prediction,
        explanation=explanation,
        request_id=rid,
    )


@app.post("/synthetic", response_model=SyntheticResponse, tags=["genai"])
def synthetic(req: SyntheticRequest, request: Request) -> SyntheticResponse:
    rid = request.state.request_id
    claim = generate_synthetic_claim(req.spec, client=get_llm_client(), seed=req.seed)
    return SyntheticResponse(claim=claim, request_id=rid    )


@app.post("/admin/reload-model", tags=["admin"])
def admin_reload_model() -> dict[str, Any]:
    bundle = reload_model_bundle()
    return {
        "reloaded": True,
        "model_name": bundle.get("model_name"),
        "trained_at_utc": bundle.get("trained_at_utc"),
    }


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    rid = getattr(request.state, "request_id", "unknown")
    log.exception("Unhandled error rid=%s", rid)
    return JSONResponse(
        status_code=500,
        content={"error": "internal_server_error", "request_id": rid},
    )
