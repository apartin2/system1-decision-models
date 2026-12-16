"""FastAPI service exposing typed System-1 parallel decision evaluation."""

from __future__ import annotations

from functools import lru_cache
import os

from fastapi import FastAPI

from system1_decision.backends import DecisionEngine, load_backend_from_env
from system1_decision.contracts import DecisionBatchRequest, DecisionBatchResponse

app = FastAPI(
    title="System-1 Typed Decision Service",
    version="0.1.0",
    description=(
        "Non-autoregressive typed decision primitives (Choice, Bool, Score) returning "
        "calibrated probability distributions and abstention flags from a single context pass."
    ),
)


@lru_cache(maxsize=4)
def get_engine(backend_name: str) -> DecisionEngine:
    return load_backend_from_env(backend_name)


@app.get("/health")
def health() -> dict[str, str]:
    backend = os.getenv("DECISION_BACKEND", "biencoder")
    return {"status": "ok", "backend": backend}


@app.post("/v1/decide", response_model=DecisionBatchResponse)
def decide(request: DecisionBatchRequest) -> DecisionBatchResponse:
    backend_name = os.getenv("DECISION_BACKEND", "biencoder")
    engine = get_engine(backend_name)
    return engine.evaluate_batch(request)
