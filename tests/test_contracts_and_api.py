"""Tests for Pydantic decision primitives, shared-context batching, and FastAPI endpoints."""

from __future__ import annotations

import os
from fastapi.testclient import TestClient
import pytest
from pydantic import ValidationError

from system1_decision.api import app, get_engine
from system1_decision.backends import DeterministicMockBackend
from system1_decision.contracts import (
    BoolSpec,
    ChoiceSpec,
    DecisionBatchRequest,
    OptionSpec,
    ScoreSpec,
)


def test_choice_spec_rejects_duplicate_keys() -> None:
    with pytest.raises(ValidationError):
        ChoiceSpec(
            name="dup_route",
            options=[
                OptionSpec(key="banking", description="banking queries"),
                OptionSpec(key="banking", description="duplicate key"),
            ],
        )


def test_batch_request_rejects_duplicate_decision_names() -> None:
    b = BoolSpec(name="same", hypothesis="customer is asking about fraud")
    with pytest.raises(ValidationError):
        DecisionBatchRequest(context="freeze my card", decisions=[b, b])


def test_shared_context_batch_evaluates_choice_bool_and_score() -> None:
    engine = DeterministicMockBackend()
    req = DecisionBatchRequest(
        context="please freeze my checking account immediately for fraud alert",
        decisions=[
            ChoiceSpec(
                name="domain",
                options=[
                    OptionSpec(key="banking", description="checking account balance fraud freeze bank"),
                    OptionSpec(key="travel", description="flight status hotel baggage airport"),
                    OptionSpec(key="work", description="pto days w2 payroll meeting"),
                ],
                abstain_threshold=0.40,
            ),
            BoolSpec(
                name="is_urgent_fraud",
                hypothesis="freeze account immediately fraud alert",
                negative_hypothesis="casual weather greeting joke",
                abstain_margin=0.05,
            ),
            ScoreSpec(
                name="urgency",
                anchors={
                    1: "routine casual question no urgency",
                    2: "moderate account question",
                    3: "freeze account immediately fraud alert",
                },
                abstain_threshold=0.20,
            ),
        ],
    )
    resp = engine.evaluate_batch(req)
    assert resp.backend == "mock-offline"
    assert len(resp.results) == 3

    domain_res, fraud_res, score_res = resp.results
    assert domain_res.value == "banking"
    assert abs(sum(domain_res.probabilities.values()) - 1.0) < 1e-6
    assert fraud_res.value is True
    assert isinstance(score_res.value, float)
    assert 1.0 <= score_res.value <= 3.0


def test_fastapi_decide_and_health(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DECISION_BACKEND", "mock")
    get_engine.cache_clear()
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    payload = {
        "context": "check my flight status and carry on luggage allowance",
        "decisions": [
            {
                "kind": "choice",
                "name": "route",
                "options": [
                    {"key": "travel", "description": "flight status carry on luggage travel"},
                    {"key": "banking", "description": "checking balance transfer routing"},
                ],
                "abstain_threshold": 0.45,
            }
        ],
    }
    resp = client.post("/v1/decide", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["results"][0]["value"] == "travel"
    assert data["total_latency_ms"] >= 0.0
