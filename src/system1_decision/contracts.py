"""Strict Pydantic v2 Jev-style System-1 typed decision primitives."""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, field_validator, model_validator


class OptionSpec(BaseModel):
    """Single discrete option inside a ChoiceSpec."""

    key: str = Field(..., min_length=1, max_length=64, description="Canonical machine key.")
    description: str = Field(
        ..., min_length=1, max_length=512, description="Semantic description or rubric."
    )


class ChoiceSpec(BaseModel):
    """Categorical selection primitive returning a calibrated distribution and argmax key."""

    kind: Literal["choice"] = "choice"
    name: str = Field(..., min_length=1, max_length=128)
    options: list[OptionSpec] = Field(..., min_length=2, max_length=255)
    abstain_threshold: float = Field(default=0.70, ge=0.0, le=1.0)

    @field_validator("options")
    @classmethod
    def _unique_keys(cls, v: list[OptionSpec]) -> list[OptionSpec]:
        keys = [opt.key for opt in v]
        if len(keys) != len(set(keys)):
            raise ValueError("OptionSpec keys within a ChoiceSpec must be unique.")
        return v


class BoolSpec(BaseModel):
    """Boolean decision primitive ('noul' style) with calibrated positive probability."""

    kind: Literal["bool"] = "bool"
    name: str = Field(..., min_length=1, max_length=128)
    hypothesis: str = Field(..., min_length=1, max_length=512)
    negative_hypothesis: str | None = Field(
        default=None,
        max_length=512,
        description="Optional explicit negation hypothesis for zero-shot comparison.",
    )
    positive_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    abstain_margin: float = Field(
        default=0.15,
        ge=0.0,
        le=0.5,
        description="Abstain when |P(true) - positive_threshold| < abstain_margin.",
    )


class ScoreSpec(BaseModel):
    """Ordinal scoring primitive returning an expected score over anchored levels."""

    kind: Literal["score"] = "score"
    name: str = Field(..., min_length=1, max_length=128)
    anchors: dict[int, str] = Field(..., min_length=2, max_length=11)
    abstain_threshold: float = Field(default=0.50, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_anchors(self) -> ScoreSpec:
        if len(self.anchors) < 2:
            raise ValueError("ScoreSpec requires at least two integer anchors.")
        for _, desc in self.anchors.items():
            if not desc.strip():
                raise ValueError("ScoreSpec anchor descriptions must be non-empty.")
        return self


DecisionSpec = Annotated[
    Union[ChoiceSpec, BoolSpec, ScoreSpec],
    Field(discriminator="kind"),
]


class DecisionResult(BaseModel):
    """Typed probabilistic output from evaluating a single decision primitive."""

    name: str
    kind: Literal["choice", "bool", "score"]
    value: Union[str, bool, float]
    probabilities: dict[str, float]
    confidence: float = Field(..., ge=0.0, le=1.0)
    entropy: float = Field(..., ge=0.0)
    abstain: bool
    latency_ms: float = Field(..., ge=0.0)


class DecisionBatchRequest(BaseModel):
    """Single shared context evaluated across one or more parallel decision specs."""

    context: str = Field(..., min_length=1, max_length=8000)
    decisions: list[DecisionSpec] = Field(..., min_length=1, max_length=32)

    @field_validator("decisions")
    @classmethod
    def _unique_names(cls, v: list[DecisionSpec]) -> list[DecisionSpec]:
        names = [d.name for d in v]
        if len(names) != len(set(names)):
            raise ValueError("Decision names within a batch must be unique.")
        return v


class DecisionBatchResponse(BaseModel):
    """Parallel evaluation response including shared context encode timing."""

    backend: str
    results: list[DecisionResult]
    total_latency_ms: float = Field(..., ge=0.0)
    context_encode_ms: float = Field(..., ge=0.0)
