"""Shared typed contracts for the ReAct agent, tools, and API."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DesignConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_length: int = Field(default=12, ge=8, le=40)
    max_length: int = Field(default=24, ge=8, le=40)
    count: int = Field(default=12, ge=1, le=48)
    seed: int = 42
    target_pathogen: str = "broad-spectrum"
    generator_backend: Literal["auto", "amp-diffusion", "esm2", "bb-amp"] = "auto"
    min_amp_score: float = Field(default=0.60, ge=0, le=1)
    max_hemolysis_risk: float = Field(default=0.45, ge=0, le=1)
    max_toxicity_risk: float = Field(default=0.45, ge=0, le=1)
    notes: str = ""

    @model_validator(mode="after")
    def validate_range(self) -> "DesignConstraints":
        if self.min_length > self.max_length:
            raise ValueError("min_length 不能大于 max_length")
        return self


class DesignRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=3, max_length=2000)
    provider: Literal["auto", "rules", "openai"] | None = "auto"
    generator_backend: Literal["auto", "amp-diffusion", "esm2", "bb-amp"] | None = None
    max_steps: int = Field(default=10, ge=4, le=16)


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    sequence: str
    source_backend: str
    valid: bool = False
    violations: list[str] = Field(default_factory=list)
    descriptors: dict[str, float | int] = Field(default_factory=dict)
    scores: dict[str, float] = Field(default_factory=dict)
    constraint_satisfied: bool = False
    pareto_front: bool = False
    rank: int = 0


class TraceEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int
    kind: Literal["thought", "action", "observation", "final"]
    tool: str | None = None
    content: str
    duration_ms: float = 0.0
    status: str = "completed"


class AgentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    prompt: str
    provider: str
    constraints: DesignConstraints
    plan: list[str]
    trace: list[TraceEvent]
    candidates: list[Candidate]
    summary: str
    extras: dict[str, Any] = Field(default_factory=dict)
