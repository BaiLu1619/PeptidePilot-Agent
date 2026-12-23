"""AMP-Diffusion microservice."""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from peptidepilot.backends.amp_diffusion import AMPDiffusionBackend
from peptidepilot.schemas import DesignConstraints

app = FastAPI(title="PeptidePilot AMP-Diffusion Service", version="1.0.0")
backend = AMPDiffusionBackend()


class GenerateRequest(BaseModel):
    min_length: int = Field(ge=8, le=40)
    max_length: int = Field(ge=8, le=40)
    count: int = Field(ge=1, le=48)
    seed: int = 42


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "model": "AMP-Diffusion", "weights": backend.weights.exists()}


@app.post("/generate")
def generate(request: GenerateRequest) -> dict[str, object]:
    constraints = DesignConstraints(
        min_length=request.min_length,
        max_length=request.max_length,
        count=request.count,
        seed=request.seed,
        generator_backend="amp-diffusion",
    )
    rows = backend.generate(constraints, oversample=1)
    return {"model": "AMP-Diffusion", "candidates": rows[: request.count]}
