"""Runtime tool implementations bound to one agent run."""
from __future__ import annotations

from typing import Any

from peptidepilot.backends import build_backend, resolve_backend
from peptidepilot.schemas import Candidate, DesignConstraints
from peptidepilot.tools.constraints import compile_constraints
from peptidepilot.tools.evaluate import evaluate_candidates
from peptidepilot.tools.pareto import rank_candidates
from peptidepilot.tools.validation import validate_candidate


class ToolRuntime:
    def __init__(self, prompt: str, provider: str, backend: str | None):
        self.prompt = prompt
        self.provider = provider
        self.backend_override = backend
        self.constraints: DesignConstraints | None = None
        self.raw_candidates: list[dict[str, Any]] = []
        self.evaluated: list[Candidate] = []
        self.ranked: list[Candidate] = []
        self.generation_rounds = 0

    def compile_constraints(self) -> dict[str, Any]:
        self.constraints = compile_constraints(
            self.prompt,
            provider=self.provider,
            backend=self.backend_override,
        )
        return self.constraints.model_dump()

    def generate_candidates(self, backend: str | None = None, count: int | None = None) -> dict[str, Any]:
        if self.constraints is None:
            raise RuntimeError("请先调用 compile_constraints")
        chosen = backend or resolve_backend(self.constraints)
        if self.backend_override and self.backend_override != "auto":
            chosen = self.backend_override
        local = self.constraints.model_copy()
        if count:
            local.count = int(count)
        generator = build_backend(chosen)
        rows = generator.generate(local)
        self.generation_rounds += 1
        self.raw_candidates.extend(rows)
        return {
            "backend": chosen,
            "generated": len(rows),
            "pool": len(self.raw_candidates),
            "preview": [row["sequence"] for row in rows[:5]],
        }

    def validate_candidates(self) -> dict[str, Any]:
        if self.constraints is None:
            raise RuntimeError("请先调用 compile_constraints")
        valid = 0
        for row in self.raw_candidates:
            ok, _ = validate_candidate(row, self.constraints)
            valid += int(ok)
        return {"pool": len(self.raw_candidates), "valid": valid}

    def evaluate_candidates(self) -> dict[str, Any]:
        if self.constraints is None:
            raise RuntimeError("请先调用 compile_constraints")
        self.evaluated = evaluate_candidates(self.raw_candidates, self.constraints)
        passing = sum(
            item.valid
            and item.scores["amp_score"] >= self.constraints.min_amp_score
            and item.scores["hemolysis_risk"] <= self.constraints.max_hemolysis_risk
            and item.scores["toxicity_risk"] <= self.constraints.max_toxicity_risk
            for item in self.evaluated
        )
        return {
            "evaluated": len(self.evaluated),
            "valid": sum(item.valid for item in self.evaluated),
            "passing": passing,
        }

    def pareto_select(self) -> dict[str, Any]:
        if self.constraints is None:
            raise RuntimeError("请先调用 compile_constraints")
        if not self.evaluated:
            self.evaluated = evaluate_candidates(self.raw_candidates, self.constraints)
        ranked = rank_candidates(self.evaluated, self.constraints)
        self.ranked = ranked[: self.constraints.count]
        return {
            "returned": len(self.ranked),
            "pareto": sum(item.pareto_front for item in self.ranked),
            "passing": sum(item.constraint_satisfied for item in self.ranked),
            "top": [item.sequence for item in self.ranked[:3]],
        }
