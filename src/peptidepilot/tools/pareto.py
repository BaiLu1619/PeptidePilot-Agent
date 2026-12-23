"""Pareto non-dominated sorting over AMP, hemolysis, and toxicity."""
from __future__ import annotations

from peptidepilot.schemas import Candidate, DesignConstraints


def _objective(candidate: Candidate) -> tuple[float, float, float]:
    return (
        candidate.scores["amp_score"],
        -candidate.scores["hemolysis_risk"],
        -candidate.scores["toxicity_risk"],
    )


def dominates(left: Candidate, right: Candidate) -> bool:
    a, b = _objective(left), _objective(right)
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def rank_candidates(candidates: list[Candidate], constraints: DesignConstraints) -> list[Candidate]:
    pool = [item for item in candidates if item.valid] or list(candidates)
    for candidate in candidates:
        candidate.pareto_front = candidate.valid and not any(
            dominates(other, candidate) for other in pool if other is not candidate
        )
        candidate.constraint_satisfied = (
            candidate.valid
            and candidate.scores.get("amp_score", 0) >= constraints.min_amp_score
            and candidate.scores.get("hemolysis_risk", 1) <= constraints.max_hemolysis_risk
            and candidate.scores.get("toxicity_risk", 1) <= constraints.max_toxicity_risk
        )

    def utility(item: Candidate) -> float:
        return (
            item.scores.get("amp_score", 0)
            + (1 - item.scores.get("hemolysis_risk", 1))
            + (1 - item.scores.get("toxicity_risk", 1))
        ) / 3

    ordered = sorted(
        candidates,
        key=lambda item: (
            item.constraint_satisfied,
            item.pareto_front,
            item.valid,
            utility(item),
            item.sequence,
        ),
        reverse=True,
    )
    for rank, candidate in enumerate(ordered, 1):
        candidate.rank = rank
    return ordered
