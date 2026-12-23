"""Score AMP tendency, hemolysis risk, and toxicity risk."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from peptidepilot.models.features import describe, feature_vector
from peptidepilot.schemas import Candidate, DesignConstraints
from peptidepilot.tools.validation import validate_candidate

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "models"


class PropertyScorer:
    def __init__(self) -> None:
        self.models = {}
        for name in ("amp_cls", "hemolysis", "toxicity"):
            path = MODEL_DIR / f"{name}.pkl"
            if path.exists():
                with path.open("rb") as handle:
                    self.models[name] = pickle.load(handle)["model"]

    def score(self, sequence: str) -> dict[str, float]:
        vector = feature_vector(sequence).reshape(1, -1)
        scores = {}
        if "amp_cls" in self.models:
            scores["amp_score"] = float(self.models["amp_cls"].predict_proba(vector)[0, 1])
        if "hemolysis" in self.models:
            scores["hemolysis_risk"] = float(self.models["hemolysis"].predict_proba(vector)[0, 1])
        if "toxicity" in self.models:
            scores["toxicity_risk"] = float(self.models["toxicity"].predict_proba(vector)[0, 1])
        if len(scores) < 3:
            desc = describe(sequence)
            charge = float(desc["charge_density"])
            hydrophobic = float(desc["hydrophobic_fraction"])
            aromatic = float(desc["aromatic_fraction"])
            repeat = float(desc["max_residue_fraction"])
            amp = 1 / (1 + np.exp(-(4.0 * charge + 2.2 * (1 - abs(hydrophobic - 0.45)) - 2.0)))
            scores.setdefault("amp_score", float(amp))
            scores.setdefault("hemolysis_risk", float(min(1.0, max(0.0, 0.72 * hydrophobic + 0.35 * aromatic))))
            scores.setdefault("toxicity_risk", float(min(1.0, max(0.0, 0.45 * hydrophobic + 0.35 * repeat + 0.20 * max(charge, 0)))))
        return {key: round(value, 4) for key, value in scores.items()}


_SCORER: PropertyScorer | None = None


def get_scorer() -> PropertyScorer:
    global _SCORER
    if _SCORER is None:
        _SCORER = PropertyScorer()
    return _SCORER


def evaluate_candidates(rows: list[dict], constraints: DesignConstraints) -> list[Candidate]:
    scorer = get_scorer()
    candidates: list[Candidate] = []
    seen: set[str] = set()
    for row in rows:
        sequence = str(row["sequence"]).upper()
        if sequence in seen:
            continue
        seen.add(sequence)
        valid, violations = validate_candidate(row, constraints)
        candidates.append(
            Candidate(
                candidate_id=str(row["candidate_id"]),
                sequence=sequence,
                source_backend=str(row["source_backend"]),
                valid=valid,
                violations=violations,
                descriptors=describe(sequence),
                scores=scorer.score(sequence),
            )
        )
    return candidates
