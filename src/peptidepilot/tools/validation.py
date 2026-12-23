"""Sequence validity checks against design constraints."""
from __future__ import annotations

from typing import Any

from peptidepilot.models.diffusion import AA
from peptidepilot.schemas import DesignConstraints

AA_SET = set(AA)


def validate_candidate(raw: dict[str, Any], constraints: DesignConstraints) -> tuple[bool, list[str]]:
    sequence = str(raw.get("sequence", "")).upper()
    violations: list[str] = []
    if not sequence or not set(sequence) <= AA_SET:
        violations.append("invalid_amino_acid_sequence")
    if not constraints.min_length <= len(sequence) <= constraints.max_length:
        violations.append("length_outside_requested_range")
    if len(set(sequence)) <= 2:
        violations.append("low_residue_diversity")
    return not violations, violations
