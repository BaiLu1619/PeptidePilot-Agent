"""Compile natural-language design requests into typed constraints."""
from __future__ import annotations

import json
import os
import re

from peptidepilot.schemas import DesignConstraints

SYSTEM_PROMPT = """You compile antimicrobial peptide design requests into JSON.
Return only fields from the schema. Do not invent sequences.
Use broad-spectrum when no pathogen is named.
Map 低溶血/低毒性 to stricter risk thresholds, and 高活性 to a higher min_amp_score.
"""


def compile_with_rules(prompt: str, backend: str | None = None) -> DesignConstraints:
    text = prompt.strip()
    lower = text.lower()
    length = re.search(r"(\d+)\s*(?:-|~|到|至)\s*(\d+)\s*(?:aa|个?氨基酸)?", lower)
    min_length, max_length = (12, 24)
    if length:
        min_length, max_length = int(length.group(1)), int(length.group(2))
    count_match = re.search(r"(?:生成|design|generate)\s*(\d+)\s*(?:条|个|peptides?)", lower)
    count = int(count_match.group(1)) if count_match else 12
    pathogen = "broad-spectrum"
    pathogen_terms = {
        "Escherichia coli": ("e. coli", "e.coli", "大肠杆菌", "escherichia"),
        "Staphylococcus aureus": ("s. aureus", "金黄色葡萄球菌", "staphylococcus"),
        "Pseudomonas aeruginosa": ("p. aeruginosa", "铜绿假单胞菌", "pseudomonas"),
    }
    for name, terms in pathogen_terms.items():
        if any(term in lower for term in terms):
            pathogen = name
            break
    min_amp = 0.70 if any(token in lower for token in ("高活性", "high activity", "potent")) else 0.60
    max_hemo = 0.35 if any(token in lower for token in ("低溶血", "low hemoly")) else 0.45
    max_tox = 0.35 if any(token in lower for token in ("低毒", "low toxic")) else 0.45
    chosen = backend or "auto"
    if "esm-2" in lower or "esm2" in lower:
        chosen = "esm2"
    elif "amp-diffusion" in lower or "扩散" in lower:
        chosen = "amp-diffusion"
    elif "bb-amp" in lower:
        chosen = "bb-amp"
    min_length = max(8, min(min_length, 40))
    max_length = max(8, min(max_length, 40))
    if min_length > max_length:
        min_length, max_length = max_length, min_length
    return DesignConstraints(
        min_length=min_length,
        max_length=max_length,
        count=max(1, min(count, 48)),
        target_pathogen=pathogen,
        generator_backend=chosen,  # type: ignore[arg-type]
        min_amp_score=min_amp,
        max_hemolysis_risk=max_hemo,
        max_toxicity_risk=max_tox,
        notes=text[:240],
    )


def compile_with_openai(prompt: str, backend: str | None = None) -> DesignConstraints:
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
    )
    schema = DesignConstraints.model_json_schema()
    schema["additionalProperties"] = False
    schema["required"] = list(schema["properties"])
    response = client.chat.completions.create(
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "design_constraints",
                "strict": True,
                "schema": schema,
            },
        },
    )
    payload = json.loads(response.choices[0].message.content or "{}")
    constraints = DesignConstraints.model_validate(payload)
    if backend:
        constraints.generator_backend = backend  # type: ignore[assignment]
    return constraints


def compile_constraints(prompt: str, provider: str = "rules", backend: str | None = None) -> DesignConstraints:
    if provider == "openai":
        return compile_with_openai(prompt, backend=backend)
    return compile_with_rules(prompt, backend=backend)
