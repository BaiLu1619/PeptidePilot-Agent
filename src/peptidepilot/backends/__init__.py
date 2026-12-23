"""Generation backend factory."""
from __future__ import annotations

from peptidepilot.backends.amp_diffusion import AMPDiffusionBackend
from peptidepilot.backends.bbamp import BBAMPBackend
from peptidepilot.backends.esm2 import ESM2Backend
from peptidepilot.schemas import DesignConstraints


def build_backend(name: str):
    key = (name or "amp-diffusion").lower()
    if key in {"amp-diffusion", "amp_diffusion"}:
        return AMPDiffusionBackend()
    if key in {"esm2", "esm-2"}:
        return ESM2Backend()
    if key in {"bb-amp", "bb_amp", "bbamp"}:
        return BBAMPBackend()
    raise ValueError(f"未知生成后端: {name}")


def resolve_backend(constraints: DesignConstraints) -> str:
    if constraints.generator_backend != "auto":
        return constraints.generator_backend
    bbamp = BBAMPBackend()
    if bbamp.available() and constraints.max_length <= 30:
        return "amp-diffusion"
    return "amp-diffusion"
