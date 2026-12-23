"""Local AMP-Diffusion generator with optional HTTP service adapter."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import torch

from peptidepilot.models.diffusion import load_diffusion, sample_sequences
from peptidepilot.schemas import DesignConstraints

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WEIGHTS = ROOT / "models" / "amp_diffusion.pt"


class AMPDiffusionBackend:
    name = "amp-diffusion"

    def __init__(self, weights: Path | None = None, base_url: str | None = None):
        self.weights = Path(weights or os.environ.get("AMP_DIFFUSION_WEIGHTS", DEFAULT_WEIGHTS))
        self.base_url = (base_url or os.environ.get("AMP_DIFFUSION_URL") or "").rstrip("/")
        self._model = None
        self._payload = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load(self) -> None:
        if self._model is None:
            if not self.weights.exists():
                raise FileNotFoundError(f"缺少 AMP-Diffusion 权重: {self.weights}")
            self._model, self._payload = load_diffusion(self.weights, self._device)

    def _http_generate(self, constraints: DesignConstraints) -> list[dict[str, Any]]:
        request = Request(
            self.base_url + "/generate",
            data=json.dumps(
                {
                    "min_length": constraints.min_length,
                    "max_length": constraints.max_length,
                    "count": constraints.count,
                    "seed": constraints.seed,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=300) as response:  # noqa: S310
            payload = json.loads(response.read().decode("utf-8"))
        rows = []
        for index, item in enumerate(payload.get("candidates", []), start=1):
            sequence = item["sequence"] if isinstance(item, dict) else str(item)
            rows.append(
                {
                    "candidate_id": f"AMPDIFF-{index:04d}",
                    "sequence": sequence,
                    "source_backend": self.name,
                }
            )
        return rows

    def generate(self, constraints: DesignConstraints, oversample: int = 3) -> list[dict[str, Any]]:
        if self.base_url:
            return self._http_generate(constraints)
        self._load()
        rng = random.Random(constraints.seed)
        torch.manual_seed(constraints.seed)
        if self._device.type == "cuda":
            torch.cuda.manual_seed_all(constraints.seed)
        wanted = max(constraints.count * oversample, constraints.count)
        lengths = [rng.randint(constraints.min_length, constraints.max_length) for _ in range(wanted)]
        steps = int((self._payload or {}).get("config", {}).get("steps", 20))
        sequences = sample_sequences(self._model, lengths, steps=steps, device=self._device)
        rows = []
        seen = set()
        for sequence in sequences:
            if sequence in seen or not sequence:
                continue
            seen.add(sequence)
            rows.append(
                {
                    "candidate_id": f"AMPDIFF-{len(rows)+1:04d}",
                    "sequence": sequence,
                    "source_backend": self.name,
                }
            )
            if len(rows) >= wanted:
                break
        return rows
