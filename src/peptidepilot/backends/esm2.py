"""ESM-2 iterative masked generation backend."""
from __future__ import annotations

import json
import os
import random
from typing import Any
from urllib.request import Request, urlopen

import torch

from peptidepilot.models.diffusion import AA
from peptidepilot.schemas import DesignConstraints


class ESM2Backend:
    name = "esm2"

    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or os.environ.get("ESM2_URL") or "").rstrip("/")
        self._model = None
        self._alphabet = None
        self._batch_converter = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load(self) -> None:
        if self._model is not None:
            return
        import esm

        model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        self._model = model.to(self._device).eval()
        self._alphabet = alphabet
        self._batch_converter = alphabet.get_batch_converter()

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
                    "candidate_id": f"ESM2-{index:04d}",
                    "sequence": sequence,
                    "source_backend": self.name,
                }
            )
        return rows

    @torch.no_grad()
    def _decode_one(self, length: int, rng: random.Random) -> str:
        mask = self._alphabet.get_idx("<mask>")
        tokens = [self._alphabet.get_idx("<cls>")] + [mask] * length + [self._alphabet.get_idx("<eos>")]
        aa_ids = [self._alphabet.get_idx(aa) for aa in AA]
        order = list(range(length))
        rng.shuffle(order)
        tensor = torch.tensor([tokens], device=self._device)
        for position in order:
            logits = self._model(tensor)["logits"][0, position + 1, aa_ids]
            probs = torch.softmax(logits / 1.0, dim=-1)
            choice = int(torch.multinomial(probs, 1).item())
            tensor[0, position + 1] = aa_ids[choice]
        decoded = [AA[aa_ids.index(int(idx))] for idx in tensor[0, 1 : length + 1].tolist()]
        return "".join(decoded)

    def generate(self, constraints: DesignConstraints, oversample: int = 2) -> list[dict[str, Any]]:
        if self.base_url:
            return self._http_generate(constraints)
        self._load()
        rng = random.Random(constraints.seed)
        torch.manual_seed(constraints.seed)
        wanted = max(constraints.count * oversample, constraints.count)
        rows = []
        seen = set()
        attempts = 0
        while len(rows) < wanted and attempts < wanted * 4:
            attempts += 1
            length = rng.randint(constraints.min_length, constraints.max_length)
            sequence = self._decode_one(length, rng)
            if sequence in seen:
                continue
            seen.add(sequence)
            rows.append(
                {
                    "candidate_id": f"ESM2-{len(rows)+1:04d}",
                    "sequence": sequence,
                    "source_backend": self.name,
                }
            )
        return rows
