"""Optional adapter for the sibling BB-AMP-Generator project."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from peptidepilot.schemas import DesignConstraints

DEFAULT_ROOT = Path(__file__).resolve().parents[3].parent / "BB-AMP-Generator"


class BBAMPBackend:
    name = "bb-amp"

    def __init__(self, root: Path | None = None):
        self.root = Path(root or os.environ.get("BB_AMP_ROOT") or DEFAULT_ROOT)

    def available(self) -> bool:
        return (self.root / "app" / "generator.py").exists() and (self.root / "models" / "natural" / "flow.pt").exists()

    def generate(self, constraints: DesignConstraints, oversample: int = 2) -> list[dict[str, Any]]:
        if not self.available():
            raise FileNotFoundError(
                f"未找到 BB-AMP-Generator，请设置 BB_AMP_ROOT。当前路径: {self.root}"
            )
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        from app.generator import PeptideGenerator

        device = os.environ.get("DEVICE", "cpu")
        generator = PeptideGenerator(device)
        wanted = max(constraints.count * oversample, constraints.count)
        rows = []
        seen = set()
        seed = constraints.seed
        while len(rows) < wanted:
            length = constraints.min_length + (len(rows) % (constraints.max_length - constraints.min_length + 1))
            batch = generator.generate(
                {"c_amidation": False, "has_d": False, "n_term": "NONE"},
                n=min(8, wanted - len(rows)),
                seed=seed,
                source_mode="noise",
                length=length,
            )
            seed += 1
            for sample in batch.get("samples", []):
                generated = sample.get("generated") or {}
                sequence = str(generated.get("sequence") or generated.get("display") or "").upper()
                sequence = "".join(ch for ch in sequence if ch.isalpha())
                if not sequence or sequence in seen:
                    continue
                seen.add(sequence)
                rows.append(
                    {
                        "candidate_id": f"BBAMP-{len(rows)+1:04d}",
                        "sequence": sequence,
                        "source_backend": self.name,
                    }
                )
                if len(rows) >= wanted:
                    break
        return rows
