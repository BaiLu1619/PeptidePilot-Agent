"""Sequence descriptors used by property models and the evaluator."""
from __future__ import annotations

from collections import Counter

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
KD = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4,
    "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5,
    "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2,
    "W": -0.9, "Y": -1.3,
}
HYDROPHOBIC = set("AVILMFWY")
AROMATIC = set("FWY")


def describe(sequence: str) -> dict[str, float | int]:
    seq = sequence.upper()
    length = len(seq)
    counts = Counter(seq)
    charge = counts["K"] + counts["R"] + 0.1 * counts["H"] - counts["D"] - counts["E"]
    gravy = sum(KD.get(aa, 0.0) for aa in seq) / max(length, 1)
    hydrophobic = sum(aa in HYDROPHOBIC for aa in seq) / max(length, 1)
    aromatic = sum(aa in AROMATIC for aa in seq) / max(length, 1)
    max_repeat = max((counts[aa] for aa in counts), default=0) / max(length, 1)
    return {
        "length": length,
        "net_charge": round(float(charge), 3),
        "charge_density": round(float(charge) / max(length, 1), 4),
        "gravy": round(float(gravy), 4),
        "hydrophobic_fraction": round(float(hydrophobic), 4),
        "aromatic_fraction": round(float(aromatic), 4),
        "max_residue_fraction": round(float(max_repeat), 4),
    }


def feature_vector(sequence: str) -> np.ndarray:
    seq = sequence.upper()
    counts = Counter(seq)
    length = max(len(seq), 1)
    aac = [counts[aa] / length for aa in AA]
    desc = describe(seq)
    extra = [
        desc["length"],
        desc["net_charge"],
        desc["gravy"],
        desc["hydrophobic_fraction"],
        desc["aromatic_fraction"],
        desc["max_residue_fraction"],
        desc["charge_density"],
    ]
    return np.asarray(aac + extra, dtype=np.float32)
