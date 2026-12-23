"""Train the local AMP-Diffusion generator and property classifiers."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from peptidepilot.models.diffusion import (  # noqa: E402
    MAX_LEN,
    PeptideDenoiser,
    corrupt,
    encode_sequence,
)
from peptidepilot.models.features import feature_vector  # noqa: E402

DATA = ROOT / "data"
MODELS = ROOT / "models"


def read_fasta(path: Path) -> list[tuple[str, str | None]]:
    rows = []
    name = None
    seq: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if name is not None:
                label = name.rsplit("|", 1)[-1] if "|" in name else None
                rows.append(("".join(seq), label))
            name = line[1:].strip()
            seq = []
        else:
            seq.append(line.strip())
    if name is not None:
        label = name.rsplit("|", 1)[-1] if "|" in name else None
        rows.append(("".join(seq), label))
    return rows


def train_diffusion(device: torch.device) -> dict:
    sequences = [seq for seq, _ in read_fasta(DATA / "amp_generate.fa") if 8 <= len(seq) <= MAX_LEN]
    tokens = torch.stack([encode_sequence(seq) for seq in sequences])
    loader = DataLoader(TensorDataset(tokens), batch_size=128, shuffle=True)
    model = PeptideDenoiser().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=2e-4)
    steps = 20
    history = []
    model.train()
    for epoch in range(1, 13):
        losses = []
        for (batch,) in loader:
            batch = batch.to(device)
            t = torch.randint(1, steps + 1, (batch.size(0),), device=device)
            noisy = corrupt(batch, t, steps)
            logits = model(noisy, t.float())
            target = batch.clone()
            mask = batch.ne(21) & noisy.eq(20)
            target = target.clamp(max=19)
            loss = torch.nn.functional.cross_entropy(logits[mask], target[mask])
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(float(loss.item()))
        mean_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "loss": round(mean_loss, 4)})
        print(f"diffusion epoch {epoch} loss {mean_loss:.4f}", flush=True)
    payload = {
        "model": model.state_dict(),
        "config": {"dim": 128, "layers": 4, "heads": 4, "max_len": MAX_LEN, "steps": steps},
        "n_train": len(sequences),
        "history": history,
    }
    torch.save(payload, MODELS / "amp_diffusion.pt")
    return {"n_train": len(sequences), "final_loss": history[-1]["loss"]}


def _xy(path: Path):
    rows = read_fasta(path)
    x = np.vstack([feature_vector(seq) for seq, _ in rows])
    y = np.asarray([int(label) for _, label in rows], dtype=np.int64)
    return x, y


def train_property(name: str) -> dict:
    x_train, y_train = _xy(DATA / f"{name}_train.fa")
    x_test, y_test = _xy(DATA / f"{name}_test.fa")
    model = RandomForestClassifier(
        n_estimators=240,
        max_depth=12,
        min_samples_leaf=2,
        random_state=17,
        n_jobs=2,
    )
    model.fit(x_train, y_train)
    proba = model.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "auroc": round(float(roc_auc_score(y_test, proba)), 4),
    }
    with (MODELS / f"{name}.pkl").open("wb") as handle:
        pickle.dump({"model": model, "metrics": metrics, "task": name}, handle)
    print(name, metrics, flush=True)
    return metrics


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {
        "diffusion": train_diffusion(device),
        "amp_cls": train_property("amp_cls"),
        "hemolysis": train_property("hemolysis"),
        "toxicity": train_property("toxicity"),
        "device": str(device),
    }
    (MODELS / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
