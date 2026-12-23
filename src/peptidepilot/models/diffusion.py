"""Discrete absorbing diffusion model for antimicrobial peptide generation."""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {aa: i for i, aa in enumerate(AA)}
MASK_ID = 20
PAD_ID = 21
VOCAB = 22
MAX_LEN = 40


class PeptideDenoiser(nn.Module):
    def __init__(self, dim: int = 128, layers: int = 4, heads: int = 4, max_len: int = MAX_LEN):
        super().__init__()
        self.max_len = max_len
        self.token = nn.Embedding(VOCAB, dim, padding_idx=PAD_ID)
        self.position = nn.Embedding(max_len, dim)
        self.time = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        encoder = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            batch_first=True,
            dropout=0.1,
        )
        self.encoder = nn.TransformerEncoder(encoder, num_layers=layers)
        self.out = nn.Linear(dim, 20)

    def forward(self, tokens: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        batch, length = tokens.shape
        pos = torch.arange(length, device=tokens.device).unsqueeze(0).expand(batch, -1)
        hidden = self.token(tokens) + self.position(pos) + self.time(t.view(-1, 1)).unsqueeze(1)
        pad_mask = tokens.eq(PAD_ID)
        hidden = self.encoder(hidden, src_key_padding_mask=pad_mask)
        return self.out(hidden)


def encode_sequence(sequence: str, max_len: int = MAX_LEN) -> torch.Tensor:
    ids = [AA_TO_ID[aa] for aa in sequence[:max_len]]
    ids.extend([PAD_ID] * (max_len - len(ids)))
    return torch.tensor(ids, dtype=torch.long)


def decode_tokens(tokens: torch.Tensor) -> str:
    chars = []
    for item in tokens.tolist():
        if item == PAD_ID:
            break
        if 0 <= item < 20:
            chars.append(AA[item])
    return "".join(chars)


def corrupt(tokens: torch.Tensor, t: torch.Tensor, steps: int) -> torch.Tensor:
    noisy = tokens.clone()
    lengths = tokens.ne(PAD_ID)
    prob = (t.float() / float(steps)).clamp(0.05, 1.0)
    for i in range(tokens.size(0)):
        mask = lengths[i] & (torch.rand(tokens.size(1), device=tokens.device) < prob[i])
        noisy[i, mask] = MASK_ID
    return noisy


@torch.no_grad()
def sample_sequences(
    model: PeptideDenoiser,
    lengths: list[int],
    steps: int = 20,
    temperature: float = 1.0,
    device: torch.device | None = None,
) -> list[str]:
    device = device or next(model.parameters()).device
    model.eval()
    batch = len(lengths)
    max_len = model.max_len
    tokens = torch.full((batch, max_len), PAD_ID, dtype=torch.long, device=device)
    for i, length in enumerate(lengths):
        tokens[i, :length] = MASK_ID
    for step in range(steps, 0, -1):
        t = torch.full((batch,), step, dtype=torch.float, device=device)
        logits = model(tokens, t) / max(temperature, 1e-4)
        probs = torch.softmax(logits, dim=-1)
        sampled = torch.multinomial(probs.view(-1, 20), 1).view(batch, max_len)
        conf = probs.max(dim=-1).values
        remain = max(0, int(math.ceil((step - 1) / steps * max(lengths))))
        for i, length in enumerate(lengths):
            masked = tokens[i, :length].eq(MASK_ID)
            if not bool(masked.any()):
                continue
            tokens[i, :length][~masked] = tokens[i, :length][~masked]
            idx = torch.where(masked)[0]
            order = torch.argsort(conf[i, idx], descending=True)
            keep = max(1, idx.numel() - remain) if step > 1 else idx.numel()
            chosen = idx[order[:keep]]
            tokens[i, chosen] = sampled[i, chosen]
            leftover = idx[order[keep:]]
            tokens[i, leftover] = MASK_ID
    return [decode_tokens(row.cpu()) for row in tokens]


def load_diffusion(path: Path, device: torch.device) -> tuple[PeptideDenoiser, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    config = payload.get("config", {})
    model = PeptideDenoiser(
        dim=int(config.get("dim", 128)),
        layers=int(config.get("layers", 4)),
        heads=int(config.get("heads", 4)),
        max_len=int(config.get("max_len", MAX_LEN)),
    ).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, payload
