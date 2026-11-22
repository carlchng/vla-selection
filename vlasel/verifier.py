"""DiVeR-style verifier (Design A): an MLP over the action-expert representation of a candidate chunk.

Spec and sources: docs/DIVER.md. Every choice the paper leaves open is a `verifier:` entry in config.yaml
and is listed in docs/VERIFIER_DECISIONS.md.

Training rows are decision points of the training rollouts (the executed chunk's rep + a label + a
weight). At test time the same model scores all K candidates of a decision point and the harness executes
the argmax (vlasel/rollout.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}


class VerifierMLP(nn.Module):
    """x -> standardize -> [Linear(hidden) -> act -> Dropout] x n_hidden_layers -> Linear(1) -> logit.

    DECIDE (paper silent): activation, whether both hidden layers have the same width, dropout placement
    (here: after every hidden activation), input standardization. See docs/VERIFIER_DECISIONS.md.
    """

    def __init__(self, d_in: int, hidden: int = 64, n_hidden_layers: int = 2, dropout: float = 0.3,
                 activation: str = "relu"):
        super().__init__()
        layers, d = [], d_in
        for _ in range(n_hidden_layers):
            layers += [nn.Linear(d, hidden), ACTIVATIONS[activation](), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sd", torch.ones(d_in))

    def set_normalization(self, x: np.ndarray, enabled: bool) -> None:
        if enabled:
            self.mu.copy_(torch.as_tensor(x.mean(0), dtype=torch.float32))
            self.sd.copy_(torch.as_tensor(x.std(0) + 1e-6, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, d_in) -> (B,) logits
        return self.net((x - self.mu) / self.sd).squeeze(-1)


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Mann-Whitney AUROC; nan if a class is missing."""
    score, label = np.asarray(score, np.float64), np.asarray(label) > 0.5
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    from scipy.stats import rankdata

    r_pos = rankdata(np.concatenate([pos, neg]))[: len(pos)].sum()  # average ranks for ties
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def save_verifier(path: Path, model: VerifierMLP, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), meta=meta), path)


def load_verifier(path: Path, device: str = "cpu") -> tuple[VerifierMLP, dict]:
    ck = torch.load(Path(path), map_location=device, weights_only=False)
    a = ck["meta"]["arch"]
    m = VerifierMLP(a["d_in"], a["hidden"], a["n_hidden_layers"], a["dropout"], a["activation"]).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck["meta"]


def make_verifier_scorer(path: Path, name: str | None = None):
    """Scorer for the selection harness: score = verifier logit of each candidate's rep (CPU, < 1 ms)."""
    model, meta = load_verifier(path, "cpu")

    @torch.no_grad()
    def scorer(cands, rng) -> np.ndarray:
        return model(torch.as_tensor(np.asarray(cands.reps), dtype=torch.float32)).numpy()

    scorer.__name__ = name or f"ver_{meta['name']}"
    return scorer


def write_metrics(path: Path, metrics: dict) -> None:
    Path(path).write_text(json.dumps(metrics, indent=1))
