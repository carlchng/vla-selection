"""Proposal critic (Design B): an MLP over [VLM prefix features, robot state, a chunk's first h actions].

Q(o, l, A) is fitted by regression onto the discounted return of the executed chunk under the base policy
(derive_targets.py: G_sparse, G_dense, G_dense_outcome with config `targets.gamma`). At test time the K candidates
of a decision point share the observation (VLM features, state) and differ only in their actions; the harness
executes the argmax (vlasel/rollout.py).

Network, save format and optimizer are the Design A verifier's (vlasel/verifier.py), so the two designs differ in
input, objective and labels only. The network's output is a predicted return here, not a logit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .verifier import load_verifier

RETURNS = {"sparse": "G_sparse", "dense": "G_dense", "dense_outcome": "G_dense_outcome"}


def critic_features(vlm_feat, state, actions) -> np.ndarray:
    """(N, D_vlm), (N, D_state), (N, h, action_dim) -> (N, D_vlm + D_state + h * action_dim) float32.

    Actions are env space (unnormalized), as dataset.npz and Candidates.actions hold them. In training, the last
    decision of an episode may have fewer than h executed actions; dataset.npz zero-pads them.
    """
    vlm_feat, state, actions = (np.asarray(a, np.float32) for a in (vlm_feat, state, actions))
    return np.concatenate([vlm_feat, state, actions.reshape(len(actions), -1)], axis=1)


def make_critic_scorer(path: Path, name: str | None = None):
    """Scorer for the selection harness: score = predicted return of each candidate's first h actions (CPU)."""
    model, meta = load_verifier(path, "cpu")
    h = meta["h"]

    @torch.no_grad()
    def scorer(cands, rng) -> np.ndarray:
        if getattr(cands, "state", None) is None:
            raise RuntimeError("critic scorer needs cands.state (set by the rollout loop in vlasel/rollout.py)")
        K = len(cands.actions)
        x = critic_features(np.broadcast_to(cands.vlm_feat, (K, len(cands.vlm_feat))),
                            np.broadcast_to(cands.state, (K, len(cands.state))), np.asarray(cands.actions)[:, :h])
        assert x.shape[1] == meta["arch"]["d_in"], (x.shape, meta["arch"]["d_in"])
        return model(torch.as_tensor(x)).numpy()

    scorer.__name__ = name or f"crit_{meta['name']}"
    return scorer
