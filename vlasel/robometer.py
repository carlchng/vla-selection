"""Offline Robometer-4B labeling of finished rollouts (never used inside the control loop).

For an episode video (T+1 frames: initial frame + one per env step) and a list of boundary frame
indices, query Robometer on the video truncated at each boundary, uniformly subsampled to the frame
budget (first and last frame always kept). p = last-frame progress (clamped to [0,1], as LeRobot's
`compute_reward`), s = last-frame success probability.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .common import pick_device

ROBOMETER_REVISION = "d909dc9caf341cfbe72c77d65acb6c13cd932d1a"


def subsample_indices(last: int, budget: int) -> np.ndarray:
    n = min(budget, last + 1)
    return np.unique(np.round(np.linspace(0, last, n)).astype(int))


def chunk_boundaries(lengths_exec: list[int]) -> list[int]:
    """Frame index at the start (0) and at the end of every executed chunk."""
    return [0] + list(np.cumsum(lengths_exec).astype(int))


def plain_boundaries(length: int, h: int) -> list[int]:
    """Plain-policy episodes re-query every h steps; the last chunk may be cut short by success/timeout."""
    return [0] + list(range(h, length, h)) + ([length] if length > 0 else [])


class RobometerLabeler:
    def __init__(self, cfg: dict, device: torch.device | None = None):
        from lerobot.configs.rewards import RewardModelConfig
        from lerobot.rewards.robometer import RobometerRewardModel
        from lerobot.rewards.robometer.modeling_robometer import ROBOMETER_INPUT_KEYS, decode_progress_outputs
        from lerobot.rewards.robometer.processor_robometer import RobometerEncoderProcessorStep

        rc = cfg["robometer"]
        self.device = device or pick_device(cfg["device"])
        self.budget = rc["frame_budget"]
        self.batch_size = rc["batch_size"]
        mcfg = RewardModelConfig.from_pretrained(rc["repo_id"], revision=ROBOMETER_REVISION)
        mcfg.device = str(self.device)
        self.model = RobometerRewardModel.from_pretrained(rc["repo_id"], config=mcfg, revision=ROBOMETER_REVISION)
        self.model.to(self.device).eval()
        self.encoder = RobometerEncoderProcessorStep(
            base_model_id=mcfg.base_model_id, max_frames=None,  # we subsample ourselves (not "last N")
            use_multi_image=mcfg.use_multi_image, use_per_frame_progress_token=mcfg.use_per_frame_progress_token,
        )
        self._keys = ROBOMETER_INPUT_KEYS
        self._decode = decode_progress_outputs
        self.discrete = mcfg.use_discrete_progress
        self.n_queries, self.query_s = 0, 0.0

    @torch.no_grad()
    def _query(self, samples: list[tuple[np.ndarray, str]]) -> tuple[np.ndarray, np.ndarray]:
        enc = self.encoder.encode_samples(samples)
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in enc.items() if k in self._keys}
        pl, sl = self.model._compute_rbm_logits(inputs)
        dec = self._decode(pl, sl, is_discrete_mode=self.discrete)
        p = np.array([np.clip(seq[-1], 0.0, 1.0) for seq in dec["progress_pred"]], np.float32)
        s = np.array([seq[-1] for seq in dec["success_probs"]], np.float32)
        return p, s

    def label(self, frames: np.ndarray, task: str, boundaries: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Progress and success prob for the video truncated at each boundary frame index."""
        samples = [(frames[subsample_indices(int(b), self.budget)], task) for b in boundaries]
        P = np.zeros(len(samples), np.float32)
        S = np.zeros(len(samples), np.float32)
        # LeRobot's token extraction stacks per-frame outputs across the batch, so a batch must hold
        # samples with equal frame counts: group by count (only the first few boundaries differ).
        groups: dict[int, list[int]] = {}
        for j, (fr, _) in enumerate(samples):
            groups.setdefault(len(fr), []).append(j)
        for idx in groups.values():
            for i in range(0, len(idx), self.batch_size):
                sel = idx[i: i + self.batch_size]
                t = time.perf_counter()
                p, s = self._query([samples[j] for j in sel])
                if self.device.type in ("cuda", "mps"):
                    getattr(torch, self.device.type).synchronize()
                self.query_s += time.perf_counter() - t
                self.n_queries += len(p)
                P[sel], S[sel] = p, s
        return P, S

    @property
    def sec_per_query(self) -> float:
        return self.query_s / max(self.n_queries, 1)
