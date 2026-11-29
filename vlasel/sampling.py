"""K-candidate sampling from frozen SmolVLA with one shared vision-language prefix (KV cache).

Mirrors `VLAFlowMatching.sample_actions` + `denoise_step` + `euler_integrate` (LeRobot 0.7.0) exactly,
except that (1) the prefix is run once at batch 1 and its KV cache is repeated K times, and (2) the
action expert's final-layer hidden states at the last denoising step are returned alongside actions.
`tests` in scripts/verify_sampling.py check numerical equivalence against `predict_action_chunk`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from .common import PolicyBundle, Timer, derive_seed


@dataclass
class Candidates:
    actions_norm: torch.Tensor  # (K, chunk, action_dim) normalized policy space
    actions: np.ndarray  # (K, chunk, action_dim) env space (unnormalized)
    reps: np.ndarray  # (K, D_expert) float32: mean-pooled final-layer action-token hidden, last denoise step
    vlm_feat: np.ndarray  # (D_vlm,) float32: mean-pooled final-layer VLM prefix hidden (valid tokens)
    state: np.ndarray | None = None  # (8,) robot state of the observation; set by the rollout loop (Design B critic)
    t_prefix: float = 0.0
    t_denoise: float = 0.0
    n_prefix_calls: int = 0

    @property
    def K(self) -> int:
        return self.actions.shape[0]


def make_noise(bundle: PolicyBundle, K: int, seed: int) -> torch.Tensor:
    """K independent initial noises on CPU (identical on any device).

    Candidate k gets its own seed derive_seed(seed, k), so candidate k's noise does not depend on K:
    the first candidate of any K equals the K=1 draw, and the K=8 pool is a prefix of the K=16 pool.
    """
    out = torch.empty((K, bundle.chunk_size, bundle.max_action_dim), dtype=torch.float32)
    for k in range(K):
        g = torch.Generator().manual_seed(derive_seed(seed, k))
        out[k] = torch.randn((bundle.chunk_size, bundle.max_action_dim), generator=g)
    return out


def criticality(reps: np.ndarray) -> float:
    """u = mean over coordinates of the variance across the K candidate representations."""
    return float(np.asarray(reps, dtype=np.float64).var(axis=0).mean())


def _denoise_with_hidden(m, prefix_pad_masks, kv, x_t, timestep):
    """Copy of VLAFlowMatching.denoise_step that also returns the expert's final-layer hidden states."""
    suffix_embs, suffix_pad_masks, suffix_att_masks = m.embed_suffix(x_t, timestep)
    suffix_len = suffix_pad_masks.shape[1]
    batch_size = prefix_pad_masks.shape[0]
    prefix_len = prefix_pad_masks.shape[1]
    prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
    suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
    full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
    position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
    outputs_embeds, _ = m.vlm_with_expert.forward(
        attention_mask=full_att_2d_masks,
        position_ids=position_ids,
        past_key_values=kv,
        inputs_embeds=[None, suffix_embs],
        use_cache=m.config.use_cache,
    )
    if kv is not None:
        for layer in kv.layers:
            layer.crop(prefix_len - layer.get_seq_length())
    suffix_out = outputs_embeds[1][:, -m.config.chunk_size :].to(dtype=torch.float32)
    return m.action_out_proj(suffix_out), suffix_out


@torch.no_grad()
def sample_candidates(bundle: PolicyBundle, batch: dict, K: int, noise: torch.Tensor | None = None,
                      seed: int | None = None, timed: bool = False) -> Candidates:
    """Draw K action chunks from K independent initial noises for one observation.

    `batch` is the output of `bundle.obs_to_batch` (batch size 1). The VLM prefix (images, language,
    state) is encoded once; its KV cache is repeated K times and the K chunks are denoised in one batched
    pass. Returns actions, per-candidate action-expert representations and pooled VLM prefix features.
    """
    policy, m = bundle.policy, bundle.policy.model
    dev = bundle.device
    if noise is None:
        noise = make_noise(bundle, K, 0 if seed is None else seed)
    assert noise.shape[0] == K
    noise = noise.to(dev, dtype=torch.float32)

    tp, td = Timer(dev if timed else None), Timer(dev if timed else None)
    with tp:
        batch = policy._prepare_batch(dict(batch))
        images, img_masks = policy.prepare_images(batch)
        state = policy.prepare_state(batch)
        lang_tokens, lang_masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        assert state.shape[0] == 1, "sample_candidates expects a single observation"
        prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        att2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
        (prefix_out, _), kv = m.vlm_with_expert.forward(
            attention_mask=att2d, position_ids=pos, past_key_values=None,
            inputs_embeds=[prefix_embs, None], use_cache=m.config.use_cache,
        )
        mask = prefix_pad_masks[0].float()
        vlm_feat = (prefix_out[0].float() * mask[:, None]).sum(0) / mask.sum()

    with td:
        if K > 1:
            for layer in kv.layers:
                layer.batch_repeat_interleave(K)
            prefix_pad_masks = prefix_pad_masks.expand(K, -1).contiguous()
        n = m.config.num_steps
        dt = -1.0 / n
        x_t, hidden = noise, None
        for step in range(n):
            t = torch.full((K,), 1.0 + step * dt, dtype=torch.float32, device=dev)
            v_t, hidden = _denoise_with_hidden(m, prefix_pad_masks, kv, x_t, t)
            x_t = x_t + dt * v_t
        actions_norm = x_t[:, :, : bundle.action_dim]
        reps = hidden.mean(dim=1)  # (K, D_expert): last-step, final-layer, mean over action tokens

    return Candidates(
        actions_norm=actions_norm,
        actions=bundle.actions_to_env(actions_norm),
        reps=reps.float().cpu().numpy(),
        vlm_feat=vlm_feat.cpu().numpy(),
        t_prefix=tp.t,
        t_denoise=td.t,
        n_prefix_calls=1,
    )
