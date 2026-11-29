"""Episode runner shared by every phase.

Two modes:
  * plain:  LeRobot's own `SmolVLAPolicy.select_action` with n_action_steps = h (the reference policy).
  * select: at each decision point draw K candidates with `sample_candidates`, let `scorer` pick one,
            execute its first h actions. Per-decision noise seeds depend only on (namespace, task,
            init-state key, decision index), so every method sees the same noises for the same K.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from .common import PolicyBundle, derive_seed, frame_from_obs, reset_env, robot_state, Timer
from .sampling import Candidates, criticality, make_noise, sample_candidates

# scorer(cands, rng) -> np.ndarray of K scores; the harness executes argmax (ties -> lowest index).
Scorer = Callable[[Candidates, np.random.Generator], np.ndarray]


def first_scorer(c: Candidates, rng) -> np.ndarray:
    s = np.zeros(c.K)
    s[0] = 1.0
    return s


def random_scorer(c: Candidates, rng) -> np.ndarray:
    return rng.random(c.K)


def medoid_scorer(c: Candidates, rng) -> np.ndarray:
    """Candidate closest on average (L2 over the whole env-space chunk) to the other candidates."""
    a = c.actions.reshape(c.K, -1).astype(np.float64)
    d = np.sqrt(((a[:, None, :] - a[None, :, :]) ** 2).sum(-1))
    return -d.sum(1) / max(c.K - 1, 1)


SCORERS = {"first": first_scorer, "random": random_scorer, "medoid": medoid_scorer}


@dataclass
class EpisodeResult:
    success: bool
    length: int  # env steps taken (excluding LIBERO's settle steps)
    n_decisions: int
    wall_s: float
    policy_s: float
    frames: list = field(default_factory=list, repr=False)
    decisions: list = field(default_factory=list, repr=False)  # per-decision log dicts (select mode)


def run_episode(
    bundle: PolicyBundle,
    env,
    init_state: np.ndarray,
    task: str,
    h: int,
    max_steps: int,
    seed: int,
    *,
    mode: str = "select",
    K: int = 1,
    scorer: Scorer | None = None,
    noise_ns: str = "noise",
    noise_key: tuple = (),
    log_decisions: bool = False,
    record_frames: bool = True,
) -> EpisodeResult:
    t0 = time.perf_counter()
    obs = reset_env(env, init_state, seed)
    frames = [frame_from_obs(obs)] if record_frames else []
    tpol = Timer(bundle.device)
    decisions = []
    step, n_dec, success = 0, 0, False

    if mode == "plain":
        bundle.policy.config.n_action_steps = h  # must precede reset(): the queue's maxlen is set there
        bundle.policy.reset()
        bundle.pre.reset()
        bundle.post.reset()
        torch.manual_seed(seed)  # SmolVLA draws its noise from the global RNG on the policy device
        while step < max_steps:
            with tpol:
                batch = bundle.obs_to_batch(obs, task)
                queue_empty = len(bundle.policy._queues["action"]) == 0
                act = bundle.policy.select_action(batch)
                act = bundle.post(act).float().cpu().numpy()[0]
            n_dec += int(queue_empty)
            obs, _, term, _, info = env.step(act)
            step += 1
            if record_frames:
                frames.append(frame_from_obs(obs))
            if info.get("is_success", False):
                success = True
                break
            if term:
                break
    else:
        scorer = scorer or first_scorer
        while step < max_steps:
            d_seed = derive_seed(noise_ns, *noise_key, n_dec)
            with tpol:
                batch = bundle.obs_to_batch(obs, task)
                cands = sample_candidates(bundle, batch, K, noise=make_noise(bundle, K, d_seed))
                cands.state = robot_state(obs)  # shared by all K candidates; part of the critic's input
                scores = np.asarray(scorer(cands, np.random.default_rng(d_seed)), dtype=np.float64)
            idx = int(np.argmax(scores))
            if log_decisions:
                decisions.append(dict(
                    step=step, chosen=idx, actions=cands.actions[idx, :h].copy(),
                    exec_rep=cands.reps[idx].copy(), cand_reps=cands.reps.astype(np.float16),
                    cand_actions=cands.actions.astype(np.float16), u=criticality(cands.reps),
                    vlm_feat=cands.vlm_feat.astype(np.float16), state=robot_state(obs),
                ))
            n_dec += 1
            for j in range(h):
                obs, _, term, _, info = env.step(cands.actions[idx, j])
                step += 1
                if record_frames:
                    frames.append(frame_from_obs(obs))
                if info.get("is_success", False):
                    success = True
                if success or term or step >= max_steps:
                    break
            if log_decisions:
                decisions[-1]["n_exec"] = j + 1
            if success or term:
                break

    return EpisodeResult(success=success, length=step, n_decisions=n_dec,
                         wall_s=time.perf_counter() - t0, policy_s=tpol.t,
                         frames=frames, decisions=decisions)
