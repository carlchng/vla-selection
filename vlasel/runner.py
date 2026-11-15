"""Run a set of episodes resumably: one JSON (+ optional mp4, + optional decision log) per episode."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .common import (PolicyBundle, derive_seed, make_env, out_dir, save_npz_atomic, standard_init_states,
                     task_language, write_json, write_video)
from .rollout import SCORERS, run_episode


def eval_episode_specs(cfg: dict, states_per_task: int | None = None, tasks=None) -> list[dict]:
    """The standard evaluation set: task t, LIBERO init state i (i < 50). init_key = 'eval{i}'."""
    n = states_per_task or cfg["env"]["n_eval_states"]
    specs = []
    for t in (tasks if tasks is not None else range(10)):
        states = standard_init_states(cfg, t)
        assert len(states) >= n
        for i in range(n):
            specs.append(dict(task_id=t, init_key=f"eval{i}", init_state=states[i]))
    return specs


def parse_shard(shard: str | None) -> tuple[int, int]:
    if not shard:
        return 0, 1
    i, n = shard.split("/")
    return int(i), int(n)


def run_set(cfg: dict, bundle: PolicyBundle, run_name: str, specs: list[dict], *, h: int, mode: str,
            K: int = 1, scorer: str = "first", noise_ns: str = "noise", save_video: bool = True,
            log_decisions: bool = False, shard: str | None = None, extra: dict | None = None) -> Path:
    """Run `specs` (task_id, init_key, init_state), skipping episodes already on disk.

    Seeds: env reset seed depends on (global seed, task, init_key) only, so it is shared by all methods.
    Noise: decision d of an episode uses derive_seed(noise_ns, global seed, task, init_key, d).
    """
    rd = out_dir(cfg, run_name)
    (rd / "episodes").mkdir(exist_ok=True)
    si, sn = parse_shard(shard)
    envs: dict[int, object] = {}
    max_steps = cfg["env"]["max_steps"]
    write_json(rd / "run_config.json", dict(h=h, mode=mode, K=K, scorer=scorer, noise_ns=noise_ns,
                                            policy=cfg["policy"], env=cfg["env"], seed=cfg["seed"],
                                            weights_digest=bundle.weights_digest(), **(extra or {})))
    todo = [s for j, s in enumerate(specs) if j % sn == si]
    t_start = time.time()
    for n_done, s in enumerate(todo):
        tid, key = s["task_id"], s["init_key"]
        name = f"t{tid}_{key}"
        jpath = rd / "episodes" / f"{name}.json"
        if jpath.exists():
            continue
        if tid not in envs:
            envs[tid] = make_env(cfg, tid)
        seed = derive_seed(cfg["seed"], "env", tid, key)
        res = run_episode(
            bundle, envs[tid], s["init_state"], task_language(cfg, tid), h, max_steps, seed,
            mode=mode, K=K, scorer=SCORERS[scorer], noise_ns=noise_ns,
            noise_key=(cfg["seed"], tid, key), log_decisions=log_decisions, record_frames=save_video,
        )
        rec = dict(task_id=tid, init_key=key, success=bool(res.success), length=res.length,
                   n_decisions=res.n_decisions, wall_s=res.wall_s, policy_s=res.policy_s, h=h, K=K,
                   mode=mode, scorer=scorer, noise_ns=noise_ns, env_seed=seed, **s.get("meta", {}))
        if save_video:
            vpath = rd / "videos" / f"{name}.mp4"
            write_video(vpath, res.frames, cfg["env"]["video_fps"])
            rec["video"] = str(vpath.relative_to(rd))
        if log_decisions:
            D = res.decisions
            acts = np.zeros((len(D), h, bundle.action_dim), np.float32)  # zero-padded past n_exec
            for i, d in enumerate(D):
                acts[i, : d["n_exec"]] = d["actions"][: d["n_exec"]]
            (rd / "decisions").mkdir(exist_ok=True)
            save_npz_atomic(
                rd / "decisions" / f"{name}.npz",
                step=np.array([d["step"] for d in D], np.int32),
                n_exec=np.array([d["n_exec"] for d in D], np.int32),
                chosen=np.array([d["chosen"] for d in D], np.int32),
                actions=acts,
                exec_rep=np.stack([d["exec_rep"] for d in D]).astype(np.float16),
                cand_reps=np.stack([d["cand_reps"] for d in D]),
                cand_actions=np.stack([d["cand_actions"] for d in D]),
                u=np.array([d["u"] for d in D], np.float32),
                vlm_feat=np.stack([d["vlm_feat"] for d in D]),
                state=np.stack([d["state"] for d in D]).astype(np.float32),
                success=np.array(res.success), task_id=np.array(tid), length=np.array(res.length),
            )
            rec["decisions"] = f"decisions/{name}.npz"
        write_json(jpath, rec)
        el = time.time() - t_start
        print(f"[{run_name}] {n_done + 1}/{len(todo)} {name} success={res.success} len={res.length} "
              f"dec={res.n_decisions} {res.wall_s:.0f}s (elapsed {el / 60:.1f}m)", flush=True)
    for e in envs.values():
        e.close()
    return rd


def load_run(cfg: dict, run_name: str) -> list[dict]:
    rd = out_dir(cfg, run_name)
    return [json.load(open(p)) for p in sorted((rd / "episodes").glob("*.json"))]
