"""Shared plumbing: config, seeds, device, LIBERO env, SmolVLA loading, observation processing, video."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # macOS dev box sets MUJOCO_GL=cgl explicitly
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Hub HEAD requests stalled startup by ~11 min on the dev box; models are prefetched by setup_env.sh.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------------- config / seeds / io
def load_config(path: str | Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def out_dir(cfg: dict, *parts: str) -> Path:
    p = ROOT / cfg["out_dir"]
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def derive_seed(*parts) -> int:
    """Deterministic 31-bit seed from any tuple of printable parts (stable across machines/processes)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def require_h(cfg: dict) -> int:
    h = cfg["h"]["chosen"]
    if h is None:
        raise SystemExit("config.yaml h.chosen is null: run scripts/h_sweep.py and set it first.")
    return int(h)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def write_json(path: Path, obj) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")  # per-process: shards write the same files
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_npz_atomic(path: Path, **arrays) -> None:
    path = Path(path)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def write_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=8) as w:
        for fr in frames:
            w.append_data(fr)


def read_video(path: Path) -> np.ndarray:
    import imageio.v3 as iio

    return iio.imread(path, plugin="FFMPEG")  # (T, H, W, 3) uint8


def quiet_logs() -> None:
    for name in ["lerobot", "transformers", "httpx", "huggingface_hub", "robosuite", "root"]:
        logging.getLogger(name).setLevel(logging.ERROR)
    import warnings

    warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------- LIBERO
_SUITE = None


def get_suite(cfg: dict):
    global _SUITE
    if _SUITE is None:
        from lerobot.sim.integrations.libero import _get_suite

        _SUITE = _get_suite(cfg["env"]["suite"])
    return _SUITE


def task_language(cfg: dict, task_id: int) -> str:
    return get_suite(cfg).get_task(task_id).language


def standard_init_states(cfg: dict, task_id: int) -> np.ndarray:
    from lerobot.sim.integrations.libero import get_task_init_states

    return get_task_init_states(get_suite(cfg), task_id)


def make_env(cfg: dict, task_id: int):
    """One LeRobot LiberoEnv per task, with LeRobot's lerobot-eval defaults (standard init states)."""
    from lerobot.sim.integrations.libero import LiberoEnv

    e = cfg["env"]
    return LiberoEnv(
        task_suite=get_suite(cfg),
        task_id=task_id,
        task_suite_name=e["suite"],
        obs_type="pixels_agent_pos",
        observation_width=e["obs_size"],
        observation_height=e["obs_size"],
        init_states=True,
        episode_index=0,
        n_envs=1,
        num_steps_wait=e["num_steps_wait"],
        episode_length=e["max_steps"],
    )


def reset_env(env, init_state: np.ndarray, seed: int):
    """Reset to an explicit flattened MuJoCo init state (standard or generated)."""
    env._init_states = np.asarray(init_state)[None]
    env.init_state_id = 0
    obs, _ = env.reset(seed=seed)
    return obs


def seeded_placement_reset(E, seed: int) -> None:
    """Hard-reset a LIBERO env so its object layout is a function of `seed` alone (train-state generation only).

    LIBERO bug: every hard reset re-runs _setup_placement_initializer, which *appends* one OpenClose/TurnOnOff
    sampler per articulated init condition to object_property_initializers without clearing it. All copies
    sample the same joint and range (the last wins, so the layout distribution is unchanged), but the number of
    RNG draws grows with each reset, so the same seed gives a different layout depending on how many resets
    came before. Affects LIBERO-10 tasks 3, 8, 9 (drawer / stove / cabinet). Clearing the list first leaves
    exactly the copy this reset adds. Not used by the evaluation path (the standard protocol is untouched;
    there the saved init state overwrites the articulated joints anyway).
    """
    getattr(E, "env", E).object_property_initializers.clear()
    E.seed(seed)
    E.reset()


# ----------------------------------------------------------------------------- policy
class PolicyBundle:
    """SmolVLA + its LeRobot pre/post processors. Weights are frozen and never written."""

    def __init__(self, cfg: dict, device: torch.device | None = None):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.device = device or pick_device(cfg["device"])
        p = cfg["policy"]
        self.repo_id, self.revision = p["repo_id"], p["revision"]
        pcfg = PreTrainedConfig.from_pretrained(self.repo_id, revision=self.revision)
        pcfg.device = str(self.device)
        self.policy = SmolVLAPolicy.from_pretrained(self.repo_id, config=pcfg, revision=self.revision)
        self.policy.to(self.device).eval()
        for prm in self.policy.parameters():
            prm.requires_grad_(False)
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=self.repo_id,
            pretrained_revision=self.revision,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        self.chunk_size = self.policy.config.chunk_size
        self.max_action_dim = self.policy.config.max_action_dim
        self.action_dim = self.policy.config.action_feature.shape[0]

    def weights_digest(self) -> str:
        """Cheap fingerprint to assert weights never change."""
        h = hashlib.sha256()
        for name, t in sorted(self.policy.state_dict().items())[::25]:
            h.update(name.encode())
            h.update(t.detach().float().cpu().numpy().tobytes()[:4096])
        return h.hexdigest()[:16]

    def obs_to_batch(self, raw_obs: dict, task: str) -> dict:
        from lerobot.envs.utils import prepare_canonical_observation
        from lerobot.sim.integrations.libero import canonical_observation

        canon = canonical_observation(raw_obs)
        batch = prepare_canonical_observation({k: v[None] for k, v in canon.items()})
        batch["task"] = [task]
        return self.pre(batch)

    def actions_to_env(self, actions_norm: torch.Tensor) -> np.ndarray:
        """(..., action_dim) normalized policy actions -> unnormalized env actions (numpy)."""
        shape = actions_norm.shape
        flat = actions_norm.reshape(-1, shape[-1])
        out = self.post(flat)
        return out.reshape(shape).float().cpu().numpy()


def frame_from_obs(raw_obs: dict) -> np.ndarray:
    """Upright agent-view frame (LIBERO renders upside down; LeRobot flips by 180 deg)."""
    img = raw_obs["pixels"]["image"]
    return np.ascontiguousarray(img[::-1, ::-1])


def robot_state(raw_obs: dict) -> np.ndarray:
    from lerobot.sim.integrations.libero import canonical_observation

    return canonical_observation(raw_obs)["observation.state"].astype(np.float32)


class Timer:
    def __init__(self, device=None):
        self.device = device
        self.t = 0.0

    def __enter__(self):
        if self.device is not None:
            sync(self.device)
        self._s = time.perf_counter()
        return self

    def __exit__(self, *a):
        if self.device is not None:
            sync(self.device)
        self.t += time.perf_counter() - self._s
