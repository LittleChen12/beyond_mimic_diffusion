"""Loader for IsaacLab-collected teacher rollouts (collect_beyondmimic_rollout.py).

The npz layout is flat `[total_steps, ...]` arrays plus `ep_start`/`ep_len`
episode indexing and a JSON `metadata` blob describing observation segments.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from beyondmimic_repro.validation import ensure_finite

STATE_KEYS = (
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
    "joint_pos",
    "joint_vel",
    "link_pos_w",
    "link_quat_w",
    "link_lin_vel_w",
    "link_ang_vel_w",
)


@dataclass(frozen=True)
class IsaacLabRollout:
    """Flat step arrays with episode indexing and semantic obs slicing."""

    obs: np.ndarray  # [total, obs_dim]
    action: np.ndarray  # [total, action_dim]
    states: dict[str, np.ndarray]  # world-frame robot state arrays, [total, ...]
    ref_frame_idx: np.ndarray  # [total]
    ep_start: np.ndarray  # [num_episodes]
    ep_len: np.ndarray  # [num_episodes]
    ep_end_reason: np.ndarray  # [num_episodes]; 0 time_out, 1 terminated, 2 cutoff
    metadata: dict
    motion_idx: np.ndarray | None = None  # [total]; index into metadata["motion_files"]
    ep_motion_idx: np.ndarray | None = None  # [num_episodes]

    @property
    def num_episodes(self) -> int:
        return int(self.ep_len.shape[0])

    @property
    def obs_segments(self) -> dict[str, int]:
        return dict(self.metadata["obs_segments"])

    def split_obs(self, obs: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Split `[.., obs_dim]` observations into named terms."""
        arr = self.obs if obs is None else obs
        segments = self.obs_segments
        total = sum(segments.values())
        if arr.shape[-1] != total:
            raise ValueError(f"obs last dim {arr.shape[-1]} != segment sum {total}")
        out: dict[str, np.ndarray] = {}
        offset = 0
        for name, size in segments.items():
            out[name] = arr[..., offset : offset + size]
            offset += size
        return out

    def _gather_terms(self, term_names: list[str], obs: np.ndarray | None = None) -> np.ndarray:
        split = self.split_obs(obs)
        return np.concatenate([split[name] for name in term_names], axis=-1)

    def encoder_inputs(self, obs: np.ndarray | None = None) -> np.ndarray:
        """Motion-intent inputs for the VAE encoder: (psi, e_anchor) terms."""
        return self._gather_terms(self.metadata["encoder_terms"], obs)

    def decoder_inputs(self, obs: np.ndarray | None = None) -> np.ndarray:
        """Proprioceptive conditioning for the VAE decoder."""
        return self._gather_terms(self.metadata["decoder_terms"], obs)

    def episode_slice(self, index: int) -> slice:
        start = int(self.ep_start[index])
        return slice(start, start + int(self.ep_len[index]))

    def iter_episodes(self):
        """Yield per-episode dicts of obs/action/states views."""
        for index in range(self.num_episodes):
            span = self.episode_slice(index)
            yield {
                "obs": self.obs[span],
                "action": self.action[span],
                "ref_frame_idx": self.ref_frame_idx[span],
                "end_reason": int(self.ep_end_reason[index]),
                "motion_idx": None if self.ep_motion_idx is None else int(self.ep_motion_idx[index]),
                **{key: value[span] for key, value in self.states.items()},
            }


def load_isaaclab_rollout(path: str | Path) -> IsaacLabRollout:
    """Load and validate a collect_beyondmimic_rollout.py npz file."""
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        obs = ensure_finite("obs", data["obs"]).astype(np.float32)
        action = ensure_finite("action", data["action"]).astype(np.float32)
        states = {
            key: ensure_finite(key, data[key]).astype(np.float32) for key in STATE_KEYS if key in data
        }
        ref_frame_idx = data["ref_frame_idx"]
        ep_start = data["ep_start"]
        ep_len = data["ep_len"]
        ep_end_reason = data["ep_end_reason"]
        motion_idx = data["motion_idx"] if "motion_idx" in data else None
        ep_motion_idx = data["ep_motion_idx"] if "ep_motion_idx" in data else None

    total = obs.shape[0]
    if action.shape[0] != total or ref_frame_idx.shape[0] != total:
        raise ValueError("obs/action/ref_frame_idx step counts disagree")
    for key, value in states.items():
        if value.shape[0] != total:
            raise ValueError(f"state '{key}' has {value.shape[0]} steps, expected {total}")
    if ep_start.shape != ep_len.shape or ep_start.shape != ep_end_reason.shape:
        raise ValueError("episode index arrays must share shape")
    if int(ep_len.sum()) != total:
        raise ValueError(f"episode lengths sum to {int(ep_len.sum())}, expected {total}")
    segment_sum = sum(metadata["obs_segments"].values())
    if obs.shape[-1] != segment_sum:
        raise ValueError(f"obs dim {obs.shape[-1]} != metadata segment sum {segment_sum}")

    return IsaacLabRollout(
        obs=obs,
        action=action,
        states=states,
        ref_frame_idx=ref_frame_idx,
        ep_start=ep_start,
        ep_len=ep_len,
        ep_end_reason=ep_end_reason,
        metadata=metadata,
        motion_idx=motion_idx,
        ep_motion_idx=ep_motion_idx,
    )
