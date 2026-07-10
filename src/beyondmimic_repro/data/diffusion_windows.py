"""Per-step feature extraction and window assembly for diffusion training.

Storing dense `[num_windows, window_len, 99]` states wastes ~window_len x the
disk/RAM of the underlying rollout, so the dataset keeps flat per-step arrays
and assembles yaw-centric windows on demand:

- anchor-independent per-step features are precomputed once
  (`compute_step_features`), including each step's own-yaw-frame body block;
- the 15-D root block is anchor-relative and therefore assembled per window
  (`assemble_window`), reproducing `state.build_paper_hybrid_state_window`
  bit-for-bit (see tests/test_diffusion_windows.py).

Window validity (`valid_window_starts`) never crosses an episode boundary,
excludes the last `survival_steps` before a failure termination, and can be
restricted to each motion's active (non-standing) reference-frame range.
"""

from __future__ import annotations

import numpy as np

from beyondmimic_repro.rollout.isaaclab_rollout import IsaacLabRollout
from beyondmimic_repro.state import (
    HybridStateSchema,
    _yaw_matrix_batch,
    hybrid_state_schema,
    matrix_to_rot6d_array,
    quat_to_matrix_array,
    yaw_from_matrix_array,
)

STEP_FEATURE_KEYS = (
    "root_pos_w",
    "root_yaw",
    "root_rot6d_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
    "body_local",
)


def compute_step_features(
    rollout: IsaacLabRollout,
    quat_format: str = "wxyz",
    schema: HybridStateSchema | None = None,
) -> dict[str, np.ndarray]:
    """Anchor-independent per-step features for the paper hybrid state.

    IsaacLab rollouts store quaternions as ``wxyz``. The body block (position
    and linear velocity in each step's own root-yaw frame) is final here; the
    root block is stored in world frame and made anchor-relative per window.
    """
    schema = schema or hybrid_state_schema()
    states = rollout.states
    root_pos = states["root_pos_w"].astype(np.float64)
    root_rot = quat_to_matrix_array(states["root_quat_w"], quat_format=quat_format)
    root_yaw = yaw_from_matrix_array(root_rot)
    root_lin_vel = states["root_lin_vel_w"].astype(np.float64)
    root_ang_vel = states["root_ang_vel_w"].astype(np.float64)
    body_pos = states["link_pos_w"].astype(np.float64)
    body_lin_vel = states["link_lin_vel_w"].astype(np.float64)
    if body_pos.shape[1] != schema.target_body_count:
        raise ValueError(
            f"rollout has {body_pos.shape[1]} target links, schema expects {schema.target_body_count}"
        )

    yaw_inv = _yaw_matrix_batch(-root_yaw)
    body_pos_local = np.einsum("tij,tbj->tbi", yaw_inv, body_pos - root_pos[:, None, :])
    body_vel_local = np.einsum("tij,tbj->tbi", yaw_inv, body_lin_vel - root_lin_vel[:, None, :])
    total = root_pos.shape[0]
    body_local = np.concatenate(
        [body_pos_local.reshape(total, -1), body_vel_local.reshape(total, -1)], axis=-1
    )

    return {
        "root_pos_w": root_pos,
        "root_yaw": root_yaw,
        "root_rot6d_w": matrix_to_rot6d_array(root_rot),
        "root_lin_vel_w": root_lin_vel,
        "root_ang_vel_w": root_ang_vel,
        "body_local": body_local,
    }


def assemble_window(
    features: dict[str, np.ndarray],
    start: int,
    window_len: int,
    anchor_offset: int,
    schema: HybridStateSchema | None = None,
) -> np.ndarray:
    """Assemble one `[window_len, 99]` yaw-centric hybrid state window.

    ``anchor_offset`` selects the current frame within the window (paper: the
    last history token); the root block is expressed relative to that frame.
    """
    schema = schema or hybrid_state_schema()
    if not 0 <= anchor_offset < window_len:
        raise ValueError(f"anchor_offset must be in [0,{window_len - 1}], got {anchor_offset}")
    stop = start + window_len
    anchor = start + anchor_offset

    yaw_inv = _yaw_matrix_batch(np.array([-features["root_yaw"][anchor]]))[0]
    pos = features["root_pos_w"][start:stop]
    lin_vel = features["root_lin_vel_w"][start:stop]
    rot6d = features["root_rot6d_w"][start:stop]

    root_pos_rel = (pos - features["root_pos_w"][anchor]) @ yaw_inv.T
    # rot6d columns are the first two rotation-matrix columns; left-multiplying
    # by the anchor yaw inverse rotates each column vector.
    cols = np.stack([rot6d[:, :3], rot6d[:, 3:]], axis=1)
    rot6d_rel = (cols @ yaw_inv.T).reshape(-1, 6)
    lin_vel_rel = (lin_vel - features["root_lin_vel_w"][anchor]) @ yaw_inv.T
    ang_vel_rel = features["root_ang_vel_w"][start:stop] @ yaw_inv.T

    window = np.concatenate(
        [root_pos_rel, rot6d_rel, lin_vel_rel, ang_vel_rel, features["body_local"][start:stop]],
        axis=-1,
    )
    if window.shape != (window_len, schema.state_dim):
        raise ValueError(f"assembled window has shape {window.shape}, expected {(window_len, schema.state_dim)}")
    return window


def assemble_windows(
    features: dict[str, np.ndarray],
    starts: np.ndarray,
    window_len: int,
    anchor_offset: int,
    schema: HybridStateSchema | None = None,
) -> np.ndarray:
    """Assemble `[num_windows, window_len, 99]` for a batch of window starts."""
    return np.stack(
        [assemble_window(features, int(s), window_len, anchor_offset, schema) for s in starts],
        axis=0,
    )


def active_reference_ranges(
    ref_frame_idx: np.ndarray,
    ref_joint_vel: np.ndarray,
    motion_idx: np.ndarray | None,
    *,
    threshold_frac: float = 0.15,
    margin_frames: int = 60,
) -> dict[int, tuple[int, int]]:
    """Per-motion active (non-standing) reference-frame range.

    Standing segments at motion starts/ends would otherwise dominate the data
    and become an attractor for the diffusion model. Activity is measured from
    the recorded reference joint velocities: a frame is active when its mean
    ``||joint_vel_ref||`` exceeds ``threshold_frac`` x the motion's median
    over active-ish frames. The range is then widened by ``margin_frames`` so
    transitions into/out of standing stay represented.
    """
    if motion_idx is None:
        motion_idx = np.zeros(ref_frame_idx.shape[0], dtype=np.int64)
    vel_norm = np.linalg.norm(ref_joint_vel, axis=-1)
    ranges: dict[int, tuple[int, int]] = {}
    for motion in np.unique(motion_idx):
        mask = motion_idx == motion
        frames = ref_frame_idx[mask].astype(np.int64)
        norms = vel_norm[mask]
        max_frame = int(frames.max())
        sums = np.bincount(frames, weights=norms, minlength=max_frame + 1)
        counts = np.bincount(frames, minlength=max_frame + 1)
        seen = counts > 0
        profile = np.zeros(max_frame + 1)
        profile[seen] = sums[seen] / counts[seen]
        reference_level = np.median(profile[seen & (profile > 0)])
        active = seen & (profile > threshold_frac * reference_level)
        if not active.any():
            ranges[int(motion)] = (0, max_frame)
            continue
        lo = max(0, int(np.flatnonzero(active).min()) - margin_frames)
        hi = min(max_frame, int(np.flatnonzero(active).max()) + margin_frames)
        ranges[int(motion)] = (lo, hi)
    return ranges


def valid_window_starts(
    rollout: IsaacLabRollout,
    window_len: int,
    anchor_offset: int,
    *,
    stride: int = 1,
    survival_steps: int = 0,
    active_ranges: dict[int, tuple[int, int]] | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Valid window start indices into the flat step arrays, plus drop stats.

    A window is valid when it lies inside one episode, ends at least
    ``survival_steps`` before a failure termination (paper's survival check:
    states shortly before a fall are already doomed), and its anchor frame is
    within the motion's active reference range.
    """
    starts: list[int] = []
    stats = {"kept": 0, "short_episode": 0, "survival_cut": 0, "standing": 0}
    for ep in range(rollout.num_episodes):
        ep_start = int(rollout.ep_start[ep])
        ep_len = int(rollout.ep_len[ep])
        usable = ep_len - (survival_steps if int(rollout.ep_end_reason[ep]) == 1 else 0)
        if usable < window_len:
            stats["short_episode"] += 1
            continue
        stats["survival_cut"] += max(0, (ep_len - usable + stride - 1) // stride)
        for offset in range(0, usable - window_len + 1, stride):
            start = ep_start + offset
            if active_ranges is not None:
                anchor = start + anchor_offset
                motion = 0 if rollout.motion_idx is None else int(rollout.motion_idx[anchor])
                lo, hi = active_ranges[motion]
                if not lo <= int(rollout.ref_frame_idx[anchor]) <= hi:
                    stats["standing"] += 1
                    continue
            starts.append(start)
    stats["kept"] = len(starts)
    return np.asarray(starts, dtype=np.int64), stats


__all__ = [
    "STEP_FEATURE_KEYS",
    "active_reference_ranges",
    "assemble_window",
    "assemble_windows",
    "compute_step_features",
    "valid_window_starts",
]
