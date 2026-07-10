"""Closed-loop tokenization for deploying the state-latent diffusion policy.

At deployment the denoiser needs history tokens built from live simulator
states with exactly the training-time numerics: per-step own-yaw body block,
anchor-relative root block (anchor = newest history frame), emphasis
projection, then per-dim normalization. This module implements that path in
torch for batched environments; ``tests/test_closed_loop_tokens.py`` checks it
bit-for-bit against the numpy training pipeline
(``data/diffusion_windows.py`` + ``data/diffusion_dataset.py``).
"""

from __future__ import annotations

from collections import deque

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install the torch extra to use beyondmimic_repro.diffusion.closed_loop") from exc


def quat_wxyz_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Rotation matrices `[.., 3, 3]` from wxyz quaternions `[.., 4]`."""
    q = quat / quat.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    rot = torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    )
    return rot.reshape(q.shape[:-1] + (3, 3))


def yaw_from_matrix(rot: torch.Tensor) -> torch.Tensor:
    return torch.atan2(rot[..., 1, 0], rot[..., 0, 0])


def yaw_rotation(yaw: torch.Tensor) -> torch.Tensor:
    """`Rz(yaw)` as `[.., 3, 3]`."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    rot = torch.stack([c, -s, zero, s, c, zero, zero, zero, one], dim=-1)
    return rot.reshape(yaw.shape + (3, 3))


def featurize_step(
    root_pos_w: torch.Tensor,
    root_quat_wxyz: torch.Tensor,
    root_lin_vel_w: torch.Tensor,
    root_ang_vel_w: torch.Tensor,
    link_pos_w: torch.Tensor,
    link_lin_vel_w: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Anchor-independent per-step features for a batch of envs.

    Mirrors ``data.diffusion_windows.compute_step_features`` (torch, batched):
    world-frame root quantities plus the body block in each step's own root
    yaw frame.
    """
    rot = quat_wxyz_to_matrix(root_quat_wxyz)
    yaw = yaw_from_matrix(rot)
    yaw_inv = yaw_rotation(-yaw)
    body_pos_local = torch.einsum("nij,nbj->nbi", yaw_inv, link_pos_w - root_pos_w[:, None, :])
    body_vel_local = torch.einsum("nij,nbj->nbi", yaw_inv, link_lin_vel_w - root_lin_vel_w[:, None, :])
    batch = root_pos_w.shape[0]
    return {
        "root_pos_w": root_pos_w,
        "root_yaw": yaw,
        "root_rot6d_w": torch.cat([rot[..., :, 0], rot[..., :, 1]], dim=-1),
        "root_lin_vel_w": root_lin_vel_w,
        "root_ang_vel_w": root_ang_vel_w,
        "body_local": torch.cat(
            [body_pos_local.reshape(batch, -1), body_vel_local.reshape(batch, -1)], dim=-1
        ),
    }


class HistoryTokenBuffer:
    """Rolling per-env buffer producing normalized history tokens.

    Push one ``featurize_step`` dict plus the executed latent per control
    step; ``tokens()`` assembles `[num_envs, history_len, token_dim]` with the
    newest frame as the yaw anchor, applying the checkpoint's emphasis
    projection and per-dim normalization.
    """

    def __init__(
        self,
        history_len: int,
        projection: torch.Tensor,
        token_mean: torch.Tensor,
        token_std: torch.Tensor,
        latent_dim: int,
    ) -> None:
        self.history_len = history_len
        self.projection = projection
        self.token_mean = token_mean
        self.token_std = token_std
        self.latent_dim = latent_dim
        self._steps: deque[dict[str, torch.Tensor]] = deque(maxlen=history_len)
        self._latents: deque[torch.Tensor] = deque(maxlen=history_len)

    def push(self, features: dict[str, torch.Tensor], latent: torch.Tensor) -> None:
        self._steps.append({k: v.clone() for k, v in features.items()})
        self._latents.append(latent.clone())

    def reset_env(self, env_ids: torch.Tensor) -> None:
        """Invalidate buffered frames for reset envs by marking them stale."""
        for step in self._steps:
            for value in step.values():
                value[env_ids] = value[env_ids] * 0.0
        for latent in self._latents:
            latent[env_ids] = 0.0

    @property
    def full(self) -> bool:
        return len(self._steps) == self.history_len

    def tokens(self) -> torch.Tensor:
        if not self.full:
            raise RuntimeError(f"history buffer has {len(self._steps)} of {self.history_len} frames")
        anchor = self._steps[-1]
        yaw_inv = yaw_rotation(-anchor["root_yaw"])  # [N, 3, 3]

        states = []
        for step in self._steps:
            pos_rel = torch.einsum("nij,nj->ni", yaw_inv, step["root_pos_w"] - anchor["root_pos_w"])
            cols = step["root_rot6d_w"].reshape(-1, 2, 3)
            rot6d_rel = torch.einsum("nij,ncj->nci", yaw_inv, cols).reshape(-1, 6)
            lin_rel = torch.einsum(
                "nij,nj->ni", yaw_inv, step["root_lin_vel_w"] - anchor["root_lin_vel_w"]
            )
            ang_rel = torch.einsum("nij,nj->ni", yaw_inv, step["root_ang_vel_w"])
            states.append(
                torch.cat([pos_rel, rot6d_rel, lin_rel, ang_rel, step["body_local"]], dim=-1)
            )
        stacked = torch.stack(states, dim=1)  # [N, H, 99]
        projected = stacked @ self.projection.T
        tokens = torch.cat([projected, torch.stack(list(self._latents), dim=1)], dim=-1)
        return (tokens - self.token_mean) / self.token_std

    def latent_from_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Denormalized latent slice of `[.., token_dim]` normalized tokens."""
        offset = self.token_mean.shape[0] - self.latent_dim
        return tokens[..., offset:] * self.token_std[offset:] + self.token_mean[offset:]


__all__ = [
    "HistoryTokenBuffer",
    "featurize_step",
    "quat_wxyz_to_matrix",
    "yaw_from_matrix",
    "yaw_rotation",
]
