"""Closed-loop tokenization must match the numpy training pipeline exactly."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from beyondmimic_repro.data.diffusion_windows import assemble_window, compute_step_features  # noqa: E402
from beyondmimic_repro.diffusion.closed_loop import (  # noqa: E402
    HistoryTokenBuffer,
    featurize_step,
)
from beyondmimic_repro.rollout.isaaclab_rollout import IsaacLabRollout  # noqa: E402
from beyondmimic_repro.state import emphasis_projection  # noqa: E402

HISTORY = 4
LINKS = 14


def _world_trajectory(rng, total=10, envs=3):
    quats = rng.normal(size=(total, envs, 4))
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    return {
        "root_pos_w": rng.normal(size=(total, envs, 3)),
        "root_quat_w": quats,
        "root_lin_vel_w": rng.normal(size=(total, envs, 3)),
        "root_ang_vel_w": rng.normal(size=(total, envs, 3)),
        "link_pos_w": rng.normal(size=(total, envs, LINKS, 3)),
        "link_lin_vel_w": rng.normal(size=(total, envs, LINKS, 3)),
    }


def test_history_tokens_match_training_pipeline():
    rng = np.random.default_rng(11)
    world = _world_trajectory(rng)
    total, envs = world["root_pos_w"].shape[:2]
    latent_dim = 5
    latents = rng.normal(size=(total, envs, latent_dim)).astype(np.float32)

    projection, _ = emphasis_projection(seed=7)
    token_dim = projection.shape[0] + latent_dim
    mean = rng.normal(size=token_dim).astype(np.float32)
    std = rng.uniform(0.5, 2.0, size=token_dim).astype(np.float32)

    # torch closed-loop path: push steps, read history tokens at the end
    buffer = HistoryTokenBuffer(
        HISTORY,
        torch.as_tensor(projection, dtype=torch.float64),
        torch.as_tensor(mean, dtype=torch.float64),
        torch.as_tensor(std, dtype=torch.float64),
        latent_dim,
    )
    for t in range(total):
        features = featurize_step(
            *(torch.as_tensor(world[key][t], dtype=torch.float64) for key in (
                "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w",
                "link_pos_w", "link_lin_vel_w",
            ))
        )
        buffer.push(features, torch.as_tensor(latents[t], dtype=torch.float64))
    tokens_torch = buffer.tokens().numpy()

    # numpy training path, per env: same window, anchor = last history frame
    start = total - HISTORY
    for env in range(envs):
        rollout = IsaacLabRollout(
            obs=np.zeros((total, 2), np.float32),
            action=np.zeros((total, 2), np.float32),
            states={
                key: world[key][:, env]
                for key in (
                    "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w",
                    "link_pos_w", "link_lin_vel_w",
                )
            }
            | {
                "joint_pos": np.zeros((total, 3), np.float32),
                "joint_vel": np.zeros((total, 3), np.float32),
                "link_quat_w": np.tile(np.array([1.0, 0, 0, 0], np.float32), (total, LINKS, 1)),
                "link_ang_vel_w": np.zeros((total, LINKS, 3), np.float32),
            },
            ref_frame_idx=np.arange(total),
            ep_start=np.array([0]),
            ep_len=np.array([total]),
            ep_end_reason=np.array([2]),
            metadata={"obs_segments": {"all": 2}},
        )
        features_np = compute_step_features(rollout, quat_format="wxyz")
        states_np = assemble_window(features_np, start, HISTORY, HISTORY - 1)
        projected = states_np @ projection.T
        tokens_np = np.concatenate([projected, latents[start:, env]], axis=-1)
        tokens_np = (tokens_np - mean) / std
        np.testing.assert_allclose(tokens_torch[env], tokens_np, atol=1e-9)


def test_reset_env_zeroes_buffered_frames():
    rng = np.random.default_rng(3)
    world = _world_trajectory(rng, total=HISTORY, envs=2)
    projection, _ = emphasis_projection(seed=7)
    buffer = HistoryTokenBuffer(
        HISTORY,
        torch.as_tensor(projection, dtype=torch.float64),
        torch.zeros(projection.shape[0] + 2, dtype=torch.float64),
        torch.ones(projection.shape[0] + 2, dtype=torch.float64),
        latent_dim=2,
    )
    for t in range(HISTORY):
        features = featurize_step(
            *(torch.as_tensor(world[key][t], dtype=torch.float64) for key in (
                "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w",
                "link_pos_w", "link_lin_vel_w",
            ))
        )
        buffer.push(features, torch.ones(2, 2, dtype=torch.float64))
    buffer.reset_env(torch.tensor([0]))
    tokens = buffer.tokens()
    assert torch.allclose(tokens[0, :, -2:], torch.zeros(HISTORY, 2, dtype=torch.float64))
    assert not torch.allclose(tokens[1, :, -2:], torch.zeros(HISTORY, 2, dtype=torch.float64))
