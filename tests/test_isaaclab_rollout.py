"""Tests for the IsaacLab teacher-rollout loader."""

import json

import numpy as np
import pytest

from beyondmimic_repro.rollout.isaaclab_rollout import load_isaaclab_rollout

SEGMENTS = {
    "joint_pos_ref": 4,
    "joint_vel_ref": 4,
    "projected_gravity": 3,
    "position_b_ref": 3,
    "rotation_ref": 6,
    "base_ang_vel": 3,
    "joint_pos": 4,
    "joint_vel": 4,
    "last_action": 4,
}
ENCODER_TERMS = ["joint_pos_ref", "joint_vel_ref", "position_b_ref", "rotation_ref"]
DECODER_TERMS = ["projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "last_action"]


def write_fixture(path, total=30, ep_lens=(20, 10)):
    rng = np.random.default_rng(0)
    obs_dim = sum(SEGMENTS.values())
    metadata = {
        "obs_segments": SEGMENTS,
        "encoder_terms": ENCODER_TERMS,
        "decoder_terms": DECODER_TERMS,
        "control_dt": 0.02,
        "num_actions": 4,
    }
    ep_len = np.asarray(ep_lens, dtype=np.int64)
    ep_start = np.concatenate([[0], np.cumsum(ep_len)[:-1]])
    motion_idx = np.zeros(total, dtype=np.int64)
    np.savez(
        path,
        metadata=json.dumps(metadata),
        obs=rng.normal(size=(total, obs_dim)).astype(np.float32),
        action=rng.normal(size=(total, 4)).astype(np.float32),
        root_pos_w=rng.normal(size=(total, 3)).astype(np.float32),
        root_quat_w=rng.normal(size=(total, 4)).astype(np.float32),
        root_lin_vel_w=rng.normal(size=(total, 3)).astype(np.float32),
        root_ang_vel_w=rng.normal(size=(total, 3)).astype(np.float32),
        joint_pos=rng.normal(size=(total, 4)).astype(np.float32),
        joint_vel=rng.normal(size=(total, 4)).astype(np.float32),
        link_pos_w=rng.normal(size=(total, 2, 3)).astype(np.float32),
        link_quat_w=rng.normal(size=(total, 2, 4)).astype(np.float32),
        link_lin_vel_w=rng.normal(size=(total, 2, 3)).astype(np.float32),
        link_ang_vel_w=rng.normal(size=(total, 2, 3)).astype(np.float32),
        ref_frame_idx=np.arange(total, dtype=np.int64),
        motion_idx=motion_idx,
        ep_start=ep_start,
        ep_len=ep_len,
        ep_end_reason=np.array([1, 2], dtype=np.int64),
        ep_env_id=np.zeros(len(ep_len), dtype=np.int64),
        ep_motion_idx=motion_idx[ep_start],
    )


def test_load_and_split(tmp_path):
    path = tmp_path / "rollout.npz"
    write_fixture(path)
    rollout = load_isaaclab_rollout(path)
    assert rollout.num_episodes == 2
    assert rollout.obs.shape == (30, sum(SEGMENTS.values()))
    split = rollout.split_obs()
    assert {k: v.shape[-1] for k, v in split.items()} == SEGMENTS
    assert rollout.encoder_inputs().shape == (30, 17)
    assert rollout.decoder_inputs().shape == (30, 18)
    episodes = list(rollout.iter_episodes())
    assert [len(ep["obs"]) for ep in episodes] == [20, 10]
    assert episodes[0]["end_reason"] == 1
    assert episodes[0]["motion_idx"] == 0
    np.testing.assert_array_equal(episodes[1]["ref_frame_idx"], np.arange(20, 30))


def test_rejects_bad_episode_sum(tmp_path):
    path = tmp_path / "rollout.npz"
    write_fixture(path, total=30, ep_lens=(20, 5))
    with pytest.raises(ValueError, match="episode lengths"):
        load_isaaclab_rollout(path)
