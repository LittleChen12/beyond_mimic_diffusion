"""Tests for per-step feature extraction and on-demand window assembly."""

import numpy as np
import pytest

from beyondmimic_repro.data.diffusion_windows import (
    active_reference_ranges,
    assemble_window,
    compute_step_features,
    valid_window_starts,
)
from beyondmimic_repro.rollout.isaaclab_rollout import IsaacLabRollout
from beyondmimic_repro.state import build_paper_hybrid_state_window, hybrid_state_schema


def _random_rollout(rng, total=60, links=14, ep_len=None, ep_end_reason=None, ref_step=2):
    quats = rng.normal(size=(total, 4))
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    ep_len = np.asarray(ep_len if ep_len is not None else [total], dtype=np.int64)
    ep_start = np.concatenate([[0], np.cumsum(ep_len)[:-1]])
    ref_frame_idx = np.concatenate(
        [np.arange(length, dtype=np.int64) * ref_step for length in ep_len]
    )
    return IsaacLabRollout(
        obs=rng.normal(size=(total, 8)).astype(np.float32),
        action=rng.normal(size=(total, 4)).astype(np.float32),
        states={
            "root_pos_w": rng.normal(size=(total, 3)),
            "root_quat_w": quats,
            "root_lin_vel_w": rng.normal(size=(total, 3)),
            "root_ang_vel_w": rng.normal(size=(total, 3)),
            "joint_pos": rng.normal(size=(total, 5)),
            "joint_vel": rng.normal(size=(total, 5)),
            "link_pos_w": rng.normal(size=(total, links, 3)),
            "link_quat_w": np.tile(np.array([1.0, 0, 0, 0]), (total, links, 1)),
            "link_lin_vel_w": rng.normal(size=(total, links, 3)),
            "link_ang_vel_w": rng.normal(size=(total, links, 3)),
        },
        ref_frame_idx=ref_frame_idx,
        ep_start=ep_start,
        ep_len=ep_len,
        ep_end_reason=np.asarray(
            ep_end_reason if ep_end_reason is not None else [2] * len(ep_len), dtype=np.int64
        ),
        metadata={"obs_segments": {"all": 8}},
        motion_idx=np.zeros(total, dtype=np.int64),
        ep_motion_idx=np.zeros(len(ep_len), dtype=np.int64),
    )


def test_assemble_window_matches_reference_implementation():
    rng = np.random.default_rng(3)
    rollout = _random_rollout(rng)
    features = compute_step_features(rollout, quat_format="wxyz")
    states = rollout.states
    for start, window_len, anchor_offset in [(0, 20, 3), (7, 20, 3), (11, 16, 0), (25, 10, 9)]:
        stop = start + window_len
        expected, _ = build_paper_hybrid_state_window(
            states["root_pos_w"][start:stop],
            states["root_quat_w"][start:stop],
            states["root_lin_vel_w"][start:stop],
            states["root_ang_vel_w"][start:stop],
            states["link_pos_w"][start:stop],
            states["link_lin_vel_w"][start:stop],
            current_index=anchor_offset,
            quat_format="wxyz",
        )
        actual = assemble_window(features, start, window_len, anchor_offset)
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_valid_window_starts_respects_episodes_and_survival():
    rng = np.random.default_rng(5)
    rollout = _random_rollout(rng, total=55, ep_len=[30, 25], ep_end_reason=[1, 0])
    starts, stats = valid_window_starts(rollout, window_len=20, anchor_offset=3, survival_steps=15)
    # episode 0 (terminated): 30 - 15 usable < 20 -> dropped entirely
    # episode 1 (time_out): starts 30..35
    assert starts.tolist() == [30, 31, 32, 33, 34, 35]
    assert stats["kept"] == 6
    assert stats["short_episode"] == 1


def test_valid_window_starts_standing_filter():
    rng = np.random.default_rng(7)
    rollout = _random_rollout(rng, total=40, ref_step=1)
    # anchor ref frame must lie in [10, 30]
    starts, stats = valid_window_starts(
        rollout, window_len=8, anchor_offset=2, active_ranges={0: (10, 30)}
    )
    anchors = starts + 2
    assert ((anchors >= 10) & (anchors <= 30)).all()
    assert stats["standing"] > 0


def test_active_reference_ranges_trims_standing_head_and_tail():
    frames = np.repeat(np.arange(100), 2)
    vel = np.ones((frames.shape[0], 6))
    standing = (frames < 20) | (frames >= 80)
    vel[standing] *= 0.01
    ranges = active_reference_ranges(
        frames, vel, None, threshold_frac=0.15, margin_frames=5
    )
    assert ranges[0] == (15, 84)


def test_active_reference_ranges_keeps_fully_active_motion():
    frames = np.repeat(np.arange(50), 3)
    vel = np.ones((frames.shape[0], 6)) + np.random.default_rng(0).normal(
        scale=0.1, size=(frames.shape[0], 6)
    )
    ranges = active_reference_ranges(frames, vel, None)
    assert ranges[0] == (0, 49)


def test_compute_step_features_rejects_wrong_link_count():
    rng = np.random.default_rng(9)
    rollout = _random_rollout(rng, links=10)
    with pytest.raises(ValueError, match="target links"):
        compute_step_features(rollout)
