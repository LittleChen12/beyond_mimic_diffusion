#!/usr/bin/env python3
"""Concatenate retargeted motion npz files into one sequential performance.

Aligns each next clip's root trajectory to the previous clip's final pose
(xy translation + yaw), inserts a short interpolated blend at every seam
(linear joints/positions, slerp orientation), and writes a merged npz
(optionally a GMR pkl for onboard deployment).

Example:
    python scripts/01_data/merge_motions.py \
        --inputs data/raw/motions/action1_retargeted.npz \
                 data/raw/motions/action2_retargeted.npz \
        --blend-seconds 0.5 \
        --output data/raw/motions/action12_retargeted.npz \
        --pkl-output data/raw/motions/action12_gmr.pkl
"""

from __future__ import annotations

import argparse
import pickle

import numpy as np


def quat_wxyz_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def yaw_quat_wxyz(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])


def quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def slerp(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    if np.dot(q0, q1) < 0.0:
        q1 = -q1
    dot = np.clip(np.dot(q0, q1), -1.0, 1.0)
    theta = np.arccos(dot)
    if theta < 1e-6:
        out = q0[None, :] * (1 - t[:, None]) + q1[None, :] * t[:, None]
    else:
        out = (
            np.sin((1 - t[:, None]) * theta) * q0[None, :] + np.sin(t[:, None] * theta) * q1[None, :]
        ) / np.sin(theta)
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def rotate_xy(points: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    rotated = points.copy()
    rotated[..., 0] = c * points[..., 0] - s * points[..., 1]
    rotated[..., 1] = s * points[..., 0] + c * points[..., 1]
    return rotated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="Retargeted npz files, in playback order.")
    parser.add_argument("--blend-seconds", type=float, default=0.5, help="Blend duration inserted at each seam.")
    parser.add_argument("--output", required=True, help="Merged npz path (name must end with retargeted.npz).")
    parser.add_argument("--pkl-output", default=None, help="Optional GMR pkl output for onboard deployment.")
    args = parser.parse_args()

    clips = [dict(np.load(path, allow_pickle=True)) for path in args.inputs]
    fps = float(clips[0]["framerate"])
    joint_names = list(clips[0]["joint_names"])
    for i, clip in enumerate(clips[1:], 1):
        if abs(float(clip["framerate"]) - fps) > 1e-6:
            raise SystemExit(f"framerate mismatch in {args.inputs[i]}")
        if list(clip["joint_names"]) != joint_names:
            raise SystemExit(f"joint order mismatch in {args.inputs[i]}")

    blend_frames = max(2, int(round(args.blend_seconds * fps)))
    joints = [clips[0]["joint_pos"].astype(np.float64)]
    root_pos = [clips[0]["base_pos_w"].astype(np.float64)]
    root_quat = [clips[0]["base_quat_w"].astype(np.float64)]

    for i, clip in enumerate(clips[1:], 1):
        prev_j, prev_p, prev_q = joints[-1][-1], root_pos[-1][-1], root_quat[-1][-1]
        j = clip["joint_pos"].astype(np.float64)
        p = clip["base_pos_w"].astype(np.float64)
        q = clip["base_quat_w"].astype(np.float64)

        # align this clip's start to the previous clip's end (yaw + xy, keep its own z)
        dyaw = quat_wxyz_to_yaw(prev_q) - quat_wxyz_to_yaw(q[0])
        original_z = p[:, 2].copy()
        p = rotate_xy(p - p[0], dyaw)
        p[:, 0] += prev_p[0]
        p[:, 1] += prev_p[1]
        p[:, 2] = original_z
        q = quat_mul_wxyz(np.broadcast_to(yaw_quat_wxyz(dyaw), q.shape), q)

        # blend segment between prev end and this clip's (aligned) start
        t = np.linspace(0.0, 1.0, blend_frames + 2)[1:-1]
        blend_j = prev_j[None, :] * (1 - t[:, None]) + j[0][None, :] * t[:, None]
        blend_p = prev_p[None, :] * (1 - t[:, None]) + p[0][None, :] * t[:, None]
        blend_q = slerp(prev_q, q[0], t)

        joints += [blend_j, j]
        root_pos += [blend_p, p]
        root_quat += [blend_q, q]
        print(f"[INFO] seam {i}: yaw aligned {np.degrees(dyaw):+.1f} deg, "
              f"blend {blend_frames} frames ({args.blend_seconds}s)")

    merged = {
        "joint_pos": np.concatenate(joints, axis=0).astype(np.float32),
        "base_pos_w": np.concatenate(root_pos, axis=0).astype(np.float32),
        "base_quat_w": np.concatenate(root_quat, axis=0).astype(np.float32),
        "joint_names": np.array(joint_names),
        "framerate": np.float64(fps),
    }
    np.savez(args.output, **merged)
    total = merged["joint_pos"].shape[0]
    print(f"[INFO] merged {len(clips)} clips -> {args.output}: {total} frames ({total/fps:.1f}s @ {fps:.0f}fps)")

    if args.pkl_output:
        quat_wxyz = merged["base_quat_w"]
        quat_xyzw = np.concatenate([quat_wxyz[:, 1:], quat_wxyz[:, :1]], axis=1)
        payload = {
            "fps": fps,
            "root_pos": merged["base_pos_w"].astype(np.float64),
            "root_rot": quat_xyzw.astype(np.float64),
            "dof_pos": merged["joint_pos"].astype(np.float64),
            "joint_names": {name: i for i, name in enumerate(joint_names)},
        }
        with open(args.pkl_output, "wb") as f:
            pickle.dump(payload, f)
        print(f"[INFO] wrote GMR pkl: {args.pkl_output}")


if __name__ == "__main__":
    main()
