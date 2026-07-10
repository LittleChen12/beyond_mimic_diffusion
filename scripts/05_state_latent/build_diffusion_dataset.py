#!/usr/bin/env python3
"""Build the diffusion training dataset from student closed-loop rollouts.

Converts one or more IsaacLab rollout npz files (student policy + OU action
noise) into flat per-step arrays ready for state-latent diffusion training:

- anchor-independent hybrid-state features (see data/diffusion_windows.py);
- per-step VAE encoder mean latents ``z`` computed from the recorded
  (pre-normalizer) observations;
- valid window start indices (windows never cross an episode boundary, end at
  least ``--survival-seconds`` before a failure termination, and are dropped
  when the anchor frame lies in a standing head/tail of the reference motion).

Example:
    PYTHONPATH=src python scripts/05_state_latent/build_diffusion_dataset.py \
        --rollout data/teacher_rollouts/student_rollout_a.npz \
                  data/teacher_rollouts/student_rollout_b.npz \
        --vae checkpoints/vae/motion_vae_dagger.pt \
        --output data/state_latent/diffusion_windows.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from beyondmimic_repro.data.diffusion_windows import (
    STEP_FEATURE_KEYS,
    active_reference_ranges,
    compute_step_features,
    valid_window_starts,
)
from beyondmimic_repro.rollout.isaaclab_rollout import load_isaaclab_rollout
from beyondmimic_repro.state import hybrid_state_schema


def encode_latents(rollout, vae_path: str, device: str, batch_size: int) -> np.ndarray:
    """Per-step VAE encoder mean latents from recorded raw observations."""
    import torch

    from beyondmimic_repro.vae.torch_model import MotionIntentVAE

    ckpt = torch.load(Path(vae_path).expanduser(), map_location=device, weights_only=False)
    vae = MotionIntentVAE(
        encoder_dim=ckpt["encoder_dim"],
        proprio_dim=ckpt["proprio_dim"],
        action_dim=ckpt["action_dim"],
        latent_dim=ckpt["latent_dim"],
        hidden_dims=tuple(ckpt["hidden_dims"]),
    ).to(device)
    vae.load_state_dict(ckpt["model_state_dict"])
    vae.eval()

    if ckpt["encoder_terms"] != rollout.metadata["encoder_terms"]:
        raise SystemExit(
            f"VAE encoder terms {ckpt['encoder_terms']} != rollout {rollout.metadata['encoder_terms']}"
        )
    inputs = rollout.encoder_inputs()
    out = np.empty((inputs.shape[0], ckpt["latent_dim"]), dtype=np.float32)
    with torch.no_grad():
        for lo in range(0, inputs.shape[0], batch_size):
            batch = torch.as_tensor(inputs[lo : lo + batch_size], device=device)
            mu, _ = vae.encode(batch)
            out[lo : lo + batch_size] = mu.cpu().numpy()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rollout", nargs="+", required=True, help="Student rollout npz files.")
    parser.add_argument("--vae", required=True, help="MotionIntentVAE checkpoint (latent source).")
    parser.add_argument("--output", required=True, help="Output npz path.")
    parser.add_argument("--history", type=int, default=4, help="Observed history tokens per window.")
    parser.add_argument("--horizon", type=int, default=16, help="Predicted future tokens per window.")
    parser.add_argument("--stride", type=int, default=1, help="Window start stride (steps).")
    parser.add_argument("--survival-seconds", type=float, default=5.0,
                        help="Exclude this much time before a failure termination.")
    parser.add_argument("--no-standing-trim", action="store_true",
                        help="Keep windows anchored in standing reference segments.")
    parser.add_argument("--standing-threshold", type=float, default=0.15,
                        help="Active-frame threshold as a fraction of median ref joint speed.")
    parser.add_argument("--standing-margin-frames", type=int, default=60,
                        help="Reference frames kept around the active range.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8192)
    args = parser.parse_args()

    window_len = args.history + args.horizon
    anchor_offset = args.history - 1
    schema = hybrid_state_schema()

    rollouts = [load_isaaclab_rollout(path) for path in args.rollout]
    control_dt = float(rollouts[0].metadata["control_dt"])
    survival_steps = int(round(args.survival_seconds / control_dt))

    # global motion table across files (each file numbers its motions locally)
    motion_files: list[str] = []
    local_to_global: list[dict[int, int]] = []
    for rollout in rollouts:
        mapping = {}
        for local_idx, name in enumerate(rollout.metadata["motion_files"]):
            if name not in motion_files:
                motion_files.append(name)
            mapping[local_idx] = motion_files.index(name)
        local_to_global.append(mapping)

    # global standing/active ranges per motion
    active_ranges = None
    if not args.no_standing_trim:
        ref_idx = np.concatenate([r.ref_frame_idx for r in rollouts])
        ref_vel = np.concatenate([r.split_obs()["joint_vel_ref"] for r in rollouts])
        global_motion = np.concatenate([
            np.vectorize(mapping.get)(r.motion_idx if r.motion_idx is not None else np.zeros(r.obs.shape[0], np.int64))
            for r, mapping in zip(rollouts, local_to_global)
        ])
        active_ranges = active_reference_ranges(
            ref_idx, ref_vel, global_motion,
            threshold_frac=args.standing_threshold,
            margin_frames=args.standing_margin_frames,
        )
        for motion, (lo, hi) in sorted(active_ranges.items()):
            print(f"[INFO] motion {motion} ({motion_files[motion]}): active ref frames [{lo}, {hi}]")

    features_parts = {key: [] for key in STEP_FEATURE_KEYS}
    latent_parts, motion_parts, ref_parts = [], [], []
    window_starts, window_motion, window_ref = [], [], []
    total_stats: dict[str, int] = {}
    offset = 0
    for rollout, mapping, path in zip(rollouts, local_to_global, args.rollout):
        features = compute_step_features(rollout, quat_format="wxyz", schema=schema)
        latents = encode_latents(rollout, args.vae, args.device, args.batch_size)
        local_motion = rollout.motion_idx if rollout.motion_idx is not None else np.zeros(rollout.obs.shape[0], np.int64)
        global_motion = np.vectorize(mapping.get)(local_motion)

        file_ranges = None
        if active_ranges is not None:
            file_ranges = {local: active_ranges[glob] for local, glob in mapping.items()}
        starts, stats = valid_window_starts(
            rollout, window_len, anchor_offset,
            stride=args.stride, survival_steps=survival_steps, active_ranges=file_ranges,
        )
        for key, value in stats.items():
            total_stats[key] = total_stats.get(key, 0) + value

        anchors = starts + anchor_offset
        window_starts.append(starts + offset)
        window_motion.append(global_motion[anchors])
        window_ref.append(rollout.ref_frame_idx[anchors])
        for key in STEP_FEATURE_KEYS:
            features_parts[key].append(features[key].astype(np.float32))
        latent_parts.append(latents)
        motion_parts.append(global_motion)
        ref_parts.append(rollout.ref_frame_idx)
        offset += rollout.obs.shape[0]
        print(f"[INFO] {path}: {rollout.obs.shape[0]} steps -> {len(starts)} windows "
              f"(dropped: {stats['short_episode']} short eps, {stats['survival_cut']} survival, "
              f"{stats['standing']} standing)")

    starts_all = np.concatenate(window_starts)
    if starts_all.size == 0:
        raise SystemExit("No valid windows produced; check filters and inputs.")

    metadata = {
        "history": args.history,
        "horizon": args.horizon,
        "window_len": window_len,
        "anchor_offset": anchor_offset,
        "schema": schema.to_dict(),
        "latent_dim": int(latent_parts[0].shape[-1]),
        "control_dt": control_dt,
        "survival_steps": survival_steps,
        "standing_trim": not args.no_standing_trim,
        "active_ranges": {str(k): list(v) for k, v in (active_ranges or {}).items()},
        "motion_files": motion_files,
        "sources": [str(Path(p).name) for p in args.rollout],
        "vae_checkpoint": str(Path(args.vae).name),
        "quat_format": "wxyz",
        "window_stats": total_stats,
    }

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        metadata=json.dumps(metadata),
        window_start=starts_all,
        window_motion_idx=np.concatenate(window_motion).astype(np.int64),
        window_ref_frame_idx=np.concatenate(window_ref).astype(np.int64),
        latent_mu=np.concatenate(latent_parts, axis=0),
        step_motion_idx=np.concatenate(motion_parts).astype(np.int64),
        step_ref_frame_idx=np.concatenate(ref_parts).astype(np.int64),
        **{key: np.concatenate(values, axis=0) for key, values in features_parts.items()},
    )
    print(f"[INFO] wrote {starts_all.shape[0]} windows over {offset} steps to {output}")
    print(f"[INFO] window stats: {total_stats}")


if __name__ == "__main__":
    main()
