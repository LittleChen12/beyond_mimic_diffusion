#!/usr/bin/env python3
"""Visualize denoiser samples against ground truth on held-out windows.

For a few validation windows: condition the trained x0 denoiser on the 4-token
history, sample several 16-token futures, unproject tokens back to hybrid
states, and plot root XY path / height / speed against the ground-truth future.

Example:
    PYTHONPATH=src python scripts/08_visualization/visualize_denoiser_samples.py \
        --dataset data/state_latent/diffusion_windows.npz \
        --checkpoint checkpoints/diffusion/state_latent_denoiser.pt \
        --output outputs/figures/denoiser_samples.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="outputs/figures/denoiser_samples.png")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--windows-per-motion", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from beyondmimic_repro.data.diffusion_dataset import DiffusionWindowDataset
    from beyondmimic_repro.diffusion.torch_denoiser import (
        StateLatentX0Denoiser,
        cosine_alpha_bar,
        sample_windows,
    )

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    dataset = DiffusionWindowDataset(
        args.dataset,
        normalization=(
            np.asarray(ckpt["dataset"]["token_mean"], dtype=np.float32),
            np.asarray(ckpt["dataset"]["token_std"], dtype=np.float32),
        ),
    )
    model = StateLatentX0Denoiser(
        token_dim=ckpt["token_dim"],
        hidden_dim=ckpt["hidden_dim"],
        depth=ckpt["depth"],
        heads=ckpt["heads"],
        max_len=ckpt["max_len"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    alpha_bar = cosine_alpha_bar(ckpt["diffusion_steps"]).to(device)

    history_len, horizon = dataset.history, dataset.horizon
    dt = float(dataset.metadata["control_dt"])
    motions = dataset.metadata["motion_files"]

    # pick validation-style windows deterministically, spread across motions
    rng = np.random.default_rng(args.seed)
    rows = []
    for motion_idx, motion_name in enumerate(motions):
        candidates = np.flatnonzero(dataset.window_motion_idx == motion_idx)
        for pick in rng.choice(candidates, size=args.windows_per_motion, replace=False):
            rows.append((int(pick), motion_name))

    # palette: samples = categorical blue, ground truth = ink (reference line)
    surface, ink, muted = "#ffffff", "#1a1a19", "#7a7a72"
    sample_hue, sample_light = "#2a78d6", "#86b6ef"

    fig, axes = plt.subplots(len(rows), 3, figsize=(13, 3.6 * len(rows)), squeeze=False)
    fig.patch.set_facecolor(surface)

    for row, (index, motion_name) in enumerate(rows):
        gt_tokens = dataset[index][None].to(device)
        history = gt_tokens[:, :history_len]
        generated = sample_windows(
            model,
            history.expand(args.samples, -1, -1),
            horizon,
            alpha_bar,
            generator=torch.Generator(device=device).manual_seed(args.seed + row),
        )
        gt_states = dataset.tokens_to_states(gt_tokens)[0].cpu().numpy()
        gen_states = dataset.tokens_to_states(generated).cpu().numpy()

        time = (np.arange(history_len + horizon) - (history_len - 1)) * dt

        def root_xy(states):
            return states[..., 0], states[..., 1]

        def root_z(states):
            return states[..., 2]

        def root_speed(states):
            return np.linalg.norm(states[..., 9:12], axis=-1)

        panels = [
            ("root XY path (m)", root_xy, None),
            ("root height rel. anchor (m)", root_z, time),
            ("root speed rel. anchor (m/s)", root_speed, time),
        ]
        for col, (title, extract, xaxis) in enumerate(panels):
            ax = axes[row][col]
            ax.set_facecolor(surface)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            for spine in ("left", "bottom"):
                ax.spines[spine].set_color(muted)
            ax.grid(True, color="#e8e6df", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(colors=muted, labelsize=8)

            if xaxis is None:  # XY path panel
                for s in range(args.samples):
                    x, y = extract(gen_states[s])
                    ax.plot(x[history_len - 1 :], y[history_len - 1 :], color=sample_hue,
                            alpha=0.45, linewidth=1.4, zorder=2)
                gx, gy = extract(gt_states)
                ax.plot(gx[: history_len], gy[: history_len], color=muted, linewidth=2.4,
                        zorder=3, solid_capstyle="round")
                ax.plot(gx[history_len - 1 :], gy[history_len - 1 :], color=ink, linewidth=2.0,
                        linestyle=(0, (4, 2)), zorder=4)
                ax.plot(gx[history_len - 1], gy[history_len - 1], "o", color=ink,
                        markersize=5, zorder=5)
                ax.set_xlabel("x (m)", fontsize=8, color=muted)
                ax.set_ylabel("y (m)", fontsize=8, color=muted)
                ax.set_aspect("equal", adjustable="datalim")
            else:
                for s in range(args.samples):
                    ax.plot(xaxis[history_len - 1 :], extract(gen_states[s])[history_len - 1 :],
                            color=sample_hue, alpha=0.45, linewidth=1.4, zorder=2)
                ax.plot(xaxis[: history_len], extract(gt_states)[: history_len], color=muted,
                        linewidth=2.4, zorder=3, solid_capstyle="round")
                ax.plot(xaxis[history_len - 1 :], extract(gt_states)[history_len - 1 :],
                        color=ink, linewidth=2.0, linestyle=(0, (4, 2)), zorder=4)
                ax.axvline(0.0, color=muted, linewidth=0.8, linestyle=":")
                ax.set_xlabel("time from anchor (s)", fontsize=8, color=muted)
            ax.set_title(f"{motion_name} — {title}", fontsize=9, color=ink)

    handles = [
        plt.Line2D([], [], color=muted, linewidth=2.4, label="history (observed)"),
        plt.Line2D([], [], color=ink, linewidth=2.0, linestyle=(0, (4, 2)), label="ground-truth future"),
        plt.Line2D([], [], color=sample_light, linewidth=1.6, label=f"{args.samples} generated futures"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("x0 denoiser: history-conditioned futures vs ground truth", fontsize=11, color=ink)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor=surface)
    print(f"[INFO] wrote {output}")

    # numeric summary alongside the figure
    summary = {"checkpoint": str(Path(args.checkpoint).name), "windows": len(rows), "samples": args.samples}
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
