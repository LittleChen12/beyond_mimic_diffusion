#!/usr/bin/env python3
"""Train the paper-spec state-latent diffusion denoiser on rollout windows.

Model: transformer predicting clean tokens x0 with an independent noise level
per token (hidden 512, depth 6, heads 8, 20 DDPM steps by default). Tokens are
emphasis-projected hybrid states + VAE latents, per-dim normalized by the
dataset. Motions are balanced with weighted sampling.

Example:
    PYTHONPATH=src python scripts/06_diffusion/train_state_latent_denoiser.py \
        --dataset data/state_latent/diffusion_windows.npz \
        --output checkpoints/diffusion/state_latent_denoiser.pt \
        --device cuda --iters 20000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, help="Windows npz from build_diffusion_dataset.py.")
    parser.add_argument("--output", required=True, help="Checkpoint output path.")
    parser.add_argument("--metrics", default="outputs/metrics/state_latent_denoiser.json")
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--diffusion-steps", type=int, default=20)
    parser.add_argument("--iters", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-windows", type=int, default=4096)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--no-motion-balance", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", default=None, help="Checkpoint to continue training from.")
    args = parser.parse_args()

    try:
        import torch
        from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
    except ImportError as exc:
        raise SystemExit("Install torch first: pip install -r requirements/torch.txt") from exc

    from beyondmimic_repro.data.diffusion_dataset import DiffusionWindowDataset
    from beyondmimic_repro.diffusion.torch_denoiser import (
        StateLatentX0Denoiser,
        cosine_alpha_bar,
        q_sample_per_token,
        sample_windows,
    )
    from beyondmimic_repro.utils.io import write_json

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    normalization = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        normalization = (
            np.asarray(resume_ckpt["dataset"]["token_mean"], dtype=np.float32),
            np.asarray(resume_ckpt["dataset"]["token_std"], dtype=np.float32),
        )
    dataset = DiffusionWindowDataset(args.dataset, normalization=normalization)
    print(f"[INFO] dataset: {len(dataset)} windows, token_dim={dataset.token_dim}, "
          f"window={dataset.window_len} (history {dataset.history} + horizon {dataset.horizon})", flush=True)

    # deterministic train/val split
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(dataset))
    val_indices = order[: args.val_windows]
    train_indices = order[args.val_windows :]

    weights = dataset.motion_weights()[train_indices] if not args.no_motion_balance else None
    train_set = Subset(dataset, train_indices.tolist())
    sampler = (
        WeightedRandomSampler(torch.as_tensor(weights), num_samples=len(train_indices), replacement=True)
        if weights is not None
        else None
    )
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=args.num_workers,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    val_tokens = torch.stack([dataset[int(i)] for i in val_indices]).to(device)

    model = StateLatentX0Denoiser(
        token_dim=dataset.token_dim,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        heads=args.heads,
        max_len=max(32, dataset.window_len),
    ).to(device)
    if args.resume:
        model.load_state_dict(resume_ckpt["model_state_dict"])
        print(f"[INFO] resumed weights from {args.resume}", flush=True)
    params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] model: {params/1e6:.1f}M params on {device}", flush=True)

    alpha_bar = cosine_alpha_bar(args.diffusion_steps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    def x0_loss(clean: torch.Tensor) -> torch.Tensor:
        levels = torch.randint(0, args.diffusion_steps + 1, clean.shape[:2], device=clean.device)
        noise = torch.randn_like(clean)
        noisy = q_sample_per_token(clean, levels, alpha_bar, noise)
        pred = model(noisy, levels)
        return torch.mean((pred - clean) ** 2)

    @torch.no_grad()
    def validate() -> dict[str, float]:
        model.eval()
        gen = torch.Generator(device=device).manual_seed(1234)
        # denoising loss on the val set at reproducible random levels
        levels = torch.randint(
            0, args.diffusion_steps + 1, val_tokens.shape[:2], device=device, generator=gen
        )
        noise = torch.randn(val_tokens.shape, device=device, generator=gen)
        noisy = q_sample_per_token(val_tokens, levels, alpha_bar, noise)
        val_mse = float(torch.mean((model(noisy, levels) - val_tokens) ** 2))
        # conditional generation: sample futures for a small batch of histories
        subset = val_tokens[:64]
        sampled = sample_windows(
            model, subset[:, : dataset.history], dataset.horizon, alpha_bar, generator=gen
        )
        gen_mse = float(torch.mean((sampled[:, dataset.history :] - subset[:, dataset.history :]) ** 2))
        model.train()
        return {"val_x0_mse": val_mse, "val_gen_future_mse": gen_mse}

    history = []
    running, start_time = [], time.time()
    iterator = iter(loader)
    for step in range(1, args.iters + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = batch.to(device, non_blocking=True)
        loss = x0_loss(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        running.append(float(loss.detach()))

        if step % args.log_every == 0:
            speed = step * args.batch_size / (time.time() - start_time)
            print(f"[iter {step:6d}] x0_mse={np.mean(running):.5f} ({speed:.0f} windows/s)", flush=True)
            running = []
        if step % args.val_every == 0 or step == args.iters:
            metrics = validate()
            history.append({"iter": step, **metrics})
            print(f"[iter {step:6d}] {metrics}", flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "token_dim": dataset.token_dim,
            "hidden_dim": args.hidden_dim,
            "depth": args.depth,
            "heads": args.heads,
            "max_len": max(32, dataset.window_len),
            "diffusion_steps": args.diffusion_steps,
            "objective": "x0",
            "per_token_noise": True,
            "dataset": dataset.checkpoint_metadata(),
            "source_windows": str(Path(args.dataset).name),
        },
        output,
    )
    write_json(args.metrics, {"status": "ok", "checkpoint": str(output), "history": history})
    print(f"[INFO] saved {output}", flush=True)
    print(f"[INFO] final: {history[-1]}", flush=True)


if __name__ == "__main__":
    main()
