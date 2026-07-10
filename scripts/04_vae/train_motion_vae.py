#!/usr/bin/env python3
"""Train the BeyondMimic motion-intent VAE on IsaacLab teacher rollouts.

Offline distillation (behavior cloning) stage: fits
``z = E(psi, e_anchor)`` / ``a_hat = D(z, proprio)`` on
collect_beyondmimic_rollout.py datasets. Serves as DAgger round 0.

Example:
    python scripts/04_vae/train_motion_vae.py \
        --dataset data/teacher_rollouts/teacher_rollout_train.npz \
        --output checkpoints/vae/motion_vae.pt --device cuda
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from beyondmimic_repro.rollout.isaaclab_rollout import load_isaaclab_rollout
from beyondmimic_repro.utils.io import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", default=["data/teacher_rollouts/teacher_rollout_train.npz"])
    parser.add_argument("--output", default="checkpoints/vae/motion_vae.pt")
    parser.add_argument("--metrics", default="outputs/metrics/motion_vae_metrics.json")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[2048, 1024, 512])
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    try:
        import torch

        from beyondmimic_repro.vae.torch_model import MotionIntentVAE, motion_vae_loss
    except ImportError as exc:
        raise SystemExit("Install torch first: pip install -r requirements/torch.txt") from exc

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # ---- load and concatenate datasets -------------------------------------
    references, proprios, actions = [], [], []
    encoder_terms = decoder_terms = None
    for path in args.dataset:
        rollout = load_isaaclab_rollout(path)
        if encoder_terms is None:
            encoder_terms = rollout.metadata["encoder_terms"]
            decoder_terms = rollout.metadata["decoder_terms"]
        elif rollout.metadata["encoder_terms"] != encoder_terms or rollout.metadata["decoder_terms"] != decoder_terms:
            raise SystemExit(f"Dataset {path} has mismatching obs term layout.")
        references.append(rollout.encoder_inputs())
        proprios.append(rollout.decoder_inputs())
        actions.append(rollout.action)
        print(f"[INFO] {path}: {rollout.obs.shape[0]} steps, {rollout.num_episodes} episodes")
    reference = np.concatenate(references, axis=0)
    proprio = np.concatenate(proprios, axis=0)
    action = np.concatenate(actions, axis=0)
    total = reference.shape[0]
    print(f"[INFO] Total samples: {total} | encoder {reference.shape[-1]}D, "
          f"proprio {proprio.shape[-1]}D, action {action.shape[-1]}D")

    # ---- train/val split (episode-agnostic random rows) --------------------
    perm = rng.permutation(total)
    val_count = max(1, int(total * args.val_fraction))
    val_idx, train_idx = perm[:val_count], perm[val_count:]

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ref_t = torch.from_numpy(reference)
    prop_t = torch.from_numpy(proprio)
    act_t = torch.from_numpy(action)

    model = MotionIntentVAE(
        encoder_dim=reference.shape[-1],
        proprio_dim=proprio.shape[-1],
        action_dim=action.shape[-1],
        latent_dim=args.latent_dim,
        hidden_dims=tuple(args.hidden_dims),
    ).to(device)
    # normalization from training rows only
    stats = {
        "encoder_mean": ref_t[train_idx].mean(0), "encoder_std": ref_t[train_idx].std(0),
        "proprio_mean": prop_t[train_idx].mean(0), "proprio_std": prop_t[train_idx].std(0),
        "action_mean": act_t[train_idx].mean(0), "action_std": act_t[train_idx].std(0),
    }
    model.set_normalization(**{k: v.to(device) for k, v in stats.items()})
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Model parameters: {param_count/1e6:.1f}M, device: {device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    def evaluate() -> dict[str, float]:
        model.eval()
        recon_sum = kl_sum = raw_mse_sum = 0.0
        with torch.no_grad():
            for start in range(0, len(val_idx), args.batch_size):
                idx = val_idx[start : start + args.batch_size]
                ref = ref_t[idx].to(device)
                prop = prop_t[idx].to(device)
                act = act_t[idx].to(device)
                mu, logvar = model.encode(ref)
                pred = model.decode(mu, prop)  # deterministic (mean latent)
                _, recon, kl = motion_vae_loss(pred, act, mu, logvar, args.beta, model.action_std)
                weight = len(idx) / len(val_idx)
                recon_sum += float(recon) * weight
                kl_sum += float(kl) * weight
                raw_mse_sum += float(torch.mean((pred - act) ** 2)) * weight
        model.train()
        return {"val_recon": recon_sum, "val_kl": kl_sum, "val_action_mse": raw_mse_sum}

    history = []
    start_time = time.time()
    for epoch in range(args.epochs):
        epoch_perm = train_idx[rng.permutation(len(train_idx))]
        recon_avg = kl_avg = 0.0
        batches = 0
        for start in range(0, len(epoch_perm), args.batch_size):
            idx = epoch_perm[start : start + args.batch_size]
            ref = ref_t[idx].to(device, non_blocking=True)
            prop = prop_t[idx].to(device, non_blocking=True)
            act = act_t[idx].to(device, non_blocking=True)
            pred, mu, logvar, _ = model(ref, prop)
            loss, recon, kl = motion_vae_loss(pred, act, mu, logvar, args.beta, model.action_std)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            recon_avg += float(recon.detach())
            kl_avg += float(kl.detach())
            batches += 1
        scheduler.step()
        entry = {
            "epoch": epoch,
            "train_recon": recon_avg / batches,
            "train_kl": kl_avg / batches,
            **evaluate(),
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(entry)
        print(f"[epoch {epoch:03d}] train_recon={entry['train_recon']:.5f} train_kl={entry['train_kl']:.3f} "
              f"val_recon={entry['val_recon']:.5f} val_kl={entry['val_kl']:.3f} "
              f"val_action_mse={entry['val_action_mse']:.6f}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "encoder_dim": reference.shape[-1],
            "proprio_dim": proprio.shape[-1],
            "action_dim": action.shape[-1],
            "latent_dim": args.latent_dim,
            "hidden_dims": list(args.hidden_dims),
            "beta": args.beta,
            "encoder_terms": encoder_terms,
            "decoder_terms": decoder_terms,
            "datasets": args.dataset,
            "history": history,
        },
        output,
    )
    summary = {
        "status": "ok",
        "checkpoint": str(output),
        "datasets": args.dataset,
        "samples": int(total),
        "parameters": int(param_count),
        "train_minutes": (time.time() - start_time) / 60.0,
        "final": history[-1],
    }
    write_json(args.metrics, summary)
    print(summary)


if __name__ == "__main__":
    main()
