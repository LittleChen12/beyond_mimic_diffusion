#!/usr/bin/env python3
"""Export the MotionIntentVAE student as a deployment ONNX actor.

Produces the same file pair as the tracking trainer's ONNX export so the onboard
code can consume it unchanged:

  actor.onnx              input  "input"  [1, obs_dim] float32
                          output "output" [1, action_dim] float32
  policy_normalizer.npz   mean/std/eps/until (identity here)

The VAE normalizes internally (buffers baked at training time), so the ONNX
graph takes the RAW policy observation and the accompanying normalizer file is
the identity. Deploy both files together — pairing this actor.onnx with the
teacher's old policy_normalizer.npz would double-normalize.

Example:
    PYTHONPATH=src python scripts/04_vae/export_vae_onnx.py \
        --vae checkpoints/vae/motion_vae_dagger.pt \
        --dataset data/teacher_rollouts/teacher_rollout_train_v2.npz \
        --output-dir checkpoints/vae/exported
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vae", default="checkpoints/vae/motion_vae_dagger.pt")
    parser.add_argument(
        "--dataset",
        default="data/teacher_rollouts/teacher_rollout_train_v2.npz",
        help="Rollout npz whose metadata provides the ordered obs segment table.",
    )
    parser.add_argument("--output-dir", default="checkpoints/vae/exported")
    args = parser.parse_args()

    import torch
    from torch import nn

    from beyondmimic_repro.vae.torch_model import MotionIntentVAE

    # ---- obs layout from dataset metadata -----------------------------------
    with np.load(args.dataset, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        sample_obs = data["obs"][:64].astype(np.float32)
    segments: dict[str, int] = metadata["obs_segments"]
    obs_dim = sum(segments.values())

    ckpt = torch.load(args.vae, map_location="cpu", weights_only=False)
    vae = MotionIntentVAE(
        encoder_dim=ckpt["encoder_dim"],
        proprio_dim=ckpt["proprio_dim"],
        action_dim=ckpt["action_dim"],
        latent_dim=ckpt["latent_dim"],
        hidden_dims=tuple(ckpt["hidden_dims"]),
    )
    vae.load_state_dict(ckpt["model_state_dict"])
    vae.eval()

    def term_indices(term_names: list[str]) -> list[int]:
        offsets, offset = {}, 0
        for name, size in segments.items():
            offsets[name] = offset
            offset += size
        indices: list[int] = []
        for name in term_names:
            indices.extend(range(offsets[name], offsets[name] + segments[name]))
        return indices

    enc_idx = term_indices(ckpt["encoder_terms"])
    dec_idx = term_indices(ckpt["decoder_terms"])
    if len(enc_idx) != ckpt["encoder_dim"] or len(dec_idx) != ckpt["proprio_dim"]:
        raise SystemExit(
            f"Obs slicing mismatch: encoder {len(enc_idx)} vs {ckpt['encoder_dim']}, "
            f"decoder {len(dec_idx)} vs {ckpt['proprio_dim']}"
        )

    class VaeActor(nn.Module):
        """Raw policy obs -> deterministic action (mean latent), ONNX-friendly."""

        def __init__(self) -> None:
            super().__init__()
            self.vae = vae
            self.register_buffer("enc_idx", torch.tensor(enc_idx, dtype=torch.long))
            self.register_buffer("dec_idx", torch.tensor(dec_idx, dtype=torch.long))

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            reference = torch.index_select(obs, 1, self.enc_idx)
            proprio = torch.index_select(obs, 1, self.dec_idx)
            mu, _ = self.vae.encode(reference)
            return self.vae.decode(mu, proprio)

    actor = VaeActor().eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "actor.onnx"
    example = torch.zeros(1, obs_dim, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            actor,
            example,
            str(onnx_path),
            input_names=["input"],
            output_names=["output"],
            opset_version=11,
            dynamo=False,
        )

    # identity normalizer: the VAE normalizes internally
    np.savez(
        output_dir / "policy_normalizer.npz",
        mean=np.zeros((1, obs_dim), dtype=np.float32),
        std=np.ones((1, obs_dim), dtype=np.float32),
        eps=1e-2,
        until=None,
    )

    # ---- verification: onnxruntime vs native torch on real observations -----
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        torch_out = actor(torch.from_numpy(sample_obs)).numpy()
    onnx_out = session.run(["output"], {"input": sample_obs[:1]})[0]
    for row in range(1, sample_obs.shape[0]):
        onnx_out = np.concatenate(
            [onnx_out, session.run(["output"], {"input": sample_obs[row : row + 1]})[0]], axis=0
        )
    max_diff = float(np.abs(torch_out - onnx_out).max())
    if max_diff > 1e-4:
        raise SystemExit(f"ONNX/torch mismatch: max diff {max_diff}")

    print(f"[INFO] Exported {onnx_path} (obs {obs_dim} -> action {ckpt['action_dim']}), "
          f"identity policy_normalizer.npz written.")
    print(f"[INFO] Verified on {sample_obs.shape[0]} real observations: max onnx/torch diff {max_diff:.2e}")
    print("[WARN] Deploy actor.onnx TOGETHER with this policy_normalizer.npz — "
          "do not reuse the teacher's normalizer file.")


if __name__ == "__main__":
    main()
