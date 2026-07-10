"""Torch dataset for state-latent diffusion training windows.

Wraps the npz produced by ``scripts/05_state_latent/build_diffusion_dataset.py``:
windows are assembled on demand from flat per-step features (see
``data/diffusion_windows.py``), states pass through the paper's emphasis
projection, the VAE latent is appended, and every token dimension is
normalized to zero mean / unit variance. Normalization is computed from a
deterministic window subsample and must be stored in checkpoints — the KL
regularizer leaves most latent dimensions with tiny variance, so unnormalized
tokens would let the state block dominate the diffusion loss.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install the torch extra to use beyondmimic_repro.data.diffusion_dataset") from exc

from beyondmimic_repro.data.diffusion_windows import STEP_FEATURE_KEYS, assemble_window
from beyondmimic_repro.state import emphasis_projection

PROJECTION_SEED = 7


class DiffusionWindowDataset(Dataset):
    """State-latent trajectory windows as normalized diffusion tokens."""

    def __init__(
        self,
        path: str | Path,
        *,
        normalization: tuple[np.ndarray, np.ndarray] | None = None,
        stats_sample: int = 20000,
        stats_seed: int = 0,
    ) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data["metadata"]))
            self.features = {key: data[key].astype(np.float32) for key in STEP_FEATURE_KEYS}
            self.latent = data["latent_mu"].astype(np.float32)
            self.window_start = data["window_start"].astype(np.int64)
            self.window_motion_idx = data["window_motion_idx"].astype(np.int64)

        self.window_len = int(self.metadata["window_len"])
        self.anchor_offset = int(self.metadata["anchor_offset"])
        self.history = int(self.metadata["history"])
        self.horizon = int(self.metadata["horizon"])
        schema = self.metadata["schema"]
        self.state_dim = int(schema["state_dim"])
        self.latent_dim = int(self.metadata["latent_dim"])

        projection, projection_inv = emphasis_projection(
            seed=PROJECTION_SEED,
            state_dim=self.state_dim,
            root_dim=int(schema["root_dim"]),
            coefficient=int(schema["coefficient"]),
            gaussian_rows=int(schema["gaussian_rows"]),
        )
        self.projection = projection.astype(np.float32)
        self.projection_inv = projection_inv.astype(np.float32)
        self.token_dim = self.projection.shape[0] + self.latent_dim

        if normalization is not None:
            self.token_mean, self.token_std = (
                np.asarray(normalization[0], dtype=np.float32),
                np.asarray(normalization[1], dtype=np.float32),
            )
        else:
            self.token_mean, self.token_std = self._fit_normalization(stats_sample, stats_seed)

    def _raw_tokens(self, index: int) -> np.ndarray:
        start = int(self.window_start[index])
        states = assemble_window(self.features, start, self.window_len, self.anchor_offset)
        projected = states.astype(np.float32) @ self.projection.T
        latents = self.latent[start : start + self.window_len]
        return np.concatenate([projected, latents], axis=-1)

    def _fit_normalization(self, stats_sample: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        count = min(stats_sample, len(self))
        picks = rng.choice(len(self), size=count, replace=False)
        stacked = np.stack([self._raw_tokens(int(i)) for i in picks], axis=0)
        flat = stacked.reshape(-1, self.token_dim)
        mean = flat.mean(axis=0)
        std = np.maximum(flat.std(axis=0), 1e-4)
        return mean.astype(np.float32), std.astype(np.float32)

    def __len__(self) -> int:
        return int(self.window_start.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        tokens = (self._raw_tokens(index) - self.token_mean) / self.token_std
        return torch.from_numpy(tokens)

    def motion_weights(self) -> np.ndarray:
        """Per-window sampling weights equalizing the motions."""
        counts = np.bincount(self.window_motion_idx)
        weights = 1.0 / counts[self.window_motion_idx]
        return (weights / weights.sum()).astype(np.float64)

    def denormalize(self, tokens: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.token_mean, device=tokens.device)
        std = torch.as_tensor(self.token_std, device=tokens.device)
        return tokens * std + mean

    def tokens_to_states(self, tokens: torch.Tensor) -> torch.Tensor:
        """Recover `[.., window_len, state_dim]` hybrid states from normalized tokens."""
        denorm = self.denormalize(tokens)
        projected = denorm[..., : self.projection.shape[0]]
        p_inv = torch.as_tensor(self.projection_inv, device=tokens.device)
        return projected @ p_inv.T

    def checkpoint_metadata(self) -> dict:
        """Everything a checkpoint needs to reuse this tokenization."""
        return {
            "token_dim": self.token_dim,
            "state_dim": self.state_dim,
            "latent_dim": self.latent_dim,
            "history": self.history,
            "horizon": self.horizon,
            "window_len": self.window_len,
            "anchor_offset": self.anchor_offset,
            "projection_seed": PROJECTION_SEED,
            "token_mean": self.token_mean.tolist(),
            "token_std": self.token_std.tolist(),
            "schema": self.metadata["schema"],
            "motion_files": self.metadata["motion_files"],
        }


__all__ = ["DiffusionWindowDataset", "PROJECTION_SEED"]
