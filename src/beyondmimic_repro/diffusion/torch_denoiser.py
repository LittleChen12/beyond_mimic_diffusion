"""Transformer denoiser for state-latent trajectory tokens (paper spec).

The denoiser predicts the clean sample ``x0`` (not the noise) for a window of
trajectory tokens, with an independent noise level per token. Per-token noise
levels are what make history conditioning natural: observed history tokens are
passed at noise level 0 and pinned to their clean values during sampling,
while future tokens start from pure noise.

Sampling is DDPM-ancestral in x0-parameterization and accepts an optional
guidance callback whose analytic gradient (via autograd) is applied to the
predicted ``x0`` inside every denoising step.
"""

from __future__ import annotations

from collections.abc import Callable

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install the torch extra to use beyondmimic_repro.diffusion.torch_denoiser") from exc


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for integer diffusion steps of any shape."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -torch.arange(half, device=timesteps.device, dtype=torch.float32)
            * (torch.log(torch.tensor(10000.0, device=timesteps.device)) / max(half - 1, 1))
        )
        angles = timesteps.float()[..., None] * freqs
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = torch.nn.functional.pad(emb, (0, self.dim - emb.shape[-1]))
        return emb


class StateLatentX0Denoiser(nn.Module):
    """Predict clean tokens ``x0`` from noisy `[batch, T, token_dim]` windows.

    Paper configuration: hidden 512, depth 6, heads 8, horizon 16 + history 4
    (window 20), 20 DDPM steps. ``noise_levels`` has shape `[batch, T]` — one
    integer level per token.
    """

    def __init__(
        self,
        token_dim: int,
        hidden_dim: int = 512,
        depth: int = 6,
        heads: int = 8,
        max_len: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.heads = heads
        self.max_len = max_len
        self.input = nn.Linear(token_dim, hidden_dim)
        self.position = nn.Parameter(torch.zeros(max_len, hidden_dim))
        self.time = nn.Sequential(
            SinusoidalTimeEmbedding(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.SiLU()
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
        self.output = nn.Linear(hidden_dim, token_dim)

    def forward(self, noisy_tokens: torch.Tensor, noise_levels: torch.Tensor) -> torch.Tensor:
        batch, length, _ = noisy_tokens.shape
        if noise_levels.shape != (batch, length):
            raise ValueError(f"noise_levels must be [batch, T]={batch, length}, got {tuple(noise_levels.shape)}")
        if length > self.max_len:
            raise ValueError(f"window length {length} exceeds max_len {self.max_len}")
        hidden = self.input(noisy_tokens) + self.position[:length] + self.time(noise_levels)
        return self.output(self.transformer(hidden))


def cosine_alpha_bar(num_steps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule ``alpha_bar[0..num_steps]`` with ``alpha_bar[0] = 1``."""
    steps = torch.arange(num_steps + 1, dtype=torch.float64)
    values = torch.cos((steps / num_steps + s) / (1.0 + s) * torch.pi / 2.0) ** 2
    return (values / values[0]).clamp(1e-5, 1.0).float()


def q_sample_per_token(
    x0: torch.Tensor, noise_levels: torch.Tensor, alpha_bar: torch.Tensor, noise: torch.Tensor
) -> torch.Tensor:
    """Forward-diffuse `[B,T,D]` tokens with per-token levels `[B,T]`."""
    ab = alpha_bar.to(x0.device)[noise_levels][..., None]
    return ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise


@torch.no_grad()
def sample_windows(
    model: StateLatentX0Denoiser,
    history: torch.Tensor,
    horizon: int,
    alpha_bar: torch.Tensor,
    *,
    guidance_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    guidance_scale: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """DDPM-ancestral sampling of future tokens conditioned on clean history.

    ``history`` is `[batch, H, token_dim]` (already normalized like training
    tokens); returns the full `[batch, H + horizon, token_dim]` window. History
    tokens carry noise level 0 and are re-pinned after every step.

    ``guidance_fn`` maps the predicted clean window to a scalar cost per batch
    element (summed for backward); its gradient is subtracted from ``x0`` at
    every denoising step — in-loop analytic guidance, cost defined in
    normalized token space.
    """
    device = history.device
    batch, hist_len, token_dim = history.shape
    total = hist_len + horizon
    num_steps = alpha_bar.shape[0] - 1
    alpha_bar = alpha_bar.to(device)

    x = torch.empty(batch, total, token_dim, device=device)
    x[:, :hist_len] = history
    x[:, hist_len:] = torch.randn(batch, horizon, token_dim, device=device, generator=generator)

    levels = torch.zeros(batch, total, dtype=torch.long, device=device)
    for step in range(num_steps, 0, -1):
        levels[:, hist_len:] = step
        x0_pred = model(x, levels)

        if guidance_fn is not None:
            with torch.enable_grad():
                candidate = x0_pred.detach().requires_grad_(True)
                cost = guidance_fn(candidate).sum()
                (grad,) = torch.autograd.grad(cost, candidate)
            x0_pred = x0_pred - guidance_scale * grad

        ab_t, ab_prev = alpha_bar[step], alpha_bar[step - 1]
        alpha_t = ab_t / ab_prev
        beta_t = 1.0 - alpha_t
        future = x[:, hist_len:]
        x0_future = x0_pred[:, hist_len:]
        mean = (
            alpha_t.sqrt() * (1.0 - ab_prev) / (1.0 - ab_t) * future
            + ab_prev.sqrt() * beta_t / (1.0 - ab_t) * x0_future
        )
        if step > 1:
            var = beta_t * (1.0 - ab_prev) / (1.0 - ab_t)
            mean = mean + var.sqrt() * torch.randn(
                batch, horizon, token_dim, device=device, generator=generator
            )
        x[:, hist_len:] = mean
        x[:, :hist_len] = history
    return x


class StateLatentTransformerDenoiser(StateLatentX0Denoiser):
    """Backward-compatible alias accepting a shared per-batch timestep."""

    def __init__(
        self,
        token_dim: int,
        hidden_dim: int = 256,
        depth: int = 4,
        heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(token_dim, hidden_dim, depth, heads, dropout=dropout)

    def forward(self, noisy_tokens: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        if timesteps.dim() == 1:
            timesteps = timesteps[:, None].expand(-1, noisy_tokens.shape[1])
        return super().forward(noisy_tokens, timesteps)
