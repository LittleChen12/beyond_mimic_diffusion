"""Conditional motion-intent VAE for BeyondMimic distillation (paper Fig. 7B).

The encoder sees only motion-reference observations and produces a latent that
captures motion intent, ``z = E(psi, e_anchor)``. The decoder combines that
latent with proprioception to reconstruct the teacher action,
``a_hat = D(z, [g, omega, theta, theta_dot, a_last])``. Input/output
normalization is stored as buffers so a trained checkpoint is self-contained
for closed-loop deployment.
"""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install the torch extra to use beyondmimic_repro.vae.torch_model") from exc


def _mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for width in hidden_dims:
        layers += [nn.Linear(prev, width), nn.ELU()]
        prev = width
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class MotionIntentVAE(nn.Module):
    """Encode motion-reference intent and decode actions from proprioception.

    Args:
        encoder_dim: dimension of the motion-reference input ``(psi, e_anchor)``.
        proprio_dim: dimension of the decoder proprioception conditioning.
        action_dim: dimension of the reconstructed joint action.
        latent_dim: latent size (paper: 32).
        hidden_dims: shared MLP widths for encoder and decoder (paper: 2048/1024/512).
    """

    def __init__(
        self,
        encoder_dim: int,
        proprio_dim: int,
        action_dim: int,
        latent_dim: int = 32,
        hidden_dims: tuple[int, ...] = (2048, 1024, 512),
    ) -> None:
        super().__init__()
        self.encoder_dim = encoder_dim
        self.proprio_dim = proprio_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.hidden_dims = tuple(hidden_dims)

        self.encoder_backbone = _mlp(encoder_dim, self.hidden_dims, self.hidden_dims[-1])
        self.mu_head = nn.Linear(self.hidden_dims[-1], latent_dim)
        self.logvar_head = nn.Linear(self.hidden_dims[-1], latent_dim)
        self.decoder = _mlp(latent_dim + proprio_dim, self.hidden_dims, action_dim)

        # normalization buffers (identity until fitted from data)
        self.register_buffer("encoder_mean", torch.zeros(encoder_dim))
        self.register_buffer("encoder_std", torch.ones(encoder_dim))
        self.register_buffer("proprio_mean", torch.zeros(proprio_dim))
        self.register_buffer("proprio_std", torch.ones(proprio_dim))
        self.register_buffer("action_mean", torch.zeros(action_dim))
        self.register_buffer("action_std", torch.ones(action_dim))

    def set_normalization(
        self,
        encoder_mean: torch.Tensor,
        encoder_std: torch.Tensor,
        proprio_mean: torch.Tensor,
        proprio_std: torch.Tensor,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
        eps: float = 1e-6,
    ) -> None:
        """Store input/output normalization statistics as buffers."""
        self.encoder_mean.copy_(encoder_mean)
        self.encoder_std.copy_(encoder_std.clamp_min(eps))
        self.proprio_mean.copy_(proprio_mean)
        self.proprio_std.copy_(proprio_std.clamp_min(eps))
        self.action_mean.copy_(action_mean)
        self.action_std.copy_(action_std.clamp_min(eps))

    def encode(self, reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return latent distribution parameters ``(mu, logvar)`` for intent input."""
        hidden = self.encoder_backbone((reference - self.encoder_mean) / self.encoder_std)
        return self.mu_head(hidden), self.logvar_head(hidden).clamp(min=-10.0, max=10.0)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        eps = torch.randn_like(mu)
        return mu + eps * torch.exp(0.5 * logvar)

    def decode(self, latent: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """Decode a normalized action, then de-normalize to joint space."""
        proprio_norm = (proprio - self.proprio_mean) / self.proprio_std
        normalized_action = self.decoder(torch.cat([latent, proprio_norm], dim=-1))
        return normalized_action * self.action_std + self.action_mean

    def forward(
        self, reference: torch.Tensor, proprio: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(reference)
        latent = self.reparameterize(mu, logvar)
        action = self.decode(latent, proprio)
        return action, mu, logvar, latent


def motion_vae_loss(
    reconstruction: torch.Tensor,
    target_action: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 0.01,
    action_std: "torch.Tensor | float" = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Modified ELBO: reconstruction MSE (in normalized action space) + beta * KL.

    Reconstruction is measured in the normalized action space so ``beta`` stays
    comparable to the paper regardless of per-joint scaling. Returns
    ``(total, reconstruction, kl)``.
    """
    scaled_error = (reconstruction - target_action) / action_std
    recon = torch.mean(torch.sum(scaled_error**2, dim=-1))
    kl = torch.mean(-0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1))
    return recon + beta * kl, recon, kl


class ConditionalActionVAE(nn.Module):
    """Legacy state+action encoder VAE kept for the synthetic smoke pipeline."""

    def __init__(self, state_dim: int, action_dim: int, latent_dim: int = 32, hidden_dim: int = 256) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(state_dim + latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def encode(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(torch.cat([state, action], dim=-1))
        return self.mu(hidden), self.logvar(hidden).clamp(min=-10.0, max=10.0)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        eps = torch.randn_like(mu)
        return mu + eps * torch.exp(0.5 * logvar)

    def decode(self, state: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([state, latent], dim=-1))

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(state, action)
        latent = self.reparameterize(mu, logvar)
        return self.decode(state, latent), mu, logvar


def vae_loss(recon: torch.Tensor, target: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float = 1e-3) -> torch.Tensor:
    recon_loss = torch.mean((recon - target) ** 2)
    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl
