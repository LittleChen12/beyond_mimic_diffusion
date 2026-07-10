from __future__ import annotations

import numpy as np
import pytest

from beyondmimic_repro.vae.latent import kl_standard_normal, reparameterize

torch = pytest.importorskip("torch")

from beyondmimic_repro.vae.torch_model import MotionIntentVAE, motion_vae_loss  # noqa: E402


def test_reparameterize_shape() -> None:
    mu = np.zeros(4)
    logvar = np.zeros(4)
    eps = np.ones(4)
    latent = reparameterize(mu, logvar, eps)
    assert latent.shape == (4,)
    assert np.allclose(latent, 1.0)


def test_kl_standard_normal_zero() -> None:
    assert kl_standard_normal(np.zeros(3), np.zeros(3)) == 0.0


def test_motion_intent_vae_shapes() -> None:
    model = MotionIntentVAE(encoder_dim=55, proprio_dim=75, action_dim=23, latent_dim=32, hidden_dims=(64, 32))
    reference = torch.randn(8, 55)
    proprio = torch.randn(8, 75)
    action, mu, logvar, latent = model(reference, proprio)
    assert action.shape == (8, 23)
    assert mu.shape == logvar.shape == latent.shape == (8, 32)
    loss, recon, kl = motion_vae_loss(action, torch.randn(8, 23), mu, logvar, beta=0.01)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert float(kl) >= 0.0


def test_motion_intent_vae_normalization_roundtrip() -> None:
    model = MotionIntentVAE(encoder_dim=3, proprio_dim=2, action_dim=2, latent_dim=4, hidden_dims=(16,))
    model.set_normalization(
        encoder_mean=torch.tensor([1.0, 2.0, 3.0]),
        encoder_std=torch.tensor([2.0, 2.0, 2.0]),
        proprio_mean=torch.zeros(2),
        proprio_std=torch.ones(2),
        action_mean=torch.tensor([10.0, -10.0]),
        action_std=torch.tensor([5.0, 5.0]),
    )
    # decoding produces actions in the de-normalized range around action_mean
    latent = torch.zeros(4, 4)
    proprio = torch.zeros(4, 2)
    action = model.decode(latent, proprio)
    assert action.shape == (4, 2)
    # buffers persist through state_dict round trips
    clone = MotionIntentVAE(encoder_dim=3, proprio_dim=2, action_dim=2, latent_dim=4, hidden_dims=(16,))
    clone.load_state_dict(model.state_dict())
    assert torch.allclose(clone.action_mean, model.action_mean)
    assert torch.allclose(clone.decode(latent, proprio), action)
