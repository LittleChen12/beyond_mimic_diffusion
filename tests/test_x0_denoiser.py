"""Tests for the x0 denoiser, per-token diffusion, and conditional sampling."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from beyondmimic_repro.diffusion.torch_denoiser import (  # noqa: E402
    StateLatentTransformerDenoiser,
    StateLatentX0Denoiser,
    cosine_alpha_bar,
    q_sample_per_token,
    sample_windows,
)


def _tiny_model(token_dim=6):
    torch.manual_seed(0)
    return StateLatentX0Denoiser(token_dim, hidden_dim=32, depth=1, heads=2, max_len=12)


def test_forward_shapes_per_token_levels():
    model = _tiny_model()
    tokens = torch.randn(3, 10, 6)
    levels = torch.randint(0, 21, (3, 10))
    out = model(tokens, levels)
    assert out.shape == tokens.shape


def test_forward_rejects_mismatched_levels():
    model = _tiny_model()
    with pytest.raises(ValueError, match="noise_levels"):
        model(torch.randn(2, 10, 6), torch.randint(0, 21, (2, 9)))


def test_cosine_alpha_bar_endpoints():
    ab = cosine_alpha_bar(20)
    assert ab.shape == (21,)
    assert ab[0] == pytest.approx(1.0)
    assert float(ab[-1]) < 0.01
    assert bool((ab[1:] < ab[:-1]).all())


def test_q_sample_per_token_level_zero_is_identity():
    x0 = torch.randn(2, 5, 4)
    noise = torch.randn_like(x0)
    ab = cosine_alpha_bar(20)
    levels = torch.zeros(2, 5, dtype=torch.long)
    assert torch.allclose(q_sample_per_token(x0, levels, ab, noise), x0, atol=1e-5)
    # max level ~ pure noise
    levels_max = torch.full((2, 5), 20, dtype=torch.long)
    noisy = q_sample_per_token(x0, levels_max, ab, noise)
    assert torch.allclose(noisy, ab[-1].sqrt() * x0 + (1 - ab[-1]).sqrt() * noise, atol=1e-5)


def test_sample_windows_pins_history_and_is_finite():
    model = _tiny_model()
    history = torch.randn(2, 4, 6)
    ab = cosine_alpha_bar(20)
    out = sample_windows(model, history, horizon=8, alpha_bar=ab)
    assert out.shape == (2, 12, 6)
    assert torch.allclose(out[:, :4], history)
    assert torch.isfinite(out).all()


def test_sample_windows_guidance_moves_output():
    model = _tiny_model()
    history = torch.randn(1, 4, 6)
    ab = cosine_alpha_bar(20)

    def cost(window: torch.Tensor) -> torch.Tensor:
        # pull the first token dim toward large values
        return -window[..., 0].sum(dim=(-1,))

    torch.manual_seed(3)
    base = sample_windows(model, history, horizon=8, alpha_bar=ab,
                          generator=torch.Generator().manual_seed(7))
    torch.manual_seed(3)
    guided = sample_windows(model, history, horizon=8, alpha_bar=ab, guidance_fn=cost,
                            guidance_scale=0.5, generator=torch.Generator().manual_seed(7))
    assert float(guided[:, 4:, 0].mean()) > float(base[:, 4:, 0].mean())


def test_tiny_overfit_x0_objective():
    torch.manual_seed(1)
    data = torch.randn(64, 8, 6)
    model = _tiny_model()
    ab = cosine_alpha_bar(20)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    def loss_value() -> torch.Tensor:
        levels = torch.randint(0, 21, (64, 8))
        noise = torch.randn_like(data)
        return torch.mean((model(q_sample_per_token(data, levels, ab, noise), levels) - data) ** 2)

    with torch.no_grad():
        initial = float(loss_value())
    for _ in range(150):
        loss = loss_value()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        final = float(loss_value())
    assert final < initial * 0.5


def test_legacy_alias_accepts_shared_timestep():
    model = StateLatentTransformerDenoiser(6, hidden_dim=32, depth=1, heads=2)
    out = model(torch.randn(2, 8, 6), torch.randint(0, 100, (2,)))
    assert out.shape == (2, 8, 6)
