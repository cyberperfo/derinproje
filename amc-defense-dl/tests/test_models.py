"""Model birim testleri:  python -m pytest -q tests/test_models.py"""
import math

import pytest
import torch

from src.models import (
    MODEL_REGISTRY, IQFeatureExpander, build_model, count_parameters, make_criterion, model_summary,
)


@pytest.mark.parametrize("name", list(MODEL_REGISTRY))
@pytest.mark.parametrize("features", ["iq", "iq_ap"])
def test_forward_shape(name, features):
    model = build_model(name, input_features=features).eval()
    logits = model(torch.randn(8, 2, 128))
    assert logits.shape == (8, 11)
    assert torch.isfinite(logits).all()


def test_attention_weights_are_distribution():
    model = build_model("cnn_bilstm_attn").eval()
    _, w = model(torch.randn(4, 2, 128), return_attention=True)
    assert w.shape == (4, 64)
    assert torch.allclose(w.sum(dim=1), torch.ones(4), atol=1e-5)
    assert (w >= 0).all()


@pytest.mark.parametrize("name", list(MODEL_REGISTRY))
def test_backward_and_one_step_reduces_loss(name):
    torch.manual_seed(0)
    model = build_model(name)
    x, y = torch.randn(32, 2, 128), torch.randint(0, 11, (32,))
    crit = make_criterion(0.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    losses = []
    for _ in range(15):  # küçük bir batch'i ezberleyebilmeli
        opt.zero_grad()
        loss = crit(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert losses[-1] < losses[0]


def test_phase_difference_invariant_to_constant_phase():
    fx = IQFeatureExpander("iq_ap")
    x = torch.randn(2, 2, 128)
    th = 1.234
    c, s = math.cos(th), math.sin(th)
    xr = torch.stack([c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1]], dim=1)
    a, b = fx(x), fx(xr)
    assert torch.allclose(a[:, 2], b[:, 2], atol=1e-5)          # genlik
    assert torch.allclose(a[:, 3, 1:], b[:, 3, 1:], atol=1e-4)  # faz farkı


def test_summary_and_param_count():
    for name in MODEL_REGISTRY:
        m = build_model(name)
        assert count_parameters(m) > 10_000
        assert "TOPLAM" in model_summary(m)
