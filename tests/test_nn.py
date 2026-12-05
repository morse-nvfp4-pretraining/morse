"""Unit tests for drop-in MorseLinear, patch_linear, and exact backward unbiasedness."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from morse_nvfp4 import MorseLinear, encode_morse_forward, morse_linear, patch_linear


def test_morse_linear_shapes_and_non_multiple_padding():
    torch.manual_seed(7)
    layer = MorseLinear(50, 73, bias=True, rule="4d")
    x = torch.randn(3, 19, 50, requires_grad=True)
    y = layer(x)
    assert y.shape == (3, 19, 73)
    y.square().mean().backward()
    assert x.grad is not None and x.grad.shape == x.shape
    assert layer.weight.grad is not None and layer.weight.grad.shape == layer.weight.shape
    assert layer.bias.grad is not None and layer.bias.grad.shape == layer.bias.shape
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(layer.weight.grad).all()


def test_morse_linear_backward_is_unbiased_on_outlier_inputs():
    """With forward_nvfp4=False, Morse-4d backward must match exact FP32 dX and dW in expectation."""
    torch.manual_seed(42)
    m, k, n = 64, 64, 64
    x = torch.randn(m, k)
    x[3, 11] = 25.0  # strong activation outlier
    w = torch.randn(n, k)
    dy = torch.randn(m, n)
    dy[7, 5] = -30.0  # strong gradient spike

    exact_dx = dy @ w
    exact_dw = dy.T @ x

    draws = 192
    acc_dx = torch.zeros_like(exact_dx, dtype=torch.float64)
    acc_dw = torch.zeros_like(exact_dw, dtype=torch.float64)
    for _ in range(draws):
        x_in = x.clone().requires_grad_(True)
        w_in = w.clone().requires_grad_(True)
        out = morse_linear(x_in, w_in, None, rule="4d", forward_nvfp4=False, backward_nvfp4=True)
        out.backward(dy)
        acc_dx += x_in.grad.double()
        acc_dw += w_in.grad.double()

    rel_dx = float((acc_dx / draws - exact_dx.double()).norm() / exact_dx.double().norm())
    rel_dw = float((acc_dw / draws - exact_dw.double()).norm() / exact_dw.double().norm())
    # Expected MC error at 192 draws is sqrt(phi / 192) ~ 0.85%; unbiased estimators sit well below 2.5%
    assert rel_dx < 0.025, f"dX running mean error too high: {rel_dx:.4f}"
    assert rel_dw < 0.025, f"dW running mean error too high: {rel_dw:.4f}"


def test_patch_linear_preserves_state_dict_and_exclusions():
    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(32, 64)
            self.fc1 = nn.Linear(64, 128)
            self.fc2 = nn.Linear(128, 64)
            self.lm_head = nn.Linear(64, 32)
            self.tiny_gate = nn.Linear(64, 4)

        def forward(self, x):
            return self.lm_head(self.fc2(torch.relu(self.fc1(self.embed(x))))) + self.tiny_gate(self.embed(x)).sum(-1, keepdim=True)

    torch.manual_seed(0)
    model = TinyBlock()
    orig_keys = list(model.state_dict().keys())
    orig_w1 = model.fc1.weight

    summary = patch_linear(model, rule="4d")
    assert set(summary["patched"]) == {"fc1", "fc2"}
    assert set(summary["skipped"]) == {"embed", "lm_head", "tiny_gate"}
    assert isinstance(model.fc1, MorseLinear)
    assert isinstance(model.fc2, MorseLinear)
    assert type(model.embed) is nn.Linear
    assert type(model.lm_head) is nn.Linear
    # Exact parameter sharing & identical state_dict keys
    assert model.fc1.weight is orig_w1
    assert list(model.state_dict().keys()) == orig_keys

    # Training step works end-to-end
    x = torch.randn(8, 32)
    loss = model(x).square().mean()
    loss.backward()
    assert model.fc1.weight.grad is not None
    assert torch.isfinite(model.fc1.weight.grad).all()


def test_encode_morse_forward_is_deterministic_and_accurate():
    torch.manual_seed(11)
    x = torch.randn(32, 128)
    q1 = encode_morse_forward(x, rule="4d")
    q2 = encode_morse_forward(x, rule="4d")
    assert torch.equal(q1, q2)
    rel_mse = float((q1 - x).square().sum() / x.square().sum())
    assert 0.005 < rel_mse < 0.009, f"Unexpected forward Morse-4d rel MSE: {rel_mse}"


def test_invalid_rule_rejected():
    with pytest.raises(ValueError):
        MorseLinear(32, 32, rule="bad")
    with pytest.raises(ValueError):
        MorseLinear(32, 32, rotation_block=32)


def test_patch_transformer_engine_wires_ablation_runtime(monkeypatch):
    from contextlib import contextmanager
    import sys
    import types
    import morse_nvfp4.ablation as ablation_mod
    from morse_nvfp4.nn import patch_transformer_engine

    calls = {}

    class FakeAdapter:
        def bind_modules(self, modules, shapes, *, tokens):
            calls["modules"] = list(modules)
            calls["shapes"] = dict(shapes)
            calls["tokens"] = tokens

        def set_proof_enabled(self, enabled):
            calls["proof"] = enabled

    @contextmanager
    def fake_runtime(**kwargs):
        calls["runtime_kwargs"] = kwargs
        yield FakeAdapter()

    @contextmanager
    def fake_autocast(**kwargs):
        calls["autocast_kwargs"] = kwargs
        yield

    class FakeRecipe:
        pass

    # Build a fake Transformer Engine Linear module
    class Linear(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(64, 32, dtype=torch.bfloat16))

    Linear.__module__ = "transformer_engine.pytorch.module.linear"

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = Linear()
            self.skip = Linear()

    fake_te = types.SimpleNamespace(fp8_autocast=fake_autocast)
    fake_recipe_mod = types.SimpleNamespace(NVFP4BlockScaling=FakeRecipe)
    monkeypatch.setitem(sys.modules, "transformer_engine", types.SimpleNamespace(pytorch=fake_te))
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", fake_te)
    monkeypatch.setitem(sys.modules, "transformer_engine.common", types.SimpleNamespace(recipe=fake_recipe_mod))
    monkeypatch.setitem(sys.modules, "transformer_engine.common.recipe", fake_recipe_mod)
    monkeypatch.setattr(ablation_mod, "quartet2_ablation_runtime", fake_runtime)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 0))

    model = FakeModel()
    with patch_transformer_engine(model, tokens=256, rule="4d", exclude=("skip",)) as adapter:
        assert isinstance(adapter, FakeAdapter)
    assert calls["modules"] == ["fc"]
    assert calls["shapes"] == {"fc": (64, 32)}
    assert calls["tokens"] == 256
    assert calls["proof"] is False
    assert calls["runtime_kwargs"] == {"backward": "morse_4d", "forward": "morse_4d", "weight_cache": "per_forward"}
    assert calls["autocast_kwargs"]["enabled"] is True
    assert isinstance(calls["autocast_kwargs"]["fp8_recipe"], FakeRecipe)
