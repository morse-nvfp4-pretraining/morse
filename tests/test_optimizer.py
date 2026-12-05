"""Unit tests for optimizer routing audits, BatchedMuon equivalence, and norm env helpers."""
from __future__ import annotations

from contextlib import nullcontext
import types
import pytest
import torch

from morse_nvfp4.models import TRAINING_MODELS, get_spec
from morse_nvfp4.optimizer import (
    apply_normalization_kernels,
    audit_parameter_routing,
    batched_muon_class,
    merge_owners,
    optimizer_selection,
    settings_for,
)


def _mock_named_params(spec):
    params = []
    emb = None
    for name, shape in spec.parameter_shapes().items():
        p = torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16))
        if name == "embedding.word_embeddings.weight":
            p.is_embedding_or_output_parameter = True
            emb = p
        params.append((name, p))
    if spec.tie_embeddings and emb is not None:
        params.append(("output_layer.weight", emb))
    return params


@pytest.mark.parametrize("model_name", TRAINING_MODELS)
def test_parameter_routing_muon_and_adamw(model_name):
    spec = get_spec(model_name)
    named = _mock_named_params(spec)
    muon_audit = audit_parameter_routing(named, spec, optimizer="muon")
    assert muon_audit["counts"]["total_parameters"] == spec.parameters
    assert muon_audit["counts"]["muon_parameters"] > 0
    assert muon_audit["counts"]["adam_parameters"] > 0

    adamw_audit = audit_parameter_routing(named, spec, optimizer="adamw")
    assert adamw_audit["counts"]["total_parameters"] == spec.parameters
    assert adamw_audit["counts"]["muon_parameters"] == 0
    assert adamw_audit["counts"]["adam_parameters"] == spec.parameters


def test_optimizer_selection_and_normalization_kernels():
    assert optimizer_selection("muon") == "muon"
    assert optimizer_selection("adamw") == "adamw"
    assert settings_for(get_spec("qwen3.5-0.8b"), "muon")["optimizer"] == "muon"
    assert settings_for(get_spec("qwen3.5-0.8b"), "adamw")["optimizer"] == "adam"
    with pytest.raises(ValueError):
        optimizer_selection("sgd")

    env = {}
    assert apply_normalization_kernels({"normalization_kernels": "stock"}, environ=env) == {}
    applied = apply_normalization_kernels({"normalization_kernels": "cudnn"}, environ=env)
    assert applied["NVTE_NORM_FWD_USE_CUDNN"] == "1"
    assert env["NVTE_NORM_BWD_USE_CUDNN"] == "1"


def test_merge_owners_validation():
    expected = {"a", "b"}
    ok, masters = merge_owners(
        [{"rank": 0, "masters": {"a": "h1"}}, {"rank": 1, "masters": {"b": "h2"}}],
        expected,
        layerwise=True,
    )
    assert ok["passed"] is True
    assert masters == {"a": "h1", "b": "h2"}

    ok_rep, _ = merge_owners(
        [{"rank": 0, "masters": {"a": "h1", "b": "h2"}}, {"rank": 1, "masters": {"a": "h1", "b": "h2"}}],
        expected,
        layerwise=False,
    )
    assert ok_rep["expected_owner_multiplicity"] == 2

    with pytest.raises(RuntimeError):
        merge_owners(
            [{"rank": 0, "masters": {"a": "h1", "b": "h2"}}, {"rank": 1, "masters": {"a": "DIFF", "b": "h2"}}],
            expected,
            layerwise=False,
        )


def test_batched_muon_step_matches_sequential():
    def stock_ns(X, a, b, c, tp_group=None):
        A = X @ X.T
        B = b * A + c * (A @ A)
        return a * X + B @ X

    muon_utils = types.SimpleNamespace(newton_schulz_step=stock_ns)
    utils = types.SimpleNamespace(fp32_matmul_precision=lambda prec: nullcontext())

    class FakeNativeMuon:
        def __init__(self, params, lr=1e-2, weight_decay=0.1, momentum=0.95):
            self.param_groups = [{"params": list(params), "lr": lr, "weight_decay": weight_decay, "momentum": momentum}]
            self.state = {}
            self.weight_decay_method = "decoupled"
            self.split_qkv = False
            self.is_qkv_fn = lambda p: False
            self.tp_mode = "blockwise"
            self.pg_collection = None
            self.nesterov = True
            self.fp32_matmul_prec = "medium"

        def _init_group(self, group):
            for p in group["params"]:
                self.state.setdefault(p, {"momentum_buffer": torch.zeros_like(p)})

        def _apply_weight_decay_inplace(self, p, grad, lr, decay):
            if decay:
                p.add_(p, alpha=-decay * lr)

        def scaled_orthogonalize_fn(self, x, *_):
            return muon_utils.newton_schulz_step(x, 3.4445, -4.7750, 2.0315)

        def orthogonalize(self, p, grad, **kwargs):
            return self.scaled_orthogonalize_fn(grad)

        @torch.no_grad()
        def step(self):
            for group in self.param_groups:
                self._init_group(group)
                lr, decay, m = group["lr"], group["weight_decay"], group["momentum"]
                for p in group["params"]:
                    self._apply_weight_decay_inplace(p, p.grad, lr, decay)
                    buf = self.state[p]["momentum_buffer"]
                    buf.lerp_(p.grad, 1 - m)
                    g = p.grad.lerp(buf, m)
                    p.add_(self.orthogonalize(p, g), alpha=-lr)

    Batched, batched_ns = batched_muon_class(FakeNativeMuon, muon_utils, utils)
    muon_utils.newton_schulz_step = batched_ns

    g = torch.Generator().manual_seed(17)
    base_params = [torch.randn(16, 32, generator=g) for _ in range(3)] + [torch.randn(8, 16, generator=g)]
    grads = [torch.randn_like(p) for p in base_params]

    seq_params = [p.clone() for p in base_params]
    bat_params = [p.clone() for p in base_params]
    for p, gr in zip(seq_params, grads):
        p.grad = gr.clone()
    for p, gr in zip(bat_params, grads):
        p.grad = gr.clone()

    seq_opt = FakeNativeMuon(seq_params)
    bat_opt = Batched(bat_params)
    for _ in range(3):
        seq_opt.step()
        bat_opt.step()

    for p_seq, p_bat in zip(seq_params, bat_params):
        assert torch.allclose(p_seq, p_bat, atol=1e-5, rtol=1e-5)
