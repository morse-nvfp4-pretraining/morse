"""Unit tests for gradient/operand diagnostics, HF export naming, and downstream bootstrap/McNemar statistics."""
from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from morse_nvfp4 import diagnostics, downstream, export_hf
from morse_nvfp4.models import TRAINING_MODELS, get_spec


def test_diagnostics_tensor_stats_and_quantizers():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(32, 128, generator=g)
    stats = diagnostics.tensor_stats(x, channels_dim=1)
    assert math.isfinite(stats["kurtosis"])
    assert 2.0 < stats["kurtosis"] < 4.5
    assert stats["rms"] > 0

    zero_stats = diagnostics.tensor_stats(torch.zeros(16, 128))
    assert math.isfinite(zero_stats["kurtosis"])
    assert zero_stats["exact_zero"] == 1.0

    q_nv, scales = diagnostics.nvfp4(x)
    assert q_nv.shape == x.shape
    metrics = diagnostics.operand_metrics(x, q_nv, scales)
    assert 0.0 < metrics["rel_mse"] < 0.05

    q_morse, _ = diagnostics.morse_rule(x, 0.25, "4d", 0.96285751)
    assert q_morse.shape == x.shape
    assert torch.isfinite(q_morse).all()


def test_diagnostics_gradient_moments_and_linear_battery():
    g = torch.Generator().manual_seed(11)
    ref = torch.randn(16, 32, generator=g)
    gm = diagnostics.GradientMoments({"w": ref})
    bias = 0.05 * torch.ones_like(ref)
    for _ in range(8):
        noise = 0.02 * torch.randn(16, 32, generator=g)
        gm.add({"w": ref + bias + noise})
    row = gm.metrics("w")
    assert row["draws"] == 8
    assert row["variance"] > 0
    assert row["bias2"] > 0
    assert math.isfinite(row["cos"])

    x = torch.randn(128, 128, generator=g)
    w = torch.randn(128, 128, generator=g)
    dy = torch.randn(128, 128, generator=g)
    battery = diagnostics.linear_battery(x, w, dy, draws=2, generator=g, recipes=("morse_4d", "nvfp4_sr"))
    assert "morse_4d" in battery
    assert "nvfp4_sr" in battery
    assert "dgrad" in battery["morse_4d"]
    assert "wgrad" in battery["morse_4d"]


@pytest.mark.parametrize("model_name", TRAINING_MODELS)
def test_export_hf_native_names(model_name):
    spec = get_spec(model_name)
    shapes = spec.parameter_shapes()
    stored = {k: torch.empty(v, dtype=torch.bfloat16) for k, v in shapes.items()}
    native = export_hf.native_names(stored, spec)
    assert set(native) == set(shapes)


def test_downstream_mcnemar_and_summarize():
    rng = np.random.default_rng(77)
    a = np.array([1, 1, 1, 0, 1, 0, 0, 1], dtype=float)
    b = np.array([1, 0, 1, 1, 0, 0, 0, 1], dtype=float)
    mc = downstream.mcnemar(a, b)
    assert mc["a_only"] == 2
    assert mc["b_only"] == 1
    assert mc["n"] == 8
    assert mc["mcnemar_se"] > 0

    # End-to-end summarize on synthetic 8-task items with paired doc hashes
    n_docs = 20
    doc_ids = list(range(n_docs))
    doc_hashes = [f"h{i}" for i in range(n_docs)]

    def make_label(acc_shift):
        items = {}
        for task, metric in downstream.TASKS.items():
            scores = (rng.random(n_docs) < (0.5 + acc_shift)).astype(float).tolist()
            entry = {"doc_id": doc_ids, "doc_hash": doc_hashes, metric: scores}
            if task == "lambada_openai":
                entry["loglik"] = [-2.0] * n_docs
            items[task] = entry
        return {"complete": {"heldout_ce": 2.75 - acc_shift}, "items": items}

    labels = {
        "100tpp-bf16": make_label(0.1),
        "100tpp-nv-mixed": make_label(0.0),
        "100tpp-morse-4d": make_label(0.08),
    }
    summary = downstream.summarize(labels)
    assert summary["schema"] == "downstream-summary-v1"
    assert "100tpp-morse-4d - 100tpp-bf16" in summary["contrasts"]
    assert "100tpp-morse-4d - 100tpp-nv-mixed" in summary["contrasts"]
    assert "pooled morse-4d - nv-mixed" in summary["contrasts"]
    for label in labels:
        assert 0.0 <= summary["accuracy"][label]["average"] <= 1.0
